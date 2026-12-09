import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";
import { defaultCapturePolicy } from "../capture/trajectory.js";
import { OperatorControlPlaneServer } from "../control-plane/server.js";
import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import { MovementControlService, type MovementGateStrengthSummary, type MovementTrainSummary } from "./control.js";
import type { MovementEpisode } from "./events.js";
import {
  describeGateStrength,
  gateRefusalReasons,
  gateWeakened,
  measureGateStrength,
  resolveGateThresholds,
  suggestGateThresholds,
  summarizeGateForPromotion,
  summarizeGateSamples,
  type GateHeldOutSample,
} from "./gate-strength.js";
import { MOVEMENT_CANDIDATE_REGISTRY, trainAndPromoteMovementModel, type MovementPromotionRecord } from "./promotion.js";
import { MovementRecordingManager } from "./recording-session.js";
import { SimulatedInputEventSource, recordEpisode, synthesizeDrag } from "./source.js";
import { FileMovementDatasetStore } from "./store.js";

const fixedNow = () => new Date("2026-12-09T00:00:00.000Z");

/** A 5×5 grid of drags in 0°–120° / 90–900 px plus three off-distribution outliers. */
async function gridWithOutliers(label = "drag"): Promise<MovementEpisode[]> {
  const out: MovementEpisode[] = [];
  let i = 0;
  const push = async (from: { x: number; y: number }, angle: number, distance: number, durationMs: number, curvature: number) => {
    const theta = (angle * Math.PI) / 180;
    const to = { x: Math.round(from.x + distance * Math.cos(theta)), y: Math.round(from.y + distance * Math.sin(theta)) };
    i += 1;
    const source = new SimulatedInputEventSource(synthesizeDrag({ from, to, durationMs, curvature, jitter: 0.3, seed: i, steps: 24 }));
    out.push(await recordEpisode(source, { id: `${label}-${String(i).padStart(3, "0")}`, label, now: fixedNow }));
  };
  for (const angle of [0, 30, 60, 90, 120]) {
    for (const distance of [90, 160, 300, 550, 900]) await push({ x: 500, y: 200 }, angle, distance, 400 + distance / 3, 0.1 + angle / 900);
  }
  await push({ x: 1500, y: 900 }, 240, 1400, 700, 0.6);
  await push({ x: 1500, y: 900 }, 200, 1200, 700, -0.5);
  await push({ x: 1500, y: 900 }, 300, 60, 700, 0.7);
  return out;
}

const sample = (over: Partial<GateHeldOutSample>): GateHeldOutSample => ({
  id: "x",
  label: "drag",
  fold: 0,
  errorPx: 1,
  normalizedError: 0.05,
  supported: true,
  spreadRatio: 0.5,
  extrapolation: 0,
  novelty: 0.5,
  reasons: [],
  ...over,
});

describe("gate-strength aggregation", () => {
  const thresholds = resolveGateThresholds();

  it("classifies refusals with the gate's own comparisons", () => {
    expect(thresholds).toEqual({ maxSpreadRatio: 1.25, maxExtrapolation: 1, maxNovelty: 3 });
    expect(gateRefusalReasons(sample({}), thresholds)).toEqual([]);
    expect(gateRefusalReasons(sample({ spreadRatio: 2, extrapolation: 1.5, novelty: 4 }), thresholds)).toEqual([
      "spread",
      "extrapolation",
      "novelty",
    ]);
    expect(gateRefusalReasons(sample({ supported: false, spreadRatio: 9 }), thresholds)).toEqual([]);
    expect(resolveGateThresholds({ maxSpreadRatio: -1, maxNovelty: 5 })).toEqual({ maxSpreadRatio: 1.25, maxExtrapolation: 1, maxNovelty: 5 });
  });

  it("reaches each verdict", () => {
    const calm = Array.from({ length: 9 }, (_, i) => sample({ id: `a${i}`, normalizedError: 0.04 }));
    expect(summarizeGateSamples([], thresholds).verdict).toBe("unsupported");
    expect(summarizeGateSamples(calm.map((s) => ({ ...s, supported: false })), thresholds).verdict).toBe("unsupported");
    expect(summarizeGateSamples(calm.slice(0, 2), thresholds).verdict).toBe("insufficient-data");
    expect(summarizeGateSamples(calm, thresholds).verdict).toBe("silent");

    const good = summarizeGateSamples([...calm, sample({ id: "bad", spreadRatio: 3, normalizedError: 0.4 })], thresholds);
    expect(good).toMatchObject({ verdict: "useful", supported: 10, refused: 1, refusalRate: 0.1, reasonCounts: { spread: 1 } });
    expect(good.lift).toBeCloseTo(10, 6);

    const blind = summarizeGateSamples([...calm, sample({ id: "ok", novelty: 9, normalizedError: 0.04 })], thresholds);
    expect(blind).toMatchObject({ verdict: "uninformative", lift: 1 });

    const strict = summarizeGateSamples(
      [...calm.slice(0, 5), ...calm.slice(5).map((s) => ({ ...s, extrapolation: 2, normalizedError: 0.5 }))],
      thresholds,
    );
    expect(strict).toMatchObject({ verdict: "over-refusing", refused: 4 });
    expect(summarizeGateSamples(calm.slice(0, 5), thresholds, { minSamples: 6 }).verdict).toBe("insufficient-data");
  });

  it("suggests positive per-metric quantile thresholds and projects their effect", () => {
    const samples = Array.from({ length: 30 }, (_, i) =>
      sample({ id: `s${i}`, spreadRatio: i / 10, extrapolation: 0, novelty: i / 5, normalizedError: 0.02 + i / 100 }),
    );
    const s = suggestGateThresholds(samples, thresholds, 0.1)!;
    expect(s.targetRefusalRate).toBe(0.1);
    // extrapolation never exceeds 0 → keeps the current threshold
    expect(s.thresholds.maxExtrapolation).toBe(1);
    expect(s.thresholds.maxSpreadRatio).toBeGreaterThan(2.5);
    expect(s.thresholds.maxSpreadRatio).toBeLessThan(2.9);
    expect(s.projected.refusalRate).toBeGreaterThan(0);
    expect(s.projected.refusalRate).toBeLessThanOrEqual(0.15);
    expect(s.projected.verdict).toBe("useful");
    expect(suggestGateThresholds(samples.slice(0, 2), thresholds, 0.1)).toBeUndefined();
  });
});

describe("measureGateStrength", () => {
  let episodes: MovementEpisode[];
  beforeAll(async () => {
    episodes = await gridWithOutliers();
  });

  it("reports an ungated kind as unsupported", () => {
    const report = measureGateStrength(MOVEMENT_CANDIDATE_REGISTRY.regression!, episodes);
    expect(report).toMatchObject({ candidate: "regression", folds: 5, overall: { verdict: "unsupported", evaluated: 28, supported: 0 } });
    expect(report.message).toMatch(/unsupported/);
  });

  it("finds the bootstrap ridge gate useful: rare refusals of much worse requests", () => {
    const report = measureGateStrength(MOVEMENT_CANDIDATE_REGISTRY["regression-bootstrap"]!, episodes);
    expect(report.overall).toMatchObject({ verdict: "useful", evaluated: 28, supported: 28 });
    expect(report.overall.refused).toBeGreaterThan(0);
    expect(report.overall.refusalRate).toBeLessThan(0.34);
    expect(report.overall.lift!).toBeGreaterThan(2);
    expect(Object.keys(report.perLabel)).toEqual(["drag"]);
    // Every sample's reasons agree with re-classifying it at the reported thresholds.
    for (const s of report.samples) expect(s.reasons).toEqual(gateRefusalReasons(s, report.thresholds));
    expect(report.suggested?.projected.supported).toBe(28);
    expect(report.message).toMatch(/suggested for ~10% refusals/);
    // deterministic
    expect(measureGateStrength(MOVEMENT_CANDIDATE_REGISTRY["regression-bootstrap"]!, episodes).overall).toEqual(report.overall);
  });

  it("over-refuses at absurdly strict thresholds and honours label filters / tiny datasets", () => {
    const strict = measureGateStrength(MOVEMENT_CANDIDATE_REGISTRY["regression-bootstrap"]!, episodes, {
      maxSpreadRatio: 0.01,
      maxNovelty: 0.01,
    });
    expect(strict.overall.verdict).toBe("over-refusing");
    expect(measureGateStrength(MOVEMENT_CANDIDATE_REGISTRY["regression-bootstrap"]!, episodes, { labels: ["nope"] })).toMatchObject({
      folds: 0,
      overall: { verdict: "unsupported", evaluated: 0 },
    });
    const tiny = measureGateStrength(MOVEMENT_CANDIDATE_REGISTRY["regression-bootstrap"]!, episodes.slice(0, 1));
    expect(describeGateStrength(tiny)).toMatch(/not enough demonstrations/);
  });
});

describe("movement.gate.strength RPC", () => {
  let root: string;
  let server: OperatorControlPlaneServer;

  beforeEach(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-gate-"));
    const runtime = new StandaloneOperatorRuntime({ rootDir: path.join(root, "operator") });
    const store = new FileMovementDatasetStore({
      rootDir: path.join(root, "movement"),
      consent: runtime.captureConsents,
      policy: () => ({ ...defaultCapturePolicy(), allowTrainingExport: true }),
    });
    await runtime.createCaptureConsent({ tier: "app", purpose: "learn" });
    await store.append(await gridWithOutliers());
    const movement = new MovementControlService({ store, manager: new MovementRecordingManager({ store }), sources: {} });
    server = new OperatorControlPlaneServer({ runtime, movement });
  });

  afterEach(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  it("defaults to regression-bootstrap, omits samples unless asked, and validates params", async () => {
    const res = await server.handle({ method: "movement.gate.strength", params: {} });
    expect(res.ok ? "" : res.error.message).toBe("");
    if (!res.ok) return;
    const summary = res.result as MovementGateStrengthSummary;
    expect(summary).toMatchObject({ candidate: "regression-bootstrap", overall: { verdict: "useful" } });
    expect(summary.samples).toBeUndefined();

    const withSamples = await server.handle({
      method: "movement.gate.strength",
      params: { candidate: "regression", samples: true, folds: 3 },
    });
    expect(withSamples).toMatchObject({ ok: true, result: { candidate: "regression", folds: 3, overall: { verdict: "unsupported" } } });
    if (withSamples.ok) expect((withSamples.result as MovementGateStrengthSummary).samples).toHaveLength(28);

    for (const [params, message] of [
      [{ candidate: "nope" }, /unknown movement model candidate/],
      [{ folds: 1 }, /folds/],
      [{ targetRefusalRate: 1.5 }, /targetRefusalRate/],
    ] as const) {
      const bad = await server.handle({ method: "movement.gate.strength", params });
      expect(bad).toMatchObject({ ok: false, error: { code: "INVALID_REQUEST" } });
      if (!bad.ok) expect(bad.error.message).toMatch(message);
    }
    expect(await server.handle({ method: "movement.gate.strength", params: { model: "ghost" } })).toMatchObject({
      ok: false,
      error: { code: "NOT_FOUND" },
    });
  });
});

describe("gate strength in the promotion record", () => {
  let root: string;
  let store: FileMovementDatasetStore;

  beforeEach(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-gate-promo-"));
    const runtime = new StandaloneOperatorRuntime({ rootDir: path.join(root, "operator") });
    store = new FileMovementDatasetStore({
      rootDir: path.join(root, "movement"),
      consent: runtime.captureConsents,
      policy: () => ({ ...defaultCapturePolicy(), allowTrainingExport: true }),
    });
    await runtime.createCaptureConsent({ tier: "app", purpose: "learn" });
    await store.append(await gridWithOutliers());
  });

  afterEach(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  it("gateWeakened only fires when a useful gate is replaced by a measurably weak one", () => {
    expect(gateWeakened("useful", "unsupported")).toBe(true);
    expect(gateWeakened("useful", "uninformative")).toBe(true);
    expect(gateWeakened("useful", "silent")).toBe(true);
    expect(gateWeakened("useful", "over-refusing")).toBe(true);
    expect(gateWeakened("useful", "insufficient-data")).toBe(false);
    expect(gateWeakened("useful", "useful")).toBe(false);
    expect(gateWeakened("uninformative", "unsupported")).toBe(false);
    expect(gateWeakened(undefined, "unsupported")).toBe(false);
  });

  it("records the winner's gate, persists it, and flags a promotion that weakens a useful gate", async () => {
    const bootstrap = MOVEMENT_CANDIDATE_REGISTRY["regression-bootstrap"]!;
    const plain = MOVEMENT_CANDIDATE_REGISTRY["regression"]!;

    const none = await trainAndPromoteMovementModel(store, { name: "nogate", candidates: [bootstrap], now: fixedNow });
    expect(none.record.gate).toBeUndefined();

    const first = await trainAndPromoteMovementModel(store, { name: "drags", candidates: [bootstrap], gateStrength: true, now: fixedNow });
    const gate = first.record.gate!;
    expect(gate).toMatchObject({ candidate: "regression-bootstrap", weakened: false, overall: { verdict: "useful" } });
    expect(gate.previousVerdict).toBeUndefined();
    expect(gate.overall.lift).toBeGreaterThan(1.5);
    expect(gate.perLabel.drag).toMatchObject({ verdict: "useful", supported: 28 });
    expect(gate.suggested?.thresholds.maxNovelty).toBeGreaterThan(0);
    expect(gate.message).toMatch(/^confidence gate useful \(/);
    expect(JSON.stringify(first.record)).not.toMatch(/"samples"/);
    const persisted = await store.loadPromotionRecord<MovementPromotionRecord>("drags");
    expect(persisted?.gate?.overall.verdict).toBe("useful");

    const second = await trainAndPromoteMovementModel(store, {
      name: "drags",
      candidates: [plain],
      gateStrength: { maxNovelty: 5 },
      now: fixedNow,
    });
    expect(second.record.gate).toMatchObject({
      candidate: "regression",
      previousVerdict: "useful",
      weakened: true,
      thresholds: { maxNovelty: 5 },
      overall: { verdict: "unsupported" },
    });
    expect(second.record.gate!.message).toMatch(/^WARNING: confidence gate unsupported replaces a useful gate/);
  });

  it("summarizeGateForPromotion drops per-sample detail and per-stat messages", () => {
    const report = {
      candidate: "c",
      kind: "k",
      folds: 3,
      thresholds: resolveGateThresholds(),
      overall: summarizeGateSamples([], resolveGateThresholds()),
      perLabel: {},
      samples: [sample({})],
      message: "",
    };
    const summary = summarizeGateForPromotion(report, "useful");
    expect(summary).toMatchObject({ previousVerdict: "useful", weakened: true, overall: { verdict: "unsupported" } });
    expect("message" in summary.overall).toBe(false);
    expect("samples" in summary).toBe(false);
  });

  it("movement.train measures the gate by default and skips it with gateStrength: false", async () => {
    const runtime = new StandaloneOperatorRuntime({ rootDir: path.join(root, "operator2") });
    const movement = new MovementControlService({ store, manager: new MovementRecordingManager({ store }), sources: {} });
    const server = new OperatorControlPlaneServer({ runtime, movement });
    const res = await server.handle({ method: "movement.train", params: { name: "drags", candidates: ["regression-bootstrap"] } });
    expect(res.ok ? "" : res.error.message).toBe("");
    if (!res.ok) return;
    const summary = res.result as MovementTrainSummary;
    expect(summary.gate?.overall.verdict).toBe("useful");
    expect(summary.message).toMatch(/confidence gate useful/);
    const got = await server.handle({ method: "movement.models.get", params: { name: "drags" } });
    expect(got).toMatchObject({ ok: true, result: { gate: { overall: { verdict: "useful" } } } });

    const off = await server.handle({
      method: "movement.train",
      params: { name: "drags2", candidates: ["regression-bootstrap"], gateStrength: false },
    });
    expect(off.ok && (off.result as MovementTrainSummary).gate).toBeUndefined();
  });
});
