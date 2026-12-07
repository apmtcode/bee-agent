import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { defaultCapturePolicy } from "../capture/trajectory.js";
import { OperatorControlPlaneServer } from "../control-plane/server.js";
import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import { assessMovementConfidence, movementUncertainty } from "./confidence.js";
import { MovementControlService, type MovementGenerateSummary, type MovementReplaySummary } from "./control.js";
import type { MovementEpisode } from "./events.js";
import { MlpMovementModel, type SerializedMlpModel } from "./mlp-model.js";
import { MixtureMovementModel } from "./mixture-model.js";
import { fitPlausibilityProfile } from "./plausibility.js";
import { MOVEMENT_CANDIDATE_REGISTRY, resolveMovementCandidates } from "./promotion.js";
import { MovementRecordingManager } from "./recording-session.js";
import { RegressionMovementModel } from "./regression-model.js";
import { SimulatedInputEventSource, recordEpisode, synthesizeDrag } from "./source.js";
import { FileMovementDatasetStore, deserializeMovementModel } from "./store.js";

const fixedNow = () => new Date("2026-12-06T00:00:00.000Z");

function bump(distance: number): number {
  return 0.3 * Math.exp(-((Math.log(distance / 300) ** 2) / 0.12));
}

/** Demonstrations covering only directions 0°–120° (screen y down) and 90–900 px. */
async function narrowSet(seedBase = 1, label = "drag"): Promise<MovementEpisode[]> {
  const out: MovementEpisode[] = [];
  let i = 0;
  for (const angle of [0, 30, 60, 90, 120]) {
    for (const distance of [90, 160, 300, 550, 900]) {
      const theta = (angle * Math.PI) / 180;
      const from = { x: 500, y: 200 };
      const to = { x: Math.round(from.x + distance * Math.cos(theta)), y: Math.round(from.y + distance * Math.sin(theta)) };
      i += 1;
      const source = new SimulatedInputEventSource(
        synthesizeDrag({ from, to, durationMs: 500, curvature: bump(distance), jitter: 0.3, seed: seedBase + i, steps: 24 }),
      );
      out.push(await recordEpisode(source, { id: `${label}-${seedBase}-${i}`, label, now: fixedNow }));
    }
  }
  return out;
}

const center = { x: 960, y: 540 };
function toward(angleDeg: number, distance: number, label = "drag") {
  const theta = (angleDeg * Math.PI) / 180;
  return {
    label,
    start: center,
    end: { x: Math.round(center.x + distance * Math.cos(theta)), y: Math.round(center.y + distance * Math.sin(theta)) },
  };
}

let episodes: MovementEpisode[];
let ensemble: MlpMovementModel;

beforeAll(async () => {
  episodes = await narrowSet();
  ensemble = new MlpMovementModel({ ensemble: 5 });
  ensemble.train(episodes);
});

describe("MlpMovementModel ensemble uncertainty", () => {
  it("never changes what is generated, only what is reported", () => {
    const single = new MlpMovementModel();
    single.train(episodes);
    for (const request of [toward(60, 300), toward(240, 300), toward(10, 1200)]) {
      expect(ensemble.generate(request).events).toEqual(single.generate(request).events);
    }
    expect(single.uncertainty(toward(60, 300))).toMatchObject({ source: "single-net", members: 1, spread: 0 });
    expect(single.uncertainty(toward(60, 300)).spreadRatio).toBeUndefined();
  });

  it("reports calibration and low disagreement inside the demonstrated region", () => {
    const report = new MlpMovementModel({ ensemble: 3, epochs: 150 }).train(episodes);
    expect(report.nets[0]).toMatchObject({ members: 3 });
    const cal = report.nets[0]!.spreadCalibration!;
    expect(cal.p50).toBeGreaterThan(0);
    expect(cal.p50).toBeLessThanOrEqual(cal.p95);
    expect(cal.p95).toBeLessThanOrEqual(cal.max);

    const inside = ensemble.uncertainty(toward(60, 300));
    expect(inside.source).toBe("ensemble");
    expect(inside.members).toBe(5);
    expect(inside.extrapolation).toBe(0);
    expect(inside.spreadRatio!).toBeLessThan(0.5);
    expect(inside.spreadPx).toBeCloseTo(inside.spread * 300, 0);
  });

  it("flags directions the demonstrations never covered, by disagreement and by range", () => {
    const inside = ensemble.uncertainty(toward(60, 300));
    const outside = ensemble.uncertainty(toward(240, 300));
    expect(outside.spread).toBeGreaterThan(inside.spread * 5);
    expect(outside.spreadRatio!).toBeGreaterThan(1.25);
    expect(outside.extrapolation).toBeGreaterThan(1);
    expect(outside.feature).toBe("sin");

    // Disagreement alone is enough to refuse (range check disabled).
    expect(assessMovementConfidence(ensemble, toward(240, 300), { maxExtrapolation: 100, maxNovelty: 100 })).toMatchObject({
      confident: false,
      supported: true,
      reasons: [expect.stringContaining("ensemble disagreement")],
    });
    const verdict = assessMovementConfidence(ensemble, toward(240, 300));
    expect(verdict.confident).toBe(false);
    expect(verdict.reasons).toHaveLength(3);
    expect(verdict.reasons[1]).toMatch(/outside the demonstrated sin range/);
    expect(verdict.reasons[2]).toMatch(/nearest-neighbour spacing.*uncovered combination/);
    expect(assessMovementConfidence(ensemble, toward(60, 300))).toMatchObject({ confident: true, reasons: [] });
  });

  it("measures distance extrapolation in training standard deviations", () => {
    const far = ensemble.uncertainty(toward(10, 1500));
    expect(far.feature).toBe("logDistance");
    expect(far.extrapolation).toBeGreaterThan(0.3);
    expect(assessMovementConfidence(ensemble, toward(10, 1500)).confident).toBe(true);
    expect(assessMovementConfidence(ensemble, toward(10, 1500), { maxExtrapolation: 0.3 })).toMatchObject({
      confident: false,
      reasons: [expect.stringMatching(/logDistance range \(max 0\.3σ\)/)],
    });
  });

  it("serves baseline-only labels and non-uncertainty models as supported:false/pass", async () => {
    const few = (await narrowSet(50, "flick")).slice(0, 4);
    const model = new MlpMovementModel({ ensemble: 3, epochs: 50 });
    model.train(few);
    expect(model.uncertainty({ label: "flick", start: { x: 100, y: 100 }, end: { x: 300, y: 200 } })).toMatchObject({
      source: "baseline-only",
      members: 0,
    });
    const ridge = new RegressionMovementModel();
    ridge.train(episodes);
    expect(movementUncertainty(ridge, toward(240, 300))).toBeUndefined();
    expect(assessMovementConfidence(ridge, toward(240, 300))).toMatchObject({ confident: true, supported: false });
    expect(() => ensemble.uncertainty({ label: "nope" })).toThrow(/no learned movement/);
  });

  it("follows mixture routes to the serving sub-model", () => {
    const mixture = new MixtureMovementModel({ drag: "mlp-ensemble" }, resolveMovementCandidates(["regression", "mlp-ensemble"]));
    mixture.train(episodes);
    expect(mixture.routeOf("drag")).toBe("mlp-ensemble");
    expect(mixture.modelFor("drag")?.kind).toBe("mlp");
    expect(movementUncertainty(mixture, toward(60, 300))?.source).toBe("ensemble");
    expect(assessMovementConfidence(mixture, toward(240, 300)).confident).toBe(false);
    expect(MOVEMENT_CANDIDATE_REGISTRY["mlp-ensemble"]!.create().kind).toBe("mlp");
  });

  it("round-trips members and calibration, loads pre-ensemble artifacts, rejects corrupt members", () => {
    const json = JSON.parse(JSON.stringify(ensemble.toJSON())) as SerializedMlpModel;
    expect(json.nets[0]!.members).toHaveLength(4);
    const restored = deserializeMovementModel(json) as MlpMovementModel;
    expect(restored.uncertainty(toward(240, 300))).toEqual(ensemble.uncertainty(toward(240, 300)));

    const legacy = structuredClone(json);
    delete legacy.options.ensemble;
    for (const net of legacy.nets) {
      delete net.members;
      delete net.zMin;
      delete net.zMax;
      delete net.spreadCalibration;
      delete net.coverage;
    }
    const old = MlpMovementModel.fromJSON(legacy);
    expect(old.uncertainty(toward(240, 300))).toMatchObject({ source: "single-net", extrapolation: 0, spread: 0 });
    expect(old.uncertainty(toward(240, 300)).novelty).toBeUndefined();
    expect(old.generate(toward(60, 300)).events).toEqual(ensemble.generate(toward(60, 300)).events);

    const corrupt = structuredClone(json);
    corrupt.nets[0]!.members![1]!.w2.pop();
    expect(() => MlpMovementModel.fromJSON(corrupt)).toThrow(/corrupt mlp head: drag/);
    const badRange = structuredClone(json);
    badRange.nets[0]!.zMax = [1];
    expect(() => MlpMovementModel.fromJSON(badRange)).toThrow(/corrupt mlp head: drag/);
    const badCoverage = structuredClone(json);
    badCoverage.nets[0]!.coverage!.points[0] = [Number.NaN, 0, 0, 0, 0];
    expect(() => MlpMovementModel.fromJSON(badCoverage)).toThrow(/corrupt mlp head: drag/);
    const shortCoverage = structuredClone(json);
    shortCoverage.nets[0]!.coverage!.points[1]!.pop();
    expect(() => MlpMovementModel.fromJSON(shortCoverage)).toThrow(/corrupt mlp head: drag/);
  });
});

describe("movement.replay / movement.generate confidence gate", () => {
  let root: string;
  let server: OperatorControlPlaneServer;

  beforeAll(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-confidence-"));
    const runtime = new StandaloneOperatorRuntime({ rootDir: path.join(root, "operator") });
    const store = new FileMovementDatasetStore({
      rootDir: path.join(root, "movement"),
      consent: runtime.captureConsents,
      policy: () => ({ ...defaultCapturePolicy(), allowTrainingExport: true }),
    });
    await store.saveModel("hand", ensemble);
    await store.savePlausibilityProfile("hand", fitPlausibilityProfile(episodes));
    const movement = new MovementControlService({
      store,
      manager: new MovementRecordingManager({ store }),
      sources: {},
    });
    server = new OperatorControlPlaneServer({ runtime, movement });
  });

  afterAll(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  it("replays covered requests and reports the verdict", async () => {
    const res = await server.handle({ method: "movement.replay", params: { model: "hand", ...toward(60, 300) } });
    expect(res.ok ? "" : res.error.message).toBe("");
    if (!res.ok) return;
    const summary = res.result as MovementReplaySummary;
    expect(summary.confidence).toMatchObject({ confident: true, supported: true });
    expect(summary.confidence!.uncertainty!.source).toBe("ensemble");
    expect(summary.message).toMatch(/confidence ok \(ensemble, spread/);
  });

  it("refuses uncovered requests unless allowUncertain, and honours per-call thresholds", async () => {
    const refused = await server.handle({ method: "movement.replay", params: { model: "hand", ...toward(240, 300) } });
    expect(refused).toMatchObject({
      ok: false,
      error: { code: "INVALID_REQUEST", message: expect.stringMatching(/not confident.*allowUncertain: true/) },
    });

    const accepted = await server.handle({
      method: "movement.replay",
      params: { model: "hand", ...toward(240, 300), allowUncertain: true, maxScore: 1000 },
    });
    expect(accepted.ok ? "" : accepted.error.message).toBe("");
    if (accepted.ok) {
      const summary = accepted.result as MovementReplaySummary;
      expect(summary.confidence?.confident).toBe(false);
      expect(summary.message).toMatch(/LOW confidence accepted \(allowUncertain\)/);
    }

    const strict = await server.handle({
      method: "movement.replay",
      params: { model: "hand", ...toward(10, 1500), maxExtrapolation: 0.3 },
    });
    expect(strict).toMatchObject({ ok: false, error: { message: expect.stringContaining("logDistance") } });

    const generated = await server.handle({ method: "movement.generate", params: { model: "hand", ...toward(240, 300) } });
    expect(generated.ok).toBe(true);
    if (!generated.ok) return;
    const g = generated.result as MovementGenerateSummary;
    expect(g.dryRun).toBe(true);
    expect(g.confidence).toMatchObject({ confident: false, supported: true });
  });

  it("rejects confidence options on dataset replay", async () => {
    const res = await server.handle({
      method: "movement.replay",
      params: { dataset: "drag", episode: 0, allowUncertain: true },
    });
    expect(res).toMatchObject({ ok: false, error: { code: "INVALID_REQUEST", message: expect.stringContaining("allowUncertain only applies") } });
  });
});
