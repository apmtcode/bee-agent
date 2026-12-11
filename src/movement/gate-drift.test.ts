import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { defaultCapturePolicy } from "../capture/trajectory.js";
import { OperatorControlPlaneServer } from "../control-plane/server.js";
import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import type { MovementConfidence } from "./confidence.js";
import { MovementControlService, type MovementGateDriftSummary, type MovementGenerateSummary } from "./control.js";
import type { MovementEpisode } from "./events.js";
import {
  appendGateOutcome,
  assessGateDrift,
  binomialUpperTail,
  classifyLiveOutcome,
  emptyGateDriftLedger,
  markGateDriftAlert,
  parseGateDriftLedger,
  type GateDriftReport,
} from "./gate-drift.js";
import { resolveGateThresholds, type PromotionGateSummary } from "./gate-strength.js";
import { MovementRecordingManager } from "./recording-session.js";
import { SimulatedInputEventSource, recordEpisode, synthesizeDrag } from "./source.js";
import { FileMovementDatasetStore } from "./store.js";

const fixedNow = () => new Date("2026-12-11T00:00:00.000Z");

function choose(n: number, k: number): number {
  let c = 1;
  for (let i = 1; i <= k; i += 1) c = (c * (n - k + i)) / i;
  return c;
}

function gate(refusalRate: number, supported = 30): PromotionGateSummary {
  const thresholds = resolveGateThresholds();
  return {
    candidate: "regression-bootstrap",
    kind: "regression",
    folds: 5,
    thresholds,
    overall: { evaluated: supported, supported, refused: 0, refusalRate, verdict: "useful" } as PromotionGateSummary["overall"],
    perLabel: { drag: { supported, refused: Math.round(refusalRate * supported), refusalRate, verdict: "useful" } },
    weakened: false,
    message: "",
  };
}

const outcome = (refused: boolean) => ({ at: "t", refused, reasons: refused ? (["novelty"] as const).slice() : [] });

describe("gate-drift statistics", () => {
  it("binomialUpperTail matches the brute-force tail", () => {
    expect(binomialUpperTail(10, 0, 0.3)).toBe(1);
    expect(binomialUpperTail(10, 11, 0.3)).toBe(0);
    expect(binomialUpperTail(10, 10, 0.5)).toBeCloseTo(1 / 1024, 12);
    for (const [n, k, p] of [
      [20, 5, 0.1],
      [50, 12, 0.08],
      [30, 1, 0.02],
    ] as const) {
      let brute = 0;
      for (let i = k; i <= n; i += 1) brute += choose(n, i) * p ** i * (1 - p) ** (n - i);
      expect(binomialUpperTail(n, k, p)).toBeCloseTo(brute, 10);
    }
    expect(() => binomialUpperTail(3.5, 1, 0.1)).toThrow(RangeError);
  });

  it("reaches each verdict and floors a zero CV baseline", () => {
    const ledger = emptyGateDriftLedger("m", "c1");
    expect(assessGateDrift(ledger, "drag", undefined).verdict).toBe("no-baseline");
    expect(assessGateDrift(ledger, "drag", gate(0.1, 0)).verdict).toBe("no-baseline");

    for (let i = 0; i < 5; i += 1) appendGateOutcome(ledger, "drag", outcome(i === 0));
    expect(assessGateDrift(ledger, "drag", gate(0.1)).verdict).toBe("insufficient-data");

    // 2/20 refused against CV 10%: stable.
    for (let i = 0; i < 15; i += 1) appendGateOutcome(ledger, "drag", outcome(i === 0));
    const stable = assessGateDrift(ledger, "drag", gate(0.1));
    expect(stable).toMatchObject({ verdict: "stable", samples: 20, refused: 2, cvRate: 0.1 });
    expect(stable.suggestedPlan).toBeUndefined();

    // A CV rate of 0 is floored at minBaselineRate: one refusal in 20 is not drift.
    const one = emptyGateDriftLedger("m", "c1");
    for (let i = 0; i < 20; i += 1) appendGateOutcome(one, "drag", outcome(i === 3));
    expect(assessGateDrift(one, "drag", gate(0)).verdict).toBe("stable");

    // 10/20 refused against CV 10%: drift, with a coverage plan.
    for (let i = 0; i < 8; i += 1) appendGateOutcome(ledger, "drag", outcome(true));
    const drift = assessGateDrift(ledger, "drag", gate(0.1), { windowSize: 50 });
    expect(drift).toMatchObject({
      verdict: "drift",
      refused: 10,
      reasons: { novelty: 10 },
      suggestedPlan: { method: "movement.plan", params: { model: "m", labels: ["drag"], coverage: true } },
    });
    expect(drift.pValue!).toBeLessThan(0.01);
    expect(drift.message).toMatch(/drifted outside the demonstrations/);

    // minExcess guards against significant-but-tiny excesses on long windows.
    expect(assessGateDrift(ledger, "drag", gate(0.1), { minExcess: 0.6 }).verdict).toBe("stable");
  });

  it("keeps a rolling window and alerts once per drift episode", () => {
    const ledger = emptyGateDriftLedger("m", "c1");
    for (let i = 0; i < 30; i += 1) appendGateOutcome(ledger, "drag", outcome(true), { windowSize: 12 });
    expect(ledger.labels.drag!.outcomes).toHaveLength(12);

    const first = markGateDriftAlert(ledger, assessGateDrift(ledger, "drag", gate(0.05)), "t1");
    expect(first.newlyDetected).toBe(true);
    const again = markGateDriftAlert(ledger, assessGateDrift(ledger, "drag", gate(0.05)), "t2");
    expect(again.newlyDetected).toBe(false);
    expect(ledger.labels.drag!.alertedAt).toBe("t1");

    for (let i = 0; i < 12; i += 1) appendGateOutcome(ledger, "drag", outcome(false), { windowSize: 12 });
    markGateDriftAlert(ledger, assessGateDrift(ledger, "drag", gate(0.05)), "t3");
    expect(ledger.labels.drag!.alertedAt).toBeUndefined();
    for (let i = 0; i < 12; i += 1) appendGateOutcome(ledger, "drag", outcome(true), { windowSize: 12 });
    expect(markGateDriftAlert(ledger, assessGateDrift(ledger, "drag", gate(0.05)), "t4").newlyDetected).toBe(true);
  });

  it("re-classifies live verdicts at the promotion thresholds and parses ledgers defensively", () => {
    const thresholds = resolveGateThresholds();
    const confidence = (over: Partial<MovementConfidence>): MovementConfidence => ({
      confident: true,
      supported: true,
      reasons: [],
      // Request-level thresholds were loosened; the ledger must still use the record's.
      thresholds: { maxSpreadRatio: 99, maxExtrapolation: 99, maxNovelty: 99 },
      uncertainty: {
        label: "drag",
        source: "ridge-bootstrap",
        members: 8,
        spread: 0,
        spreadPx: 0,
        durationLogSpread: 0,
        spreadRatio: 0.5,
        extrapolation: 2,
        novelty: 4,
      },
      ...over,
    });
    expect(classifyLiveOutcome(confidence({}), thresholds, "t")).toEqual({ at: "t", refused: true, reasons: ["extrapolation", "novelty"] });
    expect(classifyLiveOutcome(confidence({ supported: false }), thresholds, "t")).toBeUndefined();

    expect(parseGateDriftLedger(undefined, "m")).toBeUndefined();
    expect(parseGateDriftLedger({ version: 1, model: "other", promotionCreatedAt: "c", labels: {} }, "m")).toBeUndefined();
    const parsed = parseGateDriftLedger(
      {
        version: 1,
        model: "m",
        promotionCreatedAt: "c",
        labels: { drag: { outcomes: [{ at: "t", refused: true, reasons: [] }, { junk: 1 }], alertedAt: "t" }, bad: null },
      },
      "m",
    );
    expect(parsed).toEqual({
      version: 1,
      model: "m",
      promotionCreatedAt: "c",
      labels: { drag: { outcomes: [{ at: "t", refused: true, reasons: [] }], alertedAt: "t" } },
    });
  });
});

/** 5×5 grid of rightward/downward drags from (500, 200), 90–900 px. */
async function grid(label = "drag"): Promise<MovementEpisode[]> {
  const out: MovementEpisode[] = [];
  let i = 0;
  for (const angle of [0, 30, 60, 90, 120]) {
    for (const distance of [90, 160, 300, 550, 900]) {
      const theta = (angle * Math.PI) / 180;
      const from = { x: 500, y: 200 };
      const to = { x: Math.round(from.x + distance * Math.cos(theta)), y: Math.round(from.y + distance * Math.sin(theta)) };
      i += 1;
      const source = new SimulatedInputEventSource(
        synthesizeDrag({ from, to, durationMs: 400 + distance / 3, curvature: 0.1 + angle / 900, jitter: 0.3, seed: i, steps: 24 }),
      );
      out.push(await recordEpisode(source, { id: `${label}-${String(i).padStart(3, "0")}`, label, now: fixedNow }));
    }
  }
  return out;
}

describe("movement.gate.drift (live-vs-CV refusal drift)", () => {
  let root: string;
  let store: FileMovementDatasetStore;
  let server: OperatorControlPlaneServer;
  let alerts: GateDriftReport[];

  beforeEach(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-gate-drift-"));
    const runtime = new StandaloneOperatorRuntime({ rootDir: path.join(root, "operator") });
    store = new FileMovementDatasetStore({
      rootDir: path.join(root, "movement"),
      consent: runtime.captureConsents,
      policy: () => ({ ...defaultCapturePolicy(), allowTrainingExport: true }),
    });
    await runtime.createCaptureConsent({ tier: "app", purpose: "learn" });
    await store.append(await grid());
    alerts = [];
    const movement = new MovementControlService({
      store,
      manager: new MovementRecordingManager({ store }),
      sources: {},
      now: fixedNow,
      onGateDrift: (report) => alerts.push(report),
    });
    server = new OperatorControlPlaneServer({ runtime, movement });
    const trained = await server.handle({ method: "movement.train", params: { name: "drags", candidates: ["regression-bootstrap"] } });
    expect(trained.ok ? "" : trained.error.message).toBe("");
  });

  afterEach(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  const generate = async (end: { x: number; y: number }, start = { x: 500, y: 200 }) => {
    const res = await server.handle({ method: "movement.generate", params: { model: "drags", label: "drag", start, end } });
    expect(res.ok ? "" : res.error.message).toBe("");
    return res.ok ? (res.result as MovementGenerateSummary) : undefined;
  };
  const status = async (params: Record<string, unknown> = { model: "drags" }) => {
    const res = await server.handle({ method: "movement.gate.drift", params });
    expect(res.ok ? "" : res.error.message).toBe("");
    return res.ok ? (res.result as MovementGateDriftSummary) : undefined;
  };

  it("stays quiet for in-distribution traffic and flags out-of-distribution drift once", async () => {
    const before = await status();
    expect(before).toMatchObject({ drifting: [], labels: [{ label: "drag", verdict: "insufficient-data", samples: 0 }] });

    // In-distribution: inside the demonstrated 0°–120° × 90–900 px grid.
    for (const [angle, distance] of [
      [15, 200],
      [45, 400],
      [75, 250],
      [100, 700],
      [30, 120],
      [60, 600],
      [90, 350],
      [0, 450],
      [110, 200],
      [50, 800],
      [20, 300],
      [80, 500],
    ] as const) {
      const theta = (angle * Math.PI) / 180;
      const summary = await generate({ x: Math.round(500 + distance * Math.cos(theta)), y: Math.round(200 + distance * Math.sin(theta)) });
      expect(summary?.gateDrift).toBeUndefined();
    }
    const calm = await status();
    expect(calm?.labels[0]).toMatchObject({ verdict: "stable", samples: 12 });
    expect(calm?.drifting).toEqual([]);

    // Out-of-distribution: long up-left drags nobody demonstrated.
    let flagged: MovementGenerateSummary["gateDrift"];
    for (let i = 0; i < 14; i += 1) {
      const summary = await generate({ x: 500 - 1400 - i * 20, y: 200 - 900 }, { x: 500, y: 200 });
      flagged ??= summary?.gateDrift;
    }
    expect(flagged).toMatchObject({ verdict: "drift", newlyDetected: true, label: "drag" });
    expect(alerts).toHaveLength(1);
    expect(alerts[0]!.suggestedPlan).toEqual({ method: "movement.plan", params: { model: "drags", labels: ["drag"], coverage: true } });

    // Replay of the same out-of-distribution request is refused and names the drift.
    const replay = await server.handle({
      method: "movement.replay",
      params: { model: "drags", label: "drag", start: { x: 500, y: 200 }, end: { x: -1000, y: -700 } },
    });
    expect(replay.ok).toBe(false);
    if (!replay.ok) expect(replay.error.message).toMatch(/gate drift: drag: live refusal rate/);
    expect(alerts).toHaveLength(1); // repeats don't re-alert

    const drifting = await status({ model: "drags", label: "drag" });
    expect(drifting?.drifting).toEqual(["drag"]);
    expect(drifting?.message).toMatch(/drifting for drag/);

    const reset = await status({ model: "drags", reset: true });
    expect(reset).toMatchObject({ reset: true, drifting: [], labels: [{ samples: 0 }] });
  });

  it("starts over after a new promotion and validates params", async () => {
    await store.saveGateDriftLedgerData("drags", {
      version: 1,
      model: "drags",
      promotionCreatedAt: "1999-01-01T00:00:00.000Z",
      labels: { drag: { outcomes: Array.from({ length: 20 }, () => ({ at: "t", refused: true, reasons: ["novelty"] })) } },
    });
    expect((await status())?.labels[0]).toMatchObject({ samples: 0, verdict: "insufficient-data" });

    for (const [params, code] of [
      [{}, "INVALID_REQUEST"],
      [{ model: "ghost" }, "NOT_FOUND"],
      [{ model: "drags", label: "nope" }, "INVALID_REQUEST"],
    ] as const) {
      expect(await server.handle({ method: "movement.gate.drift", params })).toMatchObject({ ok: false, error: { code } });
    }
  });
});
