import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { defaultCapturePolicy } from "../capture/trajectory.js";
import { OperatorControlPlaneServer } from "../control-plane/server.js";
import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import { MovementControlService, type MovementLearningCurveSummary } from "./control.js";
import type { MovementEpisode } from "./events.js";
import {
  analyzeLearningCurve,
  demonstrationsForError,
  fitPowerLaw,
  measureLearningCurve,
  predictPowerLaw,
  type LearningCurveAnalysis,
} from "./learning-curve.js";
import { planDemonstrations, type DemonstrationPlan } from "./plan.js";
import { MOVEMENT_CANDIDATE_REGISTRY } from "./promotion.js";
import { MovementRecordingManager } from "./recording-session.js";
import { SimulatedInputEventSource, recordEpisode, synthesizeDrag } from "./source.js";
import { FileMovementDatasetStore } from "./store.js";

const NOW = new Date("2026-12-06T00:00:00.000Z");

/** Direction-dependent bow + Fitts duration (same style the promotion tests use). */
async function styledSet(count: number, label = "drag"): Promise<MovementEpisode[]> {
  const out: MovementEpisode[] = [];
  for (let i = 0; i < count; i += 1) {
    const angle = ((i * 47) % 360) * (Math.PI / 180);
    const distance = 150 + ((i * 83) % 350);
    const from = { x: 900, y: 500 };
    const to = { x: Math.round(from.x + distance * Math.cos(angle)), y: Math.round(from.y + distance * Math.sin(angle)) };
    const source = new SimulatedInputEventSource(
      synthesizeDrag({
        from,
        to,
        durationMs: Math.round(150 + 110 * Math.log2(1 + distance / 20)),
        curvature: 0.25 * Math.cos(angle),
        jitter: 0.5,
        seed: i + 1,
        steps: 24,
      }),
    );
    out.push(await recordEpisode(source, { id: `${label}-${String(i).padStart(2, "0")}`, label, now: () => NOW }));
  }
  return out;
}

describe("fitPowerLaw", () => {
  it("recovers a, b, c from exact power-law data", () => {
    const truth = { a: 40, b: 0.8, c: 3 };
    const points = [2, 4, 8, 16, 32].map((n) => ({ n, error: truth.a * n ** -truth.b + truth.c }));
    const fit = fitPowerLaw(points)!;
    expect(fit.flat).toBe(false);
    expect(fit.rmse).toBeLessThan(0.2);
    expect(fit.c).toBeGreaterThan(2);
    expect(fit.c).toBeLessThan(4);
    expect(predictPowerLaw(fit, 64)).toBeCloseTo(truth.a * 64 ** -truth.b + truth.c, 0);
  });

  it("needs three distinct sizes and returns a flat fit when error does not fall", () => {
    expect(fitPowerLaw([{ n: 2, error: 5 }, { n: 4, error: 4 }])).toBeUndefined();
    expect(fitPowerLaw([{ n: 2, error: 5 }, { n: 2, error: 4 }, { n: 4, error: 3 }])).toBeUndefined();
    const flat = fitPowerLaw([{ n: 2, error: 5 }, { n: 4, error: 5.2 }, { n: 8, error: 5.1 }])!;
    expect(flat.flat).toBe(true);
    expect(flat.c).toBeCloseTo(5.1, 5);
    expect(predictPowerLaw(flat, 100)).toBeCloseTo(5.1, 5);
  });

  it("inverts to the demonstrations needed for a target, undefined below the asymptote", () => {
    const fit = { a: 40, b: 1, c: 2, rmse: 0, flat: false };
    expect(demonstrationsForError(fit, 6)).toBe(10);
    expect(predictPowerLaw(fit, 10)).toBeCloseTo(6, 9);
    expect(demonstrationsForError(fit, 2)).toBeUndefined();
    expect(demonstrationsForError(fit, 1)).toBeUndefined();
    expect(demonstrationsForError({ a: 0, b: 0, c: 5, rmse: 0, flat: true }, 6)).toBe(1);
  });
});

describe("measureLearningCurve", () => {
  it("uses nested, growing training sizes and is deterministic", async () => {
    const episodes = await styledSet(20);
    const regression = MOVEMENT_CANDIDATE_REGISTRY.regression!;
    const a = measureLearningCurve(regression, episodes, { folds: 4 });
    const b = measureLearningCurve(regression, episodes.slice().reverse(), { folds: 4 });
    expect(a.folds).toBe(4);
    expect(a.points.map((p) => p.n)).toEqual([4, 8, 11, 15]);
    expect(a.points.every((p) => p.evaluated === 20)).toBe(true);
    // Input order only changes float summation order.
    expect(b.points.map((p) => p.n)).toEqual(a.points.map((p) => p.n));
    b.points.forEach((p, i) => expect(p.meanErrorPx).toBeCloseTo(a.points[i]!.meanErrorPx, 9));
    // More demonstrations help the regression model on a direction-dependent style.
    expect(a.points[a.points.length - 1]!.meanErrorPx).toBeLessThan(a.points[0]!.meanErrorPx);
  });

  it("collapses fractions that round to the same size and needs two folds", async () => {
    const tiny = await styledSet(4);
    const curve = measureLearningCurve(MOVEMENT_CANDIDATE_REGISTRY.regression!, tiny, { folds: 2 });
    expect(new Set(curve.points.map((p) => p.n)).size).toBe(curve.points.length);
    expect(measureLearningCurve(MOVEMENT_CANDIDATE_REGISTRY.regression!, tiny.slice(0, 1)).points).toEqual([]);
    expect(() => measureLearningCurve(MOVEMENT_CANDIDATE_REGISTRY.regression!, tiny, { fractions: [0, 2] })).toThrow(
      /fractions/,
    );
  });
});

describe("analyzeLearningCurve", () => {
  it("reports insufficient data on tiny datasets", async () => {
    const analysis = analyzeLearningCurve(MOVEMENT_CANDIDATE_REGISTRY.regression!, "drag", await styledSet(3));
    expect(analysis.verdict).toBe("insufficient-data");
    expect(analysis.message).toMatch(/not enough/);
  });

  it("gives a consistent verdict, target count and message on real CV data", async () => {
    const episodes = await styledSet(20);
    const regression = MOVEMENT_CANDIDATE_REGISTRY.regression!;
    const open = analyzeLearningCurve(regression, "drag", episodes, { folds: 4 });
    expect(open.fit).toBeDefined();
    expect(open.predictedErrorPx).toBeGreaterThan(0);
    expect(open.asymptotePx).toBeLessThanOrEqual(open.predictedErrorPx!);
    expect(["record-more", "plateau"]).toContain(open.verdict);

    const met = analyzeLearningCurve(regression, "drag", episodes, { folds: 4, targetErrorPx: open.predictedErrorPx! * 2 });
    expect(met.verdict).toBe("target-met");

    const unreachable = analyzeLearningCurve(regression, "drag", episodes, {
      folds: 4,
      targetErrorPx: open.asymptotePx! > 0 ? open.asymptotePx! * 0.5 : 1e-9,
    });
    expect(unreachable.verdict).toBe("unreachable");
    expect(unreachable.demonstrationsForTarget).toBeUndefined();
    expect(unreachable.message).toMatch(/another model kind/);

    if (!open.fit!.flat && open.predictedErrorPx! > open.asymptotePx!) {
      const between = (open.predictedErrorPx! + open.asymptotePx!) / 2;
      const more = analyzeLearningCurve(regression, "drag", episodes, { folds: 4, targetErrorPx: between, plateauFraction: 0 });
      if (more.verdict === "record-more") {
        expect(more.demonstrationsForTarget).toBeGreaterThan(20);
        expect(predictPowerLaw(more.fit!, more.demonstrationsForTarget!)).toBeLessThanOrEqual(between + 1e-9);
      }
    }
  });
});

function curve(label: string, partial: Partial<LearningCurveAnalysis>): LearningCurveAnalysis {
  return { label, candidate: "regression", episodes: 10, folds: 5, points: [], verdict: "record-more", message: "", ...partial };
}

describe("planDemonstrations with learning curves", () => {
  it("raises targets for record-more curves and advises another kind on plateaus", () => {
    const plan = planDemonstrations(
      [
        { label: "a", episodes: 10 },
        { label: "b", episodes: 10 },
        { label: "c", episodes: 10 },
        { label: "d", episodes: 10 },
      ],
      undefined,
      {
        learningCurves: [
          curve("a", { verdict: "record-more", demonstrationsForTarget: 30, predictedErrorPx: 9, asymptotePx: 2 }),
          curve("b", { verdict: "plateau", predictedErrorPx: 5, asymptotePx: 4.8 }),
          curve("c", { verdict: "record-more", demonstrationsForTarget: 500 }),
        ],
        maxTarget: 60,
      },
    );
    const by = Object.fromEntries(plan.labels.map((l) => [l.label, l]));
    expect(by.a).toMatchObject({ target: 30, needed: 20, reasons: ["learning-curve"] });
    expect(by.a!.learningCurve).toMatchObject({ verdict: "record-more", demonstrationsForTarget: 30, asymptotePx: 2 });
    expect(by.b).toMatchObject({ needed: 0, advice: "try-another-kind" });
    expect(by.c).toMatchObject({ target: 60, needed: 50 });
    expect(by.d!.learningCurve).toBeUndefined();
    expect(plan.message).toMatch(/Plateaued — try another model kind \(b\)/);
  });
});

describe("movement.learningCurve RPC", () => {
  let root: string;
  let server: OperatorControlPlaneServer;

  beforeEach(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-curve-"));
    const runtime = new StandaloneOperatorRuntime({ rootDir: path.join(root, "operator") });
    let allowTraining = true;
    const store = new FileMovementDatasetStore({
      rootDir: path.join(root, "movement"),
      consent: runtime.captureConsents,
      policy: () => ({ ...defaultCapturePolicy(), allowTrainingExport: allowTraining }),
    });
    await runtime.createCaptureConsent({ tier: "app", purpose: "learn" });
    await store.append(await styledSet(12, "swipe"));
    const movement = new MovementControlService({
      store,
      manager: new MovementRecordingManager({ store }),
      sources: {},
    });
    server = new OperatorControlPlaneServer({ runtime, movement });
    (server as unknown as { denyTraining: () => void }).denyTraining = () => {
      allowTraining = false;
    };
  });

  afterEach(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  it("fits per-label curves, feeds movement.plan and validates params", async () => {
    const res = await server.handle({ method: "movement.learningCurve", params: { folds: 3, targetErrorPx: 1e6 } });
    expect(res.ok ? "" : res.error.message).toBe("");
    if (!res.ok) return;
    const summary = res.result as MovementLearningCurveSummary;
    expect(summary.curves.map((c) => c.label)).toEqual(["swipe"]);
    expect(summary.curves[0]).toMatchObject({ candidate: "regression", episodes: 12, folds: 3, verdict: "target-met" });
    expect(summary.message).toMatch(/swipe/);

    const plan = await server.handle({
      method: "movement.plan",
      params: { folds: 3, learningCurve: true, candidate: "template", targetErrorPx: 1e6 },
    });
    expect(plan.ok ? "" : plan.error.message).toBe("");
    if (!plan.ok) return;
    expect((plan.result as DemonstrationPlan).labels[0]!.learningCurve).toMatchObject({
      candidate: "template",
      verdict: "target-met",
    });

    for (const [params, message] of [
      [{ candidate: "nope" }, /unknown movement model candidate/],
      [{ fractions: [0.5, 1.5] }, /fractions/],
      [{ folds: 1 }, /folds/],
      [{ plateauFraction: 1 }, /plateauFraction/],
    ] as const) {
      const bad = await server.handle({ method: "movement.learningCurve", params });
      expect(bad).toMatchObject({ ok: false, error: { code: "INVALID_REQUEST" } });
      if (!bad.ok) expect(bad.error.message).toMatch(message);
    }
    expect(await server.handle({ method: "movement.learningCurve", params: { model: "ghost" } })).toMatchObject({
      ok: false,
      error: { code: "NOT_FOUND" },
    });

    (server as unknown as { denyTraining: () => void }).denyTraining();
    // The server maps CONSENT_REQUIRED to INVALID_REQUEST on the wire.
    const denied = await server.handle({ method: "movement.learningCurve", params: {} });
    expect(denied).toMatchObject({ ok: false, error: { code: "INVALID_REQUEST" } });
    if (!denied.ok) expect(denied.error.message).toMatch(/allowTrainingExport/);
  });
});
