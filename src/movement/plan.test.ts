import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { OperatorControlPlaneServer } from "../control-plane/server.js";
import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import { defaultCapturePolicy } from "../capture/trajectory.js";
import { MovementControlService } from "./control.js";
import { describePlan, planDemonstrations, quotaForBaseLabel, splitSegmentLabel, type DemonstrationPlan } from "./plan.js";
import type { MovementCandidateScore, MovementPromotionRecord } from "./promotion.js";
import { MovementRecordingManager } from "./recording-session.js";
import { SimulatedInputEventSource, synthesizeDrag, type RawInputEvent } from "./source.js";
import { FileMovementDatasetStore } from "./store.js";

function score(name: string, sd: number, perLabel: Record<string, [number, number]>): MovementCandidateScore {
  return {
    name,
    kind: name,
    evaluated: Object.values(perLabel).reduce((s, [n]) => s + n, 0),
    meanNormalizedError: 0.1,
    meanErrorPx: 10,
    foldErrors: [],
    foldStdDev: sd,
    perLabel: Object.fromEntries(
      Object.entries(perLabel).map(([label, [evaluated, err]]) => [
        label,
        { evaluated, meanNormalizedError: err, meanErrorPx: err * 100 },
      ]),
    ),
  };
}

function record(scores: MovementCandidateScore[], labels: string[], extra: Partial<MovementPromotionRecord> = {}): MovementPromotionRecord {
  return {
    version: 1,
    name: "desk",
    createdAt: "2026-12-01T00:00:00.000Z",
    episodes: 0,
    labels,
    folds: 5,
    winner: { name: "regression", kind: "regression" },
    reason: "best-score",
    scores,
    regressed: false,
    ...extra,
  };
}

describe("splitSegmentLabel", () => {
  it("splits only known segment kinds", () => {
    expect(splitSegmentLabel("desk/drag")).toEqual({ base: "desk", kind: "drag" });
    expect(splitSegmentLabel("a/b/move-to")).toEqual({ base: "a/b", kind: "move-to" });
    expect(splitSegmentLabel("desk/other")).toBeUndefined();
    expect(splitSegmentLabel("desk")).toBeUndefined();
    expect(splitSegmentLabel("/drag")).toBeUndefined();
  });
});

describe("planDemonstrations", () => {
  it("asks for k-fold coverage with no record and groups segmented labels into one recording call", () => {
    const plan = planDemonstrations([
      { label: "desk/drag", episodes: 4 },
      { label: "desk/click", episodes: 12 },
      { label: "desk/scroll", episodes: 1 },
      { label: "raw-session", episodes: 2 },
    ]);
    expect(plan.folds).toBe(5);
    expect(plan.coverageTarget).toBe(10);
    const by = Object.fromEntries(plan.labels.map((l) => [l.label, l]));
    expect(by["desk/drag"]).toMatchObject({ needed: 6, reasons: ["coverage"], retrainSuggested: false });
    expect(by["desk/click"]).toMatchObject({ needed: 0, reasons: [] });
    expect(by["desk/scroll"]).toMatchObject({ needed: 9, reasons: ["coverage", "plausibility"] });
    expect(by["desk/drag"]!.newSinceTraining).toBeUndefined();
    expect(plan.totalNeeded).toBe(6 + 9 + 8);
    expect(plan.ready).toBe(false);
    expect(plan.recordCalls).toEqual([
      { method: "movement.record.start", params: { label: "desk", until: { drag: 6, scroll: 9 } }, needed: 15 },
      { method: "movement.record.start", params: { label: "raw-session", segment: false }, needed: 8 },
    ]);
    expect(quotaForBaseLabel(plan, "desk")).toEqual({ drag: 6, scroll: 9 });
    expect(quotaForBaseLabel(plan, "raw-session")).toBeUndefined();
    expect(plan.message).toMatch(/^23 more demonstrations needed — desk\/drag 4\/10 \(\+6: coverage\)/);
  });

  it("is ready when every label is covered and honours folds / minPerFold / maxTarget", () => {
    const plan = planDemonstrations([{ label: "desk/drag", episodes: 6 }], undefined, { folds: 3, minPerFold: 2 });
    expect(plan).toMatchObject({ ready: true, totalNeeded: 0, recordCalls: [], coverageTarget: 6 });
    expect(plan.message).toBe("all 1 labels covered (3-fold CV, ≥2/fold).");
    expect(planDemonstrations([{ label: "x", episodes: 0 }], undefined, { folds: 10, minPerFold: 5, maxTarget: 20 }).coverageTarget).toBe(20);
    expect(describePlan(planDemonstrations([]))).toMatch(/no movement datasets yet/);
  });

  it("asks for n·(noise/gap)² demonstrations when the two best kinds are within CV noise", () => {
    // gap 0.01, noise 0.02 → 4× the 12 evaluated demonstrations.
    const rec = record(
      [score("template", 0.02, { "desk/drag": [12, 0.11], "desk/click": [12, 0.3] }), score("regression", 0.015, { "desk/drag": [12, 0.1], "desk/click": [12, 0.05] })],
      ["desk/click", "desk/drag"],
    );
    const plan = planDemonstrations(
      [
        { label: "desk/drag", episodes: 12 },
        { label: "desk/click", episodes: 12 },
      ],
      rec,
    );
    const drag = plan.labels.find((l) => l.label === "desk/drag")!;
    expect(drag.uncertainty).toEqual({ best: "regression", runnerUp: "template", gap: expect.closeTo(0.01, 9), noise: 0.02 });
    expect(drag).toMatchObject({ target: 48, needed: 36, reasons: ["uncertain-winner"], winnerKind: "regression", newSinceTraining: 0 });
    // A clear winner (gap 0.25 ≫ noise) needs nothing beyond coverage.
    const click = plan.labels.find((l) => l.label === "desk/click")!;
    expect(click.uncertainty).toBeUndefined();
    expect(click.needed).toBe(0);
    expect(plan.modelName).toBe("desk");
    expect(plan.recordCalls).toEqual([{ method: "movement.record.start", params: { label: "desk", until: { drag: 36 } }, needed: 36 }]);
  });

  it("caps the uncertain target and treats a zero gap as maximally uncertain", () => {
    const rec = record([score("template", 0.05, { a: [10, 0.1] }), score("regression", 0.05, { a: [10, 0.1] })], ["a"]);
    const plan = planDemonstrations([{ label: "a", episodes: 10 }], rec, { maxTarget: 30 });
    expect(plan.labels[0]).toMatchObject({ target: 30, needed: 20, reasons: ["uncertain-winner"] });
  });

  it("suggests a retrain for new demonstrations, untrained labels, and replans purged labels", () => {
    const rec = record(
      [score("template", 0, { "desk/drag": [10, 0.2], gone: [10, 0.2] }), score("regression", 0, { "desk/drag": [10, 0.1], gone: [10, 0.1] })],
      ["desk/drag", "gone"],
      { routes: { "desk/drag": { candidate: "template", kind: "template", reason: "incumbent-within-margin" } } },
    );
    const plan = planDemonstrations(
      [
        { label: "desk/drag", episodes: 13 },
        { label: "desk/click", episodes: 4 },
      ],
      rec,
    );
    const by = Object.fromEntries(plan.labels.map((l) => [l.label, l]));
    expect(by["desk/drag"]).toMatchObject({ newSinceTraining: 3, retrainSuggested: true, winnerKind: "template", needed: 0 });
    expect(by["desk/click"]).toMatchObject({ reasons: ["coverage", "untrained"], retrainSuggested: true, needed: 6 });
    expect(by["desk/click"]!.winnerKind).toBeUndefined();
    expect(by.gone).toMatchObject({ episodes: 0, needed: 10, retrainSuggested: false, reasons: ["coverage", "plausibility"] });
    expect(plan.retrainSuggested).toBe(true);
    expect(plan.message).toContain("Retrain suggested (desk/click, desk/drag).");
    // Two new demos out of 10 is below the 20% default... but exactly at it with 12.
    expect(planDemonstrations([{ label: "desk/drag", episodes: 11 }], rec).labels.find((l) => l.label === "desk/drag")!.retrainSuggested).toBe(false);
    expect(planDemonstrations([{ label: "desk/drag", episodes: 12 }], rec).labels.find((l) => l.label === "desk/drag")!.retrainSuggested).toBe(true);
  });

  it("ignores the pooled mixture score when judging uncertainty", () => {
    const mixture = { ...score("mixture", 0.5, { a: [10, 0.1] }), kind: "mixture" };
    const rec = record([score("template", 0.001, { a: [10, 0.3] }), score("regression", 0.001, { a: [10, 0.1] }), mixture], ["a"]);
    expect(planDemonstrations([{ label: "a", episodes: 10 }], rec).labels[0]!.uncertainty).toBeUndefined();
  });
});

function drags(count: number): RawInputEvent[] {
  const events: RawInputEvent[] = [{ type: "window.focus", t: 0, appId: "com.apple.finder", title: "Finder" } as RawInputEvent];
  let t = 100;
  for (let i = 0; i < count; i += 1) {
    events.push(
      ...synthesizeDrag({
        from: { x: 100 + (i % 3) * 30, y: 100 + i * 25 },
        to: { x: 600 - (i % 4) * 40, y: 300 + i * 15 },
        seed: 1 + i,
        startT: t,
        durationMs: 350 + (i % 5) * 40,
      }),
    );
    t += 1500;
  }
  return events;
}

describe("movement.plan RPC and until: auto", () => {
  let root: string;
  let runtime: StandaloneOperatorRuntime;
  let store: FileMovementDatasetStore;

  beforeEach(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-plan-"));
    runtime = new StandaloneOperatorRuntime({ rootDir: path.join(root, "operator") });
    store = new FileMovementDatasetStore({
      rootDir: path.join(root, "movement"),
      consent: runtime.captureConsents,
      policy: () => ({ ...defaultCapturePolicy(), allowTrainingExport: true }),
    });
  });

  afterEach(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  async function setup(count: number) {
    let n = 0;
    const movement = new MovementControlService({
      store,
      manager: new MovementRecordingManager({ store, idFactory: () => `rec-${++n}` }),
      sources: { simulated: () => new SimulatedInputEventSource(drags(count)) },
    });
    const server = new OperatorControlPlaneServer({ runtime, movement });
    await runtime.createCaptureConsent({ tier: "app", purpose: "learn" });
    await server.handle({ method: "movement.record.start", params: { label: "desk" } });
    await new Promise((resolve) => setTimeout(resolve, 5));
    await server.handle({ method: "movement.record.stop", params: { id: "rec-1" } });
    return server;
  }

  it("plans from stored datasets, then derives an auto quota for the next recording", async () => {
    const server = await setup(4);
    const res = await server.handle({ method: "movement.plan", params: { folds: 3 } });
    expect(res.ok ? "" : res.error.message).toBe("");
    if (!res.ok) return;
    const plan = res.result as DemonstrationPlan;
    const drag = plan.labels.find((l) => l.label === "desk/drag")!;
    expect(drag.episodes).toBe(4);
    expect(drag.needed).toBe(2);
    expect(plan.recordCalls[0]).toMatchObject({ params: { label: "desk", until: { drag: 2 } } });

    const started = await server.handle({ method: "movement.record.start", params: { label: "desk", until: "auto", folds: 3 } });
    expect(started.ok ? "" : started.error.message).toBe("");
    if (!started.ok) return;
    expect((started.result as { quota?: { target: Record<string, number> } }).quota?.target).toMatchObject({ drag: 2 });
  });

  it("uses the promotion record when model is given and validates params", async () => {
    const server = await setup(8);
    await server.handle({ method: "movement.train", params: { name: "desk", folds: 4 } });
    const res = await server.handle({ method: "movement.plan", params: { model: "desk", labels: ["desk/drag"] } });
    expect(res.ok ? "" : res.error.message).toBe("");
    if (!res.ok) return;
    const plan = res.result as DemonstrationPlan;
    expect(plan.modelName).toBe("desk");
    expect(plan.folds).toBe(4);
    expect(plan.labels.map((l) => l.label)).toEqual(["desk/drag"]);
    expect(plan.labels[0]).toMatchObject({ newSinceTraining: 0, retrainSuggested: false });
    expect(plan.labels[0]!.winnerKind).toBeTruthy();

    expect(await server.handle({ method: "movement.plan", params: { model: "ghost" } })).toMatchObject({
      ok: false,
      error: { code: "NOT_FOUND" },
    });
    expect(await server.handle({ method: "movement.plan", params: { folds: 1 } })).toMatchObject({
      ok: false,
      error: { message: "folds must be ≥ 2" },
    });
    expect(await server.handle({ method: "movement.plan", params: { minPerFold: 1.5 } })).toMatchObject({
      ok: false,
      error: { message: "minPerFold must be a positive integer" },
    });
    expect(await server.handle({ method: "movement.record.start", params: { label: "desk", until: "auto", folds: 2, minPerFold: 1 } })).toMatchObject({
      ok: false,
      error: { code: "INVALID_REQUEST", message: expect.stringContaining("already meets its target") },
    });
    expect(await server.handle({ method: "movement.record.start", params: { label: "fresh", until: "auto" } })).toMatchObject({
      ok: false,
      error: { message: expect.stringContaining("no fresh/* datasets") },
    });
  });
});
