import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { OperatorControlPlaneServer } from "../control-plane/server.js";
import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import { defaultCapturePolicy } from "../capture/trajectory.js";
import { compareDemonstrations, describeComparison, dtwDistance } from "./compare.js";
import { MovementControlService, type MovementCompareSummary } from "./control.js";
import { MOVEMENT_DATASET_VERSION, type MovementEpisode, type MovementEvent } from "./events.js";
import { TemplateMovementModel } from "./model.js";
import { fitPlausibilityProfile } from "./plausibility.js";
import { MovementRecordingManager } from "./recording-session.js";
import { SimulatedInputEventSource, synthesizeDrag, type RawInputEvent } from "./source.js";
import { FileMovementDatasetStore } from "./store.js";

const screen = { width: 1920, height: 1080 };

function episode(id: string, events: MovementEvent[], label = "drag-file"): MovementEpisode {
  return { version: MOVEMENT_DATASET_VERSION, id, label, createdAt: "2026-12-04T00:00:00.000Z", source: "simulated", screen, events };
}

function humanDrags(count = 8): MovementEpisode[] {
  return Array.from({ length: count }, (_, i) =>
    episode(
      `demo-${i}`,
      synthesizeDrag({
        from: { x: 200 + i * 7, y: 300 - i * 5 },
        to: { x: 700 + i * 11, y: 450 + i * 3 },
        durationMs: 480 + i * 15,
        curvature: 0.1 + (i % 3) * 0.03,
        jitter: 1.5,
        seed: i + 1,
        steps: 20 + (i % 3),
      }),
    ),
  );
}

/** An accidental flick: constant velocity, sampled far too fast. */
function glitch(): MovementEpisode {
  const events: MovementEvent[] = [{ type: "pointer.down", t: 0, x: 200, y: 300, button: "left" }];
  for (let i = 1; i <= 40; i += 1) events.push({ type: "pointer.move", t: i * 2, x: 200 + i * 12.5, y: 300 + i * 3.75 });
  events.push({ type: "pointer.up", t: 82, x: 700, y: 450, button: "left" });
  return episode("glitch", events);
}

describe("dtwDistance", () => {
  it("is zero for identical paths and tolerant of tempo changes", () => {
    const line = Array.from({ length: 10 }, (_, i) => ({ u: i * 10, v: 0 }));
    expect(dtwDistance(line, line)).toBe(0);
    // Same shape, different sampling density: DTW aligns it far better than index-wise matching.
    const dense = Array.from({ length: 30 }, (_, i) => ({ u: (i * 90) / 29, v: 0 }));
    expect(dtwDistance(line, dense)).toBeLessThan(3);
    const shifted = line.map((p) => ({ u: p.u, v: p.v + 20 }));
    expect(dtwDistance(line, shifted)).toBeCloseTo(20, 5);
    expect(dtwDistance([], line)).toBe(0);
  });
});

describe("compareDemonstrations", () => {
  it("ranks an injected glitch first and leaves human demonstrations unflagged", () => {
    const demos = [...humanDrags(8)];
    demos.splice(3, 0, glitch());
    const report = compareDemonstrations(demos);
    expect(report.episodes).toBe(9);
    expect(report.profiled).toBe(9);
    expect(report.outliers).toBe(1);
    expect(report.ranked[0]).toMatchObject({ episodeId: "glitch", index: 3, outlier: true, gate: "leave-one-out" });
    expect(report.ranked[0]!.worst!.score).toBeGreaterThan(4);
    expect(report.ranked.slice(1).every((c) => !c.outlier)).toBe(true);
    expect(report.model).toBeUndefined();
    expect(describeComparison("drag-file", report)).toMatch(/^drag-file: 1\/9 demonstration\(s\) flagged .* Most suspicious: #3 /);
  });

  it("marks labels with too few siblings as unprofiled instead of flagging them", () => {
    const report = compareDemonstrations(humanDrags(3));
    expect(report.profiled).toBe(0);
    expect(report.outliers).toBe(0);
    expect(report.ranked.every((c) => c.gate === "unprofiled")).toBe(true);
  });

  it("still flags kinematic vetoes on unprofiled labels", () => {
    const bad = episode("reversed", [
      { type: "pointer.move", t: 10, x: 1, y: 1 },
      { type: "pointer.move", t: 5, x: 2, y: 2 },
    ]);
    const report = compareDemonstrations([bad]);
    expect(report.ranked[0]).toMatchObject({ outlier: true, gate: "unprofiled", reasons: ["timestamps go backwards"] });
  });

  it("diffs each demonstration against a model generation for the same endpoints", () => {
    const demos = humanDrags(8);
    const model = new TemplateMovementModel();
    model.train(demos);
    const report = compareDemonstrations(demos, { model, modelProfile: fitPlausibilityProfile(demos) });
    expect(report.model).toMatchObject({ kind: "template", compared: 8, implausible: 0 });
    expect(report.model!.meanDtwPx).toBeGreaterThan(0);
    expect(report.model!.meanNormalizedDtw).toBeLessThan(0.2);
    for (const c of report.ranked) {
      expect(c.model).toBeDefined();
      expect(c.model!.plausible).toBe(true);
      expect(Object.keys(c.model!.scores).length).toBeGreaterThan(0);
    }
    // Falls back to the dataset's own profile when no model profile is given.
    const fallback = compareDemonstrations(demos, { model });
    expect(fallback.model!.compared).toBe(8);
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

describe("movement.compare RPC", () => {
  let root: string;
  let runtime: StandaloneOperatorRuntime;
  let store: FileMovementDatasetStore;

  beforeEach(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-compare-"));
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

  async function setup() {
    let n = 0;
    const movement = new MovementControlService({
      store,
      manager: new MovementRecordingManager({ store, idFactory: () => `rec-${++n}` }),
      sources: { simulated: () => new SimulatedInputEventSource(drags(8)) },
    });
    const server = new OperatorControlPlaneServer({ runtime, movement });
    await runtime.createCaptureConsent({ tier: "app", purpose: "learn" });
    await server.handle({ method: "movement.record.start", params: { label: "desk" } });
    await new Promise((resolve) => setTimeout(resolve, 5));
    await server.handle({ method: "movement.record.stop", params: { id: "rec-1" } });
    return server;
  }

  it("reports a ranked hygiene report, optionally diffed against a trained model", async () => {
    const server = await setup();
    const res = await server.handle({ method: "movement.compare", params: { dataset: "desk/drag", top: 2 } });
    expect(res.ok ? "" : res.error.message).toBe("");
    if (!res.ok) return;
    const summary = res.result as MovementCompareSummary;
    expect(summary.dataset).toBe("desk/drag");
    expect(summary.episodes).toBeGreaterThanOrEqual(4);
    expect(summary.ranked).toHaveLength(2);
    expect(summary.truncated).toBe(true);
    expect(summary.message).toMatch(/^desk\/drag: \d+\/\d+ demonstration\(s\) flagged/);

    await server.handle({ method: "movement.train", params: { name: "desk", folds: 4 } });
    const withModel = await server.handle({ method: "movement.compare", params: { dataset: "desk/drag", model: "desk" } });
    expect(withModel.ok ? "" : withModel.error.message).toBe("");
    if (!withModel.ok) return;
    const diffed = withModel.result as MovementCompareSummary;
    expect(diffed.modelName).toBe("desk");
    expect(diffed.model?.compared).toBe(diffed.episodes);
    expect(diffed.truncated).toBeUndefined();
    expect(diffed.message).toContain("mean DTW");
  });

  it("validates params and reports missing datasets/models", async () => {
    const server = await setup();
    expect(await server.handle({ method: "movement.compare", params: {} })).toMatchObject({ ok: false, error: { code: "INVALID_REQUEST" } });
    expect(await server.handle({ method: "movement.compare", params: { dataset: "desk/drag", top: 1.5 } })).toMatchObject({
      ok: false,
      error: { message: "top must be a positive integer" },
    });
    expect(await server.handle({ method: "movement.compare", params: { dataset: "nope" } })).toMatchObject({
      ok: false,
      error: { message: "no movement dataset: nope" },
    });
    expect(await server.handle({ method: "movement.compare", params: { dataset: "desk/drag", model: "ghost" } })).toMatchObject({
      ok: false,
      error: { message: "no movement model: ghost" },
    });
  });
});
