import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { defaultCapturePolicy } from "../capture/trajectory.js";
import { OperatorControlPlaneServer } from "../control-plane/server.js";
import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import { MovementControlService } from "./control.js";
import { mapMovementCoverage, type CoverageGap, type MovementCoverageMap } from "./coverage-map.js";
import type { MovementEpisode } from "./events.js";
import { MlpMovementModel } from "./mlp-model.js";
import { describePlan, planDemonstrations, quotaForBaseLabel, type DemonstrationPlan } from "./plan.js";
import type { MovementPromotionRecord } from "./promotion.js";
import { MovementRecordingManager } from "./recording-session.js";
import { SimulatedInputEventSource, recordEpisode, synthesizeDrag } from "./source.js";
import { FileMovementDatasetStore } from "./store.js";

function gap(centerDeg: number, demonstrations: number, label = "drag"): CoverageGap {
  return {
    centerDeg,
    spreadDeg: 15,
    directionsDeg: [centerDeg],
    distanceRangePx: [283, 1131],
    cells: demonstrations * 2,
    worstSeverity: 2.5,
    demonstrations,
    vector: { dx: Math.round(500 * Math.cos((centerDeg * Math.PI) / 180)), dy: Math.round(500 * Math.sin((centerDeg * Math.PI) / 180)) },
    description: `${demonstrations} "${label}" drags toward ~${centerDeg}° (±15°), 283–1131 px`,
  };
}

function fakeMap(label: string, gaps: CoverageGap[], supported = true): MovementCoverageMap {
  return {
    label,
    supported,
    directionsDeg: [],
    distancesPx: [],
    cells: [],
    coveredFraction: 0.4,
    gaps,
    thresholds: { maxSpreadRatio: 1, maxExtrapolation: 1, maxNovelty: 1 },
    rendering: [],
  };
}

describe("planDemonstrations with coverage maps", () => {
  it("adds gap demonstrations on top of a met count quota and emits one targeted call per gap", () => {
    const plan = planDemonstrations([{ label: "drag", episodes: 20 }], undefined, {
      coverage: [fakeMap("drag", [gap(90, 4), gap(180, 3)])],
    });
    const label = plan.labels[0]!;
    expect(label).toMatchObject({ episodes: 20, target: 27, needed: 7, reasons: ["coverage-gap"], coveredFraction: 0.4 });
    expect(label.coverageGaps!.map((g) => g.centerDeg)).toEqual([90, 180]);
    expect(plan.recordCalls).toEqual([
      {
        method: "movement.record.start",
        params: { label: "drag", segment: false },
        needed: 4,
        reason: "coverage-gap",
        prompt: '4 "drag" drags toward ~90° (±15°), 283–1131 px',
        vector: { dx: 0, dy: 500 },
      },
      expect.objectContaining({ needed: 3, reason: "coverage-gap", vector: { dx: -500, dy: 0 } }),
    ]);
    expect(plan.totalNeeded).toBe(7);
    expect(plan.ready).toBe(false);
    expect(plan.message).toMatch(/Coverage gaps: 4 "drag" drags toward ~90°/);
  });

  it("splits a label's need between count-quota and gap calls without double counting", () => {
    const plan = planDemonstrations([{ label: "drag", episodes: 2 }], undefined, {
      coverage: [fakeMap("drag", [gap(90, 3)])],
    });
    const label = plan.labels[0]!;
    // Coverage target is 10 (5 folds × 2); gaps would only ask for 2 + 3 = 5.
    expect(label).toMatchObject({ target: 10, needed: 8 });
    expect(label.reasons).toEqual(["coverage", "plausibility", "coverage-gap"]);
    const gapCalls = plan.recordCalls.filter((c) => c.reason === "coverage-gap");
    const quotaCalls = plan.recordCalls.filter((c) => c.reason === undefined);
    expect(gapCalls.map((c) => c.needed)).toEqual([3]);
    expect(quotaCalls.map((c) => c.needed)).toEqual([5]);
    expect(plan.recordCalls.reduce((n, c) => n + c.needed, 0)).toBe(plan.totalNeeded);
  });

  it("routes segmented labels through their base with a per-kind gesture quota", () => {
    const plan = planDemonstrations([{ label: "edit/drag", episodes: 12 }], undefined, {
      coverage: [fakeMap("edit/drag", [gap(45, 3, "edit/drag")])],
    });
    expect(plan.recordCalls).toEqual([
      expect.objectContaining({ params: { label: "edit", until: { drag: 3 } }, needed: 3, reason: "coverage-gap" }),
    ]);
    expect(quotaForBaseLabel(plan, "edit")).toEqual({ drag: 3 });
  });

  it("honours maxCoverageGaps, ignores unsupported maps, and bypasses maxTarget for gaps", () => {
    const capped = planDemonstrations([{ label: "drag", episodes: 20 }], undefined, {
      coverage: [fakeMap("drag", [gap(90, 4), gap(180, 3), gap(270, 3)])],
      maxCoverageGaps: 1,
    });
    expect(capped.labels[0]!.coverageGaps).toHaveLength(1);
    expect(capped.totalNeeded).toBe(4);

    const none = planDemonstrations([{ label: "drag", episodes: 20 }], undefined, {
      coverage: [fakeMap("drag", [gap(90, 4)])],
      maxCoverageGaps: 0,
    });
    expect(none.ready).toBe(true);
    expect(none.labels[0]!.coverageGaps).toEqual([]);

    const unsupported = planDemonstrations([{ label: "drag", episodes: 20 }], undefined, {
      coverage: [fakeMap("drag", [], false)],
    });
    expect(unsupported.labels[0]).not.toHaveProperty("coverageGaps");
    expect(unsupported.labels[0]).not.toHaveProperty("coveredFraction");
    expect(unsupported.ready).toBe(true);

    const full = planDemonstrations([{ label: "drag", episodes: 100 }], undefined, {
      maxTarget: 100,
      coverage: [fakeMap("drag", [gap(90, 3)])],
    });
    expect(full.labels[0]).toMatchObject({ target: 103, needed: 3, reasons: ["coverage-gap"] });
  });

  it("leaves plans unchanged without coverage maps and covers gap-free maps", () => {
    const base = planDemonstrations([{ label: "drag", episodes: 20 }]);
    expect(base.recordCalls).toEqual([]);
    const clean = planDemonstrations([{ label: "drag", episodes: 20 }], undefined, { coverage: [fakeMap("drag", [])] });
    expect(clean.ready).toBe(true);
    expect(clean.labels[0]!.coverageGaps).toEqual([]);
    expect(describePlan(clean)).not.toMatch(/Coverage gaps/);
  });
});

const fixedNow = () => new Date("2026-12-07T00:00:00.000Z");

/** Rightward drags only: everything else is a gap. */
async function rightwardSet(): Promise<MovementEpisode[]> {
  const out: MovementEpisode[] = [];
  let i = 0;
  for (const angle of [0, 8, -8]) {
    for (const distance of [200, 300, 400, 500]) {
      const theta = (angle * Math.PI) / 180;
      const from = { x: 300, y: 300 };
      const to = { x: Math.round(from.x + distance * Math.cos(theta)), y: Math.round(from.y + distance * Math.sin(theta)) };
      i += 1;
      const source = new SimulatedInputEventSource(
        synthesizeDrag({ from, to, durationMs: 400, curvature: 0.1, jitter: 0.3, seed: 300 + i, steps: 18 }),
      );
      out.push(await recordEpisode(source, { id: `right-${i}`, label: "drag", now: fixedNow }));
    }
  }
  return out;
}

describe("movement.plan { coverage: true }", () => {
  let root: string;
  let server: OperatorControlPlaneServer;
  let model: MlpMovementModel;

  beforeAll(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-plan-coverage-"));
    const runtime = new StandaloneOperatorRuntime({ rootDir: path.join(root, "operator") });
    const store = new FileMovementDatasetStore({
      rootDir: path.join(root, "movement"),
      consent: runtime.captureConsents,
      policy: () => ({ ...defaultCapturePolicy(), allowTrainingExport: true }),
    });
    model = new MlpMovementModel({ ensemble: 3, epochs: 120 });
    model.train(await rightwardSet());
    await store.saveModel("right", model);
    const record: MovementPromotionRecord = {
      version: 1 as MovementPromotionRecord["version"],
      name: "right",
      createdAt: fixedNow().toISOString(),
      episodes: 12,
      labels: ["drag"],
      folds: 3,
      winner: { name: "mlp", kind: "mlp" },
      reason: "no-incumbent" as MovementPromotionRecord["reason"],
      scores: [],
      regressed: false,
    };
    await store.savePromotionRecord("right", record);
    const movement = new MovementControlService({ store, manager: new MovementRecordingManager({ store }), sources: {} });
    server = new OperatorControlPlaneServer({ runtime, movement });
  });

  afterAll(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  it("plans the saved model's refusal holes as targeted record calls", async () => {
    const res = await server.handle({
      method: "movement.plan",
      params: { model: "right", coverage: true, maxSpreadRatio: 1e6, maxCoverageGaps: 2 },
    });
    expect(res.ok ? "" : res.error.message).toBe("");
    if (!res.ok) return;
    const plan = res.result as DemonstrationPlan;
    const expected = mapMovementCoverage(model, "drag", { maxSpreadRatio: 1e6 });
    expect(expected.gaps.length).toBeGreaterThan(0);
    const label = plan.labels.find((l) => l.label === "drag")!;
    expect(label.coverageGaps!.map((g) => g.prompt)).toEqual(expected.gaps.slice(0, 2).map((g) => g.description));
    expect(label.reasons).toContain("coverage-gap");
    const gapCalls = plan.recordCalls.filter((c) => c.reason === "coverage-gap");
    expect(gapCalls.length).toBeGreaterThan(0);
    expect(gapCalls[0]!.params).toEqual({ label: "drag", segment: false });
    expect(plan.recordCalls.reduce((n, c) => n + c.needed, 0)).toBe(plan.totalNeeded);
  });

  it("validates coverage params", async () => {
    expect(await server.handle({ method: "movement.plan", params: { coverage: true } })).toMatchObject({
      ok: false,
      error: { code: "INVALID_REQUEST", message: expect.stringContaining("requires model") },
    });
    expect(
      await server.handle({ method: "movement.plan", params: { model: "right", coverage: true, maxCoverageGaps: 1.5 } }),
    ).toMatchObject({ ok: false, error: { message: expect.stringContaining("maxCoverageGaps") } });
  });
});
