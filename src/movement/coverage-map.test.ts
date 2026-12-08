import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { defaultCapturePolicy } from "../capture/trajectory.js";
import { OperatorControlPlaneServer } from "../control-plane/server.js";
import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import { assessMovementConfidence } from "./confidence.js";
import type { MovementCoverageSummary } from "./control.js";
import { MovementControlService } from "./control.js";
import { logDistanceBins, mapMovementCoverage, type MovementCoverageMap } from "./coverage-map.js";
import type { MovementEpisode } from "./events.js";
import { MlpMovementModel } from "./mlp-model.js";
import { RegressionMovementModel } from "./regression-model.js";
import { MovementRecordingManager } from "./recording-session.js";
import { SimulatedInputEventSource, recordEpisode, synthesizeDrag } from "./source.js";
import { FileMovementDatasetStore } from "./store.js";

const fixedNow = () => new Date("2026-12-07T00:00:00.000Z");

/** Long drags only rightward (0°/10°), short drags only downward (80°/90°). */
async function cornerSet(): Promise<MovementEpisode[]> {
  const out: MovementEpisode[] = [];
  let i = 0;
  const plan: Array<[number, number[]]> = [
    [0, [420, 500, 600, 700, 800, 900]],
    [10, [450, 550, 650, 750, 850]],
    [90, [60, 75, 90, 110, 130, 150]],
    [80, [65, 85, 105, 125, 145]],
  ];
  for (const [angle, distances] of plan) {
    for (const distance of distances) {
      const theta = (angle * Math.PI) / 180;
      const from = { x: 300, y: 200 };
      const to = { x: Math.round(from.x + distance * Math.cos(theta)), y: Math.round(from.y + distance * Math.sin(theta)) };
      i += 1;
      const source = new SimulatedInputEventSource(
        synthesizeDrag({ from, to, durationMs: 450, curvature: 0.1, jitter: 0.3, seed: 100 + i, steps: 20 }),
      );
      out.push(await recordEpisode(source, { id: `corner-${i}`, label: "drag", now: fixedNow }));
    }
  }
  return out;
}

let episodes: MovementEpisode[];
let model: MlpMovementModel;
let map: MovementCoverageMap;

beforeAll(async () => {
  episodes = await cornerSet();
  model = new MlpMovementModel({ ensemble: 3, epochs: 150 });
  model.train(episodes);
  map = mapMovementCoverage(model, "drag", { maxSpreadRatio: 1e6 });
});

function cell(m: MovementCoverageMap, directionDeg: number, distancePx: number) {
  const d = m.directionsDeg.indexOf(directionDeg);
  const k = m.distancesPx.reduce((best, v, i) => (Math.abs(v - distancePx) < Math.abs(m.distancesPx[best]! - distancePx) ? i : best), 0);
  return m.cells[d]![k]!;
}

describe("logDistanceBins", () => {
  it("log-spaces centres with geometric-midpoint edges", () => {
    const { centers, edges } = logDistanceBins(25, 1600, 7);
    expect(centers.map((c) => Math.round(c))).toEqual([25, 50, 100, 200, 400, 800, 1600]);
    expect(edges).toHaveLength(8);
    expect(edges[1]).toBeCloseTo(Math.sqrt(25 * 50), 6);
    expect(logDistanceBins(100, 400, 1)).toEqual({ centers: [200], edges: [100, 400] });
  });
});

describe("mapMovementCoverage", () => {
  it("covers the demonstrated region and agrees with the per-request gate", () => {
    expect(map.supported).toBe(true);
    expect(map.directionsDeg).toHaveLength(12);
    expect(map.distancesPx).toEqual([25, 50, 100, 200, 400, 800, 1600]);
    expect(cell(map, 0, 800).verdict).toBe("covered");
    expect(cell(map, 90, 100).verdict).toBe("covered");
    // The corner gap (long + downward) and the opposite side are refused.
    expect(cell(map, 90, 800).verdict).toBe("uncovered");
    expect(cell(map, 180, 400).verdict).toBe("uncovered");
    // Every cell is exactly what the gate would say for that request.
    for (const row of map.cells) {
      for (const c of row) {
        const theta = (c.directionDeg * Math.PI) / 180;
        const start = { x: 5000, y: 5000 };
        const request = {
          label: "drag",
          start,
          end: { x: start.x + c.distancePx * Math.cos(theta), y: start.y + c.distancePx * Math.sin(theta) },
        };
        expect(c.verdict === "covered").toBe(assessMovementConfidence(model, request, { maxSpreadRatio: 1e6 }).confident);
      }
    }
    expect(map.coveredFraction).toBeGreaterThan(0);
    expect(map.coveredFraction).toBeLessThan(0.5);
  });

  it("groups uncovered cells into ranked gaps with targeted requests", () => {
    expect(map.gaps.length).toBeGreaterThan(0);
    const total = map.cells.flat().filter((c) => c.verdict === "uncovered").length;
    expect(map.gaps.reduce((n, g) => n + g.cells, 0)).toBeLessThanOrEqual(total);
    for (let i = 1; i < map.gaps.length; i += 1) expect(map.gaps[i - 1]!.cells).toBeGreaterThanOrEqual(map.gaps[i]!.cells);
    const gap = map.gaps[0]!;
    expect(gap.demonstrations).toBeGreaterThanOrEqual(3);
    expect(gap.demonstrations).toBeLessThanOrEqual(9);
    expect(gap.description).toMatch(/^\d+ "drag" drags (toward ~\d+° \(±\d+°\)|in any direction), \d+–\d+ px$/);
    expect(gap.distanceRangePx[0]).toBeLessThan(gap.distanceRangePx[1]);
    expect(Math.hypot(gap.vector.dx, gap.vector.dy)).toBeGreaterThan(0);
    expect(gap.worstSeverity).toBeGreaterThan(1);
  });

  it("finds the long-downward corner as its own request when the sweep is restricted to long drags", () => {
    const long = mapMovementCoverage(model, "drag", { maxSpreadRatio: 1e6, minDistancePx: 500, maxDistancePx: 900, distanceBins: 3 });
    const down = long.gaps.find((g) => g.directionsDeg.includes(90));
    expect(down).toBeDefined();
    expect(down!.distanceRangePx[1]).toBeGreaterThanOrEqual(900);
    // Rightward long drags were demonstrated: no gap there.
    expect(long.gaps.some((g) => g.directionsDeg.includes(0))).toBe(false);
  });

  it("wraps gaps across 0°/360°", () => {
    // A model that only knows leftward drags: the uncovered region spans 0°.
    const fake = {
      kind: "fake",
      labels: () => ["drag"],
      train: () => ({ labels: [], skipped: [] }),
      generate: () => {
        throw new Error("unused");
      },
      uncertainty: (req: { label: string; start?: { x: number; y: number }; end?: { x: number; y: number } }) => {
        const dx = req.end!.x - req.start!.x;
        const dy = req.end!.y - req.start!.y;
        const angle = ((Math.atan2(dy, dx) * 180) / Math.PI + 360) % 360;
        const fromRight = Math.min(angle, 360 - angle);
        return {
          label: req.label,
          source: "single-net" as const,
          members: 1,
          spread: 0,
          spreadPx: 0,
          durationLogSpread: 0,
          extrapolation: 0,
          novelty: fromRight <= 45 ? 10 : 0,
        };
      },
    };
    const m = mapMovementCoverage(fake, "drag", {
      directions: 8,
      distanceBins: 2,
      minDistancePx: 50,
      maxDistancePx: 100,
      maxGapArcDeg: 180,
    });
    expect(m.gaps).toHaveLength(1);
    expect(m.gaps[0]!.directionsDeg).toEqual([0, 45, 315]);
    expect(m.gaps[0]!.centerDeg).toBe(0);
    expect(m.gaps[0]!.spreadDeg).toBe(67.5);
    expect(m.gaps[0]!.cells).toBe(6);
    expect(m.gaps[0]!.worstSeverity).toBeCloseTo(10 / 3, 3);
    expect(m.rendering[1]).toBe("    0°:  #   #");
    expect(m.rendering[3]).toBe("   90°:  .   .");
  });

  it("splits wide gaps into recordable direction sectors that cover every uncovered cell", () => {
    const all = mapMovementCoverage(model, "drag", { maxSpreadRatio: 1e6, maxGaps: 1000 });
    const uncovered = all.cells.flat().filter((c) => c.verdict === "uncovered").length;
    expect(all.gaps.reduce((n, g) => n + g.cells, 0)).toBe(uncovered);
    for (const gap of all.gaps) {
      expect(gap.description).not.toMatch(/any direction/);
      expect(gap.directionsDeg.length).toBeLessThanOrEqual(3);
      expect(gap.spreadDeg).toBeLessThanOrEqual(45);
    }
    // A full-circle arc keeps the one-component view.
    const whole = mapMovementCoverage(model, "drag", { maxSpreadRatio: 1e6, maxGapArcDeg: 360 });
    expect(whole.gaps[0]!.description).toMatch(/any direction/);
    expect(() => mapMovementCoverage(model, "drag", { maxGapArcDeg: 0 })).toThrow(/maxGapArcDeg/);
  });

  it("reports unknown (never covered) when the model can't estimate uncertainty", () => {
    const ridge = new RegressionMovementModel();
    ridge.train(episodes);
    const m = mapMovementCoverage(ridge, "drag", { directions: 4, distanceBins: 2 });
    expect(m.supported).toBe(false);
    expect(m.cells.flat().every((c) => c.verdict === "unknown")).toBe(true);
    expect(m.gaps).toEqual([]);
    expect(m.coveredFraction).toBe(0);
    expect(m.rendering.slice(1).every((row) => !row.includes(".") && row.includes("?"))).toBe(true);
  });

  it("validates its options", () => {
    expect(() => mapMovementCoverage(model, "nope")).toThrow(RangeError);
    expect(() => mapMovementCoverage(model, "drag", { directions: 0 })).toThrow(/directions/);
    expect(() => mapMovementCoverage(model, "drag", { distanceBins: 2.5 })).toThrow(/distanceBins/);
    expect(() => mapMovementCoverage(model, "drag", { minDistancePx: 2 })).toThrow(/minDistancePx/);
    expect(() => mapMovementCoverage(model, "drag", { minDistancePx: 300, maxDistancePx: 200 })).toThrow(/maxDistancePx/);
  });
});

describe("movement.coverage RPC", () => {
  let root: string;
  let server: OperatorControlPlaneServer;

  beforeAll(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-coverage-"));
    const runtime = new StandaloneOperatorRuntime({ rootDir: path.join(root, "operator") });
    const store = new FileMovementDatasetStore({
      rootDir: path.join(root, "movement"),
      consent: runtime.captureConsents,
      policy: () => ({ ...defaultCapturePolicy(), allowTrainingExport: true }),
    });
    await store.saveModel("corner", model);
    const movement = new MovementControlService({ store, manager: new MovementRecordingManager({ store }), sources: {} });
    server = new OperatorControlPlaneServer({ runtime, movement });
  });

  afterAll(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  it("maps a saved model and matches the in-process sweep", async () => {
    const res = await server.handle({ method: "movement.coverage", params: { model: "corner", label: "drag", maxSpreadRatio: 1e6 } });
    expect(res.ok).toBe(true);
    if (!res.ok) return;
    const summary = res.result as MovementCoverageSummary;
    expect(summary).toMatchObject({ model: "corner", kind: "mlp", label: "drag", supported: true });
    expect(summary.cells.map((r) => r.map((c) => c.verdict))).toEqual(map.cells.map((r) => r.map((c) => c.verdict)));
    expect(summary.gaps).toEqual(map.gaps);
  });

  it("rejects unknown models, labels, and bad options", async () => {
    expect(await server.handle({ method: "movement.coverage", params: { model: "missing", label: "drag" } })).toMatchObject({
      ok: false,
    });
    expect(await server.handle({ method: "movement.coverage", params: { model: "corner", label: "tap" } })).toMatchObject({
      ok: false,
      error: { message: expect.stringContaining('no label "tap"') },
    });
    expect(
      await server.handle({ method: "movement.coverage", params: { model: "corner", label: "drag", directions: 1000 } }),
    ).toMatchObject({ ok: false, error: { message: expect.stringContaining("directions") } });
    expect(
      await server.handle({ method: "movement.coverage", params: { model: "corner", label: "drag", minDistancePx: -1 } }),
    ).toMatchObject({ ok: false });
  });
});
