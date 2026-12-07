import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { defaultCapturePolicy } from "../capture/trajectory.js";
import { OperatorControlPlaneServer } from "../control-plane/server.js";
import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import { DEFAULT_MAX_NOVELTY, assessMovementConfidence } from "./confidence.js";
import { MovementControlService, type MovementReplaySummary } from "./control.js";
import type { MovementEpisode } from "./events.js";
import {
  MAX_COVERAGE_POINTS,
  MIN_COVERAGE_SPACING,
  MlpMovementModel,
  coverageNovelty,
  fitCoverage,
} from "./mlp-model.js";
import { fitPlausibilityProfile } from "./plausibility.js";
import { MovementRecordingManager } from "./recording-session.js";
import { SimulatedInputEventSource, recordEpisode, synthesizeDrag } from "./source.js";
import { FileMovementDatasetStore } from "./store.js";

const fixedNow = () => new Date("2026-12-07T00:00:00.000Z");

/**
 * The classic corner gap: long drags only rightward, short drags only
 * downward. Every single feature of "long + downward" lies inside the
 * per-feature range box, but no demonstration is anywhere near it.
 */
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

const center = { x: 960, y: 540 };
function toward(angleDeg: number, distance: number) {
  const theta = (angleDeg * Math.PI) / 180;
  return {
    label: "drag",
    start: center,
    end: { x: Math.round(center.x + distance * Math.cos(theta)), y: Math.round(center.y + distance * Math.sin(theta)) },
  };
}

let episodes: MovementEpisode[];
let model: MlpMovementModel;

beforeAll(async () => {
  episodes = await cornerSet();
  model = new MlpMovementModel({ ensemble: 3, epochs: 150 });
  model.train(episodes);
});

describe("fitCoverage / coverageNovelty", () => {
  it("measures leave-one-out spacing and distance to the nearest point", () => {
    const coverage = fitCoverage([[0, 0], [1, 0], [3, 0]])!;
    expect(coverage.points).toEqual([[0, 0], [1, 0], [3, 0]]);
    // LOO nearest distances: 1, 1, 2 → p95 interpolates toward 2.
    expect(coverage.nnMax).toBe(2);
    expect(coverage.nnP95).toBeCloseTo(1.9, 5);
    expect(coverageNovelty(coverage, [1, 0])).toEqual({ nearestDistance: 0, novelty: 0 });
    expect(coverageNovelty(coverage, [3, 3.8])).toMatchObject({ nearestDistance: 3.8, novelty: 2 });
  });

  it("needs three points, floors the spacing, and caps the stored points", () => {
    expect(fitCoverage([[0], [1]])).toBeUndefined();
    const dupes = fitCoverage([[0, 0], [0, 0], [0, 0], [0, 0]])!;
    expect(dupes.nnP95).toBe(0);
    expect(coverageNovelty(dupes, [0.5, 0]).novelty).toBeCloseTo(0.5 / MIN_COVERAGE_SPACING, 10);

    const many = Array.from({ length: 1000 }, (_, i) => [i / 1000, Math.sin(i) / 3]);
    const capped = fitCoverage(many)!;
    expect(capped.points).toHaveLength(MAX_COVERAGE_POINTS);
    expect(capped.points[0]).toEqual([0, 0]);
    // Evenly strided across the whole range, not just the head.
    expect(capped.points[capped.points.length - 1]![0]).toBeGreaterThan(0.99);
  });

  it("rounds stored points so artifacts stay compact", () => {
    const coverage = fitCoverage([[0.123456789], [1.987654321], [2.5]])!;
    expect(coverage.points).toEqual([[0.1235], [1.9877], [2.5]]);
  });
});

describe("coverage novelty on MlpMovementModel", () => {
  it("stores coverage per residual head", () => {
    const net = model.toJSON().nets[0]!;
    expect(net.coverage!.points).toHaveLength(episodes.length);
    expect(net.coverage!.nnP95).toBeGreaterThan(0);
  });

  it("stays quiet on and between demonstrations", () => {
    for (const request of [toward(0, 600), toward(5, 700), toward(85, 100), toward(90, 140)]) {
      const u = model.uncertainty(request);
      expect(u.novelty!).toBeLessThan(DEFAULT_MAX_NOVELTY);
      expect(u.nearestDistance!).toBeGreaterThanOrEqual(0);
    }
  });

  it("catches the corner gap the per-feature range box misses", () => {
    const corner = model.uncertainty(toward(90, 800));
    // Every feature is individually inside the demonstrated range ...
    expect(corner.extrapolation).toBeLessThanOrEqual(0.25);
    // ... but no demonstration is near the combination.
    expect(corner.novelty!).toBeGreaterThan(DEFAULT_MAX_NOVELTY);
    const verdict = assessMovementConfidence(model, toward(90, 800), { maxSpreadRatio: 1e6 });
    expect(verdict.confident).toBe(false);
    expect(verdict.reasons).toEqual([expect.stringMatching(/uncovered combination of inputs; max 3×/)]);
    expect(verdict.thresholds.maxNovelty).toBe(DEFAULT_MAX_NOVELTY);
    // Raising the threshold accepts it (operator override).
    expect(
      assessMovementConfidence(model, toward(90, 800), { maxSpreadRatio: 1e6, maxNovelty: corner.novelty! + 1 }).confident,
    ).toBe(true);
  });

  it("round-trips coverage through the artifact", () => {
    const restored = MlpMovementModel.fromJSON(JSON.parse(JSON.stringify(model.toJSON())));
    expect(restored.uncertainty(toward(90, 800))).toEqual(model.uncertainty(toward(90, 800)));
  });
});

describe("movement.replay maxNovelty", () => {
  let root: string;
  let server: OperatorControlPlaneServer;

  beforeAll(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-novelty-"));
    const runtime = new StandaloneOperatorRuntime({ rootDir: path.join(root, "operator") });
    const store = new FileMovementDatasetStore({
      rootDir: path.join(root, "movement"),
      consent: runtime.captureConsents,
      policy: () => ({ ...defaultCapturePolicy(), allowTrainingExport: true }),
    });
    await store.saveModel("corner", model);
    await store.savePlausibilityProfile("corner", fitPlausibilityProfile(episodes));
    const movement = new MovementControlService({ store, manager: new MovementRecordingManager({ store }), sources: {} });
    server = new OperatorControlPlaneServer({ runtime, movement });
  });

  afterAll(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  it("refuses the corner by default and honours a per-call maxNovelty", async () => {
    const refused = await server.handle({
      method: "movement.replay",
      params: { model: "corner", ...toward(90, 800), maxSpreadRatio: 1e6 },
    });
    expect(refused).toMatchObject({ ok: false, error: { message: expect.stringContaining("uncovered combination") } });

    const relaxed = await server.handle({
      method: "movement.replay",
      params: { model: "corner", ...toward(90, 800), maxSpreadRatio: 1e6, maxNovelty: 1e6, maxScore: 1000 },
    });
    expect(relaxed.ok ? "" : relaxed.error.message).toBe("");
    if (relaxed.ok) expect((relaxed.result as MovementReplaySummary).confidence?.thresholds.maxNovelty).toBe(1e6);
  });

  it("rejects maxNovelty on dataset replay", async () => {
    const res = await server.handle({ method: "movement.replay", params: { dataset: "drag", episode: 0, maxNovelty: 2 } });
    expect(res).toMatchObject({ ok: false, error: { message: expect.stringContaining("maxNovelty only applies") } });
  });
});
