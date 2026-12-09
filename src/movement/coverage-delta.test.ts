import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { FileCaptureConsentStore } from "../capture/consent-store.js";
import { defaultCapturePolicy } from "../capture/trajectory.js";
import type { CoverageCell, MovementCoverageMap } from "./coverage-map.js";
import {
  diffMovementCoverage,
  evaluateCoverageDelta,
  MovementCoverageLossError,
} from "./coverage-delta.js";
import type { MovementEpisode } from "./events.js";
import { MlpMovementModel } from "./mlp-model.js";
import { trainAndPromoteMovementModel, type MovementCandidate } from "./promotion.js";
import { SimulatedInputEventSource, recordEpisode, synthesizeDrag } from "./source.js";
import { FileMovementDatasetStore } from "./store.js";

const NOW = new Date("2026-12-08T00:00:00.000Z");

/** Build a map from a grid of verdict chars: `.` covered, `#` uncovered, `?` unknown. */
function fakeMap(rows: string[], opts: { label?: string; supported?: boolean; distances?: number[] } = {}): MovementCoverageMap {
  const directionsDeg = rows.map((_, i) => (360 * i) / rows.length);
  const distancesPx = opts.distances ?? rows[0]!.split("").map((_, k) => 25 * 2 ** k);
  const verdictOf = { ".": "covered", "#": "uncovered", "?": "unknown" } as const;
  const cells: CoverageCell[][] = rows.map((row, d) =>
    row.split("").map((ch, k) => ({
      directionDeg: directionsDeg[d]!,
      distancePx: distancesPx[k]!,
      verdict: verdictOf[ch as keyof typeof verdictOf],
      reasons: [],
    })),
  );
  let covered = 0;
  for (const row of cells) for (const c of row) if (c.verdict === "covered") covered += 1;
  return {
    label: opts.label ?? "drag",
    supported: opts.supported ?? true,
    directionsDeg,
    distancesPx,
    cells,
    coveredFraction: covered / (rows.length * distancesPx.length),
    gaps: [],
    thresholds: { maxSpreadRatio: 1, maxExtrapolation: 1, maxNovelty: 1 },
    rendering: rows,
  };
}

describe("diffMovementCoverage", () => {
  it("counts lost / gained cells per sector, worst loss first", () => {
    const before = fakeMap(["...", "..#", "###", "#.."]);
    const after = fakeMap(["...", "##.", "#.#", "#.."]);
    const delta = diffMovementCoverage(before, after);
    expect(delta.comparable).toBe(true);
    expect(delta.incumbentCovered).toBe(7);
    expect(delta.candidateCovered).toBe(7);
    expect(delta.lost).toBe(2);
    expect(delta.gained).toBe(2);
    expect(delta.lostFraction).toBeCloseTo(2 / 7, 3);
    expect(delta.sectors[0]).toEqual({ directionDeg: 90, previouslyCovered: 2, lost: 2, gained: 1, lostDistancesPx: [25, 50] });
    expect(delta.sectors.map((s) => s.directionDeg)).toEqual([90, 180]);
  });

  it("treats unknown candidate cells as unverifiable, not lost", () => {
    const delta = diffMovementCoverage(fakeMap(["..", ".."]), fakeMap(["??", "??"], { supported: false }));
    expect(delta).toMatchObject({ comparable: true, lost: 0, unverifiable: 4, lostFraction: 0 });
    expect(delta.reason).toMatch(/confidence gate disabled/);
  });

  it("refuses to compare mismatched grids, labels or an unsupported incumbent", () => {
    expect(diffMovementCoverage(fakeMap(["..", ".."]), fakeMap(["...", "...", "..."])).comparable).toBe(false);
    expect(diffMovementCoverage(fakeMap([".."]), fakeMap([".."], { label: "other" })).reason).toMatch(/labels differ/);
    expect(diffMovementCoverage(fakeMap(["??"], { supported: false }), fakeMap([".."])).reason).toMatch(/incumbent/);
  });
});

describe("evaluateCoverageDelta", () => {
  const heavy = diffMovementCoverage(fakeMap(["....", "...."]), fakeMap(["##..", "##.."]));
  const light = diffMovementCoverage(fakeMap(["....", "...."]), fakeMap(["#...", "...."]));

  it("blocks a label losing more than maxLossFraction", () => {
    const v = evaluateCoverageDelta([heavy, light]);
    expect(v).toMatchObject({ blocked: true, accepted: false, exceeded: ["drag"], maxLossFraction: 0.2 });
    expect(v.message).toMatch(/BLOCKED/);
    expect(v.message).toMatch(/50% lost/);
  });

  it("lets light losses through and records accepted heavy ones", () => {
    expect(evaluateCoverageDelta([light]).blocked).toBe(false);
    expect(evaluateCoverageDelta([heavy], { maxLossFraction: 0.5 }).blocked).toBe(false);
    const v = evaluateCoverageDelta([heavy], { acceptCoverageLoss: true });
    expect(v).toMatchObject({ blocked: false, accepted: true });
    expect(v.message).toMatch(/ACCEPTED/);
  });

  it("validates the threshold", () => {
    expect(() => evaluateCoverageDelta([], { maxLossFraction: 1.5 })).toThrow(RangeError);
  });
});

async function drag(id: string, angle: number, distance: number, seed: number): Promise<MovementEpisode> {
  const theta = (angle * Math.PI) / 180;
  const from = { x: 300, y: 200 };
  const to = { x: Math.round(from.x + distance * Math.cos(theta)), y: Math.round(from.y + distance * Math.sin(theta)) };
  const source = new SimulatedInputEventSource(
    synthesizeDrag({ from, to, durationMs: 450, curvature: 0.1, jitter: 0.3, seed, steps: 20 }),
  );
  return await recordEpisode(source, { id, label: "drag", now: () => NOW });
}

/** Long rightward drags plus short downward drags (two covered regions). */
async function broadSet(): Promise<MovementEpisode[]> {
  const plan: Array<[number, number[]]> = [
    [0, [420, 500, 600, 700, 800, 900]],
    [10, [450, 550, 650, 750, 850]],
    [90, [60, 75, 90, 110, 130, 150]],
    [80, [65, 85, 105, 125, 145]],
  ];
  const out: MovementEpisode[] = [];
  let i = 0;
  for (const [angle, distances] of plan) for (const d of distances) out.push(await drag(`b-${(i += 1)}`, angle, d, 100 + i));
  return out;
}

describe("trainAndPromoteMovementModel coverageCheck", () => {
  const ensemble: MovementCandidate = { name: "mlp-ensemble", create: () => new MlpMovementModel({ ensemble: 3, epochs: 150 }) };
  const map = { maxSpreadRatio: 1e6 };
  let root: string;
  let store: FileMovementDatasetStore;
  let incumbentJson: string;

  beforeAll(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-coverage-delta-"));
    const consent = new FileCaptureConsentStore(path.join(root, "consent.json"));
    const policy = { ...defaultCapturePolicy(), allowTrainingExport: true };
    store = new FileMovementDatasetStore({ rootDir: path.join(root, "movement"), consent, policy: () => policy, now: () => NOW });
    await consent.create({ tier: "app", purpose: "learn drags" });
    // Incumbent: trained on both regions. The store only holds the rightward half.
    const incumbent = new MlpMovementModel({ ensemble: 3, epochs: 150 });
    const broad = await broadSet();
    incumbent.train(broad);
    await store.saveModel("drags", incumbent);
    incumbentJson = await fs.promises.readFile(store.modelPath("drags"), "utf8");
    await store.append(broad.slice(0, 11));
  }, 60_000);

  afterAll(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  it("refuses a candidate that drops covered cells and persists nothing", async () => {
    const attempt = trainAndPromoteMovementModel(store, {
      name: "drags",
      candidates: [ensemble],
      coverageCheck: { map },
      now: () => NOW,
    });
    await expect(attempt).rejects.toBeInstanceOf(MovementCoverageLossError);
    const error = (await attempt.catch((e) => e)) as MovementCoverageLossError;
    expect(error.deltas[0]!.lost).toBeGreaterThan(0);
    // The lost cells are on the downward (short-drag) side the candidate never saw.
    expect(error.deltas[0]!.sectors[0]!.directionDeg).toBeGreaterThanOrEqual(30);
    expect(error.deltas[0]!.sectors[0]!.directionDeg).toBeLessThanOrEqual(150);
    expect(await fs.promises.readFile(store.modelPath("drags"), "utf8")).toBe(incumbentJson);
    expect(fs.existsSync(store.promotionRecordPath("drags"))).toBe(false);
  }, 60_000);

  it("promotes with acceptCoverageLoss and records the per-label delta", async () => {
    const result = await trainAndPromoteMovementModel(store, {
      name: "drags",
      candidates: [ensemble],
      coverageCheck: { map, acceptCoverageLoss: true },
      now: () => NOW,
    });
    const coverage = result.record.coverage!;
    expect(coverage.accepted).toBe(true);
    expect(coverage.exceeded).toEqual(["drag"]);
    expect(coverage.labels.drag!.lost).toBeGreaterThan(0);
    expect(coverage.message).toMatch(/ACCEPTED/);
    expect(await fs.promises.readFile(store.modelPath("drags"), "utf8")).not.toBe(incumbentJson);
    // Re-training on the same data against the just-promoted model loses nothing.
    const again = await trainAndPromoteMovementModel(store, { name: "drags", candidates: [ensemble], coverageCheck: { map } });
    expect(again.record.coverage).toMatchObject({ accepted: false, exceeded: [] });
  }, 60_000);
});
