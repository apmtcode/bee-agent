import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { defaultCapturePolicy } from "../capture/trajectory.js";
import { OperatorControlPlaneServer } from "../control-plane/server.js";
import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import { MovementControlService } from "./control.js";
import type { CoverageCell, CoverageGap, MovementCoverageMap } from "./coverage-map.js";
import type { MovementEpisode } from "./events.js";
import { gapRegionsOverlap, inGapRegion, parsePriorCoverageGap, verifyGapClosure, type PriorCoverageGap } from "./gap-closure.js";
import { MlpMovementModel } from "./mlp-model.js";
import { planDemonstrations, type DemonstrationPlan } from "./plan.js";
import type { MovementPromotionRecord } from "./promotion.js";
import { MovementRecordingManager } from "./recording-session.js";
import { SimulatedInputEventSource, recordEpisode, synthesizeDrag } from "./source.js";
import { FileMovementDatasetStore } from "./store.js";

const DIRS = Array.from({ length: 12 }, (_, i) => i * 30);
const DISTS = [50, 100, 200, 400, 800];

/** A 12 × 5 synthetic coverage map; `uncovered(dir, dist)` marks refusals. */
function gridMap(uncovered: (dir: number, dist: number) => boolean, gaps: CoverageGap[] = [], supported = true): MovementCoverageMap {
  const cells: CoverageCell[][] = DIRS.map((d) =>
    DISTS.map((k): CoverageCell => ({
      directionDeg: d,
      distancePx: k,
      verdict: supported ? (uncovered(d, k) ? "uncovered" : "covered") : "unknown",
      reasons: [],
    })),
  );
  const flat = cells.flat();
  return {
    label: "drag",
    supported,
    directionsDeg: DIRS,
    distancesPx: DISTS,
    cells,
    coveredFraction: flat.filter((c) => c.verdict === "covered").length / flat.length,
    gaps,
    thresholds: { maxSpreadRatio: 1, maxExtrapolation: 1, maxNovelty: 1 },
    rendering: [],
  };
}

// The gap "toward ~90° (±45°), 140–1131 px": directions 60/90/120 × distances 200/400/800 = 9 cells.
const DOWN: PriorCoverageGap = { centerDeg: 90, spreadDeg: 45, distanceRangePx: [140, 1131], demonstrations: 3, cells: 9, prompt: "down" };
const isDown = (d: number, k: number) => d >= 60 && d <= 120 && k >= 200;

function coverageGap(centerDeg: number, spreadDeg: number, range: [number, number], demonstrations = 3): CoverageGap {
  return {
    centerDeg,
    spreadDeg,
    directionsDeg: [centerDeg],
    distanceRangePx: range,
    cells: 4,
    worstSeverity: 2,
    demonstrations,
    vector: { dx: Math.round(300 * Math.cos((centerDeg * Math.PI) / 180)), dy: Math.round(300 * Math.sin((centerDeg * Math.PI) / 180)) },
    description: `${demonstrations} "drag" drags toward ~${centerDeg}°`,
  };
}

describe("verifyGapClosure", () => {
  it("classifies closed, shrunk, open and unknown gaps", () => {
    const closed = verifyGapClosure([DOWN], gridMap(() => false));
    expect(closed.verdicts[0]).toMatchObject({ status: "closed", before: 9, after: 0, regionCells: 9, escalate: false, prompt: "down" });
    expect(closed).toMatchObject({ closed: 1, shrunk: 0, open: 0, unknown: 0, escalate: false });

    const shrunk = verifyGapClosure([DOWN], gridMap((d, k) => d === 90 && k >= 400));
    expect(shrunk.verdicts[0]).toMatchObject({ status: "shrunk", before: 9, after: 2 });

    const open = verifyGapClosure([DOWN], gridMap(isDown));
    expect(open.verdicts[0]).toMatchObject({ status: "open", after: 9 });

    const unknown = verifyGapClosure([DOWN], gridMap(isDown, [], false));
    expect(unknown.verdicts[0]).toMatchObject({ status: "unknown", regionCells: 0 });
  });

  it("escalates only open gaps whose demonstrations were recorded", () => {
    expect(verifyGapClosure([DOWN], gridMap(isDown), { recorded: 2 }).escalate).toBe(false);
    const stuck = verifyGapClosure([DOWN], gridMap(isDown), { recorded: 3 });
    expect(stuck.escalate).toBe(true);
    expect(stuck.verdicts[0]).toMatchObject({ recorded: 3, planned: 3, escalate: true });
    // Without a recorded count there is no evidence the demonstrations happened.
    expect(verifyGapClosure([DOWN], gridMap(isDown)).escalate).toBe(false);
    // A shrinking gap is progress, never escalated.
    expect(verifyGapClosure([DOWN], gridMap((d, k) => d === 90 && k >= 200), { recorded: 10 }).escalate).toBe(false);
  });

  it("falls back to the region's known cells when the prior gap has no cell count", () => {
    const { cells: _cells, ...legacy } = DOWN;
    const v = verifyGapClosure([legacy], gridMap(isDown)).verdicts[0]!;
    expect(v).toMatchObject({ before: 9, after: 9, status: "open" });
  });

  it("handles regions that wrap around 0°", () => {
    const wrap: PriorCoverageGap = { centerDeg: 0, spreadDeg: 45, distanceRangePx: [0, 75], demonstrations: 3 };
    expect(inGapRegion(wrap, 330, 50)).toBe(true);
    expect(inGapRegion(wrap, 300, 50)).toBe(false);
    expect(inGapRegion(wrap, 30, 100)).toBe(false);
    const v = verifyGapClosure([wrap], gridMap((d, k) => (d === 330 || d === 0 || d === 30) && k === 50)).verdicts[0]!;
    expect(v).toMatchObject({ regionCells: 3, after: 3, status: "open" });
    expect(inGapRegion({ ...wrap, spreadDeg: 180 }, 180, 50)).toBe(true);
  });

  it("detects overlapping gap regions", () => {
    expect(gapRegionsOverlap(DOWN, { centerDeg: 120, spreadDeg: 15, distanceRangePx: [300, 500] })).toBe(true);
    expect(gapRegionsOverlap(DOWN, { centerDeg: 270, spreadDeg: 30, distanceRangePx: [300, 500] })).toBe(false);
    expect(gapRegionsOverlap(DOWN, { centerDeg: 90, spreadDeg: 15, distanceRangePx: [20, 100] })).toBe(false);
    expect(gapRegionsOverlap({ centerDeg: 350, spreadDeg: 20, distanceRangePx: [0, 100] }, { centerDeg: 5, spreadDeg: 10, distanceRangePx: [50, 60] })).toBe(true);
  });

  it("parses untrusted prior gaps", () => {
    expect(parsePriorCoverageGap(DOWN)).toEqual(DOWN);
    expect(parsePriorCoverageGap({ ...DOWN, extra: 1 })).toEqual(DOWN);
    expect(parsePriorCoverageGap(null)).toBeUndefined();
    expect(parsePriorCoverageGap({ ...DOWN, distanceRangePx: [5, 1] })).toBeUndefined();
    expect(parsePriorCoverageGap({ ...DOWN, centerDeg: "90" })).toBeUndefined();
    expect(parsePriorCoverageGap({ ...DOWN, cells: -1 })).toBeUndefined();
  });
});

describe("planDemonstrations with previous gaps", () => {
  it("reports closure without escalating progress", () => {
    const plan = planDemonstrations([{ label: "drag", episodes: 23 }], undefined, {
      coverage: [gridMap(() => false)],
      previous: [{ label: "drag", episodes: 20, coverageGaps: [DOWN] }],
    });
    const label = plan.labels[0]!;
    expect(label.gapClosure).toMatchObject({ closed: 1, escalate: false });
    expect(label.advice).toBeUndefined();
    expect(plan.message).toMatch(/Previous gaps: drag 1 closed \/ 0 shrunk \/ 0 open\./);
  });

  it("escalates a resisting gap to try-another-kind and stops re-requesting overlapping drags", () => {
    const sameHole = coverageGap(90, 45, [140, 1131]);
    const elsewhere = coverageGap(270, 30, [140, 400]);
    const plan = planDemonstrations([{ label: "drag", episodes: 23 }], undefined, {
      coverage: [gridMap((d, k) => isDown(d, k) || (d === 270 && k >= 200 && k <= 400), [sameHole, elsewhere])],
      previous: [{ label: "drag", episodes: 20, coverageGaps: [DOWN] }],
    });
    const label = plan.labels[0]!;
    expect(label.gapClosure).toMatchObject({ open: 1, escalate: true });
    expect(label.advice).toBe("try-another-kind");
    expect(label.coverageGaps!.map((g) => g.centerDeg)).toEqual([270]);
    expect(plan.recordCalls.filter((c) => c.reason === "coverage-gap")).toHaveLength(1);
    expect(plan.message).toMatch(/1 resisted their demonstrations/);
    expect(plan.message).toMatch(/try another model kind \(drag\)/);
  });

  it("ignores previous gaps without a coverage map and labels without previous gaps", () => {
    const noMap = planDemonstrations([{ label: "drag", episodes: 20 }], undefined, {
      previous: [{ label: "drag", episodes: 10, coverageGaps: [DOWN] }],
    });
    expect(noMap.labels[0]).not.toHaveProperty("gapClosure");
    const noGaps = planDemonstrations([{ label: "drag", episodes: 20 }], undefined, {
      coverage: [gridMap(() => false)],
      previous: [{ label: "drag", episodes: 10 }],
    });
    expect(noGaps.labels[0]).not.toHaveProperty("gapClosure");
  });
});

const fixedNow = () => new Date("2026-12-08T00:00:00.000Z");

async function dragsAlong(prefix: string, angles: number[], distances: number[], seed: number): Promise<MovementEpisode[]> {
  const out: MovementEpisode[] = [];
  let i = 0;
  for (const angle of angles) {
    for (const distance of distances) {
      const theta = (angle * Math.PI) / 180;
      const from = { x: 2000, y: 2000 };
      const to = { x: Math.round(from.x + distance * Math.cos(theta)), y: Math.round(from.y + distance * Math.sin(theta)) };
      i += 1;
      const source = new SimulatedInputEventSource(
        synthesizeDrag({ from, to, durationMs: 400, curvature: 0.1, jitter: 0.3, seed: seed + i, steps: 18 }),
      );
      out.push(await recordEpisode(source, { id: `${prefix}-${i}`, label: "drag", now: fixedNow }));
    }
  }
  return out;
}

describe("movement.plan { coverage: true, previous }", () => {
  let root: string | undefined;

  afterEach(async () => {
    if (root) await fs.promises.rm(root, { recursive: true, force: true });
    root = undefined;
  });

  async function setup() {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-gap-closure-"));
    const runtime = new StandaloneOperatorRuntime({ rootDir: path.join(root, "operator") });
    const store = new FileMovementDatasetStore({
      rootDir: path.join(root, "movement"),
      consent: runtime.captureConsents,
      policy: () => ({ ...defaultCapturePolicy(), allowTrainingExport: true }),
    });
    await runtime.createCaptureConsent({ tier: "app", purpose: "learn" });
    const rightward = await dragsAlong("right", [0, 8, -8], [200, 300, 400, 500], 300);
    await store.append(rightward);
    const train = async (episodes: MovementEpisode[]) => {
      const model = new MlpMovementModel({ ensemble: 3, epochs: 120 });
      model.train(episodes);
      await store.saveModel("right", model);
    };
    await train(rightward);
    const record: MovementPromotionRecord = {
      version: 1 as MovementPromotionRecord["version"],
      name: "right",
      createdAt: fixedNow().toISOString(),
      episodes: rightward.length,
      labels: ["drag"],
      folds: 3,
      winner: { name: "mlp", kind: "mlp" },
      reason: "no-incumbent" as MovementPromotionRecord["reason"],
      scores: [],
      regressed: false,
    };
    await store.savePromotionRecord("right", record);
    const movement = new MovementControlService({ store, manager: new MovementRecordingManager({ store }), sources: {} });
    const server = new OperatorControlPlaneServer({ runtime, movement });
    const plan = async (extra: Record<string, unknown> = {}): Promise<DemonstrationPlan> => {
      const res = await server.handle({
        method: "movement.plan",
        params: { model: "right", coverage: true, maxSpreadRatio: 1e6, maxCoverageGaps: 2, ...extra },
      });
      if (!res.ok) throw new Error(res.error.message);
      return res.result as DemonstrationPlan;
    };
    return { server, store, rightward, train, plan };
  }

  it("escalates gaps that stay open after their demonstrations were recorded without a better model", async () => {
    const { store, plan } = await setup();
    const first = await plan();
    const gaps = first.labels[0]!.coverageGaps!;
    expect(gaps.length).toBeGreaterThan(0);
    expect(gaps[0]!.cells).toBeGreaterThan(0);
    // Demonstrations land, but the (unchanged) model still refuses the region.
    await store.append(await dragsAlong("more", [0, 4, -4, 2], [250, 350, 450], 900));
    const second = await plan({ previous: first });
    const label = second.labels[0]!;
    expect(label.gapClosure!.verdicts.length).toBe(gaps.length);
    expect(label.gapClosure!.verdicts.every((v) => v.status === "open" && v.escalate)).toBe(true);
    expect(label.advice).toBe("try-another-kind");
    for (const g of label.coverageGaps ?? []) {
      expect(gaps.some((p) => gapRegionsOverlap(p, g))).toBe(false);
    }
  });

  it("marks a gap closed or shrunk once its targeted demonstrations retrain the model", async () => {
    const { store, rightward, train, plan } = await setup();
    const first = await plan();
    const target = first.labels[0]!.coverageGaps![0]!;
    const center = (Math.atan2(target.vector.dy, target.vector.dx) * 180) / Math.PI;
    const [lo, hi] = target.distanceRangePx;
    const mid = Math.sqrt(lo * hi);
    const fill = await dragsAlong("fill", [center - 20, center - 10, center, center + 10, center + 20], [lo * 1.1, mid, hi * 0.9], 500);
    await store.append(fill);
    await train([...rightward, ...fill]);
    const second = await plan({ previous: first.labels });
    const verdict = second.labels[0]!.gapClosure!.verdicts[0]!;
    expect(["closed", "shrunk"]).toContain(verdict.status);
    expect(verdict.after).toBeLessThan(verdict.before);
    expect(verdict.escalate).toBe(false);
  });

  it("validates previous", async () => {
    const { server } = await setup();
    const bad = async (previous: unknown) =>
      await server.handle({ method: "movement.plan", params: { model: "right", coverage: true, previous } });
    expect(await bad(42)).toMatchObject({ ok: false, error: { code: "INVALID_REQUEST", message: expect.stringContaining("previous") } });
    expect(await bad([{ episodes: 1 }])).toMatchObject({ ok: false, error: { message: expect.stringContaining("previous[0].label") } });
    expect(await bad([{ label: "drag", episodes: -1 }])).toMatchObject({ ok: false, error: { message: expect.stringContaining("episodes") } });
    expect(await bad([{ label: "drag", coverageGaps: [{ centerDeg: 1 }] }])).toMatchObject({
      ok: false,
      error: { message: expect.stringContaining("coverageGaps[0]") },
    });
  });
});
