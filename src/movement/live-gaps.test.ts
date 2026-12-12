import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { defaultCapturePolicy } from "../capture/trajectory.js";
import { OperatorControlPlaneServer } from "../control-plane/server.js";
import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import { MovementControlService } from "./control.js";
import type { CoverageGap, CoverageProbe, MovementCoverageMap } from "./coverage-map.js";
import type { MovementEpisode } from "./events.js";
import { inGapRegion, MAX_GAP_PROBES, parsePriorCoverageGap, verifyGapClosure, type PriorCoverageGap } from "./gap-closure.js";
import { seedLiveGaps } from "./live-gaps.js";
import { appendPlanHistory, emptyPlanHistory, parsePlanHistory, type PlanHistoryEntry } from "./plan-history.js";
import { planDemonstrations, type DemonstrationPlan } from "./plan.js";
import { MovementRecordingManager } from "./recording-session.js";
import { SimulatedInputEventSource, recordEpisode, synthesizeDrag } from "./source.js";
import { FileMovementDatasetStore } from "./store.js";

const fixedNow = () => new Date("2026-12-11T00:00:00.000Z");

const vec = (deg: number, px: number) => ({
  dx: px * Math.cos((deg * Math.PI) / 180),
  dy: px * Math.sin((deg * Math.PI) / 180),
});
const covered: CoverageProbe = { verdict: "covered", severity: 0.2, reasons: [] };
const uncovered: CoverageProbe = { verdict: "uncovered", severity: 3, reasons: ["x"] };

function fakeMap(gaps: CoverageGap[]): MovementCoverageMap {
  return {
    label: "drag",
    supported: true,
    directionsDeg: [],
    distancesPx: [],
    cells: [],
    coveredFraction: 1,
    gaps,
    thresholds: { maxSpreadRatio: 1, maxExtrapolation: 1, maxNovelty: 1 },
    rendering: [],
  };
}

const mapGap: CoverageGap = {
  centerDeg: 180,
  spreadDeg: 15,
  directionsDeg: [180],
  distanceRangePx: [200, 900],
  cells: 4,
  worstSeverity: 2,
  demonstrations: 3,
  vector: { dx: -424, dy: 0 },
  description: "map gap",
};

describe("seedLiveGaps", () => {
  it("clusters by direction and log-distance, densest first, wrapping at 0°", () => {
    const vectors = [vec(355, 500), vec(5, 520), vec(10, 480), vec(90, 100), vec(92, 110), vec(90, 1000), vec(200, 500)];
    const gaps = seedLiveGaps("drag", vectors);
    expect(gaps.map((g) => [g.centerDeg, g.refusals])).toEqual([
      [3, 3],
      [91, 2],
    ]);
    expect(gaps[0]).toMatchObject({ source: "live", demonstrations: 3, worstSeverity: 1 });
    expect(gaps[0]!.description).toMatch(/^3 "drag" drags toward ~3° \(±10°\), \d+–\d+ px$/);
    // Every clustered request lies inside its gap's region; the 1000 px one is a different gesture.
    for (const v of [355, 5, 10]) expect(inGapRegion(gaps[0]!, v, 500)).toBe(true);
    expect(inGapRegion(gaps[1]!, 90, 1000)).toBe(false);
  });

  it("does not chain a trail of refusals into one wide gap", () => {
    const gaps = seedLiveGaps("drag", Array.from({ length: 18 }, (_, i) => vec(i * 20, 400)));
    expect(gaps.length).toBeGreaterThan(3);
    for (const g of gaps) expect(g.spreadDeg).toBeLessThanOrEqual(31);
  });

  it("honours minRefusals, skips probe-covered and in-place requests, caps distinct probes", () => {
    expect(seedLiveGaps("drag", [vec(0, 500)])).toEqual([]);
    expect(seedLiveGaps("drag", [vec(0, 500)], { minRefusals: 1 })).toHaveLength(1);
    expect(seedLiveGaps("drag", [vec(0, 500), vec(0, 500)], { probe: () => covered })).toEqual([]);
    expect(seedLiveGaps("drag", [vec(0, 1), vec(0, 2), { dx: 0, dy: 0 }, { dx: Number.NaN, dy: 1 }])).toEqual([]);
    const same = seedLiveGaps("drag", [vec(0, 500), vec(0, 500), vec(0, 500)], { probe: () => uncovered })[0]!;
    expect(same).toMatchObject({ refusals: 3, cells: 1, worstSeverity: 3 });
    const many = seedLiveGaps("drag", Array.from({ length: 30 }, (_, i) => vec(0, 500 + i)))[0]!;
    expect(many.probes).toHaveLength(MAX_GAP_PROBES);
    expect(many.demonstrations).toBe(9);
  });
});

describe("planner with live gaps", () => {
  const datasets = [{ label: "drag", episodes: 20 }];
  const offMap = [vec(45, 500), vec(47, 520), vec(44, 480)];

  it("plans off-map refusals as record calls ahead of unrequested map gaps", () => {
    const plan = planDemonstrations(datasets, undefined, {
      coverage: [fakeMap([mapGap])],
      maxCoverageGaps: 1,
      liveRefusals: [{ label: "drag", vectors: [...offMap, vec(300, 500)] }],
    });
    const label = plan.labels[0]!;
    expect(label.coverageGaps).toHaveLength(1);
    expect(label.coverageGaps![0]).toMatchObject({ source: "live", centerDeg: 45, liveRefusals: 3, cells: 3 });
    expect(label.liveRefusals).toEqual({ total: 4, inPlannedGaps: 0, inUnplannedGaps: 0, outsideGaps: 4, inLiveGaps: 3 });
    expect(plan.recordCalls.at(-1)).toMatchObject({ reason: "coverage-gap", needed: 3, prompt: expect.stringContaining("3 live requests refused here") });
    // Only the stray 300° request is still unaddressed.
    expect(plan.message).toContain("outside every mapped gap (drag 1/4)");
  });

  it("stops re-asking for a live gap that resisted its demonstrations, without vetoing the map gap it touches", () => {
    const prior: PriorCoverageGap = { centerDeg: 170, spreadDeg: 10, distanceRangePx: [400, 1200], demonstrations: 3, source: "live", probes: [vec(170, 1000)] };
    const plan = planDemonstrations(datasets, undefined, {
      coverage: [fakeMap([mapGap])],
      previous: [{ label: "drag", episodes: 17, coverageGaps: [prior] }],
      liveRefusals: [{ label: "drag", vectors: [vec(170, 1000), vec(171, 1010)] }],
      probe: () => uncovered,
    });
    const label = plan.labels[0]!;
    expect(label.gapClosure!.verdicts[0]).toMatchObject({ source: "live", status: "open", escalate: true });
    expect(label.advice).toBe("try-another-kind");
    expect(label.coverageGaps!.map((g) => g.centerDeg)).toEqual([180]);
  });
});

describe("live gap closure and history", () => {
  const prior: PriorCoverageGap = {
    centerDeg: 45,
    spreadDeg: 10,
    distanceRangePx: [400, 600],
    demonstrations: 3,
    cells: 2,
    source: "live",
    probes: [vec(45, 500), vec(47, 520)],
  };

  it("verifies by probing the refused vectors, never by reading the blind grid", () => {
    const run = (probe?: (v: { dx: number; dy: number }) => CoverageProbe) =>
      verifyGapClosure([prior], fakeMap([]), { recorded: 3, ...(probe ? { probe } : {}) }).verdicts[0]!;
    expect(run()).toMatchObject({ status: "unknown", escalate: false });
    expect(run(() => covered)).toMatchObject({ status: "closed", before: 2, after: 0 });
    expect(run((v) => (v.dx === prior.probes![0]!.dx ? covered : uncovered))).toMatchObject({ status: "shrunk", after: 1 });
    expect(run(() => uncovered)).toMatchObject({ status: "open", escalate: true });
  });

  it("parses live fields defensively", () => {
    expect(parsePriorCoverageGap(prior)).toEqual(prior);
    expect(parsePriorCoverageGap({ ...prior, probes: Array(50).fill({ dx: 1, dy: 2 }) })!.probes).toHaveLength(MAX_GAP_PROBES);
    for (const bad of [{ probes: [{ dx: "1", dy: 2 }] }, { probes: [null] }, { probes: {} }, { source: "x" }, { episodesAtPlan: -1 }]) {
      expect(parsePriorCoverageGap({ ...prior, ...bad })).toBeUndefined();
    }
  });

  it("merges later live gaps into the version's entry with their own episode baseline", () => {
    const entry = (episodes: number, gaps: PriorCoverageGap[]): PlanHistoryEntry => ({
      plannedAt: "t",
      modelCreatedAt: "v1",
      labels: [{ label: "drag", episodes, coverageGaps: gaps }],
    });
    const { source: _s, probes: _p, ...sweep } = prior;
    const first = appendPlanHistory(emptyPlanHistory("m"), entry(10, [sweep])).history;
    const second = appendPlanHistory(first, entry(15, [sweep, prior]));
    expect(second).toMatchObject({ saved: false, mergedLiveGaps: 1 });
    expect(second.history.entries).toHaveLength(1);
    const stored = second.history.entries[0]!.labels[0]!;
    expect(stored.episodes).toBe(10);
    expect(stored.coverageGaps).toEqual([sweep, { ...prior, episodesAtPlan: 15 }]);
    expect(parsePlanHistory(JSON.parse(JSON.stringify(second.history)), "m")).toEqual(second.history);
    // Same region again: nothing to add, history untouched.
    const third = appendPlanHistory(second.history, entry(16, [prior]));
    expect(third).toEqual({ history: second.history, saved: false, mergedLiveGaps: 0 });
    // 7 recorded since the entry but only 2 since this gap was planned: too early to escalate.
    const verdict = verifyGapClosure(stored.coverageGaps!.slice(1), fakeMap([]), { recorded: 7, episodes: 17, probe: () => uncovered }).verdicts[0]!;
    expect(verdict).toMatchObject({ recorded: 2, status: "open", escalate: false });
  });
});

async function drags(prefix: string, angles: number[], distances: number[]): Promise<MovementEpisode[]> {
  const out: MovementEpisode[] = [];
  for (const angle of angles) {
    for (const distance of distances) {
      const v = vec(angle, distance);
      const from = { x: 500, y: 200 };
      const source = new SimulatedInputEventSource(
        synthesizeDrag({
          from,
          to: { x: Math.round(from.x + v.dx), y: Math.round(from.y + v.dy) },
          durationMs: 400 + distance / 3,
          curvature: 0.1 + angle / 900,
          jitter: 0.3,
          seed: out.length + 1,
          steps: 24,
        }),
      );
      out.push(await recordEpisode(source, { id: `${prefix}-${String(out.length).padStart(3, "0")}`, label: "drag", now: fixedNow }));
    }
  }
  return out;
}

describe("movement.plan end to end", () => {
  let root: string;
  let server: OperatorControlPlaneServer;
  let store: FileMovementDatasetStore;
  let clock = 0;

  beforeEach(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-live-gaps-"));
    const runtime = new StandaloneOperatorRuntime({ rootDir: path.join(root, "operator") });
    store = new FileMovementDatasetStore({
      rootDir: path.join(root, "movement"),
      consent: runtime.captureConsents,
      policy: () => ({ ...defaultCapturePolicy(), allowTrainingExport: true }),
    });
    await runtime.createCaptureConsent({ tier: "app", purpose: "learn" });
    const now = () => new Date(Date.UTC(2026, 11, 11) + 1000 * (clock += 1));
    const movement = new MovementControlService({ store, manager: new MovementRecordingManager({ store }), sources: {}, now });
    server = new OperatorControlPlaneServer({ runtime, movement });
  });

  afterEach(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  const call = async <T>(method: string, params: Record<string, unknown>): Promise<T> => {
    const res = await server.handle({ method, params } as Parameters<typeof server.handle>[0]);
    expect(res.ok ? "" : res.error.message).toBe("");
    return (res as { result: T }).result;
  };
  const train = () => call("movement.train", { name: "drags", candidates: ["regression-bootstrap"], force: true });
  const plan = (extra: Record<string, unknown> = {}) => call<DemonstrationPlan>("movement.plan", { model: "drags", coverage: true, maxCoverageGaps: 1, ...extra });

  it("turns refusals beyond the sweep's range into a record call, then verifies it closed after retraining", async () => {
    await store.append(await drags("a", [0, 30, 60, 90, 120], [90, 160, 300, 550, 900]));
    await train();
    expect((await plan()).history).toMatchObject({ saved: true });

    // The sweep stops at 1600 px; users on a large display ask for ~3000 px.
    for (const px of [2900, 3000, 3100]) {
      const v = vec(45, px);
      await call("movement.generate", { model: "drags", label: "drag", start: { x: 500, y: 200 }, end: { x: Math.round(500 + v.dx), y: Math.round(200 + v.dy) } });
    }
    const seeded = await plan();
    const gap = seeded.labels[0]!.coverageGaps![0]!;
    expect(gap).toMatchObject({ source: "live", centerDeg: 45, liveRefusals: 3 });
    expect(gap.probes).toHaveLength(3);
    expect(seeded.history).toMatchObject({ saved: false, mergedLiveGaps: 1, entries: 1 });
    expect((await plan()).history!.mergedLiveGaps).toBeUndefined();
    expect((await plan({ liveRefusals: false })).labels[0]!.coverageGaps![0]!.source).toBeUndefined();
    expect((await plan({ minLiveGapRefusals: 4 })).labels[0]!.coverageGaps![0]!.source).toBeUndefined();

    await store.append(await drags("b", [35, 45, 55], [2700, 3000, 3300]));
    await train();
    const after = await plan();
    expect(after.history).toMatchObject({ previousFrom: "history" });
    const live = after.labels[0]!.gapClosure!.verdicts.find((v) => v.source === "live")!;
    expect(live).toMatchObject({ status: "closed", before: 3, after: 0, recorded: 9, escalate: false });
  });

  it("rejects a fractional minLiveGapRefusals", async () => {
    await store.append(await drags("a", [0, 90], [100, 300, 900]));
    await train();
    const res = await server.handle({ method: "movement.plan", params: { model: "drags", coverage: true, minLiveGapRefusals: 1.5 } });
    expect(res).toMatchObject({ ok: false, error: { message: expect.stringContaining("minLiveGapRefusals") } });
  });
});
