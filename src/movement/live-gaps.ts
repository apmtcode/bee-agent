import { circularMeanDeg, type CoverageGap, type CoverageProbe } from "./coverage-map.js";
import { circularDistanceDeg, MAX_GAP_PROBES } from "./gap-closure.js";
import { IN_PLACE_THRESHOLD_PX } from "./model.js";

/**
 * Refusal-seeded coverage gaps.
 *
 * The coverage sweep samples a fixed polar grid, so it can call a region
 * covered (or never look at it) while live requests there are refused: the
 * hole is narrower than a grid bin, beyond the grid's distance range, or below
 * the map's `maxGaps` cut. This module clusters those refused requests into
 * synthetic gaps (`source: "live"`) the planner treats like any other, so they
 * become concrete record calls.
 *
 * Clustering is densest-first in direction × log-distance: the request with
 * the most unclaimed neighbours (within `maxArcDeg / 2` and a factor of
 * `maxDistanceRatio` in length) claims them, then the rest are clustered
 * again. Unlike single linkage, a trail of refusals can't chain into one
 * unrecordably wide gap. A cluster smaller than `minRefusals` is ignored: one
 * stray request is not evidence that users want that region.
 *
 * Each gap keeps some of its refused vectors as `probes`. The grid can't see
 * these holes, so closure is verified by re-asking exactly those requests.
 */
export type LiveGapOptions = {
  /** Refusals a cluster needs to become a gap. Default 2. */
  minRefusals?: number;
  /** Widest direction arc gathered around a cluster's seed request. Default 60 (±30°). */
  maxArcDeg?: number;
  /** Largest length ratio between a cluster's seed request and a member. Default 1.6. */
  maxDistanceRatio?: number;
  /** Demonstrations asked per gap (more refusals ask for more, capped at 3×). Default 3. */
  demonstrationsPerGap?: number;
  /** Re-assesses a request; ones it calls covered (e.g. under looser thresholds) are skipped. */
  probe?: (vector: { dx: number; dy: number }) => CoverageProbe;
};

export type LiveCoverageGap = CoverageGap & {
  source: "live";
  /** Refused requests clustered into this gap. */
  refusals: number;
  /** Distinct refused drag vectors to re-check after a retrain (at most `MAX_GAP_PROBES`). */
  probes: Array<{ dx: number; dy: number }>;
};

export const DEFAULT_MIN_LIVE_GAP_REFUSALS = 2;
const DEFAULT_MAX_ARC_DEG = 60;
const DEFAULT_MAX_DISTANCE_RATIO = 1.6;
/** Regions are padded so a recorded drag need not hit the refused vectors exactly. */
const MIN_SPREAD_DEG = 10;
const DISTANCE_PAD = 1.15;

export type PolarRequest = { directionDeg: number; distancePx: number; dx: number; dy: number };

/** Screen-coordinate polar form (0° = right, 90° = down) matching the coverage map's grid. Empty for zero/non-finite vectors. */
export function toPolarRequest(v: { dx: number; dy: number }): PolarRequest[] {
  const distancePx = Math.hypot(v.dx, v.dy);
  if (!Number.isFinite(distancePx) || distancePx === 0) return [];
  const directionDeg = ((Math.atan2(v.dy, v.dx) * 180) / Math.PI + 360) % 360;
  return [{ directionDeg, distancePx, dx: v.dx, dy: v.dy }];
}

/** Cluster refused live requests into synthetic coverage gaps, most refusals first. */
export function seedLiveGaps(label: string, vectors: readonly { dx: number; dy: number }[], options: LiveGapOptions = {}): LiveCoverageGap[] {
  const minRefusals = Math.max(1, Math.floor(options.minRefusals ?? DEFAULT_MIN_LIVE_GAP_REFUSALS));
  const halfArc = (options.maxArcDeg ?? DEFAULT_MAX_ARC_DEG) / 2;
  const maxLogRatio = Math.log(options.maxDistanceRatio ?? DEFAULT_MAX_DISTANCE_RATIO);
  const perGap = Math.max(1, Math.floor(options.demonstrationsPerGap ?? 3));

  let pending = vectors
    .flatMap(toPolarRequest)
    .filter((p) => p.distancePx >= IN_PLACE_THRESHOLD_PX)
    .map((p) => ({ ...p, result: options.probe?.({ dx: p.dx, dy: p.dy }) }))
    .filter((p) => p.result?.verdict !== "covered");
  type Member = (typeof pending)[number];
  const near = (a: Member, b: Member) =>
    circularDistanceDeg(a.directionDeg, b.directionDeg) <= halfArc + 1e-9 &&
    Math.abs(Math.log(a.distancePx / b.distancePx)) <= maxLogRatio + 1e-9;

  const gaps: LiveCoverageGap[] = [];
  while (pending.length >= minRefusals) {
    let best: Member[] = [];
    for (const seed of pending) {
      const members = pending.filter((p) => near(seed, p));
      if (members.length > best.length) best = members;
    }
    if (best.length < minRefusals) break;
    gaps.push(buildLiveGap(label, best, perGap));
    const claimed = new Set(best);
    pending = pending.filter((p) => !claimed.has(p));
  }
  return gaps;
}

function buildLiveGap(label: string, members: Array<PolarRequest & { result?: CoverageProbe }>, perGap: number): LiveCoverageGap {
  const dirs = members.map((m) => m.directionDeg);
  const dists = members.map((m) => m.distancePx);
  const centerDeg = Math.round(circularMeanDeg(dirs)) % 360;
  const spreadDeg = Math.max(MIN_SPREAD_DEG, Math.ceil(Math.max(...dirs.map((d) => circularDistanceDeg(d, centerDeg)))));
  const lo = Math.floor(Math.min(...dists) / DISTANCE_PAD);
  const hi = Math.ceil(Math.max(...dists) * DISTANCE_PAD);
  const typical = Math.exp(dists.reduce((s, d) => s + Math.log(d), 0) / dists.length);
  const theta = (centerDeg * Math.PI) / 180;
  const demonstrations = Math.min(perGap * 3, Math.max(perGap, Math.ceil(members.length / 2)));
  const distinct = [...new Map(members.map((m) => [`${m.dx},${m.dy}`, { dx: m.dx, dy: m.dy }])).values()];
  const step = Math.max(1, distinct.length / MAX_GAP_PROBES);
  const probes = Array.from({ length: Math.min(distinct.length, MAX_GAP_PROBES) }, (_, i) => distinct[Math.floor(i * step)]!);
  // Every member was refused, so severity is at least 1 even when no probe can measure it.
  const worstSeverity = Math.max(1, ...members.map((m) => m.result?.severity ?? 1));
  return {
    source: "live",
    refusals: members.length,
    probes,
    centerDeg,
    spreadDeg,
    directionsDeg: [...new Set(dirs.map((d) => Math.round(d) % 360))].sort((a, b) => a - b),
    distanceRangePx: [lo, hi],
    cells: probes.length,
    worstSeverity,
    demonstrations,
    vector: { dx: Math.round(typical * Math.cos(theta)), dy: Math.round(typical * Math.sin(theta)) },
    description: `${demonstrations} "${label}" drags toward ~${centerDeg}° (±${spreadDeg}°), ${lo}–${hi} px`,
  };
}
