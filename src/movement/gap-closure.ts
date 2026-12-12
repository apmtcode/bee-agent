import type { CoverageProbe, MovementCoverageMap } from "./coverage-map.js";

/**
 * Gap-closure verification: did the demonstrations we asked for actually work?
 *
 * `movement.plan { coverage: true }` turns a model's refusal holes into
 * targeted record calls ("3 drags toward ~240°, 250–400 px"). After those
 * drags are recorded and the model retrained, this module re-reads the *new*
 * coverage map inside each previously planned gap's region (direction arc ×
 * distance range) and classifies the gap:
 *
 * - **closed**: no uncovered cell left in the region;
 * - **shrunk**: fewer uncovered cells than when it was planned;
 * - **open**: as many (or more) uncovered cells as before;
 * - **unknown**: the new map can't say (unsupported, or no known cell there).
 *
 * A gap that is still **open** after at least its planned number of
 * demonstrations were recorded is *escalated*: the model kind evidently can't
 * express that region, so asking for the same drags again would loop forever.
 * The planner turns escalations into `advice: "try-another-kind"` and stops
 * re-requesting overlapping gaps.
 *
 * Gaps seeded from refused live requests (`source: "live"`) describe holes the
 * grid doesn't see, so reading the grid there would always say "closed". They
 * are verified by re-assessing their stored `probes` (the refused vectors)
 * against the new model instead.
 *
 * Pure: compares two plain JSON shapes, so a previous plan can come back from
 * a client or from disk.
 */

export type PriorCoverageGap = {
  centerDeg: number;
  spreadDeg: number;
  distanceRangePx: [number, number];
  /** Demonstrations the gap asked for. */
  demonstrations: number;
  /** Uncovered cells when planned (absent on old plans: the region's known cells are the baseline). */
  cells?: number;
  prompt?: string;
  /** "live": seeded from refused live requests; verified with `probes`, not the grid. */
  source?: "live";
  /** Refused drag vectors (end − start, px) to re-assess (live gaps only). */
  probes?: Array<{ dx: number; dy: number }>;
  /** Label episodes when this gap was planned, if later than the rest of its plan. */
  episodesAtPlan?: number;
};

/** Most probes a live gap keeps (and accepts from a client or from disk). */
export const MAX_GAP_PROBES = 8;

export type GapClosureStatus = "closed" | "shrunk" | "open" | "unknown";

export type GapClosureVerdict = {
  centerDeg: number;
  spreadDeg: number;
  distanceRangePx: [number, number];
  status: GapClosureStatus;
  /** Uncovered cells baseline at planning time. */
  before: number;
  /** Uncovered cells inside the region in the new map. */
  after: number;
  /** Known (covered + uncovered) cells inside the region in the new map. */
  regionCells: number;
  /** Demonstrations the gap asked for. */
  planned: number;
  /** Demonstrations recorded for the label since the gap was planned (when known). */
  recorded?: number;
  /** Open despite ≥ `planned` demonstrations recorded: the model kind can't express this region. */
  escalate: boolean;
  prompt?: string;
  /** "live" verdicts count re-assessed refused requests instead of grid cells. */
  source?: "live";
};

export type GapClosureReport = {
  label: string;
  verdicts: GapClosureVerdict[];
  closed: number;
  shrunk: number;
  open: number;
  unknown: number;
  /** True when any verdict escalated. */
  escalate: boolean;
};

export type GapClosureOptions = {
  /** Demonstrations recorded for this label since the gaps were planned. */
  recorded?: number;
  /** Demonstrations stored now; overrides `recorded` for gaps that carry `episodesAtPlan`. */
  episodes?: number;
  /** Assess one drag vector under the new model. Without it live gaps are "unknown". */
  probe?: (vector: { dx: number; dy: number }) => CoverageProbe;
};

export function circularDistanceDeg(a: number, b: number): number {
  const d = Math.abs(a - b) % 360;
  return Math.min(d, 360 - d);
}

const EPS = 1e-6;

/** True when a direction/distance sample falls inside a gap's region. */
export function inGapRegion(gap: Pick<PriorCoverageGap, "centerDeg" | "spreadDeg" | "distanceRangePx">, directionDeg: number, distancePx: number): boolean {
  const [lo, hi] = gap.distanceRangePx;
  const withinArc = gap.spreadDeg >= 180 - EPS || circularDistanceDeg(directionDeg, gap.centerDeg) <= gap.spreadDeg + EPS;
  return withinArc && distancePx >= lo - EPS && distancePx <= hi + EPS;
}

/** True when two gap regions overlap in both direction and distance. */
export function gapRegionsOverlap(
  a: Pick<PriorCoverageGap, "centerDeg" | "spreadDeg" | "distanceRangePx">,
  b: Pick<PriorCoverageGap, "centerDeg" | "spreadDeg" | "distanceRangePx">,
): boolean {
  const arcs = circularDistanceDeg(a.centerDeg, b.centerDeg) < a.spreadDeg + b.spreadDeg - EPS || a.spreadDeg >= 180 || b.spreadDeg >= 180;
  const ranges = a.distanceRangePx[0] < b.distanceRangePx[1] && b.distanceRangePx[0] < a.distanceRangePx[1];
  return arcs && ranges;
}

export function verifyGapClosure(prior: readonly PriorCoverageGap[], map: MovementCoverageMap, options: GapClosureOptions = {}): GapClosureReport {
  const planRecorded = options.recorded !== undefined && Number.isFinite(options.recorded) ? Math.max(0, Math.floor(options.recorded)) : undefined;
  const verdicts = prior.map((gap): GapClosureVerdict => {
    let after = 0;
    let regionCells = 0;
    const live = gap.source === "live";
    const recorded =
      gap.episodesAtPlan !== undefined && options.episodes !== undefined
        ? Math.max(0, options.episodes - gap.episodesAtPlan)
        : planRecorded;
    if (live) {
      for (const vector of gap.probes ?? []) {
        const verdict = options.probe?.(vector).verdict ?? "unknown";
        if (verdict === "unknown") continue;
        regionCells += 1;
        if (verdict === "uncovered") after += 1;
      }
    } else if (map.supported) {
      for (const row of map.cells) {
        for (const cell of row) {
          if (cell.verdict === "unknown" || !inGapRegion(gap, cell.directionDeg, cell.distancePx)) continue;
          regionCells += 1;
          if (cell.verdict === "uncovered") after += 1;
        }
      }
    }
    // Every probe was refused when planned, so the probes that can be assessed now are the live baseline.
    const before = !live && gap.cells !== undefined && gap.cells > 0 ? gap.cells : regionCells;
    let status: GapClosureStatus;
    if (regionCells === 0) status = "unknown";
    else if (after === 0) status = "closed";
    else if (after < before) status = "shrunk";
    else status = "open";
    const planned = Math.max(0, Math.floor(gap.demonstrations));
    const escalate = status === "open" && recorded !== undefined && recorded >= Math.max(1, planned);
    return {
      centerDeg: gap.centerDeg,
      spreadDeg: gap.spreadDeg,
      distanceRangePx: [gap.distanceRangePx[0], gap.distanceRangePx[1]],
      status,
      before,
      after,
      regionCells,
      planned,
      ...(recorded !== undefined ? { recorded } : {}),
      escalate,
      ...(gap.prompt !== undefined ? { prompt: gap.prompt } : {}),
      ...(live ? { source: "live" as const } : {}),
    };
  });
  const count = (s: GapClosureStatus) => verdicts.filter((v) => v.status === s).length;
  return {
    label: map.label,
    verdicts,
    closed: count("closed"),
    shrunk: count("shrunk"),
    open: count("open"),
    unknown: count("unknown"),
    escalate: verdicts.some((v) => v.escalate),
  };
}

/** Validate an untrusted prior-gap shape (e.g. from an RPC param). Returns undefined when malformed. */
export function parsePriorCoverageGap(value: unknown): PriorCoverageGap | undefined {
  if (!value || typeof value !== "object") return undefined;
  const v = value as Record<string, unknown>;
  const num = (x: unknown) => typeof x === "number" && Number.isFinite(x);
  const range = v.distanceRangePx;
  if (!num(v.centerDeg) || !num(v.spreadDeg) || !num(v.demonstrations)) return undefined;
  if (!Array.isArray(range) || range.length !== 2 || !num(range[0]) || !num(range[1]) || (range[0] as number) > (range[1] as number)) {
    return undefined;
  }
  if ((v.spreadDeg as number) < 0 || (v.demonstrations as number) < 0) return undefined;
  if (v.cells !== undefined && !(num(v.cells) && (v.cells as number) >= 0)) return undefined;
  if (v.source !== undefined && v.source !== "live") return undefined;
  if (v.episodesAtPlan !== undefined && !(num(v.episodesAtPlan) && (v.episodesAtPlan as number) >= 0)) return undefined;
  let probes: Array<{ dx: number; dy: number }> | undefined;
  if (v.probes !== undefined) {
    if (!Array.isArray(v.probes)) return undefined;
    probes = [];
    for (const p of v.probes.slice(0, MAX_GAP_PROBES) as Array<{ dx?: unknown; dy?: unknown } | null>) {
      if (!p || !num(p.dx) || !num(p.dy)) return undefined;
      probes.push({ dx: p.dx as number, dy: p.dy as number });
    }
  }
  return {
    centerDeg: v.centerDeg as number,
    spreadDeg: v.spreadDeg as number,
    distanceRangePx: [range[0] as number, range[1] as number],
    demonstrations: v.demonstrations as number,
    ...(v.cells !== undefined ? { cells: v.cells as number } : {}),
    ...(typeof v.prompt === "string" ? { prompt: v.prompt } : {}),
    ...(v.source === "live" ? { source: "live" as const } : {}),
    ...(probes ? { probes } : {}),
    ...(v.episodesAtPlan !== undefined ? { episodesAtPlan: v.episodesAtPlan as number } : {}),
  };
}
