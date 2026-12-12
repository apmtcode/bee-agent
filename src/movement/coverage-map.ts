import {
  assessMovementConfidence,
  DEFAULT_MAX_EXTRAPOLATION,
  DEFAULT_MAX_NOVELTY,
  DEFAULT_MAX_SPREAD_RATIO,
  type MovementConfidenceOptions,
} from "./confidence.js";
import type { Point } from "./events.js";
import { IN_PLACE_THRESHOLD_PX, type MovementModel } from "./model.js";

/**
 * Coverage map: where is a learned movement safe to ask for?
 *
 * The confidence gate (`assessMovementConfidence`) answers "is *this* request
 * covered?" one request at a time, and only after the operator has asked.
 * `mapMovementCoverage` sweeps the same gate over a polar grid of requests
 * (direction × log-spaced distance) so the operator can see, before asking,
 * which drag directions/lengths the model will refuse. Uncovered cells are
 * grouped into connected gaps (direction wraps around 360°), ranked, and each
 * turned into a targeted demonstration request ("3 drags toward ~240°,
 * 250–400 px") that, once recorded and retrained, closes exactly that hole.
 *
 * Directions use screen coordinates: 0° = right, 90° = down (y grows down).
 * The features the models see depend only on the start→end vector, so the
 * sweep uses a fixed virtual origin far from any screen edge.
 */
export type CoverageMapOptions = MovementConfidenceOptions & {
  /** Direction bins around the circle. Default 12 (every 30°). */
  directions?: number;
  /** Shortest swept distance in px. Default 25. */
  minDistancePx?: number;
  /** Longest swept distance in px. Default 1600. */
  maxDistancePx?: number;
  /** Log-spaced distance bins between min and max. Default 7. */
  distanceBins?: number;
  /** Most gaps to report. Default 5. */
  maxGaps?: number;
  /** Widest direction arc one gap request may span; wider gaps are split into sectors. Default 90. */
  maxGapArcDeg?: number;
  /** Demonstrations asked per gap (a gap with more cells asks for more, capped at 3×). Default 3. */
  demonstrationsPerGap?: number;
};

export type CoverageVerdict = "covered" | "uncovered" | "unknown";

/** Gate verdict for one drag vector. */
export type CoverageProbe = Omit<CoverageCell, "directionDeg" | "distancePx">;

export type CoverageCell = {
  directionDeg: number;
  distancePx: number;
  verdict: CoverageVerdict;
  /** max over signals of value ÷ threshold; > 1 means refused. Absent when unknown. */
  severity?: number;
  novelty?: number;
  extrapolation?: number;
  spreadRatio?: number;
  reasons: string[];
};

export type CoverageGap = {
  /** Circular mean of the gap's directions. */
  centerDeg: number;
  /** Half-width of the gap's direction arc, including half a bin. */
  spreadDeg: number;
  directionsDeg: number[];
  /** Outer edges of the gap's distance bins. */
  distanceRangePx: [number, number];
  cells: number;
  worstSeverity: number;
  demonstrations: number;
  /** Representative drag vector (end − start, px) for a recording prompt: gap centre, geometric-mean distance. */
  vector: { dx: number; dy: number };
  description: string;
};

export type MovementCoverageMap = {
  label: string;
  /** False when the serving model can't estimate uncertainty for this label (every cell unknown). */
  supported: boolean;
  directionsDeg: number[];
  distancesPx: number[];
  /** `cells[d][k]` = direction `directionsDeg[d]`, distance `distancesPx[k]`. */
  cells: CoverageCell[][];
  coveredFraction: number;
  gaps: CoverageGap[];
  thresholds: { maxSpreadRatio: number; maxExtrapolation: number; maxNovelty: number };
  /** ASCII grid: one row per direction, `.` covered, `#` uncovered, `?` unknown. */
  rendering: string[];
};

export const DEFAULT_COVERAGE_DIRECTIONS = 12;
export const DEFAULT_COVERAGE_MIN_PX = 25;
export const DEFAULT_COVERAGE_MAX_PX = 1600;
export const DEFAULT_COVERAGE_DISTANCE_BINS = 7;
export const DEFAULT_MAX_GAP_ARC_DEG = 90;
export const MAX_COVERAGE_DIRECTIONS = 72;
export const MAX_COVERAGE_DISTANCE_BINS = 24;

const VIRTUAL_ORIGIN: Point = { x: 5000, y: 5000 };
const VIRTUAL_SCREEN = { width: 10000, height: 10000 };

function intOption(value: number | undefined, fallback: number, min: number, max: number, name: string): number {
  if (value === undefined) return fallback;
  if (!Number.isInteger(value) || value < min || value > max) {
    throw new RangeError(`${name} must be an integer in [${min}, ${max}]`);
  }
  return value;
}

function round(value: number, digits = 1): number {
  const f = 10 ** digits;
  return Math.round(value * f) / f;
}

/** Log-spaced bin centres from min to max inclusive, plus their geometric-midpoint edges. */
export function logDistanceBins(minPx: number, maxPx: number, bins: number): { centers: number[]; edges: number[] } {
  if (bins === 1) {
    const c = Math.sqrt(minPx * maxPx);
    return { centers: [c], edges: [minPx, maxPx] };
  }
  const ratio = (maxPx / minPx) ** (1 / (bins - 1));
  const centers = Array.from({ length: bins }, (_, i) => minPx * ratio ** i);
  const edges = [centers[0]! / Math.sqrt(ratio)];
  for (let i = 1; i < bins; i += 1) edges.push(Math.sqrt(centers[i - 1]! * centers[i]!));
  edges.push(centers[bins - 1]! * Math.sqrt(ratio));
  return { centers, edges };
}

function endpoint(origin: Point, directionDeg: number, distancePx: number): Point {
  const theta = (directionDeg * Math.PI) / 180;
  return { x: origin.x + distancePx * Math.cos(theta), y: origin.y + distancePx * Math.sin(theta) };
}

export function circularMeanDeg(degs: number[]): number {
  let s = 0;
  let c = 0;
  for (const d of degs) {
    s += Math.sin((d * Math.PI) / 180);
    c += Math.cos((d * Math.PI) / 180);
  }
  const mean = (Math.atan2(s, c) * 180) / Math.PI;
  return ((mean % 360) + 360) % 360;
}

function circularGapDeg(a: number, b: number): number {
  const d = Math.abs(a - b) % 360;
  return Math.min(d, 360 - d);
}

/** Assess one drag vector (end − start, px) exactly as the coverage sweep assesses a grid cell. */
export function probeMovementCoverage(
  model: MovementModel,
  label: string,
  vector: { dx: number; dy: number },
  options: MovementConfidenceOptions = {},
): CoverageProbe {
  const request = {
    label,
    start: VIRTUAL_ORIGIN,
    end: { x: VIRTUAL_ORIGIN.x + vector.dx, y: VIRTUAL_ORIGIN.y + vector.dy },
    screen: VIRTUAL_SCREEN,
  };
  let verdict;
  try {
    verdict = assessMovementConfidence(model, request, options);
  } catch (error) {
    return { verdict: "unknown", reasons: [error instanceof Error ? error.message : String(error)] };
  }
  const u = verdict.uncertainty;
  // A label served without a residual net (in-place, or too few demos) has no evidence either way.
  if (!verdict.supported || !u || u.source === "baseline-only") return { verdict: "unknown", reasons: [] };
  const t = assessThresholds(options);
  const severity = Math.max(
    u.extrapolation / t.maxExtrapolation,
    u.novelty !== undefined ? u.novelty / t.maxNovelty : 0,
    u.spreadRatio !== undefined ? u.spreadRatio / t.maxSpreadRatio : 0,
  );
  return {
    verdict: verdict.confident ? "covered" : "uncovered",
    severity: round(severity, 3),
    ...(u.novelty !== undefined ? { novelty: round(u.novelty, 3) } : {}),
    extrapolation: round(u.extrapolation, 3),
    ...(u.spreadRatio !== undefined ? { spreadRatio: round(u.spreadRatio, 3) } : {}),
    reasons: verdict.reasons,
  };
}

/** Sweep the confidence gate over a polar direction × distance grid for one label. */
export function mapMovementCoverage(model: MovementModel, label: string, options: CoverageMapOptions = {}): MovementCoverageMap {
  const nDir = intOption(options.directions, DEFAULT_COVERAGE_DIRECTIONS, 1, MAX_COVERAGE_DIRECTIONS, "directions");
  const nDist = intOption(options.distanceBins, DEFAULT_COVERAGE_DISTANCE_BINS, 1, MAX_COVERAGE_DISTANCE_BINS, "distanceBins");
  const maxGaps = intOption(options.maxGaps, 5, 0, 1000, "maxGaps");
  const perGap = intOption(options.demonstrationsPerGap, 3, 1, 100, "demonstrationsPerGap");
  const maxArcDeg = options.maxGapArcDeg ?? DEFAULT_MAX_GAP_ARC_DEG;
  if (!Number.isFinite(maxArcDeg) || maxArcDeg <= 0 || maxArcDeg > 360) throw new RangeError("maxGapArcDeg must be in (0, 360]");
  const minPx = options.minDistancePx ?? DEFAULT_COVERAGE_MIN_PX;
  const maxPx = options.maxDistancePx ?? DEFAULT_COVERAGE_MAX_PX;
  if (!Number.isFinite(minPx) || minPx < IN_PLACE_THRESHOLD_PX * 2) {
    throw new RangeError(`minDistancePx must be ≥ ${IN_PLACE_THRESHOLD_PX * 2}`);
  }
  if (!Number.isFinite(maxPx) || maxPx < minPx || maxPx > VIRTUAL_ORIGIN.x - 1) {
    throw new RangeError(`maxDistancePx must be in [minDistancePx, ${VIRTUAL_ORIGIN.x - 1}]`);
  }
  if (!model.labels().includes(label)) throw new RangeError(`model has no label "${label}"`);

  const thresholds = assessThresholds(options);
  const directionsDeg = Array.from({ length: nDir }, (_, i) => round((360 * i) / nDir, 2));
  const { centers, edges } = logDistanceBins(minPx, maxPx, nDist);
  const distancesPx = centers.map((c) => round(c));

  const cells: CoverageCell[][] = directionsDeg.map((directionDeg) =>
    centers.map((distance, k): CoverageCell => {
      const end = endpoint(VIRTUAL_ORIGIN, directionDeg, distance);
      const vector = { dx: end.x - VIRTUAL_ORIGIN.x, dy: end.y - VIRTUAL_ORIGIN.y };
      return { directionDeg, distancePx: distancesPx[k]!, ...probeMovementCoverage(model, label, vector, options) };
    }),
  );

  const flat = cells.flat();
  const known = flat.filter((c) => c.verdict !== "unknown");
  const coveredFraction = known.length === 0 ? 0 : round(known.filter((c) => c.verdict === "covered").length / known.length, 4);
  const gaps = findGaps(cells, directionsDeg, centers, edges, label, perGap, maxArcDeg).slice(0, maxGaps);
  return {
    label,
    supported: known.length > 0,
    directionsDeg,
    distancesPx,
    cells,
    coveredFraction,
    gaps,
    thresholds,
    rendering: renderCoverage(cells, directionsDeg, distancesPx),
  };
}

function assessThresholds(options: MovementConfidenceOptions) {
  // Same normalisation the gate applies (non-positive / non-finite → default).
  const pick = (v: number | undefined, d: number) => (v !== undefined && Number.isFinite(v) && v > 0 ? v : d);
  return {
    maxSpreadRatio: pick(options.maxSpreadRatio, DEFAULT_MAX_SPREAD_RATIO),
    maxExtrapolation: pick(options.maxExtrapolation, DEFAULT_MAX_EXTRAPOLATION),
    maxNovelty: pick(options.maxNovelty, DEFAULT_MAX_NOVELTY),
  };
}

/**
 * Connected components of uncovered cells (4-neighbour; direction wraps),
 * split into direction sectors no wider than `maxArcDeg` so every request is a
 * recordable gesture ("drags toward ~240°") rather than "drags in any
 * direction". Worst first.
 */
function findGaps(
  cells: CoverageCell[][],
  directionsDeg: number[],
  centers: number[],
  edges: number[],
  label: string,
  perGap: number,
  maxArcDeg: number,
): CoverageGap[] {
  const nDir = cells.length;
  const nDist = centers.length;
  const seen = cells.map((row) => row.map(() => false));
  const gaps: CoverageGap[] = [];
  const binDeg = 360 / Math.max(nDir, 1);
  const perSector = Math.max(1, Math.floor(maxArcDeg / binDeg + 1e-9));
  for (let d0 = 0; d0 < nDir; d0 += 1) {
    for (let k0 = 0; k0 < nDist; k0 += 1) {
      if (seen[d0]![k0] || cells[d0]![k0]!.verdict !== "uncovered") continue;
      const members: Array<[number, number]> = [];
      const stack: Array<[number, number]> = [[d0, k0]];
      seen[d0]![k0] = true;
      while (stack.length > 0) {
        const [d, k] = stack.pop()!;
        members.push([d, k]);
        const neighbours: Array<[number, number]> = [
          [(d + 1) % nDir, k],
          [(d - 1 + nDir) % nDir, k],
          [d, k + 1],
          [d, k - 1],
        ];
        for (const [nd, nk] of neighbours) {
          if (nk < 0 || nk >= nDist || seen[nd]![nk] || cells[nd]![nk]!.verdict !== "uncovered") continue;
          seen[nd]![nk] = true;
          stack.push([nd, nk]);
        }
      }
      for (const sector of splitSectors(members, nDir, perSector)) {
        gaps.push(buildGap(sector, cells, directionsDeg, centers, edges, label, perGap, binDeg));
      }
    }
  }
  return gaps.sort((a, b) => b.cells - a.cells || b.worstSeverity - a.worstSeverity);
}

/**
 * A component's direction set is circularly contiguous (4-connectivity only
 * steps to adjacent directions). Walk it from the start of its run and cut it
 * into near-equal chunks of at most `perSector` directions.
 */
function splitSectors(members: Array<[number, number]>, nDir: number, perSector: number): Array<Array<[number, number]>> {
  const present = new Set(members.map(([d]) => d));
  let first = 0;
  if (present.size < nDir) {
    // Start right after an absent direction.
    first = [...present].find((d) => !present.has((d - 1 + nDir) % nDir))!;
  }
  const order: number[] = [];
  for (let i = 0; i < nDir && present.has((first + i) % nDir); i += 1) order.push((first + i) % nDir);
  if (order.length <= perSector) return [members];
  const chunks = Math.ceil(order.length / perSector);
  const sectorOf = new Map<number, number>();
  order.forEach((d, i) => sectorOf.set(d, Math.floor((i * chunks) / order.length)));
  const out: Array<Array<[number, number]>> = Array.from({ length: chunks }, () => []);
  for (const m of members) out[sectorOf.get(m[0])!]!.push(m);
  return out.filter((c) => c.length > 0);
}

function buildGap(
  members: Array<[number, number]>,
  cells: CoverageCell[][],
  directionsDeg: number[],
  centers: number[],
  edges: number[],
  label: string,
  perGap: number,
  binDeg: number,
): CoverageGap {
  const nDir = cells.length;
  const dirIdx = [...new Set(members.map(([d]) => d))].sort((a, b) => a - b);
  const distIdx = members.map(([, k]) => k);
  const kLo = Math.min(...distIdx);
  const kHi = Math.max(...distIdx);
  const dirs = dirIdx.map((d) => directionsDeg[d]!);
  const wholeCircle = dirIdx.length === nDir && nDir > 1;
  const centerDeg = wholeCircle ? 0 : round(circularMeanDeg(dirs));
  const spreadDeg = wholeCircle ? 180 : round(Math.max(...dirs.map((x) => circularGapDeg(x, centerDeg))) + binDeg / 2);
  const worstSeverity = Math.max(...members.map(([d, k]) => cells[d]![k]!.severity ?? 0));
  const demonstrations = Math.min(perGap * 3, Math.max(perGap, Math.ceil(members.length / 2)));
  const lo = Math.round(edges[kLo]!);
  const hi = Math.round(edges[kHi + 1]!);
  const sampleEnd = endpoint(VIRTUAL_ORIGIN, centerDeg, Math.sqrt(centers[kLo]! * centers[kHi]!));
  const where = wholeCircle ? "in any direction" : `toward ~${Math.round(centerDeg)}° (±${Math.round(spreadDeg)}°)`;
  return {
    centerDeg,
    spreadDeg,
    directionsDeg: dirs,
    distanceRangePx: [lo, hi],
    cells: members.length,
    worstSeverity: round(worstSeverity, 3),
    demonstrations,
    vector: { dx: Math.round(sampleEnd.x - VIRTUAL_ORIGIN.x), dy: Math.round(sampleEnd.y - VIRTUAL_ORIGIN.y) },
    description: `${demonstrations} "${label}" drags ${where}, ${lo}–${hi} px`,
  };
}

const GLYPH: Record<CoverageVerdict, string> = { covered: ".", uncovered: "#", unknown: "?" };

export function renderCoverage(cells: CoverageCell[][], directionsDeg: number[], distancesPx: number[]): string[] {
  const header = `      px: ${distancesPx.map((d) => String(Math.round(d))).join(" ")}`;
  const widths = distancesPx.map((d) => String(Math.round(d)).length);
  const rows = cells.map((row, i) => {
    const label = `${String(Math.round(directionsDeg[i]!)).padStart(5)}°`;
    const glyphs = row.map((c, k) => GLYPH[c.verdict].padStart(widths[k]!)).join(" ");
    return `${label}: ${glyphs}`;
  });
  return [header, ...rows];
}
