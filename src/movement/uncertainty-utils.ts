/**
 * Shared ensemble + coverage helpers for movement models that report
 * per-request uncertainty (`MlpMovementModel`, bootstrap `RegressionMovementModel`).
 * Kept dependency-free so both models can import it without an import cycle.
 */

export type MovementCoverageSummary = {
  points: number[][];
  /** p95 / max of each point's distance to its nearest other point. */
  nnP95: number;
  nnMax: number;
};

/** mulberry32: tiny deterministic PRNG in [0, 1). */
export function prng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Seeded bootstrap resample of row indices (with replacement). */
export function bootstrapRows(n: number, seed: number): number[] {
  const rand = prng(seed ^ 0x9e3779b9);
  return Array.from({ length: n }, () => Math.min(n - 1, Math.floor(rand() * n)));
}

export function meanRows(rows: number[][]): number[] {
  const out = new Array<number>(rows[0]!.length).fill(0);
  for (const row of rows) for (let k = 0; k < row.length; k += 1) out[k] = out[k]! + row[k]! / rows.length;
  return out;
}

/** RMS over the first `pathOutputs` outputs of the across-member std-dev, plus the last output's std-dev. */
export function memberSpread(rows: number[][], pathOutputs: number): { spread: number; last: number } {
  if (rows.length < 2) return { spread: 0, last: 0 };
  const mean = meanRows(rows);
  const variance = (k: number) => rows.reduce((s, row) => s + (row[k]! - mean[k]!) ** 2, 0) / rows.length;
  let sum = 0;
  for (let k = 0; k < pathOutputs; k += 1) sum += variance(k);
  return { spread: Math.sqrt(sum / pathOutputs), last: Math.sqrt(variance(mean.length - 1)) };
}

export function quantile(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  const x = q * (sorted.length - 1);
  const i = Math.floor(x);
  const j = Math.min(sorted.length - 1, i + 1);
  return sorted[i]! + (sorted[j]! - sorted[i]!) * (x - i);
}

/** Most demonstration points an artifact keeps per label for the coverage check. */
export const MAX_COVERAGE_POINTS = 400;
/**
 * Smallest nearest-neighbour spacing novelty is taken against (feature units:
 * 0.1 ≈ a 10% distance change or ~5° of direction), so dense or duplicated
 * demonstrations don't explode it.
 */
export const MIN_COVERAGE_SPACING = 0.1;

function euclid(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i += 1) s += (a[i]! - b[i]!) ** 2;
  return Math.sqrt(s);
}

function nearestDistance(points: number[][], z: number[], skip = -1): number {
  let best = Infinity;
  points.forEach((p, i) => {
    if (i !== skip) best = Math.min(best, euclid(p, z));
  });
  return best;
}

/**
 * Coverage summary of demonstration input features: an evenly strided
 * subset (≤ `MAX_COVERAGE_POINTS`, rounded to 1e-4) and the p95/max of each
 * kept point's leave-one-out nearest-neighbour distance. Undefined below 3 points.
 */
export function fitCoverage(zs: number[][]): MovementCoverageSummary | undefined {
  if (zs.length < 3) return undefined;
  const stride = Math.max(1, zs.length / MAX_COVERAGE_POINTS);
  const points: number[][] = [];
  for (let k = 0; Math.floor(k * stride) < zs.length && points.length < MAX_COVERAGE_POINTS; k += 1) {
    points.push(zs[Math.floor(k * stride)]!.map((v) => Math.round(v * 1e4) / 1e4));
  }
  const nn = points.map((p, i) => nearestDistance(points, p, i)).sort((a, b) => a - b);
  return { points, nnP95: quantile(nn, 0.95), nnMax: nn[nn.length - 1]! };
}

/** Distance from `z` to the nearest covered point, and that distance ÷ the floored LOO spacing. */
export function coverageNovelty(coverage: MovementCoverageSummary, z: number[]): { nearestDistance: number; novelty: number } {
  const d = nearestDistance(coverage.points, z);
  return { nearestDistance: d, novelty: d / Math.max(coverage.nnP95, MIN_COVERAGE_SPACING) };
}

