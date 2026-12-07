import type { MovementEpisode } from "./events.js";
import { evaluateMovementModel } from "./model.js";
import { assignMovementFolds, type MovementCandidate } from "./promotion.js";

/**
 * Learning-curve extrapolation.
 *
 * The demonstration planner (`plan.ts`) knows how many demonstrations CV
 * coverage needs, but not whether more data would actually lower the error.
 * This module answers that per label. It re-runs k-fold CV with nested
 * subsamples of each training fold (25/50/75/100% by default) and fits the
 * classic power law
 *
 *     error(n) = a · n^-b + c
 *
 * to (training size, held-out pixel error). `c` is the asymptote, the error no
 * amount of data removes for this model kind. Then:
 *
 * - `demonstrationsForTarget`: smallest n whose predicted error ≤ target;
 * - `plateau`: most of the current error is the asymptote, so the operator
 *   should try another model kind instead of recording more;
 * - `unreachable`: the target sits below the asymptote.
 *
 * Pure and deterministic: subsample order is a stable hash of episode ids, and
 * subsamples are nested (every smaller subsample is a prefix of the larger).
 */

export type LearningCurvePoint = {
  /** Requested subsample fraction of each training fold. */
  fraction: number;
  /** Mean training-set size across folds at this fraction. */
  n: number;
  /** Held-out episodes scored. */
  evaluated: number;
  meanErrorPx: number;
  meanNormalizedError: number;
};

export type PowerLawFit = {
  a: number;
  b: number;
  /** Asymptotic error (same units as the fitted errors). */
  c: number;
  /** Root-mean-square residual of the fit. */
  rmse: number;
  /** True when the errors did not fall with n (b = 0, c = mean error). */
  flat: boolean;
};

export type LearningCurveVerdict = "insufficient-data" | "target-met" | "record-more" | "plateau" | "unreachable";

export type LearningCurveAnalysis = {
  label: string;
  candidate: string;
  /** Demonstrations currently stored for the label (the final model trains on all of them). */
  episodes: number;
  folds: number;
  points: LearningCurvePoint[];
  fit?: PowerLawFit;
  /** Fitted error (px) at `episodes` training demonstrations. */
  predictedErrorPx?: number;
  /** `fit.c` in pixels. */
  asymptotePx?: number;
  /** Share of the predicted error more data could still remove: (predicted − c) / predicted. */
  reducibleFraction?: number;
  targetErrorPx?: number;
  /** Total demonstrations predicted to reach `targetErrorPx` (absent when unreachable or no target). */
  demonstrationsForTarget?: number;
  /** Total demonstrations predicted to halve the reducible error. */
  demonstrationsToHalveGap?: number;
  verdict: LearningCurveVerdict;
  message: string;
};

export type LearningCurveOptions = {
  /** Nested subsample fractions of each training fold, in (0, 1]. Default [0.25, 0.5, 0.75, 1]. */
  fractions?: number[];
  /** Requested CV folds. Default 5, capped by the label's demonstration count. */
  folds?: number;
  /** Smallest training subsample worth fitting. Default 2. */
  minTrain?: number;
  /** Pixel error the operator wants. */
  targetErrorPx?: number;
  /** Below this reducible fraction the curve counts as plateaued. Default 0.15. */
  plateauFraction?: number;
  /** Predictions above this many demonstrations are reported as unreachable. Default 10 000. */
  maxDemonstrations?: number;
};

export const DEFAULT_LEARNING_CURVE_FRACTIONS: readonly number[] = Object.freeze([0.25, 0.5, 0.75, 1]);

/** Evaluate one label's nested-subsample learning curve for a candidate. */
export function measureLearningCurve(
  candidate: MovementCandidate,
  episodes: MovementEpisode[],
  options: LearningCurveOptions = {},
): { folds: number; points: LearningCurvePoint[] } {
  const fractions = normalizeFractions(options.fractions);
  const minTrain = Math.max(1, Math.floor(options.minTrain ?? 2));
  const folds = Math.min(Math.max(2, Math.floor(options.folds ?? 5)), episodes.length);
  if (folds < 2) return { folds: 0, points: [] };

  const assignment = assignMovementFolds(episodes, folds);
  const order = (e: MovementEpisode) => stableHash(e.id);
  const points: LearningCurvePoint[] = [];
  for (const fraction of fractions) {
    const errorsPx: number[] = [];
    const errorsNorm: number[] = [];
    const sizes: number[] = [];
    for (let fold = 0; fold < folds; fold += 1) {
      const heldOut = episodes.filter((e) => assignment.get(e.id) === fold);
      const pool = episodes
        .filter((e) => assignment.get(e.id) !== fold)
        .sort((x, y) => order(x) - order(y) || (x.id < y.id ? -1 : x.id > y.id ? 1 : 0));
      const size = Math.min(pool.length, Math.max(minTrain, Math.round(fraction * pool.length)));
      if (heldOut.length === 0 || size === 0) continue;
      const model = candidate.create();
      model.train(pool.slice(0, size));
      const result = evaluateMovementModel(model, heldOut);
      if (result.episodes === 0) continue;
      sizes.push(size);
      for (const e of result.perEpisode) {
        errorsPx.push(e.errorPx);
        errorsNorm.push(e.normalizedError);
      }
    }
    if (errorsPx.length === 0) continue;
    const n = mean(sizes);
    // Small datasets collapse neighbouring fractions onto the same size; keep the first.
    if (points.some((p) => Math.abs(p.n - n) < 1e-9)) continue;
    points.push({ fraction, n, evaluated: errorsPx.length, meanErrorPx: mean(errorsPx), meanNormalizedError: mean(errorsNorm) });
  }
  return { folds, points };
}

/**
 * Least-squares fit of `error = a·n^-b + c`: grid over the asymptote c in
 * [0, min error), log-linear regression for (a, b) at each c, best residual in
 * the original space wins. Needs ≥ 3 distinct sizes.
 */
export function fitPowerLaw(points: Array<{ n: number; error: number }>): PowerLawFit | undefined {
  const usable = points.filter((p) => p.n > 0 && Number.isFinite(p.error) && p.error >= 0);
  if (new Set(usable.map((p) => p.n)).size < 3) return undefined;
  const minError = Math.min(...usable.map((p) => p.error));
  const flat = (): PowerLawFit => {
    const c = mean(usable.map((p) => p.error));
    return { a: 0, b: 0, c, rmse: rmse(usable, () => c), flat: true };
  };
  if (!(minError > 0)) return flat();

  let best: PowerLawFit | undefined;
  const steps = 64;
  for (let i = 0; i < steps; i += 1) {
    const c = (minError * i) / steps;
    const xs = usable.map((p) => Math.log(p.n));
    const ys = usable.map((p) => Math.log(p.error - c));
    const mx = mean(xs);
    const my = mean(ys);
    let sxy = 0;
    let sxx = 0;
    for (let k = 0; k < xs.length; k += 1) {
      sxy += (xs[k]! - mx) * (ys[k]! - my);
      sxx += (xs[k]! - mx) ** 2;
    }
    if (!(sxx > 0)) continue;
    const b = -sxy / sxx;
    if (!(b > 0)) continue;
    const a = Math.exp(my + b * mx);
    const candidate: PowerLawFit = { a, b, c, rmse: rmse(usable, (n) => a * n ** -b + c), flat: false };
    if (!best || candidate.rmse < best.rmse - 1e-12) best = candidate;
  }
  if (!best) return flat();
  const flatFit = flat();
  // A decreasing fit must explain the data better than a constant.
  return best.rmse <= flatFit.rmse ? best : flatFit;
}

export function predictPowerLaw(fit: PowerLawFit, n: number): number {
  return fit.flat || n <= 0 ? fit.c : fit.a * n ** -fit.b + fit.c;
}

/** Smallest n with predicted error ≤ target; undefined when the target is at or below the asymptote. */
export function demonstrationsForError(fit: PowerLawFit, target: number): number | undefined {
  if (fit.flat) return target >= fit.c ? 1 : undefined;
  if (target <= fit.c) return undefined;
  return Math.max(1, Math.ceil((fit.a / (target - fit.c)) ** (1 / fit.b) - 1e-9));
}

/** Measure, fit and interpret one label's learning curve. */
export function analyzeLearningCurve(
  candidate: MovementCandidate,
  label: string,
  episodes: MovementEpisode[],
  options: LearningCurveOptions = {},
): LearningCurveAnalysis {
  const own = episodes.filter((e) => e.label === label);
  const { folds, points } = measureLearningCurve(candidate, own, options);
  const plateauFraction = options.plateauFraction ?? 0.15;
  const maxDemos = Math.max(1, Math.floor(options.maxDemonstrations ?? 10_000));
  const target = options.targetErrorPx !== undefined && options.targetErrorPx > 0 ? options.targetErrorPx : undefined;
  const base = {
    label,
    candidate: candidate.name,
    episodes: own.length,
    folds,
    points,
    ...(target !== undefined ? { targetErrorPx: target } : {}),
  };
  const fit = fitPowerLaw(points.map((p) => ({ n: p.n, error: p.meanErrorPx })));
  if (!fit) {
    const analysis: LearningCurveAnalysis = { ...base, verdict: "insufficient-data", message: "" };
    analysis.message = describeLearningCurve(analysis);
    return analysis;
  }

  const n = Math.max(1, own.length);
  const predicted = predictPowerLaw(fit, n);
  const reducible = predicted > 0 ? Math.max(0, (predicted - fit.c) / predicted) : 0;
  let forTarget = target !== undefined ? demonstrationsForError(fit, target) : undefined;
  if (forTarget !== undefined && forTarget > maxDemos) forTarget = undefined;
  let toHalve: number | undefined;
  if (!fit.flat && predicted > fit.c) {
    const halved = Math.ceil(n * 2 ** (1 / fit.b) - 1e-9);
    if (halved <= maxDemos) toHalve = halved;
  }

  let verdict: LearningCurveVerdict;
  if (target !== undefined && predicted <= target) verdict = "target-met";
  else if (target !== undefined && forTarget === undefined) verdict = "unreachable";
  else if (reducible < plateauFraction) verdict = "plateau";
  else verdict = "record-more";

  const analysis: LearningCurveAnalysis = {
    ...base,
    fit,
    predictedErrorPx: predicted,
    asymptotePx: fit.c,
    reducibleFraction: reducible,
    ...(forTarget !== undefined ? { demonstrationsForTarget: forTarget } : {}),
    ...(toHalve !== undefined ? { demonstrationsToHalveGap: toHalve } : {}),
    verdict,
    message: "",
  };
  analysis.message = describeLearningCurve(analysis);
  return analysis;
}

/** Analyze every label present in `episodes` (sorted by label). */
export function analyzeLearningCurves(
  candidate: MovementCandidate,
  episodes: MovementEpisode[],
  options: LearningCurveOptions = {},
): LearningCurveAnalysis[] {
  const labels = [...new Set(episodes.map((e) => e.label))].sort();
  return labels.map((label) => analyzeLearningCurve(candidate, label, episodes, options));
}

export function describeLearningCurve(a: LearningCurveAnalysis): string {
  const px = (v: number | undefined) => (v === undefined ? "?" : `${v.toFixed(1)} px`);
  const head = `${a.label} (${a.candidate}, ${a.episodes} demos)`;
  switch (a.verdict) {
    case "insufficient-data":
      return `${head}: not enough distinct training sizes to fit a learning curve; record more demonstrations.`;
    case "target-met":
      return `${head}: predicted ${px(a.predictedErrorPx)} already meets the ${px(a.targetErrorPx)} target.`;
    case "unreachable":
      return `${head}: asymptote ${px(a.asymptotePx)} is above the ${px(a.targetErrorPx)} target — more data won't get there; try another model kind.`;
    case "plateau":
      return `${head}: plateaued at ${px(a.predictedErrorPx)} (asymptote ${px(a.asymptotePx)}): more demos won't lower it much — if that is too high, try another model kind.`;
    case "record-more": {
      const goal =
        a.demonstrationsForTarget !== undefined
          ? `~${a.demonstrationsForTarget} demos reach ${px(a.targetErrorPx)}`
          : a.demonstrationsToHalveGap !== undefined
            ? `~${a.demonstrationsToHalveGap} demos halve the reducible error`
            : "more demos should help";
      return `${head}: ${px(a.predictedErrorPx)} now, asymptote ${px(a.asymptotePx)}; ${goal}.`;
    }
  }
}

function normalizeFractions(fractions: readonly number[] | undefined): number[] {
  const raw = fractions ?? DEFAULT_LEARNING_CURVE_FRACTIONS;
  const out = [...new Set(raw.filter((f) => Number.isFinite(f) && f > 0 && f <= 1))].sort((a, b) => a - b);
  if (out.length === 0) throw new Error("learning curve fractions must be in (0, 1]");
  return out;
}

/** FNV-1a 32-bit: a stable, id-derived shuffle so subsamples are not biased toward the oldest demos. */
function stableHash(text: string): number {
  let hash = 0x811c9dc5;
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash;
}

function mean(values: number[]): number {
  return values.length === 0 ? 0 : values.reduce((s, v) => s + v, 0) / values.length;
}

function rmse(points: Array<{ n: number; error: number }>, predict: (n: number) => number): number {
  return Math.sqrt(mean(points.map((p) => (predict(p.n) - p.error) ** 2)));
}
