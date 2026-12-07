import { MOVEMENT_DATASET_VERSION, type MovementEpisode } from "./events.js";
import type { MovementGenerateRequest, MovementModel } from "./model.js";
import {
  RegressionMovementModel,
  type RegressionTrainingReport,
  type SerializedRegressionModel,
} from "./regression-model.js";

/**
 * Learned movement model #3: a small residual MLP on top of the ridge model.
 *
 * The ridge model is linear in φ(d) = [1, ln(|d|/ref), cos θ, sin θ, cos 2θ,
 * sin 2θ], so it cannot express interactions such as "medium-length reaches
 * bow, short and long ones are straight" (a bump in ln|d|) or "the bow
 * flips only for upward-left drags" (a product of distance and direction).
 * This model keeps the ridge fit as its baseline and learns, per label,
 *
 *   ŷ(φ) = ridge(φ) + s · (W₂ tanh(W₁ z + b₁) + b₂),   z = standardised φ[1:]
 *
 * by deterministic full-batch Adam with weight decay (seeded init, fixed
 * epochs — no deps, same artifact for the same data). W₂ starts near zero
 * and decay pulls it back there, so with little evidence the model collapses
 * to the ridge model instead of inventing structure. Labels with fewer than
 * `minDemonstrations` directed demonstrations (and in-place labels) are served
 * by the ridge baseline alone. Whether the MLP is actually better is not
 * decided here: the promotion gate cross-validates it against the others.
 */
export type MlpMovementModelOptions = {
  /** Hidden units. Default 12. */
  hidden?: number;
  /** Full-batch Adam steps. Default 600. */
  epochs?: number;
  /** Adam step size. Default 0.01. */
  learningRate?: number;
  /** L2 penalty on W₁ and W₂ (mean-loss units). Default 1e-3. */
  weightDecay?: number;
  /** Directed demonstrations a label needs before a residual net is fitted. Default 6. */
  minDemonstrations?: number;
  /** PRNG seed for weight init. Default 1. */
  seed?: number;
  /** Ridge strength of the baseline. Default 0.1. */
  lambda?: number;
  /** Samples per canonical path. Default 32. */
  points?: number;
  /**
   * Residual nets fitted per label with different seeds (1–16). Default 1.
   * With K ≥ 2 the prediction is the members' mean and their disagreement is
   * a per-request uncertainty (`uncertainty()`), calibrated on the training
   * inputs — an out-of-distribution detector for actuation.
   */
  ensemble?: number;
};

/** Weights of one residual net. */
export type MlpWeights = {
  /** hidden × inputs */
  w1: number[][];
  b1: number[];
  /** outputs × hidden */
  w2: number[][];
  b2: number[];
};

/** In-sample ensemble spread (canonical path units) over the training inputs. */
export type MlpSpreadCalibration = { p50: number; p95: number; max: number };

/** Names of the standardised net inputs (φ without the bias). */
export const MLP_INPUT_FEATURES = ["logDistance", "cos", "sin", "cos2", "sin2"] as const;

/**
 * How unsure the model is about one request.
 * - `spread`: RMS standard deviation of the ensemble members' path outputs, in
 *   chord fractions (× chord = `spreadPx`); 0 with a single net.
 * - `spreadRatio`: spread ÷ the label's in-sample p95 spread (floored), when
 *   the label has an ensemble. ≫ 1 means the members disagree far more than
 *   they did anywhere on the demonstrations.
 * - `extrapolation`: how far (in training standard deviations) the request's
 *   features lie outside the range the demonstrations covered; 0 inside.
 */
export type MovementUncertainty = {
  label: string;
  source: "ensemble" | "single-net" | "baseline-only";
  members: number;
  spread: number;
  spreadPx: number;
  /** Std-dev of the members' ln(duration) predictions. */
  durationLogSpread: number;
  spreadRatio?: number;
  extrapolation: number;
  /** Feature that extrapolates most (when `extrapolation` > 0). */
  feature?: string;
  /**
   * Coverage novelty: distance in raw input-feature space (ln distance +
   * direction harmonics, so it is isotropic and unit-meaningful: ln 2 ≈ one
   * doubling) from the request to its nearest
   * demonstration ÷ the demonstrations' own leave-one-out nearest-neighbour
   * spacing (p95, floored). Unlike the per-feature box behind
   * `extrapolation`, it catches "corner" gaps such as long + upward when only
   * long-rightward and short-upward drags were recorded. Absent on artifacts
   * trained before coverage was stored.
   */
  novelty?: number;
  /** Raw feature-space distance to the nearest demonstration (with `novelty`). */
  nearestDistance?: number;
  calibration?: MlpSpreadCalibration;
};

export type MlpCoverage = {
  points: number[][];
  /** p95 / max of each point's distance to its nearest other point. */
  nnP95: number;
  nnMax: number;
};

export type MlpNet = {
  label: string;
  demonstrations: number;
  inputMean: number[];
  inputStd: number[];
  /** Global residual scale; the net predicts residual / scale. */
  scale: number;
  /** hidden × inputs */
  w1: number[][];
  b1: number[];
  /** outputs × hidden */
  w2: number[][];
  b2: number[];
  /**
   * Extra ensemble members (bagged, seeds 2..K). They only measure
   * uncertainty: the prediction is always the full-data net above, so turning
   * the ensemble on never changes what is generated.
   */
  members?: MlpWeights[];
  /** Per-feature range of the standardised training inputs. */
  zMin?: number[];
  zMax?: number[];
  /** Raw demonstration input features (capped, rounded) + their leave-one-out nearest-neighbour spacing. */
  coverage?: MlpCoverage;
  /** In-sample member disagreement (only with members). */
  spreadCalibration?: MlpSpreadCalibration;
  /** Training RMSE over all outputs before (ridge only) and after the residual net. */
  baselineRmse: number;
  trainingRmse: number;
};

type CoreOptions = Required<Omit<MlpMovementModelOptions, "lambda" | "points" | "ensemble">> & { ensemble?: number };

export type SerializedMlpModel = {
  kind: "mlp";
  version: typeof MOVEMENT_DATASET_VERSION;
  options: CoreOptions;
  base: SerializedRegressionModel;
  nets: MlpNet[];
};

export type MlpTrainingReport = RegressionTrainingReport & {
  nets: Array<{
    label: string;
    demonstrations: number;
    baselineRmse: number;
    trainingRmse: number;
    /** Ensemble members fitted for the label. */
    members: number;
    spreadCalibration?: MlpSpreadCalibration;
  }>;
  /** Labels served by the ridge baseline alone, with the reason. */
  baselineOnly: Array<{ label: string; reason: "in-place" | "too-few-demonstrations" }>;
};

/** mulberry32: tiny deterministic PRNG in [0, 1). */
function prng(seed: number): () => number {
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
function bootstrapRows(n: number, seed: number): number[] {
  const rand = prng(seed ^ 0x9e3779b9);
  return Array.from({ length: n }, () => Math.min(n - 1, Math.floor(rand() * n)));
}

function rms(values: number[][]): number {
  let sq = 0;
  let n = 0;
  for (const row of values) for (const v of row) {
    sq += v * v;
    n += 1;
  }
  return n === 0 ? 0 : Math.sqrt(sq / n);
}

/** Forward pass; returns hidden activations and outputs. */
function forward(net: Pick<MlpNet, "w1" | "b1" | "w2" | "b2">, z: number[]): { h: number[]; o: number[] } {
  const h = net.w1.map((row, j) => Math.tanh(row.reduce((s, w, i) => s + w * z[i]!, net.b1[j]!)));
  const o = net.w2.map((row, k) => row.reduce((s, w, j) => s + w * h[j]!, net.b2[k]!));
  return { h, o };
}

/** Every member's scaled residual output for standardised input `z`. */
function memberOutputs(net: MlpNet, z: number[]): number[][] {
  const all: MlpWeights[] = [net, ...(net.members ?? [])];
  return all.map((w) => forward(w, z).o.map((v) => net.scale * v));
}

function meanRows(rows: number[][]): number[] {
  const out = new Array<number>(rows[0]!.length).fill(0);
  for (const row of rows) for (let k = 0; k < row.length; k += 1) out[k] = out[k]! + row[k]! / rows.length;
  return out;
}

/** RMS over the first `pathOutputs` outputs of the across-member std-dev, plus the last output's std-dev. */
function memberSpread(rows: number[][], pathOutputs: number): { spread: number; last: number } {
  if (rows.length < 2) return { spread: 0, last: 0 };
  const mean = meanRows(rows);
  const variance = (k: number) => rows.reduce((s, row) => s + (row[k]! - mean[k]!) ** 2, 0) / rows.length;
  let sum = 0;
  for (let k = 0; k < pathOutputs; k += 1) sum += variance(k);
  return { spread: Math.sqrt(sum / pathOutputs), last: Math.sqrt(variance(mean.length - 1)) };
}

function quantile(sorted: number[], q: number): number {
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
export function fitCoverage(zs: number[][]): MlpCoverage | undefined {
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
export function coverageNovelty(coverage: MlpCoverage, z: number[]): { nearestDistance: number; novelty: number } {
  const d = nearestDistance(coverage.points, z);
  return { nearestDistance: d, novelty: d / Math.max(coverage.nnP95, MIN_COVERAGE_SPACING) };
}

/** Smallest spread the ratio is taken against (chord fractions) so near-identical members don't explode it. */
export const MIN_CALIBRATED_SPREAD = 0.002;

function standardise(input: number[], mean: number[], std: number[]): number[] {
  return input.map((v, i) => (v - mean[i]!) / std[i]!);
}

type Adam = { m: number[]; v: number[] };

/**
 * Fit a one-hidden-layer tanh net to `targets` (already divided by the
 * residual scale) from standardised inputs `zs`. Deterministic.
 */
export function fitResidualNet(
  zs: number[][],
  targets: number[][],
  options: { hidden: number; epochs: number; learningRate: number; weightDecay: number; seed: number },
): Pick<MlpNet, "w1" | "b1" | "w2" | "b2"> {
  const inputs = zs[0]!.length;
  const outputs = targets[0]!.length;
  const hidden = options.hidden;
  const rand = prng(options.seed);
  const a1 = Math.sqrt(6 / (inputs + hidden));
  const w1 = Array.from({ length: hidden }, () => Array.from({ length: inputs }, () => (rand() * 2 - 1) * a1));
  const b1 = new Array<number>(hidden).fill(0);
  const a2 = 0.01 * Math.sqrt(6 / (hidden + outputs));
  const w2 = Array.from({ length: outputs }, () => Array.from({ length: hidden }, () => (rand() * 2 - 1) * a2));
  const b2 = new Array<number>(outputs).fill(0);

  // Flat parameter views for Adam.
  const size = hidden * inputs + hidden + outputs * hidden + outputs;
  const adam: Adam = { m: new Array<number>(size).fill(0), v: new Array<number>(size).fill(0) };
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const n = zs.length;
  const net = { w1, b1, w2, b2 };

  for (let step = 1; step <= options.epochs; step += 1) {
    const gw1 = w1.map((row) => row.map(() => 0));
    const gb1 = b1.map(() => 0);
    const gw2 = w2.map((row) => row.map(() => 0));
    const gb2 = b2.map(() => 0);
    for (let r = 0; r < n; r += 1) {
      const z = zs[r]!;
      const { h, o } = forward(net, z);
      // d(mean over rows and outputs of ½(o−t)²)/do = (o−t)/(n·K)
      const dh = new Array<number>(hidden).fill(0);
      for (let k = 0; k < outputs; k += 1) {
        const d = (o[k]! - targets[r]![k]!) / (n * outputs);
        if (d === 0) continue;
        gb2[k] = gb2[k]! + d;
        const row = w2[k]!;
        const grow = gw2[k]!;
        for (let j = 0; j < hidden; j += 1) {
          grow[j] = grow[j]! + d * h[j]!;
          dh[j] = dh[j]! + d * row[j]!;
        }
      }
      for (let j = 0; j < hidden; j += 1) {
        const da = dh[j]! * (1 - h[j]! * h[j]!);
        gb1[j] = gb1[j]! + da;
        const grow = gw1[j]!;
        for (let i = 0; i < inputs; i += 1) grow[i] = grow[i]! + da * z[i]!;
      }
    }
    let p = 0;
    const update = (value: number, grad: number, decay: boolean): number => {
      const g = grad + (decay ? options.weightDecay * value : 0);
      adam.m[p] = beta1 * adam.m[p]! + (1 - beta1) * g;
      adam.v[p] = beta2 * adam.v[p]! + (1 - beta2) * g * g;
      const mHat = adam.m[p]! / (1 - beta1 ** step);
      const vHat = adam.v[p]! / (1 - beta2 ** step);
      p += 1;
      return value - (options.learningRate * mHat) / (Math.sqrt(vHat) + eps);
    };
    for (let j = 0; j < hidden; j += 1) for (let i = 0; i < inputs; i += 1) w1[j]![i] = update(w1[j]![i]!, gw1[j]![i]!, true);
    for (let j = 0; j < hidden; j += 1) b1[j] = update(b1[j]!, gb1[j]!, false);
    for (let k = 0; k < outputs; k += 1) for (let j = 0; j < hidden; j += 1) w2[k]![j] = update(w2[k]![j]!, gw2[k]![j]!, true);
    for (let k = 0; k < outputs; k += 1) b2[k] = update(b2[k]!, gb2[k]!, false);
  }
  return net;
}

const DEFAULTS: Required<Omit<MlpMovementModelOptions, "lambda" | "points">> = {
  hidden: 12,
  epochs: 600,
  learningRate: 0.01,
  weightDecay: 1e-3,
  minDemonstrations: 6,
  seed: 1,
  ensemble: 1,
};

const MAX_ENSEMBLE = 16;
/** Seed offset between ensemble members (a prime, so member seeds never collide across labels). */
const MEMBER_SEED_STRIDE = 7919;

function positiveInt(value: number | undefined, fallback: number): number {
  return value !== undefined && Number.isFinite(value) && value >= 1 ? Math.floor(value) : fallback;
}

function nonNegative(value: number | undefined, fallback: number): number {
  return value !== undefined && Number.isFinite(value) && value >= 0 ? value : fallback;
}

export class MlpMovementModel implements MovementModel {
  readonly kind = "mlp";
  private base: RegressionMovementModel;
  private nets = new Map<string, MlpNet>();
  private readonly options: Required<Omit<MlpMovementModelOptions, "lambda" | "points">>;
  private readonly pathOutputs: number;
  private readonly baseOptions: { lambda?: number; points?: number };

  constructor(options: MlpMovementModelOptions = {}) {
    this.options = {
      hidden: positiveInt(options.hidden, DEFAULTS.hidden),
      epochs: positiveInt(options.epochs, DEFAULTS.epochs),
      learningRate: options.learningRate !== undefined && options.learningRate > 0 ? options.learningRate : DEFAULTS.learningRate,
      weightDecay: nonNegative(options.weightDecay, DEFAULTS.weightDecay),
      minDemonstrations: positiveInt(options.minDemonstrations, DEFAULTS.minDemonstrations),
      seed: Number.isFinite(options.seed) ? Math.floor(options.seed!) : DEFAULTS.seed,
      ensemble: Math.min(MAX_ENSEMBLE, positiveInt(options.ensemble, DEFAULTS.ensemble)),
    };
    this.baseOptions = {
      ...(options.lambda !== undefined ? { lambda: options.lambda } : {}),
      ...(options.points !== undefined ? { points: options.points } : {}),
    };
    this.base = new RegressionMovementModel(this.baseOptions);
    this.pathOutputs = 2 * this.base.toJSON().points;
  }

  train(episodes: MovementEpisode[]): MlpTrainingReport {
    this.base = new RegressionMovementModel(this.baseOptions);
    this.nets.clear();
    const nets: MlpTrainingReport["nets"] = [];
    const baselineOnly: MlpTrainingReport["baselineOnly"] = [];
    const report = this.base.train(episodes, ({ label, inPlace, x, y, baseline }) => {
      if (inPlace) {
        baselineOnly.push({ label, reason: "in-place" });
        return;
      }
      if (x.length < this.options.minDemonstrations) {
        baselineOnly.push({ label, reason: "too-few-demonstrations" });
        return;
      }
      const inputs = x.map((phi) => phi.slice(1));
      const width = inputs[0]!.length;
      const inputMean = Array.from({ length: width }, (_, i) => inputs.reduce((s, row) => s + row[i]!, 0) / inputs.length);
      const inputStd = Array.from({ length: width }, (_, i) => {
        const sd = Math.sqrt(inputs.reduce((s, row) => s + (row[i]! - inputMean[i]!) ** 2, 0) / inputs.length);
        return sd > 1e-6 ? sd : 1;
      });
      const residuals = x.map((phi, r) => {
        const b = baseline(phi);
        return y[r]!.map((v, k) => v - b[k]!);
      });
      const baselineRmse = rms(residuals);
      const scale = Math.max(baselineRmse, 1e-6);
      const zs = inputs.map((row) => standardise(row, inputMean, inputStd));
      const scaled = residuals.map((row) => row.map((v) => v / scale));
      // Member 0 sees every demonstration; the others are bagged (bootstrap
      // resamples), so they disagree where the demonstrations are thin.
      const fits = Array.from({ length: this.options.ensemble }, (_, m) => {
        const seed = this.options.seed + nets.length + m * MEMBER_SEED_STRIDE;
        const rows = m === 0 ? zs.map((_, r) => r) : bootstrapRows(zs.length, seed);
        return fitResidualNet(
          rows.map((r) => zs[r]!),
          rows.map((r) => scaled[r]!),
          { ...this.options, seed },
        );
      });
      const width2 = zs[0]!.length;
      const net: MlpNet = {
        label,
        demonstrations: x.length,
        inputMean,
        inputStd,
        scale,
        ...fits[0]!,
        ...(fits.length > 1 ? { members: fits.slice(1) } : {}),
        zMin: Array.from({ length: width2 }, (_, i) => Math.min(...zs.map((z) => z[i]!))),
        zMax: Array.from({ length: width2 }, (_, i) => Math.max(...zs.map((z) => z[i]!))),
        ...(() => {
          // Raw features, not z-scores: standardising would blow up
          // low-variance features (e.g. a second direction harmonic when
          // all demos sit near two angles) and flag plain interpolation.
          const coverage = fitCoverage(inputs);
          return coverage ? { coverage } : {};
        })(),
        baselineRmse,
        trainingRmse: 0,
      };
      const spreads: number[] = [];
      const after = zs.map((z, r) => {
        spreads.push(memberSpread(memberOutputs(net, z), this.pathOutputs).spread);
        const { o } = forward(net, z);
        return residuals[r]!.map((v, k) => v - scale * o[k]!);
      });
      net.trainingRmse = rms(after);
      if (fits.length > 1) {
        spreads.sort((a, b) => a - b);
        net.spreadCalibration = { p50: quantile(spreads, 0.5), p95: quantile(spreads, 0.95), max: spreads[spreads.length - 1]! };
      }
      this.nets.set(label, net);
      nets.push({
        label,
        demonstrations: net.demonstrations,
        baselineRmse,
        trainingRmse: net.trainingRmse,
        members: fits.length,
        ...(net.spreadCalibration ? { spreadCalibration: net.spreadCalibration } : {}),
      });
    });
    return { ...report, nets, baselineOnly };
  }

  labels(): string[] {
    return this.base.labels();
  }

  /** Labels that have a fitted residual net (the rest are served by ridge alone). */
  residualLabels(): string[] {
    return [...this.nets.keys()].sort();
  }

  generate(request: MovementGenerateRequest): MovementEpisode {
    const episode = this.base.generate(request, ({ label, inPlace, phi, out }) => {
      const net = this.nets.get(label);
      if (!net || inPlace) return out;
      const { o } = forward(net, standardise(phi.slice(1), net.inputMean, net.inputStd));
      return out.map((v, k) => v + net.scale * o[k]!);
    });
    return { ...episode, id: episode.id.replace(/^gen-reg-/, "gen-mlp-") };
  }

  /**
   * Per-request uncertainty: ensemble disagreement plus input-range
   * extrapolation. Throws like `generate` on unknown labels / bad requests.
   */
  uncertainty(request: MovementGenerateRequest): MovementUncertainty {
    let captured: { label: string; inPlace: boolean; phi: number[]; chord: number } | undefined;
    this.base.generate(request, (fit) => {
      captured = fit;
      return fit.out;
    });
    const { label, inPlace, phi, chord } = captured!;
    const net = this.nets.get(label);
    if (!net || inPlace) {
      return { label, source: "baseline-only", members: 0, spread: 0, spreadPx: 0, durationLogSpread: 0, extrapolation: 0 };
    }
    const z = standardise(phi.slice(1), net.inputMean, net.inputStd);
    const outs = memberOutputs(net, z);
    const { spread, last } = memberSpread(outs, this.pathOutputs);
    let extrapolation = 0;
    let feature: string | undefined;
    if (net.zMin && net.zMax) {
      z.forEach((v, i) => {
        const beyond = Math.max(net.zMin![i]! - v, v - net.zMax![i]!, 0);
        if (beyond > extrapolation) {
          extrapolation = beyond;
          feature = MLP_INPUT_FEATURES[i] ?? `f${i}`;
        }
      });
    }
    const novelty = net.coverage ? coverageNovelty(net.coverage, phi.slice(1)) : undefined;
    return {
      label,
      source: outs.length > 1 ? "ensemble" : "single-net",
      members: outs.length,
      spread,
      spreadPx: spread * chord,
      durationLogSpread: last,
      ...(net.spreadCalibration
        ? { spreadRatio: spread / Math.max(net.spreadCalibration.p95, MIN_CALIBRATED_SPREAD), calibration: net.spreadCalibration }
        : {}),
      extrapolation,
      ...(feature ? { feature } : {}),
      ...(novelty ? { novelty: novelty.novelty, nearestDistance: novelty.nearestDistance } : {}),
    };
  }

  toJSON(): SerializedMlpModel {
    return {
      kind: "mlp",
      version: MOVEMENT_DATASET_VERSION,
      options: { ...this.options },
      base: this.base.toJSON(),
      nets: [...this.nets.values()],
    };
  }

  static fromJSON(data: SerializedMlpModel): MlpMovementModel {
    if (data.kind !== "mlp" || data.version !== MOVEMENT_DATASET_VERSION) {
      throw new Error("unsupported movement model artifact");
    }
    const model = new MlpMovementModel({ ...data.options, lambda: data.base.lambda, points: data.base.points });
    model.base = RegressionMovementModel.fromJSON(data.base);
    const outputs = 2 * data.base.points + 1;
    const labels = new Set(model.base.labels());
    for (const net of data.nets) {
      const inputs = net.inputMean.length;
      const hidden = net.b1.length;
      const ok =
        labels.has(net.label) &&
        inputs > 0 &&
        net.inputStd.length === inputs &&
        net.inputStd.every((v) => Number.isFinite(v) && v > 0) &&
        Number.isFinite(net.scale) &&
        net.w1.length === hidden &&
        net.w1.every((row) => row.length === inputs) &&
        net.w2.length === outputs &&
        net.b2.length === outputs &&
        net.w2.every((row) => row.length === hidden) &&
        [net.w1, net.w2].every((m) => m.every((row) => row.every(Number.isFinite))) &&
        (net.members ?? []).every(
          (m) =>
            m.w1.length === hidden &&
            m.b1.length === hidden &&
            m.w1.every((row) => row.length === inputs && row.every(Number.isFinite)) &&
            m.w2.length === outputs &&
            m.b2.length === outputs &&
            m.w2.every((row) => row.length === hidden && row.every(Number.isFinite)),
        ) &&
        [net.zMin, net.zMax].every((r) => r === undefined || (r.length === inputs && r.every(Number.isFinite))) &&
        (net.coverage === undefined ||
          (Array.isArray(net.coverage.points) &&
            net.coverage.points.length > 0 &&
            net.coverage.points.length <= MAX_COVERAGE_POINTS &&
            net.coverage.points.every((p) => Array.isArray(p) && p.length === inputs && p.every(Number.isFinite)) &&
            Number.isFinite(net.coverage.nnP95) &&
            net.coverage.nnP95 >= 0 &&
            Number.isFinite(net.coverage.nnMax)));
      if (!ok) throw new Error(`corrupt mlp head: ${net.label}`);
      model.nets.set(net.label, net);
    }
    return model;
  }
}
