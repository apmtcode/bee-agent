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
  /** Training RMSE over all outputs before (ridge only) and after the residual net. */
  baselineRmse: number;
  trainingRmse: number;
};

export type SerializedMlpModel = {
  kind: "mlp";
  version: typeof MOVEMENT_DATASET_VERSION;
  options: Required<Omit<MlpMovementModelOptions, "lambda" | "points">>;
  base: SerializedRegressionModel;
  nets: MlpNet[];
};

export type MlpTrainingReport = RegressionTrainingReport & {
  nets: Array<{ label: string; demonstrations: number; baselineRmse: number; trainingRmse: number }>;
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
};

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
  private readonly baseOptions: { lambda?: number; points?: number };

  constructor(options: MlpMovementModelOptions = {}) {
    this.options = {
      hidden: positiveInt(options.hidden, DEFAULTS.hidden),
      epochs: positiveInt(options.epochs, DEFAULTS.epochs),
      learningRate: options.learningRate !== undefined && options.learningRate > 0 ? options.learningRate : DEFAULTS.learningRate,
      weightDecay: nonNegative(options.weightDecay, DEFAULTS.weightDecay),
      minDemonstrations: positiveInt(options.minDemonstrations, DEFAULTS.minDemonstrations),
      seed: Number.isFinite(options.seed) ? Math.floor(options.seed!) : DEFAULTS.seed,
    };
    this.baseOptions = {
      ...(options.lambda !== undefined ? { lambda: options.lambda } : {}),
      ...(options.points !== undefined ? { points: options.points } : {}),
    };
    this.base = new RegressionMovementModel(this.baseOptions);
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
      const fitted = fitResidualNet(
        zs,
        residuals.map((row) => row.map((v) => v / scale)),
        { ...this.options, seed: this.options.seed + nets.length },
      );
      const after = zs.map((z, r) => {
        const { o } = forward(fitted, z);
        return residuals[r]!.map((v, k) => v - scale * o[k]!);
      });
      const net: MlpNet = {
        label,
        demonstrations: x.length,
        inputMean,
        inputStd,
        scale,
        ...fitted,
        baselineRmse,
        trainingRmse: rms(after),
      };
      this.nets.set(label, net);
      nets.push({ label, demonstrations: net.demonstrations, baselineRmse, trainingRmse: net.trainingRmse });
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
        [net.w1, net.w2].every((m) => m.every((row) => row.every(Number.isFinite)));
      if (!ok) throw new Error(`corrupt mlp head: ${net.label}`);
      model.nets.set(net.label, net);
    }
    return model;
  }
}
