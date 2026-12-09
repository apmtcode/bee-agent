import {
  MOVEMENT_DATASET_VERSION,
  episodeDuration,
  isPointerEvent,
  pointerAnchors,
  type MovementEpisode,
  type MovementEvent,
  type Point,
  type ScreenSize,
} from "./events.js";
import {
  IN_PLACE_THRESHOLD_PX,
  RESAMPLE_POINTS,
  evaluateMovementModel,
  fromCanonical,
  pathDistance,
  resamplePath,
  toCanonical,
  type CanonicalEvent,
  type MovementEvalResult,
  type MovementGenerateRequest,
  type MovementModel,
  type MovementTrainingReport,
} from "./model.js";
import type { MovementUncertainty } from "./mlp-model.js";
import {
  MAX_COVERAGE_POINTS,
  bootstrapRows,
  coverageNovelty,
  fitCoverage,
  memberSpread,
  quantile,
  type MovementCoverageSummary,
} from "./uncertainty-utils.js";

/**
 * Learned movement model #2: per-label ridge regression from the requested
 * displacement to the whole canonical path and the movement duration.
 *
 * `TemplateMovementModel` reuses one medoid demonstration for every request,
 * so a label whose shape depends on where it goes (rightward drags bow up,
 * leftward ones bow down; long reaches take longer than Fitts' sqrt guess)
 * is reproduced with the wrong shape. This model conditions on the request:
 *
 *   features φ(d) = [1, ln(|d| / refChord), cos θ, sin θ, cos 2θ, sin 2θ]
 *   targets  y    = [u_0..u_{N-1}, v_0..v_{N-1}, ln durationMs]
 *
 * where (u, v) is the path resampled by progress in the canonical
 * start→end frame. W = (ΦᵀΦ + λ·diag(0,1,…,1))⁻¹ ΦᵀY is solved in closed
 * form (no deps, deterministic), the bias is not penalised, so with a single
 * demonstration it collapses to that demonstration and with many it learns
 * the direction/distance dependence. Discrete events (button, keys) and
 * their relative timing come from the label's medoid skeleton.
 *
 * In-place labels (clicks, typing) use the bias-only fit in pixel offsets.
 */
export type RegressionMovementModelOptions = {
  /** Ridge strength for non-bias weights. Default 0.1. */
  lambda?: number;
  /** Samples per canonical path. Default RESAMPLE_POINTS (32). */
  points?: number;
  /**
   * Bootstrap ridge heads per directed label (2–16; 0/1 = off, the default).
   * Head 0 is always the full-data fit, so generation is unchanged; the extra
   * heads are fitted on bootstrap resamples and their disagreement, plus
   * input-range extrapolation and coverage novelty, give the default
   * `regression` kind the same confidence gate as `mlp-ensemble` — at closed-form
   * cost (a 6×6 solve per head).
   */
  bootstrap?: number;
  /** Directed demonstrations a label needs before bootstrap heads are fitted. Default 4. */
  minBootstrapDemonstrations?: number;
  /** Seed for the bootstrap resamples. Default 1. */
  seed?: number;
};

/** Per-label uncertainty state of a bootstrap ridge head. */
export type RegressionHeadUncertainty = {
  /** Bootstrap weight matrices (same shape as `weights`), heads 2..K. */
  members: number[][][];
  /** Mean / std of the non-bias features over the demonstrations. */
  inputMean: number[];
  inputStd: number[];
  /** Range of the standardised features over the demonstrations. */
  zMin: number[];
  zMax: number[];
  /** Raw non-bias demonstration features for the k-NN novelty check (≥ 3 demos). */
  coverage?: MovementCoverageSummary;
  /** In-sample head disagreement (canonical path units). */
  spreadCalibration: { p50: number; p95: number; max: number };
};

export const MAX_REGRESSION_BOOTSTRAP = 16;
/** Names of the non-bias directed features (same as the MLP's inputs). */
export const REGRESSION_INPUT_FEATURES = ["logDistance", "cos", "sin", "cos2", "sin2"] as const;
/** Smallest in-sample spread the ratio is taken against (chord fractions). */
const MIN_RIDGE_CALIBRATED_SPREAD = 0.002;
const BOOTSTRAP_SEED_STRIDE = 7919;

type RegressionHead = {
  label: string;
  demonstrations: number;
  inPlace: boolean;
  /** Geometric-mean chord of the demonstrations; features are relative to it. */
  refChord: number;
  /** Feature-major weights: weights[f][k] for output k. */
  weights: number[][];
  /** Medoid skeleton supplying discrete events and their progress. */
  skeleton: CanonicalEvent[];
  reference: { start: Point; end: Point };
  screen: ScreenSize;
  meanDurationMs: number;
  /** Training RMSE of the path outputs in canonical units (chord fractions, or px if in place). */
  trainingRmse: number;
  /** Bootstrap uncertainty (only with `bootstrap ≥ 2` and enough directed demonstrations). */
  uncertainty?: RegressionHeadUncertainty;
};

export type SerializedRegressionModel = {
  kind: "regression";
  version: typeof MOVEMENT_DATASET_VERSION;
  lambda: number;
  points: number;
  /** Bootstrap settings (absent on artifacts trained without bootstrap). */
  bootstrap?: { heads: number; minDemonstrations: number; seed: number };
  heads: RegressionHead[];
};

/**
 * Per-label fit callback used by models that build on the ridge baseline
 * (e.g. `MlpMovementModel` learns its residuals). `x` holds the feature rows,
 * `y` the targets and `baseline(phi)` the fitted ridge prediction.
 */
export type RegressionFitHook = (fit: {
  label: string;
  inPlace: boolean;
  x: number[][];
  y: number[][];
  baseline: (phi: number[]) => number[];
}) => void;

/** Post-processes the raw ridge output vector before it becomes a path. */
export type RegressionOutputAdjuster = (fit: {
  label: string;
  inPlace: boolean;
  phi: number[];
  out: number[];
  /** Requested start→end distance in px (0 for in-place labels' effective chord). */
  chord: number;
}) => number[];

export type RegressionTrainingReport = MovementTrainingReport & {
  fits: Array<{
    label: string;
    features: number;
    trainingRmse: number;
    /** Bootstrap heads fitted for the label (1 = full fit only). */
    heads?: number;
    spreadCalibration?: RegressionHeadUncertainty["spreadCalibration"];
  }>;
};

const DIRECTED_FEATURES = 6;

function features(chord: number, refChord: number, dx: number, dy: number, inPlace: boolean): number[] {
  if (inPlace) return [1];
  const theta = Math.atan2(dy, dx);
  return [
    1,
    Math.log(Math.max(chord, 1e-6) / Math.max(refChord, 1e-6)),
    Math.cos(theta),
    Math.sin(theta),
    Math.cos(2 * theta),
    Math.sin(2 * theta),
  ];
}

/**
 * Solve (A) X = B for X with Gaussian elimination + partial pivoting.
 * A is n×n, B is n×m. Throws on a singular system.
 */
export function solveLinearSystem(a: number[][], b: number[][]): number[][] {
  const n = a.length;
  const m = b[0]?.length ?? 0;
  const aug = a.map((row, i) => [...row, ...b[i]!]);
  for (let col = 0; col < n; col += 1) {
    let pivot = col;
    for (let r = col + 1; r < n; r += 1) {
      if (Math.abs(aug[r]![col]!) > Math.abs(aug[pivot]![col]!)) pivot = r;
    }
    if (Math.abs(aug[pivot]![col]!) < 1e-12) throw new Error("singular system");
    [aug[col], aug[pivot]] = [aug[pivot]!, aug[col]!];
    const pr = aug[col]!;
    for (let r = 0; r < n; r += 1) {
      if (r === col) continue;
      const row = aug[r]!;
      const factor = row[col]! / pr[col]!;
      if (factor === 0) continue;
      for (let c = col; c < n + m; c += 1) row[c] = row[c]! - factor * pr[c]!;
    }
  }
  return aug.map((row, i) => row.slice(n).map((value) => value / row[i]!));
}

/** Ridge regression with an unpenalised first (bias) column. Returns F×K weights. */
export function fitRidge(x: number[][], y: number[][], lambda: number): number[][] {
  const f = x[0]!.length;
  const k = y[0]!.length;
  const xtx = Array.from({ length: f }, (_, i) =>
    Array.from({ length: f }, (_, j) => x.reduce((s, row) => s + row[i]! * row[j]!, 0) + (i === j && i > 0 ? lambda : 0)),
  );
  const xty = Array.from({ length: f }, (_, i) =>
    Array.from({ length: k }, (_, j) => x.reduce((s, row, r) => s + row[i]! * y[r]![j]!, 0)),
  );
  return solveLinearSystem(xtx, xty);
}

function predict(weights: number[][], phi: number[]): number[] {
  const k = weights[0]!.length;
  const out = new Array<number>(k).fill(0);
  phi.forEach((value, f) => {
    const row = weights[f]!;
    for (let j = 0; j < k; j += 1) out[j] = out[j]! + value * row[j]!;
  });
  return out;
}

function interpolateGrid(grid: Array<{ u: number; v: number }>, p: number): { u: number; v: number } {
  const n = grid.length;
  if (n === 1) return grid[0]!;
  const x = Math.min(1, Math.max(0, p)) * (n - 1);
  const i = Math.min(n - 2, Math.floor(x));
  const w = x - i;
  const a = grid[i]!;
  const b = grid[i + 1]!;
  return { u: a.u + (b.u - a.u) * w, v: a.v + (b.v - a.v) * w };
}

type Demo = { episode: MovementEpisode; canonical: CanonicalEvent[]; chord: number; dx: number; dy: number; inPlace: boolean };

export class RegressionMovementModel implements MovementModel {
  readonly kind = "regression";
  private heads = new Map<string, RegressionHead>();
  private readonly lambda: number;
  private readonly points: number;
  private readonly bootstrap: { heads: number; minDemonstrations: number; seed: number };

  constructor(options: RegressionMovementModelOptions = {}) {
    this.lambda = Math.max(0, options.lambda ?? 0.1);
    this.points = Math.max(2, Math.floor(options.points ?? RESAMPLE_POINTS));
    const heads = Number.isFinite(options.bootstrap) ? Math.floor(options.bootstrap!) : 0;
    const minDemos = Number.isFinite(options.minBootstrapDemonstrations) ? Math.floor(options.minBootstrapDemonstrations!) : 4;
    this.bootstrap = {
      heads: heads >= 2 ? Math.min(MAX_REGRESSION_BOOTSTRAP, heads) : 0,
      minDemonstrations: Math.max(3, minDemos),
      seed: Number.isFinite(options.seed) ? Math.floor(options.seed!) : 1,
    };
  }

  /** Bootstrap heads + calibration for one directed label; undefined when off or too few demos. */
  private fitUncertainty(x: number[][], y: number[][], weights: number[][], labelIndex: number): RegressionHeadUncertainty | undefined {
    const { heads, minDemonstrations, seed } = this.bootstrap;
    if (heads < 2 || x.length < minDemonstrations) return undefined;
    const members = Array.from({ length: heads - 1 }, (_, m) => {
      const rows = bootstrapRows(x.length, seed + labelIndex + (m + 1) * BOOTSTRAP_SEED_STRIDE);
      return this.fitWithFallback(
        rows.map((r) => x[r]!),
        rows.map((r) => y[r]!),
      );
    });
    const inputs = x.map((phi) => phi.slice(1));
    const width = inputs[0]!.length;
    const inputMean = Array.from({ length: width }, (_, i) => inputs.reduce((sum, row) => sum + row[i]!, 0) / inputs.length);
    const inputStd = Array.from({ length: width }, (_, i) => {
      const sd = Math.sqrt(inputs.reduce((sum, row) => sum + (row[i]! - inputMean[i]!) ** 2, 0) / inputs.length);
      return sd > 1e-6 ? sd : 1;
    });
    const zs = inputs.map((row) => row.map((v, i) => (v - inputMean[i]!) / inputStd[i]!));
    const all = [weights, ...members];
    const spreads = x
      .map((phi) => memberSpread(all.map((w) => predict(w, phi)), 2 * this.points).spread)
      .sort((a, b) => a - b);
    const coverage = fitCoverage(inputs);
    return {
      members,
      inputMean,
      inputStd,
      zMin: Array.from({ length: width }, (_, i) => Math.min(...zs.map((z) => z[i]!))),
      zMax: Array.from({ length: width }, (_, i) => Math.max(...zs.map((z) => z[i]!))),
      ...(coverage ? { coverage } : {}),
      spreadCalibration: { p50: quantile(spreads, 0.5), p95: quantile(spreads, 0.95), max: spreads[spreads.length - 1]! },
    };
  }

  train(episodes: MovementEpisode[], onFit?: RegressionFitHook): RegressionTrainingReport {
    const skipped: MovementTrainingReport["skipped"] = [];
    const byLabel = new Map<string, Demo[]>();
    for (const episode of episodes) {
      const duration = episodeDuration(episode);
      const anchors = pointerAnchors(episode);
      if (episode.events.length === 0 || !anchors) {
        skipped.push({ id: episode.id, reason: episode.events.length === 0 ? "no events" : "no pointer events" });
        continue;
      }
      const dx = anchors.end.x - anchors.start.x;
      const dy = anchors.end.y - anchors.start.y;
      const chord = Math.hypot(dx, dy);
      const inPlace = chord < IN_PLACE_THRESHOLD_PX;
      const canonical = episode.events.map<CanonicalEvent>((event) => {
        const p = duration === 0 ? 0 : event.t / duration;
        if (!isPointerEvent(event)) return { p, event };
        return { p, event, ...toCanonical(event, anchors.start, anchors.end, inPlace) };
      });
      const group = byLabel.get(episode.label) ?? [];
      group.push({ episode, canonical, chord, dx, dy, inPlace });
      byLabel.set(episode.label, group);
    }

    const fits: RegressionTrainingReport["fits"] = [];
    for (const [label, group] of byLabel) {
      const inPlace = group.filter((g) => g.inPlace).length * 2 > group.length;
      const consistent = group.filter((g) => g.inPlace === inPlace);
      for (const g of group) {
        if (g.inPlace !== inPlace) skipped.push({ id: g.episode.id, reason: "inconsistent with label's movement kind" });
      }
      const paths = consistent.map((g) => resamplePath(g.canonical, this.points));
      const refChord = inPlace
        ? 0
        : Math.exp(consistent.reduce((s, g) => s + Math.log(Math.max(g.chord, 1e-6)), 0) / consistent.length);
      const x = consistent.map((g) => features(g.chord, refChord, g.dx, g.dy, inPlace));
      const y = consistent.map((g, i) => [
        ...paths[i]!.map((pt) => pt.u),
        ...paths[i]!.map((pt) => pt.v),
        Math.log(Math.max(1, episodeDuration(g.episode))),
      ]);
      const weights = this.fitWithFallback(x, y);

      let sq = 0;
      let count = 0;
      x.forEach((phi, r) => {
        const out = predict(weights, phi);
        for (let j = 0; j < 2 * this.points; j += 1) {
          sq += (out[j]! - y[r]![j]!) ** 2;
          count += 1;
        }
      });
      const trainingRmse = count === 0 ? 0 : Math.sqrt(sq / count);
      onFit?.({ label, inPlace, x, y, baseline: (phi) => predict(weights, phi) });

      let medoid = 0;
      let best = Infinity;
      paths.forEach((path, i) => {
        const cost = paths.reduce((s, other) => s + pathDistance(path, other), 0);
        if (cost < best) {
          best = cost;
          medoid = i;
        }
      });
      const chosen = consistent[medoid]!;
      const chosenAnchors = pointerAnchors(chosen.episode)!;
      const uncertainty = inPlace ? undefined : this.fitUncertainty(x, y, weights, fits.length);
      this.heads.set(label, {
        label,
        demonstrations: consistent.length,
        inPlace,
        refChord,
        weights,
        skeleton: chosen.canonical,
        reference: chosenAnchors,
        screen: chosen.episode.screen,
        meanDurationMs: consistent.reduce((s, g) => s + episodeDuration(g.episode), 0) / consistent.length,
        trainingRmse,
        ...(uncertainty ? { uncertainty } : {}),
      });
      fits.push({
        label,
        features: x[0]!.length,
        trainingRmse,
        ...(uncertainty ? { heads: uncertainty.members.length + 1, spreadCalibration: uncertainty.spreadCalibration } : {}),
      });
    }

    return {
      labels: [...this.heads.values()].map((h) => ({
        label: h.label,
        demonstrations: h.demonstrations,
        meanDurationMs: Math.round(h.meanDurationMs),
      })),
      skipped,
      fits,
    };
  }

  /** Ridge fit; if the system is still singular (λ=0, few demos) fall back to bias-only. */
  private fitWithFallback(x: number[][], y: number[][]): number[][] {
    try {
      return fitRidge(x, y, this.lambda);
    } catch {
      const bias = fitRidge(
        x.map(() => [1]),
        y,
        0,
      );
      const width = x[0]!.length;
      return [bias[0]!, ...Array.from({ length: width - 1 }, () => new Array<number>(y[0]!.length).fill(0))];
    }
  }

  labels(): string[] {
    return [...this.heads.keys()].sort();
  }

  private geometry(request: MovementGenerateRequest): { head: RegressionHead; start: Point; end: Point; chord: number; phi: number[] } {
    const head = this.heads.get(request.label);
    if (!head) throw new Error(`no learned movement for label: ${request.label}`);
    const start = request.start ?? head.reference.start;
    const end = head.inPlace ? start : (request.end ?? head.reference.end);
    const dx = end.x - start.x;
    const dy = end.y - start.y;
    const chord = Math.hypot(dx, dy);
    if (!head.inPlace && chord < IN_PLACE_THRESHOLD_PX) {
      throw new Error(`label ${request.label} is a directed movement; start and end must differ`);
    }
    return { head, start, end, chord, phi: features(chord, head.refChord, dx, dy, head.inPlace) };
  }

  /** Labels whose heads carry bootstrap uncertainty (the confidence gate applies to these). */
  gatedLabels(): string[] {
    return [...this.heads.values()].filter((h) => h.uncertainty).map((h) => h.label).sort();
  }

  /**
   * Per-request uncertainty from the bootstrap heads: head disagreement
   * (calibrated against the in-sample p95), input-range extrapolation in
   * training std-devs, and k-NN coverage novelty. Undefined for labels without
   * bootstrap heads (in-place, too few demonstrations, or bootstrap off), so the
   * confidence gate reports them `supported: false` exactly as before.
   * Throws like `generate` on unknown labels / degenerate requests.
   */
  uncertainty(request: MovementGenerateRequest): MovementUncertainty | undefined {
    const { head, chord, phi } = this.geometry(request);
    const u = head.uncertainty;
    if (!u || head.inPlace) return undefined;
    const outs = [head.weights, ...u.members].map((w) => predict(w, phi));
    const { spread, last } = memberSpread(outs, 2 * this.points);
    const raw = phi.slice(1);
    let extrapolation = 0;
    let feature: string | undefined;
    raw.forEach((v, i) => {
      const z = (v - u.inputMean[i]!) / u.inputStd[i]!;
      const beyond = Math.max(u.zMin[i]! - z, z - u.zMax[i]!, 0);
      if (beyond > extrapolation) {
        extrapolation = beyond;
        feature = REGRESSION_INPUT_FEATURES[i] ?? `f${i}`;
      }
    });
    const novelty = u.coverage ? coverageNovelty(u.coverage, raw) : undefined;
    return {
      label: head.label,
      source: "ridge-bootstrap",
      members: outs.length,
      spread,
      spreadPx: spread * chord,
      durationLogSpread: last,
      spreadRatio: spread / Math.max(u.spreadCalibration.p95, MIN_RIDGE_CALIBRATED_SPREAD),
      calibration: u.spreadCalibration,
      extrapolation,
      ...(feature ? { feature } : {}),
      ...(novelty ? { novelty: novelty.novelty, nearestDistance: novelty.nearestDistance } : {}),
    };
  }

  generate(request: MovementGenerateRequest, adjust?: RegressionOutputAdjuster): MovementEpisode {
    const { head, start, end, chord, phi } = this.geometry(request);
    const screen = request.screen ?? head.screen;
    const raw = predict(head.weights, phi);
    const out = adjust ? adjust({ label: head.label, inPlace: head.inPlace, phi, out: raw, chord }) : raw;
    const n = this.points;
    const grid = Array.from({ length: n }, (_, i) => ({ u: out[i]!, v: out[n + i]! }));
    if (!head.inPlace) {
      // Pin the anchors exactly: the request's endpoints are the contract.
      grid[0] = { u: 0, v: 0 };
      grid[n - 1] = { u: 1, v: 0 };
    }
    const duration = Math.max(1, Math.exp(out[2 * n]!));
    const clamp = (point: Point): Point => ({
      x: Math.min(screen.width - 1, Math.max(0, point.x)),
      y: Math.min(screen.height - 1, Math.max(0, point.y)),
    });

    const pointerIdx = head.skeleton.flatMap((e, i) => (e.u !== undefined && isPointerEvent(e.event) ? [i] : []));
    const firstPointer = pointerIdx[0];
    const lastPointer = pointerIdx[pointerIdx.length - 1];
    const events = head.skeleton.map<MovementEvent>(({ p, event, u }, i) => {
      const t = Math.round(p * duration);
      if (u === undefined || !isPointerEvent(event)) return { ...event, t } as MovementEvent;
      let point: Point;
      if (!head.inPlace && i === firstPointer) point = start;
      else if (!head.inPlace && i === lastPointer) point = end;
      else {
        const c = interpolateGrid(grid, p);
        point = fromCanonical(c.u, c.v, start, end, head.inPlace);
      }
      const clamped = clamp(point);
      return { ...event, t, x: clamped.x, y: clamped.y } as MovementEvent;
    });

    return {
      version: MOVEMENT_DATASET_VERSION,
      id: `gen-reg-${request.label}-${Math.round(start.x)}-${Math.round(start.y)}-${Math.round(end.x)}-${Math.round(end.y)}`,
      label: request.label,
      createdAt: new Date().toISOString(),
      source: "simulated",
      screen: { ...screen },
      events,
    };
  }

  toJSON(): SerializedRegressionModel {
    return {
      kind: "regression",
      version: MOVEMENT_DATASET_VERSION,
      lambda: this.lambda,
      points: this.points,
      ...(this.bootstrap.heads >= 2 ? { bootstrap: { ...this.bootstrap } } : {}),
      heads: [...this.heads.values()],
    };
  }

  static fromJSON(data: SerializedRegressionModel): RegressionMovementModel {
    if (data.kind !== "regression" || data.version !== MOVEMENT_DATASET_VERSION) {
      throw new Error("unsupported movement model artifact");
    }
    const model = new RegressionMovementModel({
      lambda: data.lambda,
      points: data.points,
      ...(data.bootstrap
        ? { bootstrap: data.bootstrap.heads, minBootstrapDemonstrations: data.bootstrap.minDemonstrations, seed: data.bootstrap.seed }
        : {}),
    });
    const outputs = 2 * data.points + 1;
    const matrixOk = (w: unknown, width: number) =>
      Array.isArray(w) &&
      w.length === width &&
      w.every((row) => Array.isArray(row) && row.length === outputs && row.every(Number.isFinite));
    for (const head of data.heads) {
      const width = head.inPlace ? 1 : DIRECTED_FEATURES;
      if (head.weights.length !== width || head.weights.some((row) => row.length !== outputs)) {
        throw new Error(`corrupt regression head: ${head.label}`);
      }
      const u = head.uncertainty;
      if (u !== undefined) {
        const inputs = DIRECTED_FEATURES - 1;
        const vec = (v: unknown) => Array.isArray(v) && v.length === inputs && v.every(Number.isFinite);
        const ok =
          !head.inPlace &&
          Array.isArray(u.members) &&
          u.members.length >= 1 &&
          u.members.length < MAX_REGRESSION_BOOTSTRAP &&
          u.members.every((m) => matrixOk(m, width)) &&
          [u.inputMean, u.zMin, u.zMax].every(vec) &&
          vec(u.inputStd) &&
          u.inputStd.every((v) => v > 0) &&
          [u.spreadCalibration?.p50, u.spreadCalibration?.p95, u.spreadCalibration?.max].every(Number.isFinite) &&
          (u.coverage === undefined ||
            (Array.isArray(u.coverage.points) &&
              u.coverage.points.length > 0 &&
              u.coverage.points.length <= MAX_COVERAGE_POINTS &&
              u.coverage.points.every(vec) &&
              Number.isFinite(u.coverage.nnP95) &&
              u.coverage.nnP95 >= 0));
        if (!ok) throw new Error(`corrupt regression head uncertainty: ${head.label}`);
      }
      model.heads.set(head.label, head);
    }
    return model;
  }
}

export type MovementBenchmarkEntry = { name: string; kind: string; result: MovementEvalResult };

/**
 * Train each candidate on the same split and rank by held-out normalized path
 * error (lower is better). Used to gate promotion of a new model kind: a
 * candidate only replaces the incumbent if it ranks first.
 */
export function benchmarkMovementModels(
  candidates: Array<{ name: string; model: MovementModel }>,
  train: MovementEpisode[],
  heldOut: MovementEpisode[],
): MovementBenchmarkEntry[] {
  return candidates
    .map(({ name, model }) => {
      model.train(train);
      return { name, kind: model.kind, result: evaluateMovementModel(model, heldOut) };
    })
    .sort((a, b) => a.result.meanNormalizedError - b.result.meanNormalizedError);
}
