import type { MovementGenerateRequest, MovementModel } from "./model.js";
import type { MovementUncertainty } from "./mlp-model.js";

/**
 * Generation confidence gate.
 *
 * A learned movement model is only trustworthy near the demonstrations it was
 * fitted on. `assessMovementConfidence` asks a model that can report
 * per-request uncertainty (`MlpMovementModel` ensembles and bootstrap
 * `RegressionMovementModel`s, directly or as a mixture route) whether a request is inside that region:
 *
 * - `spreadRatio` — an ensemble's members disagree far more than they did on
 *   any demonstration (calibrated in-sample p95), and
 * - `extrapolation` — the requested distance lies outside the demonstrated
 *   range by more than `maxExtrapolation` training standard deviations, and
 * - `novelty` — the request is more than `maxNovelty` × the demonstrations'
 *   own nearest-neighbour spacing away from every demonstration (catches
 *   corner gaps the per-feature range box misses).
 *
 * Models without an uncertainty estimate are reported `supported: false` and
 * pass: the gate only ever *adds* refusals where it has evidence.
 */
export type MovementConfidenceOptions = {
  /** Refuse when spread ÷ calibrated in-sample p95 exceeds this. Default 1.25. */
  maxSpreadRatio?: number;
  /** Refuse when inputs lie this many training std-devs outside the demonstrated range. Default 1. */
  maxExtrapolation?: number;
  /** Refuse when the nearest demonstration is this many LOO nearest-neighbour spacings away. Default 3. */
  maxNovelty?: number;
};

export type MovementConfidence = {
  confident: boolean;
  /** Whether the model could estimate uncertainty at all. */
  supported: boolean;
  /** Human-readable reasons for `confident: false`. */
  reasons: string[];
  uncertainty?: MovementUncertainty;
  thresholds: { maxSpreadRatio: number; maxExtrapolation: number; maxNovelty: number };
};

export const DEFAULT_MAX_SPREAD_RATIO = 1.25;
export const DEFAULT_MAX_EXTRAPOLATION = 1;
export const DEFAULT_MAX_NOVELTY = 3;

/** `undefined` means "this model/label has no estimate" (reported `supported: false`). */
type UncertaintyCapable = { uncertainty(request: MovementGenerateRequest): MovementUncertainty | undefined };
type Routed = { modelFor(label: string): MovementModel | undefined };

function hasUncertainty(model: unknown): model is UncertaintyCapable {
  return typeof (model as Partial<UncertaintyCapable> | null)?.uncertainty === "function";
}

function isRouted(model: unknown): model is Routed {
  return typeof (model as Partial<Routed> | null)?.modelFor === "function";
}

/** Uncertainty for `request`, following mixture routes; undefined when the serving model can't estimate it. */
export function movementUncertainty(model: MovementModel, request: MovementGenerateRequest): MovementUncertainty | undefined {
  let serving: MovementModel | undefined = model;
  for (let depth = 0; serving && isRouted(serving) && depth < 4; depth += 1) serving = serving.modelFor(request.label);
  return serving && hasUncertainty(serving) ? serving.uncertainty(request) : undefined;
}

function threshold(value: number | undefined, fallback: number): number {
  return value !== undefined && Number.isFinite(value) && value > 0 ? value : fallback;
}

export function assessMovementConfidence(
  model: MovementModel,
  request: MovementGenerateRequest,
  options: MovementConfidenceOptions = {},
): MovementConfidence {
  const thresholds = {
    maxSpreadRatio: threshold(options.maxSpreadRatio, DEFAULT_MAX_SPREAD_RATIO),
    maxExtrapolation: threshold(options.maxExtrapolation, DEFAULT_MAX_EXTRAPOLATION),
    maxNovelty: threshold(options.maxNovelty, DEFAULT_MAX_NOVELTY),
  };
  const uncertainty = movementUncertainty(model, request);
  if (!uncertainty) return { confident: true, supported: false, reasons: [], thresholds };
  const reasons: string[] = [];
  if (uncertainty.spreadRatio !== undefined && uncertainty.spreadRatio > thresholds.maxSpreadRatio) {
    reasons.push(
      `ensemble disagreement ${uncertainty.spreadRatio.toFixed(1)}× the demonstrated level ` +
        `(${uncertainty.spreadPx.toFixed(1)} px; max ${thresholds.maxSpreadRatio}×)`,
    );
  }
  if (uncertainty.extrapolation > thresholds.maxExtrapolation) {
    reasons.push(
      `request ${uncertainty.extrapolation.toFixed(2)}σ outside the demonstrated ${uncertainty.feature ?? "input"} range ` +
        `(max ${thresholds.maxExtrapolation}σ)`,
    );
  }
  if (uncertainty.novelty !== undefined && uncertainty.novelty > thresholds.maxNovelty) {
    reasons.push(
      `request ${uncertainty.novelty.toFixed(1)}× the demonstrations' nearest-neighbour spacing from any demonstration ` +
        `(uncovered combination of inputs; max ${thresholds.maxNovelty}×)`,
    );
  }
  return { confident: reasons.length === 0, supported: true, reasons, uncertainty, thresholds };
}
