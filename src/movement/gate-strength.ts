import { pointerAnchors, type MovementEpisode } from "./events.js";
import { evaluateMovementModel } from "./model.js";
import {
  DEFAULT_MAX_EXTRAPOLATION,
  DEFAULT_MAX_NOVELTY,
  DEFAULT_MAX_SPREAD_RATIO,
  movementUncertainty,
  type MovementConfidenceOptions,
} from "./confidence.js";
import { assignMovementFolds, type CrossValidationOptions, type MovementCandidate } from "./promotion.js";

/**
 * Gate-strength metric.
 *
 * The confidence gate (`confidence.ts`) refuses requests whose uncertainty
 * exceeds three constant thresholds. Whether those constants are any good is
 * an empirical question: a *useful* gate refuses rarely, and the requests it
 * refuses are the ones the model would have got badly wrong.
 *
 * `measureGateStrength` answers it with label-stratified k-fold
 * cross-validation: for every held-out demonstration it asks the fold's model
 * for the same label between the same endpoints, records the path error, and
 * asks the gate whether it would have refused. It then reports, overall and
 * per label:
 *
 * - `refusalRate` — fraction of gate-supported held-out requests refused,
 * - `lift` — mean normalized error of refused ÷ accepted requests (> 1 means
 *   the gate is refusing the right things),
 * - a verdict (`useful`, `silent`, `over-refusing`, `uninformative`, …), and
 * - `suggested` thresholds: per-metric quantiles of the held-out uncertainty
 *   that would refuse ≈ `targetRefusalRate`, with the refusal rate and lift
 *   they would have produced on the same samples — so `maxSpreadRatio` /
 *   `maxExtrapolation` / `maxNovelty` can be tuned from data, not constants.
 *
 * Read-only and deterministic for deterministic candidates.
 */

export type GateStrengthOptions = CrossValidationOptions &
  MovementConfidenceOptions & {
    /** Restrict to these labels. */
    labels?: string[];
    /** Refusal rate the suggested thresholds aim for. Default 0.1. */
    targetRefusalRate?: number;
    /** Above this refusal rate the gate is `over-refusing`. Default 0.34. */
    maxRefusalRate?: number;
    /** Below this lift the gate is `uninformative`. Default 1.5. */
    minLift?: number;
    /** Fewer gate-supported samples than this → `insufficient-data`. Default 4. */
    minSamples?: number;
  };

export type GateThresholds = { maxSpreadRatio: number; maxExtrapolation: number; maxNovelty: number };

export type GateRefusalReason = "spread" | "extrapolation" | "novelty";

export type GateHeldOutSample = {
  id: string;
  label: string;
  fold: number;
  errorPx: number;
  normalizedError: number;
  /** The fold's model reported an uncertainty estimate for this request. */
  supported: boolean;
  spreadRatio?: number;
  extrapolation?: number;
  novelty?: number;
  /** Reasons the gate (at the measured thresholds) would refuse; empty = accepted. */
  reasons: GateRefusalReason[];
};

export type GateStrengthVerdict =
  | "unsupported"
  | "insufficient-data"
  | "silent"
  | "over-refusing"
  | "uninformative"
  | "useful";

export type GateStrengthStats = {
  evaluated: number;
  supported: number;
  refused: number;
  /** refused ÷ supported (0 when nothing is supported). */
  refusalRate: number;
  /** Mean normalized error of accepted supported requests. */
  meanErrorAccepted?: number;
  /** Mean normalized error of refused requests. */
  meanErrorRefused?: number;
  /** meanErrorRefused ÷ meanErrorAccepted. */
  lift?: number;
  reasonCounts: Record<GateRefusalReason, number>;
  verdict: GateStrengthVerdict;
  message: string;
};

export type GateThresholdSuggestion = {
  targetRefusalRate: number;
  thresholds: GateThresholds;
  /** Statistics the suggested thresholds would have produced on the same held-out samples. */
  projected: GateStrengthStats;
};

export type GateStrengthReport = {
  candidate: string;
  kind: string;
  folds: number;
  thresholds: GateThresholds;
  overall: GateStrengthStats;
  perLabel: Record<string, GateStrengthStats>;
  suggested?: GateThresholdSuggestion;
  samples: GateHeldOutSample[];
  message: string;
};

export const DEFAULT_GATE_TARGET_REFUSAL_RATE = 0.1;
export const DEFAULT_GATE_MAX_REFUSAL_RATE = 0.34;
export const DEFAULT_GATE_MIN_LIFT = 1.5;
export const DEFAULT_GATE_MIN_SAMPLES = 4;

type Criteria = { maxRefusalRate: number; minLift: number; minSamples: number };

function positive(value: number | undefined, fallback: number): number {
  return value !== undefined && Number.isFinite(value) && value > 0 ? value : fallback;
}

export function resolveGateThresholds(options: MovementConfidenceOptions = {}): GateThresholds {
  return {
    maxSpreadRatio: positive(options.maxSpreadRatio, DEFAULT_MAX_SPREAD_RATIO),
    maxExtrapolation: positive(options.maxExtrapolation, DEFAULT_MAX_EXTRAPOLATION),
    maxNovelty: positive(options.maxNovelty, DEFAULT_MAX_NOVELTY),
  };
}

/** Which gate checks `sample` fails at `thresholds` (same comparisons as `assessMovementConfidence`). */
export function gateRefusalReasons(
  sample: Pick<GateHeldOutSample, "supported" | "spreadRatio" | "extrapolation" | "novelty">,
  thresholds: GateThresholds,
): GateRefusalReason[] {
  if (!sample.supported) return [];
  const reasons: GateRefusalReason[] = [];
  if (sample.spreadRatio !== undefined && sample.spreadRatio > thresholds.maxSpreadRatio) reasons.push("spread");
  if ((sample.extrapolation ?? 0) > thresholds.maxExtrapolation) reasons.push("extrapolation");
  if (sample.novelty !== undefined && sample.novelty > thresholds.maxNovelty) reasons.push("novelty");
  return reasons;
}

const mean = (values: number[]): number | undefined =>
  values.length === 0 ? undefined : values.reduce((s, v) => s + v, 0) / values.length;

/** Aggregate samples into stats, classifying each at `thresholds`. */
export function summarizeGateSamples(
  samples: readonly GateHeldOutSample[],
  thresholds: GateThresholds,
  criteria: Partial<Criteria> = {},
): GateStrengthStats {
  const c: Criteria = {
    maxRefusalRate: positive(criteria.maxRefusalRate, DEFAULT_GATE_MAX_REFUSAL_RATE),
    minLift: positive(criteria.minLift, DEFAULT_GATE_MIN_LIFT),
    minSamples: Math.max(1, Math.floor(positive(criteria.minSamples, DEFAULT_GATE_MIN_SAMPLES))),
  };
  const supported = samples.filter((s) => s.supported);
  const reasonCounts: Record<GateRefusalReason, number> = { spread: 0, extrapolation: 0, novelty: 0 };
  const accepted: number[] = [];
  const refused: number[] = [];
  for (const sample of supported) {
    const reasons = gateRefusalReasons(sample, thresholds);
    for (const reason of reasons) reasonCounts[reason] += 1;
    (reasons.length > 0 ? refused : accepted).push(sample.normalizedError);
  }
  const meanErrorAccepted = mean(accepted);
  const meanErrorRefused = mean(refused);
  const lift =
    meanErrorAccepted !== undefined && meanErrorRefused !== undefined && meanErrorAccepted > 0
      ? meanErrorRefused / meanErrorAccepted
      : undefined;
  const refusalRate = supported.length === 0 ? 0 : refused.length / supported.length;

  let verdict: GateStrengthVerdict;
  let message: string;
  const pct = (x: number) => `${Math.round(x * 100)}%`;
  if (supported.length === 0) {
    verdict = "unsupported";
    message = "model reports no uncertainty, so the gate never refuses (train a gated kind such as regression-bootstrap)";
  } else if (supported.length < c.minSamples) {
    verdict = "insufficient-data";
    message = `only ${supported.length} gate-supported held-out request(s); need ≥ ${c.minSamples}`;
  } else if (refused.length === 0) {
    verdict = "silent";
    message = `gate refused none of ${supported.length} held-out requests (its value cannot be judged; lower the thresholds or hold out harder demonstrations)`;
  } else if (refusalRate > c.maxRefusalRate) {
    verdict = "over-refusing";
    message = `gate refused ${pct(refusalRate)} of held-out requests (max ${pct(c.maxRefusalRate)}); thresholds are too strict for this data`;
  } else if (lift === undefined || lift < c.minLift) {
    verdict = "uninformative";
    message =
      `gate refused ${pct(refusalRate)} but refused requests were ` +
      (lift === undefined ? "not measurably worse" : `only ${lift.toFixed(2)}× worse (min ${c.minLift}×)`) +
      " than accepted ones";
  } else {
    verdict = "useful";
    message = `gate refused ${pct(refusalRate)} of held-out requests and those were ${lift.toFixed(2)}× worse than accepted ones`;
  }
  return {
    evaluated: samples.length,
    supported: supported.length,
    refused: refused.length,
    refusalRate,
    ...(meanErrorAccepted !== undefined ? { meanErrorAccepted } : {}),
    ...(meanErrorRefused !== undefined ? { meanErrorRefused } : {}),
    ...(lift !== undefined ? { lift } : {}),
    reasonCounts,
    verdict,
    message,
  };
}

/** Linear-interpolated quantile of a non-empty sorted array. */
function quantile(sorted: number[], q: number): number {
  const pos = (sorted.length - 1) * Math.min(1, Math.max(0, q));
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (pos - lo);
}

/**
 * Thresholds that would refuse ≈ `target` of the supported samples: each
 * metric's (1 − target/3) quantile, so the three checks together land near the
 * target. A metric that never exceeds 0 keeps the current threshold (the gate
 * requires positive thresholds). Undefined when fewer than `minSamples` are supported.
 */
export function suggestGateThresholds(
  samples: readonly GateHeldOutSample[],
  current: GateThresholds,
  target: number,
  criteria: Partial<Criteria> = {},
): GateThresholdSuggestion | undefined {
  const supported = samples.filter((s) => s.supported);
  const minSamples = Math.max(1, Math.floor(positive(criteria.minSamples, DEFAULT_GATE_MIN_SAMPLES)));
  if (supported.length < minSamples) return undefined;
  const q = 1 - target / 3;
  const pick = (values: Array<number | undefined>, fallback: number): number => {
    const finite = values.filter((v): v is number => v !== undefined && Number.isFinite(v)).sort((a, b) => a - b);
    if (finite.length === 0) return fallback;
    const value = quantile(finite, q);
    return value > 0 ? round(value) : fallback;
  };
  const thresholds: GateThresholds = {
    maxSpreadRatio: pick(supported.map((s) => s.spreadRatio), current.maxSpreadRatio),
    maxExtrapolation: pick(supported.map((s) => s.extrapolation), current.maxExtrapolation),
    maxNovelty: pick(supported.map((s) => s.novelty), current.maxNovelty),
  };
  return { targetRefusalRate: target, thresholds, projected: summarizeGateSamples(samples, thresholds, criteria) };
}

const round = (x: number) => Math.round(x * 1000) / 1000;

export function measureGateStrength(
  candidate: MovementCandidate,
  allEpisodes: MovementEpisode[],
  options: GateStrengthOptions = {},
): GateStrengthReport {
  const labelFilter = options.labels && options.labels.length > 0 ? new Set(options.labels) : undefined;
  const episodes = labelFilter ? allEpisodes.filter((e) => labelFilter.has(e.label)) : allEpisodes;
  const thresholds = resolveGateThresholds(options);
  const criteria: Partial<Criteria> = {
    ...(options.maxRefusalRate !== undefined ? { maxRefusalRate: options.maxRefusalRate } : {}),
    ...(options.minLift !== undefined ? { minLift: options.minLift } : {}),
    ...(options.minSamples !== undefined ? { minSamples: options.minSamples } : {}),
  };
  const target = Math.min(0.9, positive(options.targetRefusalRate, DEFAULT_GATE_TARGET_REFUSAL_RATE));

  const labelCounts = new Map<string, number>();
  for (const e of episodes) labelCounts.set(e.label, (labelCounts.get(e.label) ?? 0) + 1);
  const largest = Math.max(0, ...labelCounts.values());
  const folds = Math.min(Math.max(2, Math.floor(options.folds ?? 5)), largest);

  const samples: GateHeldOutSample[] = [];
  let kind = candidate.create().kind;
  if (folds >= 2) {
    const assignment = assignMovementFolds(episodes, folds);
    for (let fold = 0; fold < folds; fold += 1) {
      const train = episodes.filter((e) => assignment.get(e.id) !== fold);
      const heldOut = episodes.filter((e) => assignment.get(e.id) === fold);
      if (train.length === 0 || heldOut.length === 0) continue;
      const model = candidate.create();
      kind = model.kind;
      model.train(train);
      const labels = new Set(model.labels());
      for (const episode of heldOut) {
        const anchors = pointerAnchors(episode);
        if (!anchors || !labels.has(episode.label)) continue;
        const scored = evaluateMovementModel(model, [episode]).perEpisode[0];
        if (!scored) continue;
        const u = movementUncertainty(model, { label: episode.label, ...anchors, screen: episode.screen });
        const sample: GateHeldOutSample = {
          id: episode.id,
          label: episode.label,
          fold,
          errorPx: scored.errorPx,
          normalizedError: scored.normalizedError,
          supported: u !== undefined,
          ...(u?.spreadRatio !== undefined ? { spreadRatio: u.spreadRatio } : {}),
          ...(u ? { extrapolation: u.extrapolation } : {}),
          ...(u?.novelty !== undefined ? { novelty: u.novelty } : {}),
          reasons: [],
        };
        sample.reasons = gateRefusalReasons(sample, thresholds);
        samples.push(sample);
      }
    }
  }

  const overall = summarizeGateSamples(samples, thresholds, criteria);
  const perLabel: Record<string, GateStrengthStats> = {};
  for (const label of [...new Set(samples.map((s) => s.label))].sort()) {
    perLabel[label] = summarizeGateSamples(
      samples.filter((s) => s.label === label),
      thresholds,
      criteria,
    );
  }
  const suggested = suggestGateThresholds(samples, thresholds, target, criteria);
  const report: GateStrengthReport = {
    candidate: candidate.name,
    kind,
    folds: folds >= 2 ? folds : 0,
    thresholds,
    overall,
    perLabel,
    ...(suggested ? { suggested } : {}),
    samples,
    message: "",
  };
  report.message = describeGateStrength(report);
  return report;
}

export function describeGateStrength(report: GateStrengthReport): string {
  if (report.folds === 0) return `${report.candidate}: not enough demonstrations to cross-validate the confidence gate`;
  const lines = [`${report.candidate} (${report.kind}), ${report.folds}-fold: ${report.overall.verdict} — ${report.overall.message}`];
  for (const [label, stats] of Object.entries(report.perLabel)) lines.push(`  ${label}: ${stats.verdict} — ${stats.message}`);
  const s = report.suggested;
  if (s && report.overall.verdict !== "unsupported") {
    const t = s.thresholds;
    lines.push(
      `  suggested for ~${Math.round(s.targetRefusalRate * 100)}% refusals: maxSpreadRatio ${t.maxSpreadRatio}, ` +
        `maxExtrapolation ${t.maxExtrapolation}, maxNovelty ${t.maxNovelty} → ${s.projected.verdict}` +
        (s.projected.lift !== undefined ? ` (lift ${s.projected.lift.toFixed(2)}×)` : ""),
    );
  }
  return lines.join("\n");
}

/**
 * Compact gate-strength summary persisted in a promotion record
 * (`MovementPromotionRecord.gate`), so `movement.models.get` shows whether the
 * promoted model's safety gate is actually informative.
 */
export type PromotionGateLabelStats = Pick<GateStrengthStats, "supported" | "refused" | "refusalRate" | "lift" | "verdict">;

export type PromotionGateSummary = {
  candidate: string;
  kind: string;
  folds: number;
  thresholds: GateThresholds;
  overall: Omit<GateStrengthStats, "message">;
  perLabel: Record<string, PromotionGateLabelStats>;
  suggested?: { thresholds: GateThresholds; verdict: GateStrengthVerdict; refusalRate: number; lift?: number };
  /** Overall verdict of the previous promotion record's gate, when it recorded one. */
  previousVerdict?: GateStrengthVerdict;
  /** The previous gate was `useful` and this one is measurably not (see `gateWeakened`). */
  weakened: boolean;
  message: string;
};

/** Verdicts that mean "the gate no longer protects replay" when they replace a `useful` gate. */
const WEAK_VERDICTS: ReadonlySet<GateStrengthVerdict> = new Set(["unsupported", "silent", "over-refusing", "uninformative"]);

/**
 * True when a promotion replaces a `useful` gate with one that is unsupported,
 * silent, over-refusing or uninformative. `insufficient-data` is not counted:
 * it says nothing about the new gate.
 */
export function gateWeakened(previous: GateStrengthVerdict | undefined, next: GateStrengthVerdict): boolean {
  return previous === "useful" && WEAK_VERDICTS.has(next);
}

export function summarizeGateForPromotion(
  report: GateStrengthReport,
  previousVerdict?: GateStrengthVerdict,
): PromotionGateSummary {
  const { message: _overallMessage, ...overall } = report.overall;
  const perLabel: Record<string, PromotionGateLabelStats> = {};
  for (const [label, stats] of Object.entries(report.perLabel)) {
    perLabel[label] = {
      supported: stats.supported,
      refused: stats.refused,
      refusalRate: stats.refusalRate,
      ...(stats.lift !== undefined ? { lift: stats.lift } : {}),
      verdict: stats.verdict,
    };
  }
  const weakened = gateWeakened(previousVerdict, report.overall.verdict);
  const s = report.suggested;
  const base = `confidence gate ${report.overall.verdict}`;
  const message = weakened
    ? `WARNING: ${base} replaces a useful gate (${report.overall.message})`
    : report.overall.verdict === "useful"
      ? `${base} (${report.overall.message})`
      : `${base}`;
  return {
    candidate: report.candidate,
    kind: report.kind,
    folds: report.folds,
    thresholds: report.thresholds,
    overall,
    perLabel,
    ...(s
      ? {
          suggested: {
            thresholds: s.thresholds,
            verdict: s.projected.verdict,
            refusalRate: s.projected.refusalRate,
            ...(s.projected.lift !== undefined ? { lift: s.projected.lift } : {}),
          },
        }
      : {}),
    ...(previousVerdict ? { previousVerdict } : {}),
    weakened,
    message,
  };
}
