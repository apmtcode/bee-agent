import type { MovementConfidence } from "./confidence.js";
import type { Point } from "./events.js";
import { gateRefusalReasons, type GateRefusalReason, type GateThresholds, type PromotionGateSummary } from "./gate-strength.js";

/**
 * Live-vs-CV refusal drift.
 *
 * At promotion time `movement.train` cross-validates the winner's confidence
 * gate and persists, per label, the fraction of held-out demonstrations the
 * gate would refuse (`record.gate.perLabel[label].refusalRate`). That is the
 * refusal rate to expect while live requests look like the demonstrations.
 *
 * This module keeps a small rolling window of *live* gate outcomes per label
 * (every model `movement.generate` / `movement.replay` the gate could assess),
 * re-classified at the promotion record's own thresholds so per-request
 * threshold overrides don't skew the comparison, and runs a one-sided exact
 * binomial test of the live refusal count against the CV rate. A live rate far
 * above CV means requests have moved out of the demonstrated distribution:
 * the operator should record demonstrations covering them
 * (`movement.plan { coverage: true, labels: [label] }`).
 *
 * Windows are bound to the promotion record (`createdAt`): a retrain starts
 * them over, because the new model has a new CV baseline.
 */

export type GateDriftOptions = {
  /** Outcomes kept per label. Default 50. */
  windowSize?: number;
  /** Fewer live outcomes than this → `insufficient-data`. Default 10. */
  minSamples?: number;
  /** One-sided significance level. Default 0.01. */
  alpha?: number;
  /** Live rate must exceed CV by at least this much (absolute). Default 0.1. */
  minExcess?: number;
  /** Floor on the CV baseline (a CV rate of 0 would make any refusal "significant"). Default 0.02. */
  minBaselineRate?: number;
};

export type GateDriftOutcome = {
  at: string;
  refused: boolean;
  reasons: GateRefusalReason[];
  /**
   * Refused outcomes only: the requested drag (end − start, px) when the
   * request carried both points. Lets `movement.plan { coverage: true }`
   * prioritise coverage gaps where users were actually refused.
   */
  request?: { dx: number; dy: number };
};

/** A refused live request's drag vector (end − start, px). */
export type LiveRefusalVector = { dx: number; dy: number };

export type GateDriftLabelWindow = {
  outcomes: GateDriftOutcome[];
  /** Set when drift was reported; cleared once the window is no longer drifting. */
  alertedAt?: string;
};

export type GateDriftLedger = {
  version: 1;
  model: string;
  /** `createdAt` of the promotion record the windows were collected under. */
  promotionCreatedAt: string;
  labels: Record<string, GateDriftLabelWindow>;
};

export type GateDriftVerdict = "drift" | "stable" | "insufficient-data" | "no-baseline";

export type GateDriftReport = {
  model: string;
  label: string;
  verdict: GateDriftVerdict;
  /** Live outcomes in the window. */
  samples: number;
  refused: number;
  liveRate: number;
  /** Cross-validated refusal rate from the promotion record (absent without a baseline). */
  cvRate?: number;
  /** Baseline actually tested against (`max(cvRate, minBaselineRate)`). */
  baselineRate?: number;
  /** P(X ≥ refused | samples, baselineRate). */
  pValue?: number;
  /** Most common refusal reasons in the window. */
  reasons: Partial<Record<GateRefusalReason, number>>;
  /** Thresholds the window was classified at (the promotion record's). */
  thresholds?: GateThresholds;
  /** True on the first report of this drift episode (not on repeats). */
  newlyDetected?: boolean;
  /** Drift only: the call that plans demonstrations closing the gap. */
  suggestedPlan?: { method: "movement.plan"; params: { model: string; labels: string[]; coverage: true } };
  message: string;
};

export const DEFAULT_GATE_DRIFT_WINDOW = 50;
export const DEFAULT_GATE_DRIFT_MIN_SAMPLES = 10;
export const DEFAULT_GATE_DRIFT_ALPHA = 0.01;
export const DEFAULT_GATE_DRIFT_MIN_EXCESS = 0.1;
export const DEFAULT_GATE_DRIFT_MIN_BASELINE = 0.02;

type Resolved = Required<GateDriftOptions>;

function resolve(options: GateDriftOptions): Resolved {
  const pos = (v: number | undefined, d: number) => (v !== undefined && Number.isFinite(v) && v > 0 ? v : d);
  return {
    windowSize: Math.max(1, Math.floor(pos(options.windowSize, DEFAULT_GATE_DRIFT_WINDOW))),
    minSamples: Math.max(1, Math.floor(pos(options.minSamples, DEFAULT_GATE_DRIFT_MIN_SAMPLES))),
    alpha: Math.min(0.5, pos(options.alpha, DEFAULT_GATE_DRIFT_ALPHA)),
    minExcess: options.minExcess !== undefined && options.minExcess >= 0 ? options.minExcess : DEFAULT_GATE_DRIFT_MIN_EXCESS,
    minBaselineRate: Math.min(0.99, pos(options.minBaselineRate, DEFAULT_GATE_DRIFT_MIN_BASELINE)),
  };
}

/** Exact one-sided binomial tail P(X ≥ k) for X ~ Bin(n, p), summed in log space. */
export function binomialUpperTail(n: number, k: number, p: number): number {
  if (!Number.isInteger(n) || n < 0 || !Number.isInteger(k)) throw new RangeError("n and k must be integers, n ≥ 0");
  if (k <= 0) return 1;
  if (k > n) return 0;
  if (p <= 0) return 0;
  if (p >= 1) return 1;
  const logP = Math.log(p);
  const logQ = Math.log1p(-p);
  // log C(n, k) by summation (n is a small window size).
  let logChoose = 0;
  for (let i = 1; i <= k; i += 1) logChoose += Math.log(n - k + i) - Math.log(i);
  let total = 0;
  let logTerm = logChoose + k * logP + (n - k) * logQ;
  for (let i = k; i <= n; i += 1) {
    total += Math.exp(logTerm);
    // C(n, i+1) / C(n, i) = (n - i) / (i + 1)
    logTerm += Math.log(n - i) - Math.log(i + 1) + logP - logQ;
  }
  return Math.min(1, total);
}

export function emptyGateDriftLedger(model: string, promotionCreatedAt: string): GateDriftLedger {
  return { version: 1, model, promotionCreatedAt, labels: {} };
}

/** Parse a stored ledger; anything malformed yields `undefined` (start over). */
export function parseGateDriftLedger(data: unknown, model: string): GateDriftLedger | undefined {
  if (typeof data !== "object" || data === null) return undefined;
  const d = data as Partial<GateDriftLedger>;
  if (d.version !== 1 || d.model !== model || typeof d.promotionCreatedAt !== "string") return undefined;
  if (typeof d.labels !== "object" || d.labels === null) return undefined;
  const labels: Record<string, GateDriftLabelWindow> = {};
  for (const [label, w] of Object.entries(d.labels)) {
    if (!w || !Array.isArray(w.outcomes)) continue;
    const outcomes = w.outcomes
      .filter(
        (o): o is GateDriftOutcome => !!o && typeof o.at === "string" && typeof o.refused === "boolean" && Array.isArray(o.reasons),
      )
      .map((o) => {
        const { request, ...rest } = o;
        return o.refused && isVector(request) ? { ...rest, request: { dx: request.dx, dy: request.dy } } : rest;
      });
    labels[label] = { outcomes, ...(typeof w.alertedAt === "string" ? { alertedAt: w.alertedAt } : {}) };
  }
  return { version: 1, model, promotionCreatedAt: d.promotionCreatedAt, labels };
}

/**
 * Classify a live confidence verdict at the promotion record's thresholds.
 * Returns undefined when the gate could not assess the request (no baseline to compare).
 */
export function classifyLiveOutcome(
  confidence: MovementConfidence,
  thresholds: GateThresholds,
  at: string,
  request?: { start?: Point; end?: Point },
): GateDriftOutcome | undefined {
  const u = confidence.uncertainty;
  if (!confidence.supported || !u) return undefined;
  const reasons = gateRefusalReasons(
    {
      supported: true,
      extrapolation: u.extrapolation,
      ...(u.spreadRatio !== undefined ? { spreadRatio: u.spreadRatio } : {}),
      ...(u.novelty !== undefined ? { novelty: u.novelty } : {}),
    },
    thresholds,
  );
  const refused = reasons.length > 0;
  const vector =
    refused && request?.start && request.end
      ? { dx: request.end.x - request.start.x, dy: request.end.y - request.start.y }
      : undefined;
  return { at, refused, reasons, ...(vector && isVector(vector) ? { request: vector } : {}) };
}

function isVector(v: unknown): v is LiveRefusalVector {
  if (typeof v !== "object" || v === null) return false;
  const { dx, dy } = v as { dx?: unknown; dy?: unknown };
  return typeof dx === "number" && typeof dy === "number" && Number.isFinite(dx) && Number.isFinite(dy);
}

/**
 * Drag vectors of the refused live requests in each label's window (labels
 * with none are omitted). Feed to `planDemonstrations({ liveRefusals })`.
 */
export function liveRefusalVectors(ledger: GateDriftLedger, labels?: readonly string[]): Array<{ label: string; vectors: LiveRefusalVector[] }> {
  const out: Array<{ label: string; vectors: LiveRefusalVector[] }> = [];
  for (const label of Object.keys(ledger.labels).sort()) {
    if (labels && !labels.includes(label)) continue;
    const vectors = ledger.labels[label]!.outcomes.flatMap((o) => (o.refused && o.request ? [o.request] : []));
    if (vectors.length > 0) out.push({ label, vectors });
  }
  return out;
}

/** Append an outcome to `label`'s window (mutates and returns the ledger), keeping the last `windowSize`. */
export function appendGateOutcome(
  ledger: GateDriftLedger,
  label: string,
  outcome: GateDriftOutcome,
  options: GateDriftOptions = {},
): GateDriftLedger {
  const { windowSize } = resolve(options);
  const window = (ledger.labels[label] ??= { outcomes: [] });
  window.outcomes.push(outcome);
  if (window.outcomes.length > windowSize) window.outcomes.splice(0, window.outcomes.length - windowSize);
  return ledger;
}

const pct = (x: number) => `${(x * 100).toFixed(0)}%`;

/**
 * Test `label`'s live window against the promotion record's CV refusal rate.
 * Pure: does not touch `alertedAt` (see `markGateDriftAlert`).
 */
export function assessGateDrift(
  ledger: GateDriftLedger,
  label: string,
  gate: PromotionGateSummary | undefined,
  options: GateDriftOptions = {},
): GateDriftReport {
  const o = resolve(options);
  const outcomes = ledger.labels[label]?.outcomes ?? [];
  const samples = outcomes.length;
  const refused = outcomes.filter((x) => x.refused).length;
  const liveRate = samples === 0 ? 0 : refused / samples;
  const reasons: Partial<Record<GateRefusalReason, number>> = {};
  for (const x of outcomes) for (const r of x.reasons) reasons[r] = (reasons[r] ?? 0) + 1;
  const base = { model: ledger.model, label, samples, refused, liveRate, reasons };
  const stats = gate?.perLabel[label];
  if (!gate || !stats || stats.supported === 0) {
    return {
      ...base,
      verdict: "no-baseline",
      message: `${label}: no cross-validated gate baseline in the promotion record (retrain with gateStrength on)`,
    };
  }
  const cvRate = stats.refusalRate;
  const baselineRate = Math.min(0.99, Math.max(cvRate, o.minBaselineRate));
  const withBaseline = { ...base, cvRate, baselineRate, thresholds: gate.thresholds };
  if (samples < o.minSamples) {
    return {
      ...withBaseline,
      verdict: "insufficient-data",
      message: `${label}: ${samples}/${o.minSamples} live gate outcomes so far (live ${pct(liveRate)} vs CV ${pct(cvRate)})`,
    };
  }
  const pValue = binomialUpperTail(samples, refused, baselineRate);
  const drift = pValue < o.alpha && liveRate - cvRate >= o.minExcess;
  if (!drift) {
    return {
      ...withBaseline,
      pValue,
      verdict: "stable",
      message: `${label}: live refusal rate ${pct(liveRate)} over ${samples} requests is consistent with CV ${pct(cvRate)}`,
    };
  }
  const top = Object.entries(reasons)
    .sort((a, b) => b[1] - a[1])
    .map(([r, n]) => `${r} ×${n}`)
    .join(", ");
  return {
    ...withBaseline,
    pValue,
    verdict: "drift",
    suggestedPlan: { method: "movement.plan", params: { model: ledger.model, labels: [label], coverage: true } },
    message:
      `${label}: live refusal rate ${pct(liveRate)} (${refused}/${samples}) far above CV ${pct(cvRate)} ` +
      `(p=${pValue.toExponential(1)}${top ? `; ${top}` : ""}) — live requests have drifted outside the demonstrations; ` +
      `run movement.plan { coverage: true, labels: ["${label}"] }`,
  };
}

/**
 * Update `label`'s alert state from a report: the first drift report of an
 * episode is `newlyDetected` and stamps `alertedAt`; any non-drift verdict
 * clears it so a later relapse alerts again. Mutates the ledger.
 */
export function markGateDriftAlert(ledger: GateDriftLedger, report: GateDriftReport, at: string): GateDriftReport {
  const window = ledger.labels[report.label];
  if (!window) return report;
  if (report.verdict !== "drift") {
    delete window.alertedAt;
    return report;
  }
  const newlyDetected = window.alertedAt === undefined;
  if (newlyDetected) window.alertedAt = at;
  return { ...report, newlyDetected };
}
