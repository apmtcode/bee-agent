import { isPointerEvent, pointerAnchors, type MovementEpisode, type MovementEvent } from "./events.js";
import type { MovementGenerateRequest, MovementModel } from "./model.js";
import {
  assessPlausibility,
  type AssessPlausibilityOptions,
  type PlausibilityAssessment,
  type PlausibilityFeature,
  type PlausibilityProfile,
} from "./plausibility.js";
import { seededRandom } from "./source.js";

/**
 * Plausibility-guided rejection sampling.
 *
 * The plausibility gate (`plausibility.ts`) can only say "no". This module
 * turns a "no" into a retry: the model's output is perturbed with small,
 * seeded, human-shaped variations (a monotone time warp that reshapes the
 * speed profile, a perpendicular path bow, a duration jitter) and each
 * candidate is re-assessed. The first candidate that passes is returned; if
 * none passes within the attempt budget, `NoPlausibleCandidateError` carries
 * every assessment so callers can see why.
 *
 * Perturbations never move a movement's endpoints, never reorder events, and
 * keep pointer coordinates on screen, so the hard vetoes (teleports, reversed
 * time, off-screen input) are not something the sampler can "learn around".
 */

export type EpisodePerturbation = {
  /** Coefficient of the sin(πp) time-warp term: skews the speed peak earlier (<0) or later (>0). */
  skew: number;
  /** Coefficient of the sin(2πp) time-warp term: sharpens (>0) or flattens (<0) the speed peak. */
  peak: number;
  /** Perpendicular bow, as a fraction of the start→end chord. */
  bow: number;
  /** Multiplier on the episode's duration. */
  durationScale: number;
};

export type PerturbationRanges = {
  /** Max |skew|. Default 0.3. */
  skew?: number;
  /** Max |peak|. Default 0.6. */
  peak?: number;
  /** Max |bow|. Default 0.08. */
  bow?: number;
  /** Max relative duration change. Default 0.15. */
  duration?: number;
};

/** Keeps the warp derivative 1 + skew·cos(πp) + peak·cos(2πp) strictly positive. */
const MAX_WARP_MAGNITUDE = 0.9;

/** Draw a perturbation from `ranges` using a seeded PRNG. Deterministic per seed. */
export function samplePerturbation(seed: number, ranges: PerturbationRanges = {}): EpisodePerturbation {
  const random = seededRandom(seed);
  const symmetric = (max: number) => (random() * 2 - 1) * max;
  let skew = symmetric(ranges.skew ?? 0.3);
  let peak = symmetric(ranges.peak ?? 0.6);
  const magnitude = Math.abs(skew) + Math.abs(peak);
  if (magnitude > MAX_WARP_MAGNITUDE) {
    skew *= MAX_WARP_MAGNITUDE / magnitude;
    peak *= MAX_WARP_MAGNITUDE / magnitude;
  }
  const bow = symmetric(ranges.bow ?? 0.08);
  const durationScale = 1 + symmetric(ranges.duration ?? 0.15);
  return { skew, peak, bow, durationScale };
}

/** Monotone warp of normalized time, w(0)=0, w(1)=1. */
function warp(p: number, skew: number, peak: number): number {
  return p + (skew * Math.sin(Math.PI * p)) / Math.PI + (peak * Math.sin(2 * Math.PI * p)) / (2 * Math.PI);
}

/**
 * Apply a perturbation to an episode. Endpoints, event order, and non-pointer
 * payloads are preserved; pointer coordinates are clamped to the screen.
 */
export function perturbEpisode(episode: MovementEpisode, perturbation: EpisodePerturbation): MovementEpisode {
  const { skew, peak, bow, durationScale } = perturbation;
  if (Math.abs(skew) + Math.abs(peak) >= 1) {
    throw new Error("time-warp coefficients must satisfy |skew| + |peak| < 1 to stay monotone");
  }
  if (!(durationScale > 0)) throw new Error("durationScale must be positive");
  const times = episode.events.map((e) => e.t);
  const t0 = times.length > 0 ? Math.min(...times) : 0;
  const span = times.length > 0 ? Math.max(...times) - t0 : 0;
  const anchors = pointerAnchors(episode);
  const dx = anchors ? anchors.end.x - anchors.start.x : 0;
  const dy = anchors ? anchors.end.y - anchors.start.y : 0;
  const chord = Math.hypot(dx, dy);
  // Unit normal to the chord; in-place movements get no bow.
  const nx = chord > 4 ? -dy / chord : 0;
  const ny = chord > 4 ? dx / chord : 0;
  const clamp = (v: number, max: number) => Math.min(Math.max(v, 0), Math.max(0, max - 1));

  const events = episode.events.map((event): MovementEvent => {
    const p = span > 0 ? (event.t - t0) / span : 0;
    const t = t0 + warp(p, skew, peak) * span * durationScale;
    if (!isPointerEvent(event)) return { ...event, t };
    const offset = bow * chord * Math.sin(Math.PI * p);
    return {
      ...event,
      t,
      x: clamp(event.x + nx * offset, episode.screen.width),
      y: clamp(event.y + ny * offset, episode.screen.height),
    };
  });
  return { ...episode, events };
}

export type PlausibleGenerateOptions = AssessPlausibilityOptions & {
  /** Total candidates to assess, including the unperturbed model output. Default 8. */
  maxAttempts?: number;
  /** Base seed; attempt k uses seed + k. Default 1. */
  seed?: number;
  perturbation?: PerturbationRanges;
};

export type PlausibleCandidate = {
  attempt: number;
  perturbation?: EpisodePerturbation;
  plausible: boolean;
  worst?: { feature: PlausibilityFeature; score: number };
  reasons: string[];
};

export type PlausibleGenerateResult = {
  episode: MovementEpisode;
  assessment: PlausibilityAssessment;
  /** Number of candidates assessed (1 = the model's raw output passed). */
  attempts: number;
  /** Perturbation applied to the accepted candidate; undefined when the raw output passed. */
  perturbation?: EpisodePerturbation;
  candidates: PlausibleCandidate[];
};

export class NoPlausibleCandidateError extends Error {
  constructor(
    readonly label: string,
    readonly candidates: PlausibleCandidate[],
  ) {
    const best = [...candidates].sort((a, b) => (a.worst?.score ?? Infinity) - (b.worst?.score ?? Infinity))[0];
    super(
      `no plausible "${label}" movement after ${candidates.length} attempt(s)` +
        (best ? `; closest candidate: ${best.reasons.join("; ") || "n/a"}` : ""),
    );
    this.name = "NoPlausibleCandidateError";
  }
}

/** Generate, assess, and (if needed) perturb-and-retry until a candidate passes the gate. */
export function generatePlausible(
  model: MovementModel,
  profile: PlausibilityProfile,
  request: MovementGenerateRequest,
  options: PlausibleGenerateOptions = {},
): PlausibleGenerateResult {
  const maxAttempts = Math.max(1, Math.floor(options.maxAttempts ?? 8));
  const seed = options.seed ?? 1;
  const base = model.generate(request);
  const candidates: PlausibleCandidate[] = [];
  for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
    const perturbation = attempt === 0 ? undefined : samplePerturbation(seed + attempt, options.perturbation);
    const episode = perturbation ? perturbEpisode(base, perturbation) : base;
    const assessment = assessPlausibility(profile, episode, options);
    candidates.push({
      attempt,
      perturbation,
      plausible: assessment.plausible,
      worst: assessment.worst,
      reasons: assessment.reasons,
    });
    if (assessment.plausible) {
      return { episode, assessment, attempts: attempt + 1, perturbation, candidates };
    }
    // Hard vetoes on the raw output can't be fixed by perturbation; stop early.
    const k = assessment.kinematics;
    if (k.timeReversed || k.offScreenEvents > 0 || k.maxZeroTimeJumpPx > (options.maxZeroTimeJumpPx ?? 2)) break;
    if (assessment.reasons.some((r) => r.startsWith("no plausibility profile"))) break;
  }
  throw new NoPlausibleCandidateError(request.label, candidates);
}

export type PlausibilityRejectionReport = {
  requests: number;
  /** Requests whose raw model output failed the gate. */
  rawRejected: number;
  rawRejectionRate: number;
  /** Requests for which no candidate passed within the attempt budget. */
  unrecovered: number;
  /** Mean candidates assessed per request (1.0 = model always plausible first try). */
  meanAttempts: number;
};

/**
 * Model-quality metric: how often a model's raw output is rejected by the
 * gate, and how much rejection sampling it needs. Lower is better.
 */
export function measurePlausibilityRejection(
  model: MovementModel,
  profile: PlausibilityProfile,
  requests: MovementGenerateRequest[],
  options: PlausibleGenerateOptions = {},
): PlausibilityRejectionReport {
  let rawRejected = 0;
  let unrecovered = 0;
  let attempts = 0;
  for (const request of requests) {
    try {
      const result = generatePlausible(model, profile, request, options);
      attempts += result.attempts;
      if (result.attempts > 1) rawRejected += 1;
    } catch (error) {
      if (!(error instanceof NoPlausibleCandidateError)) throw error;
      attempts += error.candidates.length;
      rawRejected += 1;
      unrecovered += 1;
    }
  }
  const n = requests.length;
  return {
    requests: n,
    rawRejected,
    rawRejectionRate: n === 0 ? 0 : rawRejected / n,
    unrecovered,
    meanAttempts: n === 0 ? 0 : attempts / n,
  };
}
