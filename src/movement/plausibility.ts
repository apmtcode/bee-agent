import { MOVEMENT_DATASET_VERSION, isPointerEvent, type MovementEpisode } from "./events.js";

/**
 * Offline human-plausibility check for movement episodes.
 *
 * `GovernedActuator` bounds what reaches the OS *online* (rate, speed, region).
 * This module complements it *offline*: before a generated episode is replayed,
 * its kinematic profile is compared with the distribution of the human
 * demonstrations it was learned from. Model bugs (teleports, robotic constant
 * velocity, wild detours, absurd sampling rates) are refused before any input
 * is produced.
 *
 * Statistics are robust (median + MAD) so a few odd demonstrations in the
 * training set do not widen the acceptance band.
 */

export const PLAUSIBILITY_FEATURES = [
  /** Peak pointer speed, px/ms. Scales with distance, so tolerance is generous. */
  "peakSpeed",
  /** Peak / mean speed. Minimum-jerk human reaches sit near ~1.9; robots near 1. */
  "peakToMeanSpeed",
  /** Straight chord / travelled path, 0..1. */
  "pathEfficiency",
  /** Fraction of the movement's duration at which peak speed occurs, 0..1. */
  "timeToPeak",
  /** Pointer samples per second. */
  "sampleRateHz",
] as const;

export type PlausibilityFeature = (typeof PLAUSIBILITY_FEATURES)[number];

export type EpisodeKinematics = {
  features: Partial<Record<PlausibilityFeature, number>>;
  /** Largest pointer displacement that happened with zero elapsed time, px. */
  maxZeroTimeJumpPx: number;
  /** Pointer events outside the episode's screen. */
  offScreenEvents: number;
  /** True when timestamps ever decrease. */
  timeReversed: boolean;
};

export type FeatureStats = { median: number; mad: number; samples: number };

export type LabelPlausibilityProfile = {
  label: string;
  demonstrations: number;
  features: Partial<Record<PlausibilityFeature, FeatureStats>>;
};

export type PlausibilityProfile = {
  kind: "movement-plausibility";
  version: typeof MOVEMENT_DATASET_VERSION;
  labels: LabelPlausibilityProfile[];
};

export type FitPlausibilityOptions = {
  /** Labels with fewer demonstrations are not profiled. Default 3. */
  minDemonstrations?: number;
};

export type AssessPlausibilityOptions = {
  /** Max robust z-score (|x - median| / scaled MAD) per feature. Default 6. */
  maxScore?: number;
  /** Per-feature overrides of `maxScore`. */
  featureMaxScore?: Partial<Record<PlausibilityFeature, number>>;
  /** Features to skip (e.g. `peakSpeed` when retargeting far beyond training distances). */
  ignore?: PlausibilityFeature[];
  /** Treat a label with no profile as plausible (kinematic vetoes still apply). Default false. */
  allowUnknownLabel?: boolean;
  /** Zero-time pointer jumps above this many px are a hard veto. Default 2. */
  maxZeroTimeJumpPx?: number;
  /** Relative floor on the spread, as a fraction of |median|. Default 0.05. */
  relativeSpreadFloor?: number;
};

export type PlausibilityAssessment = {
  plausible: boolean;
  label: string;
  /** Robust z-score per assessed feature. */
  scores: Partial<Record<PlausibilityFeature, number>>;
  worst?: { feature: PlausibilityFeature; score: number };
  reasons: string[];
  kinematics: EpisodeKinematics;
};

export class ImplausibleEpisodeError extends Error {
  constructor(readonly assessment: PlausibilityAssessment) {
    super(`implausible movement episode (${assessment.label}): ${assessment.reasons.join("; ")}`);
    this.name = "ImplausibleEpisodeError";
  }
}

const MAD_SCALE = 1.4826;
const ABSOLUTE_SPREAD_FLOOR = 1e-6;

/** Extract kinematic features from an episode's pointer stream. */
export function episodeKinematics(episode: MovementEpisode): EpisodeKinematics {
  const pointer = episode.events.filter(isPointerEvent);
  let timeReversed = false;
  let lastT = -Infinity;
  for (const event of episode.events) {
    if (event.t < lastT) timeReversed = true;
    lastT = event.t;
  }
  let offScreenEvents = 0;
  for (const p of pointer) {
    if (p.x < 0 || p.y < 0 || p.x > episode.screen.width || p.y > episode.screen.height) offScreenEvents += 1;
  }

  const features: EpisodeKinematics["features"] = {};
  let maxZeroTimeJumpPx = 0;
  let pathLength = 0;
  let peakSpeed = 0;
  let peakAt = 0;
  for (let i = 1; i < pointer.length; i += 1) {
    const a = pointer[i - 1]!;
    const b = pointer[i]!;
    const dist = Math.hypot(b.x - a.x, b.y - a.y);
    const dt = b.t - a.t;
    pathLength += dist;
    if (dt <= 0) {
      maxZeroTimeJumpPx = Math.max(maxZeroTimeJumpPx, dist);
      continue;
    }
    const speed = dist / dt;
    if (speed > peakSpeed) {
      peakSpeed = speed;
      peakAt = (a.t + b.t) / 2;
    }
  }

  if (pointer.length >= 3) {
    const first = pointer[0]!;
    const last = pointer[pointer.length - 1]!;
    const duration = last.t - first.t;
    const chord = Math.hypot(last.x - first.x, last.y - first.y);
    if (duration > 0) {
      features.sampleRateHz = ((pointer.length - 1) / duration) * 1000;
      if (pathLength > 0 && peakSpeed > 0) {
        const meanSpeed = pathLength / duration;
        features.peakSpeed = peakSpeed;
        features.peakToMeanSpeed = peakSpeed / meanSpeed;
        features.timeToPeak = (peakAt - first.t) / duration;
      }
    }
    if (pathLength > 0) features.pathEfficiency = Math.min(1, chord / pathLength);
  }
  return { features, maxZeroTimeJumpPx, offScreenEvents, timeReversed };
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1]! + sorted[mid]!) / 2 : sorted[mid]!;
}

/** Fit a per-label robust kinematic profile from (human) demonstrations. */
export function fitPlausibilityProfile(
  episodes: MovementEpisode[],
  options: FitPlausibilityOptions = {},
): PlausibilityProfile {
  const minDemonstrations = Math.max(1, options.minDemonstrations ?? 3);
  const byLabel = new Map<string, EpisodeKinematics[]>();
  for (const episode of episodes) {
    const group = byLabel.get(episode.label) ?? [];
    group.push(episodeKinematics(episode));
    byLabel.set(episode.label, group);
  }
  const labels: LabelPlausibilityProfile[] = [];
  for (const [label, group] of [...byLabel.entries()].sort(([a], [b]) => a.localeCompare(b))) {
    if (group.length < minDemonstrations) continue;
    const features: LabelPlausibilityProfile["features"] = {};
    for (const feature of PLAUSIBILITY_FEATURES) {
      const values = group.map((k) => k.features[feature]).filter((v): v is number => v !== undefined);
      if (values.length < minDemonstrations) continue;
      const m = median(values);
      features[feature] = { median: m, mad: median(values.map((v) => Math.abs(v - m))), samples: values.length };
    }
    labels.push({ label, demonstrations: group.length, features });
  }
  return { kind: "movement-plausibility", version: MOVEMENT_DATASET_VERSION, labels };
}

/** Score an episode (typically model output) against the profile of its label. */
export function assessPlausibility(
  profile: PlausibilityProfile,
  episode: MovementEpisode,
  options: AssessPlausibilityOptions = {},
): PlausibilityAssessment {
  const maxScore = options.maxScore ?? 6;
  const maxJump = options.maxZeroTimeJumpPx ?? 2;
  const relFloor = options.relativeSpreadFloor ?? 0.05;
  const ignore = new Set(options.ignore ?? []);
  const kinematics = episodeKinematics(episode);
  const reasons: string[] = [];
  const scores: PlausibilityAssessment["scores"] = {};
  let worst: PlausibilityAssessment["worst"];

  if (kinematics.timeReversed) reasons.push("timestamps go backwards");
  if (kinematics.maxZeroTimeJumpPx > maxJump) {
    reasons.push(`pointer teleports ${kinematics.maxZeroTimeJumpPx.toFixed(1)}px in zero time`);
  }
  if (kinematics.offScreenEvents > 0) reasons.push(`${kinematics.offScreenEvents} pointer event(s) off screen`);

  const labelProfile = profile.labels.find((l) => l.label === episode.label);
  if (!labelProfile) {
    if (!options.allowUnknownLabel) reasons.push(`no plausibility profile for label "${episode.label}"`);
  } else {
    for (const feature of PLAUSIBILITY_FEATURES) {
      if (ignore.has(feature)) continue;
      const stats = labelProfile.features[feature];
      const value = kinematics.features[feature];
      if (!stats) continue;
      if (value === undefined) {
        reasons.push(`missing ${feature} (demonstrations have it)`);
        continue;
      }
      const spread = Math.max(stats.mad * MAD_SCALE, Math.abs(stats.median) * relFloor, ABSOLUTE_SPREAD_FLOOR);
      const score = Math.abs(value - stats.median) / spread;
      scores[feature] = score;
      if (!worst || score > worst.score) worst = { feature, score };
      const limit = options.featureMaxScore?.[feature] ?? maxScore;
      if (score > limit) {
        reasons.push(
          `${feature}=${value.toFixed(3)} is ${score.toFixed(1)} robust SDs from demonstrations (median ${stats.median.toFixed(3)}, limit ${limit})`,
        );
      }
    }
  }
  return { plausible: reasons.length === 0, label: episode.label, scores, worst, reasons, kinematics };
}

/** Throws `ImplausibleEpisodeError` unless the episode passes; returns the assessment otherwise. */
export function assertPlausible(
  profile: PlausibilityProfile,
  episode: MovementEpisode,
  options?: AssessPlausibilityOptions,
): PlausibilityAssessment {
  const assessment = assessPlausibility(profile, episode, options);
  if (!assessment.plausible) throw new ImplausibleEpisodeError(assessment);
  return assessment;
}

/** Validate a deserialized profile (e.g. loaded from the movement store's models dir). */
export function parsePlausibilityProfile(value: unknown): PlausibilityProfile {
  const v = value as Partial<PlausibilityProfile> | null;
  if (!v || v.kind !== "movement-plausibility" || v.version !== MOVEMENT_DATASET_VERSION || !Array.isArray(v.labels)) {
    throw new Error("not a movement plausibility profile");
  }
  for (const label of v.labels) {
    if (!label || typeof label.label !== "string" || typeof label.features !== "object" || !label.features) {
      throw new Error("invalid plausibility profile label entry");
    }
    for (const [name, stats] of Object.entries(label.features)) {
      if (!(PLAUSIBILITY_FEATURES as readonly string[]).includes(name)) {
        throw new Error(`unknown plausibility feature: ${name}`);
      }
      const s = stats as FeatureStats;
      if (!Number.isFinite(s?.median) || !Number.isFinite(s?.mad) || s.mad < 0) {
        throw new Error(`invalid stats for feature ${name}`);
      }
    }
  }
  return v as PlausibilityProfile;
}
