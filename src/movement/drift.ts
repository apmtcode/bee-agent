import type { MovementEpisode } from "./events.js";
import { assessNewDemonstrations, type NewDemonstrationsReport } from "./compare.js";
import {
  PLAUSIBILITY_FEATURES,
  episodeKinematics,
  fitPlausibilityProfile,
  type EpisodeKinematics,
  type PlausibilityFeature,
} from "./plausibility.js";

/**
 * Session drift alarm.
 *
 * Record-stop hygiene flags new demonstrations that do not look like the
 * pre-existing ones. When *most* of a session is flagged, two very different
 * things may have happened:
 *
 *  - glitches: the outliers are scattered (some too fast, some too slow,
 *    teleports, off-screen samples) — the session is noise and should be
 *    inspected or discarded;
 *  - drift: the new demonstrations agree with *each other* but are shifted as
 *    a group (e.g. every drag is ~3× faster) — the operator is performing a
 *    different movement, which deserves its own label rather than quarantine.
 *
 * `detectSessionDrift` tells them apart per label. A feature drifts when the
 * new demonstrations' robust median sits ≥ `shiftScore` baseline spreads from
 * the baseline median, at least `minAgreement` of them lie on the same side
 * of the baseline median, and their own spread is small relative to the gap
 * (`maxCohesion`). Sessions where kinematic vetoes (teleports, reversed time,
 * off-screen samples) are common are never called drift.
 */

export type DriftVerdict = "drift" | "glitches" | "stable" | "insufficient";

export type DriftFeature = {
  feature: PlausibilityFeature;
  baselineMedian: number;
  newMedian: number;
  /** (newMedian − baselineMedian) / baseline robust spread; signed. */
  shift: number;
  /** Fraction of new demonstrations on the same side of the baseline median as `newMedian`. */
  agreement: number;
  /** New demonstrations' robust spread / |newMedian − baselineMedian| (lower = tighter cluster). */
  cohesion: number;
  /** Shifted, agreeing and cohesive. */
  consistent: boolean;
};

export type SessionDriftAssessment = {
  label: string;
  verdict: DriftVerdict;
  /** New demonstrations of this label. */
  assessed: number;
  /** Pre-existing demonstrations of this label. */
  baseline: number;
  /** New demonstrations flagged as outliers by the hygiene gate. */
  flagged: number;
  /** New demonstrations with a kinematic veto (teleport, reversed time, off screen). */
  vetoed: number;
  /** Features whose |shift| ≥ shiftScore, most shifted first. */
  shifted: DriftFeature[];
  /** Verdict "drift": a label to record this movement under instead. */
  suggestedLabel?: string;
  message: string;
};

export type DetectSessionDriftOptions = {
  /** Hygiene outlier threshold (z). Default 4. */
  maxScore?: number;
  /** |shift| (baseline spreads) that counts as shifted. Default = maxScore. */
  shiftScore?: number;
  /** Flagged share of the new demonstrations that triggers the analysis. Default 0.5. */
  minFlaggedFraction?: number;
  /** Fewest new demonstrations needed to judge consistency. Default 4. */
  minNew?: number;
  /** Baseline demonstrations needed to profile a label. Default 3. */
  minDemonstrations?: number;
  /** Required same-side share for a shifted feature. Default 0.8. */
  minAgreement?: number;
  /** Max new-spread / gap ratio for a shifted feature. Default 0.5. */
  maxCohesion?: number;
  /** Max share of vetoed new demonstrations for a drift verdict. Default 0.2. */
  maxVetoFraction?: number;
  /** Reuse an existing hygiene report instead of recomputing it. */
  report?: NewDemonstrationsReport;
};

const MAD_SCALE = 1.4826;
const REL_SPREAD_FLOOR = 0.05;
const ABS_SPREAD_FLOOR = 1e-6;

/** Suffix naming the direction of the dominant drifted feature. */
const DRIFT_SUFFIX: Record<PlausibilityFeature, [up: string, down: string]> = {
  peakSpeed: ["fast", "slow"],
  peakToMeanSpeed: ["jerky", "steady"],
  pathEfficiency: ["straight", "curved"],
  timeToPeak: ["late-peak", "early-peak"],
  sampleRateHz: ["hi-rate", "lo-rate"],
};

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1]! + sorted[mid]!) / 2 : sorted[mid]!;
}

function robustSpread(values: number[], center: number): number {
  return median(values.map((v) => Math.abs(v - center))) * MAD_SCALE;
}

function isVetoed(k: EpisodeKinematics, maxJumpPx = 2): boolean {
  return k.timeReversed || k.offScreenEvents > 0 || k.maxZeroTimeJumpPx > maxJumpPx;
}

export function suggestDriftLabel(label: string, feature: DriftFeature): string {
  const [up, down] = DRIFT_SUFFIX[feature.feature];
  return `${label}-${feature.shift >= 0 ? up : down}`;
}

/**
 * Judge, per label, whether a session's new demonstrations drifted as a
 * consistent group (verdict "drift"), are scattered glitches ("glitches"),
 * mostly pass hygiene ("stable"), or cannot be judged ("insufficient": too few
 * new demonstrations or no baseline profile for the label).
 */
export function detectSessionDrift(
  baseline: MovementEpisode[],
  candidates: MovementEpisode[],
  options: DetectSessionDriftOptions = {},
): SessionDriftAssessment[] {
  const maxScore = options.maxScore ?? 4;
  const shiftScore = options.shiftScore ?? maxScore;
  const minFlagged = options.minFlaggedFraction ?? 0.5;
  const minNew = Math.max(2, options.minNew ?? 4);
  const minDemonstrations = options.minDemonstrations ?? 3;
  const minAgreement = options.minAgreement ?? 0.8;
  const maxCohesion = options.maxCohesion ?? 0.5;
  const maxVeto = options.maxVetoFraction ?? 0.2;
  const report = options.report ?? assessNewDemonstrations(baseline, candidates, { maxScore, minDemonstrations });
  const flaggedIds = new Set(report.ranked.filter((c) => c.outlier).map((c) => c.episodeId));
  const profile = fitPlausibilityProfile(baseline, { minDemonstrations });

  const labels = [...new Set(candidates.map((e) => e.label))].sort((a, b) => a.localeCompare(b));
  return labels.map((label) => {
    const fresh = candidates.filter((e) => e.label === label);
    const prior = baseline.filter((e) => e.label === label);
    const kinematics = fresh.map(episodeKinematics);
    const flagged = fresh.filter((e) => flaggedIds.has(e.id)).length;
    const vetoed = kinematics.filter((k) => isVetoed(k)).length;
    const base = { label, assessed: fresh.length, baseline: prior.length, flagged, vetoed };
    const labelProfile = profile.labels.find((l) => l.label === label);
    if (!labelProfile || fresh.length < minNew) {
      const why = !labelProfile
        ? `no baseline profile (${prior.length} prior, need ${minDemonstrations})`
        : `${fresh.length} new demonstration(s), need ${minNew}`;
      return { ...base, verdict: "insufficient" as const, shifted: [], message: `${label}: drift not assessed — ${why}.` };
    }

    const shifted: DriftFeature[] = [];
    for (const feature of PLAUSIBILITY_FEATURES) {
      const stats = labelProfile.features[feature];
      if (!stats) continue;
      const values = kinematics.map((k) => k.features[feature]).filter((v): v is number => v !== undefined);
      if (values.length < minNew) continue;
      const spread = Math.max(stats.mad * MAD_SCALE, Math.abs(stats.median) * REL_SPREAD_FLOOR, ABS_SPREAD_FLOOR);
      const newMedian = median(values);
      const delta = newMedian - stats.median;
      const shift = delta / spread;
      if (Math.abs(shift) < shiftScore) continue;
      const side = Math.sign(delta);
      const agreement = values.filter((v) => Math.sign(v - stats.median) === side).length / values.length;
      const cohesion = robustSpread(values, newMedian) / Math.abs(delta);
      shifted.push({
        feature,
        baselineMedian: stats.median,
        newMedian,
        shift,
        agreement,
        cohesion,
        consistent: agreement >= minAgreement && cohesion <= maxCohesion,
      });
    }
    shifted.sort((a, b) => Math.abs(b.shift) - Math.abs(a.shift));

    if (flagged / fresh.length < minFlagged) {
      return {
        ...base,
        verdict: "stable" as const,
        shifted,
        message: `${label}: ${flagged}/${fresh.length} new flagged — no session-level drift.`,
      };
    }
    // Name the drift after a kinematic feature: sample rate is a property of
    // the capture device and co-moves with speed when the event count is
    // fixed, so it only names the label when nothing else drifted.
    const consistent = shifted.filter((f) => f.consistent);
    const dominant = consistent.find((f) => f.feature !== "sampleRateHz") ?? consistent[0];
    if (dominant && vetoed / fresh.length <= maxVeto) {
      const suggestedLabel = suggestDriftLabel(label, dominant);
      const features = consistent
        .map((f) => `${f.feature} ${f.shift >= 0 ? "+" : ""}${f.shift.toFixed(1)}σ`)
        .join(", ");
      return {
        ...base,
        verdict: "drift" as const,
        shifted,
        suggestedLabel,
        message:
          `${label}: ${flagged}/${fresh.length} new flagged but consistent with each other (${features}) — ` +
          `looks like a different movement; consider recording it as "${suggestedLabel}" instead of quarantining.`,
      };
    }
    const why =
      vetoed / fresh.length > maxVeto
        ? `${vetoed} with kinematic vetoes`
        : shifted.length === 0
          ? "no common shift"
          : "shifts are scattered, not a consistent group";
    return {
      ...base,
      verdict: "glitches" as const,
      shifted,
      message: `${label}: ${flagged}/${fresh.length} new flagged and inconsistent (${why}) — likely glitches; inspect before training.`,
    };
  });
}
