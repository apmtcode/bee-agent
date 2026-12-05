import { episodeDuration, isPointerEvent, pointerAnchors, type MovementEpisode } from "./events.js";
import { resamplePath, type CanonicalEvent, type MovementModel } from "./model.js";
import {
  assessPlausibility,
  fitPlausibilityProfile,
  type PlausibilityFeature,
  type PlausibilityProfile,
} from "./plausibility.js";

/**
 * Demonstration-vs-model diff and dataset hygiene report.
 *
 * Each stored demonstration is scored against a leave-one-out plausibility
 * profile fitted on its siblings (robust per-feature z-scores plus kinematic
 * vetoes), so recordings that do not look like the rest of the dataset —
 * accidental flicks, interrupted drags, sensor glitches — can be ranked and
 * deleted before they poison the next training run.
 *
 * With a model, the same endpoints are re-generated and compared side by
 * side: the generation's z-scores against the model's profile, and a
 * DTW path distance to the demonstration (time-warp tolerant, so a correct
 * shape performed at a different tempo is not penalized like a wrong shape).
 */

export type DemonstrationModelDiff = {
  kind: string;
  /** Mean per-step DTW cost between the demo's and the generation's pointer paths, px. */
  dtwPx: number;
  /** `dtwPx` / chord length (scale-free); 0 for in-place movements. */
  normalizedDtw: number;
  /** Generation's robust z-scores (vs `modelProfile`, else the full dataset's profile). */
  scores: Partial<Record<PlausibilityFeature, number>>;
  worst?: { feature: PlausibilityFeature; score: number };
  plausible: boolean;
  reasons: string[];
};

export type DemonstrationComparison = {
  episodeId: string;
  index: number;
  label: string;
  /** "leave-one-out" when siblings were sufficient to fit a profile. */
  gate: "leave-one-out" | "unprofiled";
  /** Robust z-scores against the leave-one-out profile. */
  scores: Partial<Record<PlausibilityFeature, number>>;
  worst?: { feature: PlausibilityFeature; score: number };
  /** Kinematic vetoes or features beyond `maxScore`. */
  outlier: boolean;
  reasons: string[];
  model?: DemonstrationModelDiff;
};

export type CompareDemonstrationsOptions = {
  /** z-score above which a demonstration is an outlier. Default 4 (stricter than the replay gate's 6). */
  maxScore?: number;
  /** Labels need this many *other* demonstrations to be profiled. Default 3. */
  minDemonstrations?: number;
  model?: MovementModel;
  /** Profile the generations are assessed against (e.g. the model's trained profile). */
  modelProfile?: PlausibilityProfile;
  /** DTW resample resolution. Default 32. */
  resamplePoints?: number;
};

export type DemonstrationComparisonReport = {
  episodes: number;
  profiled: number;
  outliers: number;
  maxScore: number;
  /** Most suspicious first: outliers, then by worst z-score descending. */
  ranked: DemonstrationComparison[];
  model?: {
    kind: string;
    compared: number;
    meanDtwPx: number;
    meanNormalizedDtw: number;
    /** Generations failing their plausibility assessment. */
    implausible: number;
  };
};

/**
 * Dynamic-time-warping distance between two point sequences: the mean
 * Euclidean cost along the optimal monotone alignment path.
 */
export function dtwDistance(a: Array<{ u: number; v: number }>, b: Array<{ u: number; v: number }>): number {
  const n = a.length;
  const m = b.length;
  if (n === 0 || m === 0) return 0;
  // cost[i][j] = accumulated cost, steps[i][j] = alignment path length.
  const cost = new Float64Array((n + 1) * (m + 1)).fill(Infinity);
  const steps = new Float64Array((n + 1) * (m + 1));
  const at = (i: number, j: number) => i * (m + 1) + j;
  cost[at(0, 0)] = 0;
  for (let i = 1; i <= n; i += 1) {
    for (let j = 1; j <= m; j += 1) {
      const d = Math.hypot(a[i - 1]!.u - b[j - 1]!.u, a[i - 1]!.v - b[j - 1]!.v);
      let best = at(i - 1, j - 1);
      if (cost[at(i - 1, j)]! < cost[best]!) best = at(i - 1, j);
      if (cost[at(i, j - 1)]! < cost[best]!) best = at(i, j - 1);
      cost[at(i, j)] = cost[best]! + d;
      steps[at(i, j)] = steps[best]! + 1;
    }
  }
  return cost[at(n, m)]! / steps[at(n, m)]!;
}

function pixelPath(episode: MovementEpisode): CanonicalEvent[] {
  const duration = episodeDuration(episode);
  return episode.events.filter(isPointerEvent).map((event) => ({
    p: duration === 0 ? 0 : event.t / duration,
    event,
    u: event.x,
    v: event.y,
  }));
}

function diffAgainstModel(
  episode: MovementEpisode,
  model: MovementModel,
  profile: PlausibilityProfile,
  maxScore: number,
  points: number,
): DemonstrationModelDiff | undefined {
  const anchors = pointerAnchors(episode);
  if (!anchors || !model.labels().includes(episode.label)) return undefined;
  const generated = model.generate({ label: episode.label, ...anchors, screen: episode.screen });
  const dtwPx = dtwDistance(resamplePath(pixelPath(episode), points), resamplePath(pixelPath(generated), points));
  const chord = Math.hypot(anchors.end.x - anchors.start.x, anchors.end.y - anchors.start.y);
  const assessment = assessPlausibility(profile, generated, { maxScore, allowUnknownLabel: true });
  return {
    kind: model.kind,
    dtwPx,
    normalizedDtw: chord > 0 ? dtwPx / chord : 0,
    scores: assessment.scores,
    ...(assessment.worst ? { worst: assessment.worst } : {}),
    plausible: assessment.plausible,
    reasons: assessment.reasons,
  };
}

export function compareDemonstrations(
  episodes: MovementEpisode[],
  options: CompareDemonstrationsOptions = {},
): DemonstrationComparisonReport {
  const maxScore = options.maxScore ?? 4;
  const minDemonstrations = options.minDemonstrations ?? 3;
  const points = Math.max(2, Math.floor(options.resamplePoints ?? 32));
  const fullProfile = options.model && !options.modelProfile ? fitPlausibilityProfile(episodes, { minDemonstrations }) : undefined;
  const generationProfile = options.modelProfile ?? fullProfile;

  const comparisons: DemonstrationComparison[] = episodes.map((episode, index) => {
    const siblings = episodes.filter((_, i) => i !== index);
    const profile = fitPlausibilityProfile(siblings, { minDemonstrations });
    const profiled = profile.labels.some((l) => l.label === episode.label);
    const assessment = assessPlausibility(profile, episode, { maxScore, allowUnknownLabel: true });
    const comparison: DemonstrationComparison = {
      episodeId: episode.id,
      index,
      label: episode.label,
      gate: profiled ? "leave-one-out" : "unprofiled",
      scores: assessment.scores,
      ...(assessment.worst ? { worst: assessment.worst } : {}),
      outlier: !assessment.plausible,
      reasons: assessment.reasons,
    };
    if (options.model && generationProfile) {
      const diff = diffAgainstModel(episode, options.model, generationProfile, maxScore, points);
      if (diff) comparison.model = diff;
    }
    return comparison;
  });

  const ranked = [...comparisons].sort(
    (a, b) =>
      Number(b.outlier) - Number(a.outlier) ||
      (b.worst?.score ?? 0) - (a.worst?.score ?? 0) ||
      a.index - b.index,
  );
  const report: DemonstrationComparisonReport = {
    episodes: episodes.length,
    profiled: comparisons.filter((c) => c.gate === "leave-one-out").length,
    outliers: comparisons.filter((c) => c.outlier).length,
    maxScore,
    ranked,
  };
  if (options.model) {
    const diffs = comparisons.flatMap((c) => (c.model ? [c.model] : []));
    const mean = (values: number[]) => (values.length === 0 ? 0 : values.reduce((s, v) => s + v, 0) / values.length);
    report.model = {
      kind: options.model.kind,
      compared: diffs.length,
      meanDtwPx: mean(diffs.map((d) => d.dtwPx)),
      meanNormalizedDtw: mean(diffs.map((d) => d.normalizedDtw)),
      implausible: diffs.filter((d) => !d.plausible).length,
    };
  }
  return report;
}

export function describeComparison(dataset: string, report: DemonstrationComparisonReport): string {
  const top = report.ranked.find((c) => c.outlier);
  const worst = top
    ? ` Most suspicious: #${top.index} (${top.worst ? `${top.worst.feature}=${top.worst.score.toFixed(1)}σ` : top.reasons[0] ?? "veto"}).`
    : "";
  const model = report.model
    ? ` Model ${report.model.kind}: mean DTW ${report.model.meanDtwPx.toFixed(1)}px over ${report.model.compared}, ${report.model.implausible} implausible generation(s).`
    : "";
  return `${dataset}: ${report.outliers}/${report.episodes} demonstration(s) flagged as outliers at ${report.maxScore}σ (${report.profiled} profiled).${worst}${model}`;
}
