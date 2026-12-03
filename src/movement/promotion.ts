import { evaluateMovementModel, TemplateMovementModel, type MovementEvalResult } from "./model.js";
import type { MovementEpisode } from "./events.js";
import { RegressionMovementModel } from "./regression-model.js";
import type { FileMovementDatasetStore, SerializableMovementModel } from "./store.js";

/**
 * Model promotion gate.
 *
 * Training several model kinds is cheap, but trusting the newest one is not
 * safe. This module scores every candidate with label-stratified k-fold
 * cross-validation on the label's own demonstrations. Only the winner is
 * trained on all the data and persisted. An incumbent kind (the kind that won
 * last time) is kept unless a challenger beats it by a clear relative margin.
 * That stops the persisted model from flapping between kinds on noise.
 */

export type MovementCandidate = {
  name: string;
  /** Fresh untrained instance; called once per fold plus once for the final fit. */
  create: () => SerializableMovementModel;
};

export type CrossValidationOptions = {
  /** Requested number of folds. Default 5. Capped by the largest label's demonstration count. */
  folds?: number;
};

export type MovementCandidateScore = {
  name: string;
  kind: string;
  /** Held-out episodes scored across all folds. */
  evaluated: number;
  /** Pooled mean normalized path error over every held-out episode (lower is better). */
  meanNormalizedError: number;
  /** Pooled mean pixel path error. */
  meanErrorPx: number;
  /** Per-fold mean normalized error (folds that scored nothing are omitted). */
  foldErrors: number[];
  /** Standard deviation of `foldErrors`; a stability signal. */
  foldStdDev: number;
};

export type CrossValidationResult = {
  folds: number;
  /** Ranked best first. Candidates with `evaluated === 0` sort last. */
  scores: MovementCandidateScore[];
};

export const DEFAULT_MOVEMENT_CANDIDATES: readonly MovementCandidate[] = Object.freeze([
  { name: "template", create: () => new TemplateMovementModel() },
  { name: "regression", create: () => new RegressionMovementModel() },
]);

/**
 * Deterministic label-stratified fold assignment: within each label, episodes
 * are sorted by id and dealt round-robin, so every fold holds out a slice of
 * every label that has enough demonstrations.
 */
export function assignMovementFolds(episodes: MovementEpisode[], folds: number): Map<string, number> {
  const byLabel = new Map<string, MovementEpisode[]>();
  for (const episode of episodes) {
    const group = byLabel.get(episode.label) ?? [];
    group.push(episode);
    byLabel.set(episode.label, group);
  }
  const assignment = new Map<string, number>();
  for (const group of byLabel.values()) {
    group
      .slice()
      .sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0))
      .forEach((episode, index) => assignment.set(episode.id, index % folds));
  }
  return assignment;
}

export function crossValidateMovementModels(
  candidates: readonly MovementCandidate[],
  episodes: MovementEpisode[],
  options: CrossValidationOptions = {},
): CrossValidationResult {
  const labelCounts = new Map<string, number>();
  for (const episode of episodes) labelCounts.set(episode.label, (labelCounts.get(episode.label) ?? 0) + 1);
  const largest = Math.max(0, ...labelCounts.values());
  const folds = Math.min(Math.max(2, Math.floor(options.folds ?? 5)), largest);

  if (folds < 2) {
    // Not enough data to hold anything out while still training the label.
    return { folds: 0, scores: candidates.map((c) => emptyScore(c)) };
  }

  const assignment = assignMovementFolds(episodes, folds);
  const scores = candidates.map((candidate) => {
    const perEpisode: MovementEvalResult["perEpisode"] = [];
    const foldErrors: number[] = [];
    let kind = "";
    for (let fold = 0; fold < folds; fold += 1) {
      const train = episodes.filter((e) => assignment.get(e.id) !== fold);
      const heldOut = episodes.filter((e) => assignment.get(e.id) === fold);
      if (heldOut.length === 0 || train.length === 0) continue;
      const model = candidate.create();
      kind = model.kind;
      model.train(train);
      const result = evaluateMovementModel(model, heldOut);
      if (result.episodes === 0) continue;
      foldErrors.push(result.meanNormalizedError);
      perEpisode.push(...result.perEpisode);
    }
    if (perEpisode.length === 0) return emptyScore(candidate, kind);
    return {
      name: candidate.name,
      kind,
      evaluated: perEpisode.length,
      meanNormalizedError: mean(perEpisode.map((e) => e.normalizedError)),
      meanErrorPx: mean(perEpisode.map((e) => e.errorPx)),
      foldErrors,
      foldStdDev: stdDev(foldErrors),
    };
  });
  return { folds, scores: rankScores(scores) };
}

export type PromotionDecision = {
  winner: { name: string; kind: string };
  reason: "best-score" | "incumbent-within-margin" | "insufficient-data";
  challenger?: { name: string; kind: string; relativeImprovement: number };
};

export type SelectMovementModelOptions = {
  /** Kind of the currently persisted model, if any. */
  incumbentKind?: string;
  /** Relative error reduction a challenger needs to replace the incumbent. Default 0.05 (5%). */
  minRelativeImprovement?: number;
};

/** Pick the model to persist from ranked cross-validation scores. */
export function selectMovementModel(
  scores: MovementCandidateScore[],
  candidates: readonly MovementCandidate[],
  options: SelectMovementModelOptions = {},
): PromotionDecision {
  if (candidates.length === 0) throw new Error("no movement model candidates");
  const margin = Math.max(0, options.minRelativeImprovement ?? 0.05);
  const scored = rankScores(scores.filter((s) => s.evaluated > 0));
  const incumbent = options.incumbentKind
    ? candidates.find((c) => candidateKind(c, scores) === options.incumbentKind)
    : undefined;

  if (scored.length === 0) {
    const fallback = incumbent ?? candidates[0]!;
    return { winner: { name: fallback.name, kind: candidateKind(fallback, scores) }, reason: "insufficient-data" };
  }

  const best = scored[0]!;
  const incumbentScore = incumbent ? scored.find((s) => s.name === incumbent.name) : undefined;
  if (incumbentScore && incumbentScore.name !== best.name) {
    const relativeImprovement =
      incumbentScore.meanNormalizedError > 0
        ? (incumbentScore.meanNormalizedError - best.meanNormalizedError) / incumbentScore.meanNormalizedError
        : 0;
    if (relativeImprovement < margin) {
      return {
        winner: { name: incumbentScore.name, kind: incumbentScore.kind },
        reason: "incumbent-within-margin",
        challenger: { name: best.name, kind: best.kind, relativeImprovement },
      };
    }
  }
  return { winner: { name: best.name, kind: best.kind }, reason: "best-score" };
}

export const MOVEMENT_PROMOTION_RECORD_VERSION = 1;

export type MovementPromotionRecord = {
  version: typeof MOVEMENT_PROMOTION_RECORD_VERSION;
  name: string;
  createdAt: string;
  episodes: number;
  labels: string[];
  folds: number;
  winner: { name: string; kind: string };
  reason: PromotionDecision["reason"];
  challenger?: PromotionDecision["challenger"];
  scores: MovementCandidateScore[];
  previous?: { kind: string; meanNormalizedError?: number; createdAt: string };
  /**
   * True when the winner's cross-validated error is worse than the previous
   * record's winner by more than `regressionTolerance`. Datasets differ between
   * runs, so this is a warning signal, not a hard failure.
   */
  regressed: boolean;
};

export type TrainAndPromoteOptions = {
  /** Model artifact name in the store. */
  name: string;
  /** Labels to train on; default every dataset in the store. */
  labels?: string[];
  candidates?: readonly MovementCandidate[];
  folds?: number;
  minRelativeImprovement?: number;
  /** Relative CV-error increase vs the previous record that counts as a regression. Default 0.1. */
  regressionTolerance?: number;
  now?: () => Date;
};

export type TrainAndPromoteResult = {
  record: MovementPromotionRecord;
  model: SerializableMovementModel;
  modelPath: string;
  recordPath: string;
};

/**
 * Cross-validate the candidates on the store's training episodes (gated by
 * `allowTrainingExport`), fit the selected kind on all episodes, persist it
 * under `name`, and write `<name>.promotion.json` beside it.
 */
export async function trainAndPromoteMovementModel(
  store: FileMovementDatasetStore,
  options: TrainAndPromoteOptions,
): Promise<TrainAndPromoteResult> {
  const candidates = options.candidates ?? DEFAULT_MOVEMENT_CANDIDATES;
  const episodes = await store.loadTrainingEpisodes(options.labels);
  if (episodes.length === 0) throw new Error("no training episodes for movement model promotion");

  const previous = await store.loadPromotionRecord<MovementPromotionRecord>(options.name);
  const cv = crossValidateMovementModels(candidates, episodes, { folds: options.folds });
  const decision = selectMovementModel(cv.scores, candidates, {
    incumbentKind: previous?.winner.kind,
    minRelativeImprovement: options.minRelativeImprovement,
  });

  const chosen = candidates.find((c) => c.name === decision.winner.name)!;
  const model = chosen.create();
  model.train(episodes);
  const modelPath = await store.saveModel(options.name, model);

  const winnerScore = cv.scores.find((s) => s.name === decision.winner.name);
  const previousScore = previous?.scores.find((s) => s.name === previous.winner.name);
  const tolerance = Math.max(0, options.regressionTolerance ?? 0.1);
  const regressed =
    winnerScore !== undefined &&
    winnerScore.evaluated > 0 &&
    previousScore !== undefined &&
    previousScore.evaluated > 0 &&
    winnerScore.meanNormalizedError > previousScore.meanNormalizedError * (1 + tolerance);

  const record: MovementPromotionRecord = {
    version: MOVEMENT_PROMOTION_RECORD_VERSION,
    name: options.name,
    createdAt: (options.now ?? (() => new Date()))().toISOString(),
    episodes: episodes.length,
    labels: [...new Set(episodes.map((e) => e.label))].sort(),
    folds: cv.folds,
    winner: { name: decision.winner.name, kind: model.kind },
    reason: decision.reason,
    ...(decision.challenger ? { challenger: decision.challenger } : {}),
    scores: cv.scores,
    ...(previous
      ? {
          previous: {
            kind: previous.winner.kind,
            ...(previousScore && previousScore.evaluated > 0
              ? { meanNormalizedError: previousScore.meanNormalizedError }
              : {}),
            createdAt: previous.createdAt,
          },
        }
      : {}),
    regressed,
  };
  const recordPath = await store.savePromotionRecord(options.name, record);
  return { record, model, modelPath, recordPath };
}

function candidateKind(candidate: MovementCandidate, scores: MovementCandidateScore[]): string {
  const scored = scores.find((s) => s.name === candidate.name)?.kind;
  return scored || candidate.create().kind;
}

function emptyScore(candidate: MovementCandidate, kind = ""): MovementCandidateScore {
  return {
    name: candidate.name,
    kind: kind || candidate.create().kind,
    evaluated: 0,
    // 0 rather than Infinity so the record round-trips through JSON; ranking keys on `evaluated`.
    meanNormalizedError: 0,
    meanErrorPx: 0,
    foldErrors: [],
    foldStdDev: 0,
  };
}

function rankScores(scores: MovementCandidateScore[]): MovementCandidateScore[] {
  return scores.slice().sort((a, b) => {
    if ((a.evaluated === 0) !== (b.evaluated === 0)) return a.evaluated === 0 ? 1 : -1;
    return a.meanNormalizedError - b.meanNormalizedError;
  });
}

function mean(values: number[]): number {
  return values.length === 0 ? 0 : values.reduce((sum, v) => sum + v, 0) / values.length;
}

function stdDev(values: number[]): number {
  if (values.length < 2) return 0;
  const m = mean(values);
  return Math.sqrt(values.reduce((sum, v) => sum + (v - m) ** 2, 0) / values.length);
}
