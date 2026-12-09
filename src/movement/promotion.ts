import { evaluateMovementModel, TemplateMovementModel, type MovementEvalResult } from "./model.js";
import type { MovementEpisode } from "./events.js";
import { MixtureMovementModel } from "./mixture-model.js";
import { RegressionMovementModel } from "./regression-model.js";
import { MlpMovementModel } from "./mlp-model.js";
import type { FileMovementDatasetStore, SerializableMovementModel } from "./store.js";
import { mapMovementCoverage, type CoverageMapOptions } from "./coverage-map.js";
import {
  diffMovementCoverage,
  evaluateCoverageDelta,
  MovementCoverageLossError,
  type CoverageDeltaVerdict,
  type MovementCoverageDelta,
} from "./coverage-delta.js";
import { measureGateStrength, summarizeGateForPromotion, type GateStrengthOptions, type PromotionGateSummary } from "./gate-strength.js";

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
  /** Pooled held-out error per label (labels never scored are omitted). Feeds per-label promotion. */
  perLabel?: Record<string, MovementLabelScore>;
};

export type MovementLabelScore = { evaluated: number; meanNormalizedError: number; meanErrorPx: number };

export type CrossValidationResult = {
  folds: number;
  /** Ranked best first. Candidates with `evaluated === 0` sort last. */
  scores: MovementCandidateScore[];
};

export const DEFAULT_MOVEMENT_CANDIDATES: readonly MovementCandidate[] = Object.freeze([
  { name: "template", create: () => new TemplateMovementModel() },
  { name: "regression", create: () => new RegressionMovementModel() },
]);

/** Opt-in candidate: residual MLP on the ridge baseline. Slower to train, so not in the default set. */
export const MLP_MOVEMENT_CANDIDATE: MovementCandidate = Object.freeze({
  name: "mlp",
  create: () => new MlpMovementModel(),
});

/**
 * Residual MLP with a 5-member bagged ensemble: generates exactly like "mlp"
 * but can report per-request uncertainty, so `movement.replay` refuses
 * requests far outside the demonstrations. ~5× the MLP's training time.
 */
export const MLP_ENSEMBLE_MOVEMENT_CANDIDATE: MovementCandidate = Object.freeze({
  name: "mlp-ensemble",
  create: () => new MlpMovementModel({ ensemble: 5 }),
});

/**
 * Ridge regression with 8 bootstrap heads: generates exactly like "regression"
 * (head 0 is the full-data fit) but reports per-request uncertainty, so the
 * default model kind gets the `movement.replay` confidence gate and coverage
 * maps at closed-form cost instead of the MLP ensemble's training time.
 */
export const REGRESSION_BOOTSTRAP_MOVEMENT_CANDIDATE: MovementCandidate = Object.freeze({
  name: "regression-bootstrap",
  create: () => new RegressionMovementModel({ bootstrap: 8 }),
});

/** Every built-in candidate by name; `movement.train { candidates }` selects from these. */
export const MOVEMENT_CANDIDATE_REGISTRY: Readonly<Record<string, MovementCandidate>> = Object.freeze({
  template: DEFAULT_MOVEMENT_CANDIDATES[0]!,
  regression: DEFAULT_MOVEMENT_CANDIDATES[1]!,
  mlp: MLP_MOVEMENT_CANDIDATE,
  "mlp-ensemble": MLP_ENSEMBLE_MOVEMENT_CANDIDATE,
  "regression-bootstrap": REGRESSION_BOOTSTRAP_MOVEMENT_CANDIDATE,
});

/**
 * Resolve candidate names against the registry (deduplicated, order kept).
 * Throws on unknown names or an empty list.
 */
export function resolveMovementCandidates(names: readonly string[]): MovementCandidate[] {
  const out: MovementCandidate[] = [];
  for (const name of names) {
    const candidate = MOVEMENT_CANDIDATE_REGISTRY[name];
    if (!candidate) {
      throw new Error(`unknown movement model candidate: ${name} (known: ${Object.keys(MOVEMENT_CANDIDATE_REGISTRY).join(", ")})`);
    }
    if (!out.includes(candidate)) out.push(candidate);
  }
  if (out.length === 0) throw new Error("no movement model candidates");
  return out;
}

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
    const labelOf = new Map(episodes.map((e) => [e.id, e.label]));
    const grouped = new Map<string, MovementEvalResult["perEpisode"]>();
    for (const entry of perEpisode) {
      const label = labelOf.get(entry.id) ?? "";
      grouped.set(label, [...(grouped.get(label) ?? []), entry]);
    }
    const perLabel: Record<string, MovementLabelScore> = {};
    for (const label of [...grouped.keys()].sort()) {
      const group = grouped.get(label)!;
      perLabel[label] = {
        evaluated: group.length,
        meanNormalizedError: mean(group.map((e) => e.normalizedError)),
        meanErrorPx: mean(group.map((e) => e.errorPx)),
      };
    }
    return {
      name: candidate.name,
      kind,
      evaluated: perEpisode.length,
      meanNormalizedError: mean(perEpisode.map((e) => e.normalizedError)),
      meanErrorPx: mean(perEpisode.map((e) => e.errorPx)),
      foldErrors,
      foldStdDev: stdDev(foldErrors),
      perLabel,
    };
  });
  return { folds, scores: rankScores(scores) };
}

export type PromotionDecision = {
  winner: { name: string; kind: string };
  reason: "best-score" | "incumbent-within-margin" | "insufficient-data" | "per-label";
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

export type PerLabelSelectionOptions = {
  /** label → kind that served it last time; each label keeps its incumbent within the margin. */
  incumbentKindByLabel?: Record<string, string>;
  minRelativeImprovement?: number;
};

export type PerLabelSelection = {
  /** label → winning candidate name. */
  assignment: Record<string, string>;
  decisions: Record<string, PromotionDecision>;
  /**
   * Pooled CV score of the per-label combination (name/kind "mixture"):
   * each label contributes its winner's held-out errors. Fold errors are not
   * tracked per label, so `foldErrors` is empty.
   */
  mixtureScore: MovementCandidateScore;
};

/**
 * Run the promotion decision separately for every label using each
 * candidate's `perLabel` CV scores. Labels with no held-out score keep their
 * incumbent, or the first candidate (the template by default, the safest choice
 * for a label with few demonstrations).
 */
export function selectPerLabelMovementModels(
  scores: MovementCandidateScore[],
  candidates: readonly MovementCandidate[],
  labels: string[],
  options: PerLabelSelectionOptions = {},
): PerLabelSelection {
  const assignment: Record<string, string> = {};
  const decisions: Record<string, PromotionDecision> = {};
  let evaluated = 0;
  let sumNormalized = 0;
  let sumPx = 0;
  const perLabel: Record<string, MovementLabelScore> = {};
  for (const label of [...new Set(labels)].sort()) {
    const labelScores: MovementCandidateScore[] = scores.map((s) => {
      const entry = s.perLabel?.[label];
      return {
        name: s.name,
        kind: s.kind,
        evaluated: entry?.evaluated ?? 0,
        meanNormalizedError: entry?.meanNormalizedError ?? 0,
        meanErrorPx: entry?.meanErrorPx ?? 0,
        foldErrors: [],
        foldStdDev: 0,
      };
    });
    const decision = selectMovementModel(labelScores, candidates, {
      incumbentKind: options.incumbentKindByLabel?.[label],
      minRelativeImprovement: options.minRelativeImprovement,
    });
    assignment[label] = decision.winner.name;
    decisions[label] = decision;
    const won = labelScores.find((s) => s.name === decision.winner.name);
    if (won && won.evaluated > 0) {
      evaluated += won.evaluated;
      sumNormalized += won.meanNormalizedError * won.evaluated;
      sumPx += won.meanErrorPx * won.evaluated;
      perLabel[label] = { evaluated: won.evaluated, meanNormalizedError: won.meanNormalizedError, meanErrorPx: won.meanErrorPx };
    }
  }
  return {
    assignment,
    decisions,
    mixtureScore: {
      name: "mixture",
      kind: "mixture",
      evaluated,
      meanNormalizedError: evaluated > 0 ? sumNormalized / evaluated : 0,
      meanErrorPx: evaluated > 0 ? sumPx / evaluated : 0,
      foldErrors: [],
      foldStdDev: 0,
      perLabel,
    },
  };
}

export const MOVEMENT_PROMOTION_RECORD_VERSION = 1;

export type MovementPromotionRoute = {
  candidate: string;
  kind: string;
  reason: PromotionDecision["reason"];
  relativeImprovement?: number;
};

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
  /** "single" (one kind for every label) or "per-label". Absent in records written before per-label promotion. */
  strategy?: "single" | "per-label";
  /** Per-label routing decisions (per-label strategy only). Seeds next run's per-label incumbents. */
  routes?: Record<string, MovementPromotionRoute>;
  previous?: { kind: string; meanNormalizedError?: number; createdAt: string };
  /**
   * True when the winner's cross-validated error is worse than the previous
   * record's winner by more than `regressionTolerance`. Datasets differ between
   * runs, so this is a warning signal, not a hard failure.
   */
  regressed: boolean;
  /**
   * Quarantined demonstrations per trained label that were excluded from this
   * run (see `FileMovementDatasetStore.quarantine`). Absent when none were.
   */
  quarantined?: Record<string, number>;
  /**
   * Coverage-delta check vs the incumbent model (`coverageCheck` option):
   * per-label lost/gained confidence-gate cells. Absent when not requested or
   * when there was no incumbent artifact to compare against.
   */
  coverage?: {
    maxLossFraction: number;
    accepted: boolean;
    exceeded: string[];
    message: string;
    labels: Record<string, Omit<MovementCoverageDelta, "label">>;
  };
  /**
   * Cross-validated strength of the winner's replay confidence gate
   * (`gateStrength` option): refusal rate, refused-vs-accepted error lift and
   * verdict, overall and per label, plus `weakened` when this promotion
   * replaced a `useful` gate. Absent when not requested.
   */
  gate?: PromotionGateSummary;
  /** Why the gate measurement failed (promotion still succeeded). */
  gateError?: string;
};

export type CoverageCheckOptions = {
  /** Largest fraction of a label's incumbent-covered cells the candidate may lose. Default 0.2. */
  maxLossFraction?: number;
  /** Promote even when a label exceeds `maxLossFraction` (recorded as `accepted`). */
  acceptCoverageLoss?: boolean;
  /** Grid/threshold options for both maps (must match to be comparable). */
  map?: CoverageMapOptions;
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
  /**
   * "single" (default) persists one kind for every label. "per-label" picks a
   * winner per label and persists a `kind: "mixture"` artifact when labels
   * disagree; if every label picks the same candidate the plain model is saved.
   */
  strategy?: "single" | "per-label";
  /**
   * Compare the candidate's coverage map against the incumbent artifact's
   * before persisting. A label losing more than `maxLossFraction` of its
   * covered cells throws `MovementCoverageLossError` and nothing is written,
   * unless `acceptCoverageLoss` is set.
   */
  coverageCheck?: CoverageCheckOptions;
  /**
   * Cross-validate the winner's confidence gate (`measureGateStrength`) and
   * record the summary as `record.gate`. `true` uses the default thresholds;
   * an object passes gate thresholds / criteria through. Costs one extra
   * k-fold pass of the winning kind; a failure is recorded as `gateError` and
   * never blocks the promotion.
   */
  gateStrength?: boolean | GateStrengthOptions;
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
  const labels = [...new Set(episodes.map((e) => e.label))].sort();
  const strategy = options.strategy ?? "single";

  let decision: PromotionDecision;
  let model: SerializableMovementModel;
  let routes: Record<string, MovementPromotionRoute> | undefined;
  let winnerCandidate: MovementCandidate | undefined;
  const scores = cv.scores.slice();
  if (strategy === "per-label") {
    const selection = selectPerLabelMovementModels(cv.scores, candidates, labels, {
      incumbentKindByLabel: previousKindByLabel(previous, labels),
      minRelativeImprovement: options.minRelativeImprovement,
    });
    routes = {};
    for (const label of labels) {
      const d = selection.decisions[label]!;
      routes[label] = {
        candidate: d.winner.name,
        kind: d.winner.kind,
        reason: d.reason,
        ...(d.challenger ? { relativeImprovement: d.challenger.relativeImprovement } : {}),
      };
    }
    const distinct = [...new Set(Object.values(selection.assignment))];
    if (distinct.length === 1) {
      const chosen = candidates.find((c) => c.name === distinct[0])!;
      model = chosen.create();
      model.train(episodes);
      winnerCandidate = chosen;
      decision = { winner: { name: chosen.name, kind: model.kind }, reason: "per-label" };
    } else {
      model = new MixtureMovementModel(selection.assignment, candidates);
      model.train(episodes);
      const assignment = selection.assignment;
      winnerCandidate = { name: "mixture", create: () => new MixtureMovementModel(assignment, candidates) };
      scores.push(selection.mixtureScore);
      decision = { winner: { name: "mixture", kind: "mixture" }, reason: "per-label" };
    }
  } else {
    decision = selectMovementModel(cv.scores, candidates, {
      incumbentKind: previous?.winner.kind,
      minRelativeImprovement: options.minRelativeImprovement,
    });
    const chosen = candidates.find((c) => c.name === decision.winner.name)!;
    model = chosen.create();
    model.train(episodes);
    winnerCandidate = chosen;
  }
  const coverage = options.coverageCheck ? await checkCoverageAgainstIncumbent(store, options.name, model, labels, options.coverageCheck) : undefined;
  const modelPath = await store.saveModel(options.name, model);
  const quarantined = await store.quarantineCounts(labels);
  let gate: PromotionGateSummary | undefined;
  let gateError: string | undefined;
  if (options.gateStrength && winnerCandidate) {
    try {
      const gateOptions: GateStrengthOptions = {
        ...(options.folds !== undefined ? { folds: options.folds } : {}),
        ...(typeof options.gateStrength === "object" ? options.gateStrength : {}),
      };
      gate = summarizeGateForPromotion(
        measureGateStrength(winnerCandidate, episodes, gateOptions),
        previous?.gate?.overall.verdict,
      );
    } catch (error) {
      gateError = error instanceof Error ? error.message : String(error);
    }
  }

  const winnerScore = scores.find((s) => s.name === decision.winner.name);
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
    labels,
    folds: cv.folds,
    winner: { name: decision.winner.name, kind: model.kind },
    reason: decision.reason,
    ...(decision.challenger ? { challenger: decision.challenger } : {}),
    scores,
    strategy,
    ...(routes ? { routes } : {}),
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
    ...(Object.keys(quarantined).length > 0 ? { quarantined } : {}),
    ...(coverage ? { coverage } : {}),
    ...(gate ? { gate } : {}),
    ...(gateError ? { gateError } : {}),
  };
  const recordPath = await store.savePromotionRecord(options.name, record);
  return { record, model, modelPath, recordPath };
}

/**
 * Map the incumbent artifact and the freshly trained candidate over the same
 * grid for every shared label and diff them. Throws `MovementCoverageLossError`
 * (before anything is persisted) when the verdict is blocked.
 */
async function checkCoverageAgainstIncumbent(
  store: FileMovementDatasetStore,
  name: string,
  candidate: SerializableMovementModel,
  labels: string[],
  options: CoverageCheckOptions,
): Promise<MovementPromotionRecord["coverage"]> {
  // Validate the threshold up-front so a bad option fails even without an incumbent.
  evaluateCoverageDelta([], options);
  let incumbent;
  try {
    incumbent = await store.loadAnyModel(name);
  } catch {
    return undefined; // unreadable / unknown-kind artifact: nothing trustworthy to protect
  }
  if (!incumbent) return undefined;
  const incumbentLabels = new Set(incumbent.labels());
  const candidateLabels = new Set(candidate.labels());
  const deltas: MovementCoverageDelta[] = [];
  for (const label of labels) {
    if (!incumbentLabels.has(label) || !candidateLabels.has(label)) continue;
    const before = mapMovementCoverage(incumbent, label, options.map);
    const after = mapMovementCoverage(candidate, label, options.map);
    deltas.push(diffMovementCoverage(before, after));
  }
  const verdict: CoverageDeltaVerdict = evaluateCoverageDelta(deltas, options);
  if (verdict.blocked) throw new MovementCoverageLossError(deltas, verdict);
  const byLabel: Record<string, Omit<MovementCoverageDelta, "label">> = {};
  for (const { label, ...rest } of deltas) byLabel[label] = rest;
  return {
    maxLossFraction: verdict.maxLossFraction,
    accepted: verdict.accepted,
    exceeded: verdict.exceeded,
    message: verdict.message,
    labels: byLabel,
  };
}

/** Per-label incumbents: the previous route's kind, else the previous single-kind winner. */
function previousKindByLabel(previous: MovementPromotionRecord | undefined, labels: string[]): Record<string, string> {
  const out: Record<string, string> = {};
  if (!previous) return out;
  for (const label of labels) {
    const kind = previous.routes?.[label]?.kind ?? (previous.winner.kind !== "mixture" ? previous.winner.kind : undefined);
    if (kind) out[label] = kind;
  }
  return out;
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
