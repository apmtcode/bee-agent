import type { CoverageGap, CoverageProbe, MovementCoverageMap } from "./coverage-map.js";
import { gapRegionsOverlap, inGapRegion, verifyGapClosure, type GapClosureReport, type PriorCoverageGap } from "./gap-closure.js";
import type { GestureQuota } from "./gesture-counter.js";
import type { LearningCurveAnalysis, LearningCurveVerdict } from "./learning-curve.js";
import { seedLiveGaps, toPolarRequest, type LiveCoverageGap } from "./live-gaps.js";
import type { MovementCandidateScore, MovementPromotionRecord } from "./promotion.js";
import type { MovementSegmentKind } from "./segment.js";

/**
 * Demonstration quota planner.
 *
 * Recording demonstrations is the expensive, human part of the movement
 * pipeline, so the operator should know exactly how many more are worth
 * recording, and for which gestures. For each dataset label this module
 * combines the current episode count with the last promotion record and reports:
 *
 * - the **coverage target**: enough demonstrations for `folds`-fold CV with at
 *   least `minPerFold` held out per fold, and enough for a plausibility
 *   profile (`minPlausibility`);
 * - **uncertain winners**: labels where the best two model kinds' held-out
 *   errors are closer than the CV noise (the larger fold standard deviation).
 *   Standard error shrinks as 1/√n, so the planner asks for
 *   `n · (noise / gap)²` demonstrations, capped at `maxTarget`. That is the
 *   count at which the gap would stand out of the noise;
 * - **staleness**: demonstrations recorded since the model was trained
 *   (a retrain is suggested once they reach `retrainFraction` of the label).
 *
 * It also emits ready-to-send `movement.record.start` calls. Segmented
 * datasets (`<base>/<kind>`) are grouped by base label with an `until`
 * gesture quota, which pairs with the live gesture-count heartbeat.
 *
 * With `coverage` maps (`mapMovementCoverage`) the planner also closes
 * **refusal holes**: the top gaps of each label's map become extra
 * demonstrations (reason `"coverage-gap"`) and their own record calls, each
 * carrying the gap's direction/distance prompt and a representative drag
 * vector. A label can meet every count quota and still be refused for whole
 * regions of the plane; these calls ask for exactly those drags.
 * Read-only and pure: it never touches episode contents.
 */

export const PLAN_SEGMENT_KINDS: readonly MovementSegmentKind[] = Object.freeze([
  "drag",
  "click",
  "move-to",
  "move",
  "scroll",
  "typing",
  "chord",
]);

export type DemonstrationPlanOptions = {
  /** CV folds to plan for. Default: the record's folds when ≥ 2, else 5. */
  folds?: number;
  /** Held-out demonstrations wanted per fold. Default 2. */
  minPerFold?: number;
  /** Demonstrations a plausibility profile needs. Default 3 (matches `fitPlausibilityProfile`). */
  minPlausibility?: number;
  /** Cap on any single label's target. Default 100. */
  maxTarget?: number;
  /** New demonstrations (as a fraction of the label) that make a retrain worthwhile. Default 0.2. */
  retrainFraction?: number;
  /**
   * Per-label learning curves (`analyzeLearningCurves`). A "record-more" curve
   * with a target raises the label's target to `demonstrationsForTarget`
   * (capped); a "plateau"/"unreachable" curve adds `advice: "try-another-kind"`.
   */
  learningCurves?: readonly LearningCurveAnalysis[];
  /**
   * Per-label coverage maps (`mapMovementCoverage`). The top `maxCoverageGaps`
   * gaps of each supported map raise the label's target by their
   * `demonstrations` (on top of what is stored) and get targeted record calls.
   */
  coverage?: readonly MovementCoverageMap[];
  /** Gaps planned per label. Default 3. */
  maxCoverageGaps?: number;
  /**
   * The previous plan's labels (`plan.labels`). With `coverage`, each label's
   * previously planned gaps are checked against the new map
   * (`verifyGapClosure`); a gap still open after its demonstrations were
   * recorded (`episodes` grew by ≥ its `demonstrations`) escalates the label
   * to `advice: "try-another-kind"`, and overlapping gaps are not re-requested.
   */
  previous?: readonly PreviousLabelPlan[];
  /**
   * Drag vectors (end − start, px) of live requests the confidence gate
   * refused, per label (`liveRefusalVectors` over the gate-drift ledger).
   * With `coverage`, gaps containing refused requests are planned first
   * (most refusals first), so demonstrations go where users actually asked.
   * Refusals in no mapped gap are clustered into gaps of their own
   * (`source: "live"`, see `seedLiveGaps`) that compete for the same slots.
   */
  liveRefusals?: readonly LiveRefusalsForLabel[];
  /** Off-map refusals a cluster needs to be planned as a live gap. Default 2. */
  minLiveGapRefusals?: number;
  /**
   * Assess one drag vector under the current model (`probeMovementCoverage`).
   * Used to verify previously planned live gaps, and to skip refusals the
   * plan's thresholds would accept.
   */
  probe?: (label: string, vector: { dx: number; dy: number }) => CoverageProbe;
};

export type LiveRefusalsForLabel = { label: string; vectors: readonly { dx: number; dy: number }[] };

/** Where a label's refused live requests fall relative to its coverage map. */
export type LiveRefusalPlacement = {
  /** Refused live requests with a drag vector. */
  total: number;
  /** Inside a gap this plan asks demonstrations for. */
  inPlannedGaps: number;
  /** Inside a map gap that was not planned (maxCoverageGaps, or escalated as stuck). */
  inUnplannedGaps: number;
  /** In no gap of the map: the sweep calls the region covered (or it lies off the grid). */
  outsideGaps: number;
  /** Of `outsideGaps`: planned anyway through a gap seeded from the refusals. Absent when none. */
  inLiveGaps?: number;
};

/** The parts of a previous label plan gap-closure verification needs. */
export type PreviousLabelPlan = {
  label: string;
  /** Demonstrations stored when the previous plan was made. */
  episodes?: number;
  coverageGaps?: readonly PriorCoverageGap[];
};

export type DemonstrationPlanReason = "coverage" | "plausibility" | "uncertain-winner" | "untrained" | "learning-curve" | "coverage-gap";

/** A coverage gap the planner asks demonstrations for. */
export type PlannedCoverageGap = {
  centerDeg: number;
  spreadDeg: number;
  distanceRangePx: [number, number];
  /** Representative drag (end − start, px) to show the operator. */
  vector: { dx: number; dy: number };
  demonstrations: number;
  worstSeverity: number;
  /** Uncovered grid cells when planned (baseline for gap-closure verification). */
  cells: number;
  /** Refused live requests inside this gap (present with `liveRefusals`). */
  liveRefusals?: number;
  /** "live": seeded from refused requests the coverage sweep has no gap for. */
  source?: "live";
  /** Refused vectors to re-assess after a retrain (live gaps only). */
  probes?: Array<{ dx: number; dy: number }>;
  /** Human prompt, e.g. `3 "drag" drags toward ~90° (±45°), 283–1131 px`. */
  prompt: string;
};

/** Compact learning-curve summary carried on a label plan. */
export type LabelLearningCurveSummary = {
  candidate: string;
  verdict: LearningCurveVerdict;
  predictedErrorPx?: number;
  asymptotePx?: number;
  demonstrationsForTarget?: number;
};

export type LabelDemonstrationPlan = {
  label: string;
  /** Demonstrations currently stored. */
  episodes: number;
  /** Demonstrations wanted in total. */
  target: number;
  /** `max(0, target - episodes)`. */
  needed: number;
  /** Why `needed > 0` (empty when the label is covered). */
  reasons: DemonstrationPlanReason[];
  /** Segmented dataset split: `<base>/<kind>`. Absent for unsegmented labels. */
  segment?: { base: string; kind: MovementSegmentKind };
  /** Kind serving this label in the last promotion record. */
  winnerKind?: string;
  /** Present when the best two kinds are within the CV noise of each other. */
  uncertainty?: { best: string; runnerUp: string; gap: number; noise: number };
  /** Demonstrations stored since the record was trained (absent with no record). */
  newSinceTraining?: number;
  /** True when the record lacks this label or `newSinceTraining` passed `retrainFraction`. */
  retrainSuggested: boolean;
  /** Present when a learning curve was supplied for this label. */
  learningCurve?: LabelLearningCurveSummary;
  /** "try-another-kind" when the label's learning curve plateaued or cannot reach the target. */
  advice?: "try-another-kind";
  /** Coverage gaps planned for this label (present when a supported coverage map was supplied). */
  coverageGaps?: PlannedCoverageGap[];
  /** Covered fraction of the label's coverage map, when supplied. */
  coveredFraction?: number;
  /** Fate of the previous plan's gaps under the new coverage map (with `previous` + `coverage`). */
  gapClosure?: GapClosureReport;
  /** Placement of refused live requests (with `coverage` + `liveRefusals`). */
  liveRefusals?: LiveRefusalPlacement;
};

export type PlannedRecordCall = {
  method: "movement.record.start";
  params: { label: string; until?: GestureQuota; segment?: false };
  /** Demonstrations this call is meant to collect. */
  needed: number;
  /** Set on calls that target one coverage gap (absent on count-quota calls). */
  reason?: "coverage-gap";
  /** What to demonstrate (gap calls only). */
  prompt?: string;
  /** Representative drag vector for the prompt (gap calls only). */
  vector?: { dx: number; dy: number };
};

export type DemonstrationPlan = {
  modelName?: string;
  folds: number;
  minPerFold: number;
  /** Baseline coverage target every label is held to. */
  coverageTarget: number;
  labels: LabelDemonstrationPlan[];
  recordCalls: PlannedRecordCall[];
  totalNeeded: number;
  /** True when no label needs more demonstrations. */
  ready: boolean;
  /** True when at least one label suggests a retrain. */
  retrainSuggested: boolean;
  message: string;
  /** Plan-history bookkeeping (`movement.plan { model, coverage: true }` only). */
  history?: DemonstrationPlanHistoryStatus;
};

export type DemonstrationPlanHistoryStatus = {
  /** Where `previous` came from: the request, the stored history, or nowhere. */
  previousFrom: "params" | "history" | "none";
  /** Model version (`createdAt`) of the history entry used as `previous`. */
  previousModelCreatedAt?: string;
  /** True when this plan was appended (first plan against this model version). */
  saved: boolean;
  /** Live-refusal gaps added to the entry already stored for this model version. */
  mergedLiveGaps?: number;
  /** Entries stored after this call. */
  entries: number;
};

export type DatasetCount = { label: string; episodes: number };

/** Split `<base>/<kind>` dataset labels produced by segmentation. */
export function splitSegmentLabel(label: string): { base: string; kind: MovementSegmentKind } | undefined {
  const slash = label.lastIndexOf("/");
  if (slash <= 0) return undefined;
  const kind = label.slice(slash + 1);
  if (!(PLAN_SEGMENT_KINDS as readonly string[]).includes(kind)) return undefined;
  return { base: label.slice(0, slash), kind: kind as MovementSegmentKind };
}

export function planDemonstrations(
  datasets: DatasetCount[],
  record?: MovementPromotionRecord,
  options: DemonstrationPlanOptions = {},
): DemonstrationPlan {
  const folds = Math.max(2, Math.floor(options.folds ?? (record && record.folds >= 2 ? record.folds : 5)));
  const minPerFold = Math.max(1, Math.floor(options.minPerFold ?? 2));
  const minPlausibility = Math.max(1, Math.floor(options.minPlausibility ?? 3));
  const maxTarget = Math.max(1, Math.floor(options.maxTarget ?? 100));
  const retrainFraction = Math.max(0, options.retrainFraction ?? 0.2);
  const maxCoverageGaps = Math.max(0, Math.floor(options.maxCoverageGaps ?? 3));
  const coverageTarget = Math.min(maxTarget, Math.max(folds * minPerFold, minPlausibility));

  const counts = new Map<string, number>();
  for (const d of datasets) counts.set(d.label, (counts.get(d.label) ?? 0) + Math.max(0, d.episodes));
  // Labels the model was trained on but whose data is gone (purged) still need demonstrations.
  for (const label of record?.labels ?? []) if (!counts.has(label)) counts.set(label, 0);

  const labels: LabelDemonstrationPlan[] = [];
  for (const label of [...counts.keys()].sort()) {
    const episodes = counts.get(label)!;
    const reasons: DemonstrationPlanReason[] = [];
    let target = coverageTarget;
    if (episodes < folds * minPerFold) reasons.push("coverage");
    if (episodes < minPlausibility) reasons.push("plausibility");

    const uncertainty = record ? labelUncertainty(record.scores, label) : undefined;
    if (uncertainty) {
      const evaluated = Math.max(1, episodes);
      const wanted = uncertainty.gap > 0 ? Math.ceil(evaluated * (uncertainty.noise / uncertainty.gap) ** 2 - 1e-9) : maxTarget;
      const uncertainTarget = Math.min(maxTarget, Math.max(wanted, episodes + 1));
      if (uncertainTarget > episodes) {
        target = Math.max(target, uncertainTarget);
        reasons.push("uncertain-winner");
      }
    }

    const curve = options.learningCurves?.find((c) => c.label === label);
    let advice: LabelDemonstrationPlan["advice"];
    if (curve?.verdict === "plateau" || curve?.verdict === "unreachable") advice = "try-another-kind";
    if (curve?.verdict === "record-more" && curve.demonstrationsForTarget !== undefined) {
      const curveTarget = Math.min(maxTarget, curve.demonstrationsForTarget);
      if (curveTarget > target && curveTarget > episodes) {
        target = curveTarget;
        reasons.push("learning-curve");
      }
    }

    const map = options.coverage?.find((m) => m.label === label);
    const probeFn = options.probe;
    const probe = probeFn ? (v: { dx: number; dy: number }) => probeFn(label, v) : undefined;
    const prev = options.previous?.find((p) => p.label === label);
    let gapClosure: GapClosureReport | undefined;
    if (map && prev?.coverageGaps && prev.coverageGaps.length > 0) {
      const recorded = prev.episodes !== undefined ? episodes - prev.episodes : undefined;
      gapClosure = verifyGapClosure(prev.coverageGaps, map, {
        episodes,
        ...(recorded !== undefined ? { recorded } : {}),
        ...(probe ? { probe } : {}),
      });
      if (gapClosure.escalate) advice = "try-another-kind";
    }
    let coverageGaps: PlannedCoverageGap[] | undefined;
    let liveRefusals: LiveRefusalPlacement | undefined;
    if (map?.supported) {
      // Escalated regions resisted their demonstrations: asking for the same drags again would loop.
      const stuck = gapClosure?.verdicts.filter((v) => v.escalate) ?? [];
      const refusedAt = (options.liveRefusals?.find((r) => r.label === label)?.vectors ?? []).flatMap(toPolarRequest);
      const hits = (g: CoverageGap) => refusedAt.filter((p) => inGapRegion(g, p.directionDeg, p.distancePx)).length;
      const inAny = (p: { directionDeg: number; distancePx: number }, regions: readonly PolarRegion[]) =>
        regions.some((g) => inGapRegion(g, p.directionDeg, p.distancePx));
      // A stuck live gap is a small region: it must not veto a whole mapped sector, only its own refusals.
      const stuckMapped = stuck.filter((v) => v.source !== "live");
      const mapped: Array<{ gap: CoverageGap | LiveCoverageGap; hits: number }> = map.gaps
        .filter((g) => !stuckMapped.some((v) => gapRegionsOverlap(v, g)))
        .map((gap) => ({ gap, hits: hits(gap) }));
      const seeded = seedLiveGaps(
        label,
        refusedAt.filter((p) => !inAny(p, map.gaps) && !inAny(p, stuck)),
        {
          ...(options.minLiveGapRefusals !== undefined ? { minRefusals: options.minLiveGapRefusals } : {}),
          ...(probe ? { probe } : {}),
        },
      ).map((gap) => ({ gap, hits: gap.refusals }));
      const open = [...mapped, ...seeded].map((g, rank) => ({ ...g, rank }));
      // Gaps where users were actually refused come first (stable: map rank breaks ties).
      if (refusedAt.length > 0) open.sort((a, b) => b.hits - a.hits || a.rank - b.rank);
      const chosen = open.slice(0, maxCoverageGaps);
      coverageGaps = chosen.map(({ gap, hits: n }) => toPlannedGap(gap, refusedAt.length > 0 ? n : undefined));
      if (refusedAt.length > 0) {
        const plannedGaps = chosen.map((c) => c.gap).filter((g) => !("source" in g));
        const inLiveGaps = chosen.reduce((n, { gap }) => n + ("source" in gap ? gap.refusals : 0), 0);
        const inPlannedGaps = refusedAt.filter((p) => inAny(p, plannedGaps)).length;
        const inMap = refusedAt.filter((p) => inAny(p, map.gaps)).length;
        liveRefusals = {
          total: refusedAt.length,
          inPlannedGaps,
          inUnplannedGaps: inMap - inPlannedGaps,
          outsideGaps: refusedAt.length - inMap,
          ...(inLiveGaps > 0 ? { inLiveGaps } : {}),
        };
      }
      const gapDemos = coverageGaps.reduce((n, g) => n + g.demonstrations, 0);
      if (gapDemos > 0) {
        // Gap demonstrations are new data in specific regions: they add to what is stored,
        // whatever the count quota (or maxTarget) says. maxCoverageGaps bounds them instead.
        const gapTarget = episodes + gapDemos;
        if (gapTarget > target) target = gapTarget;
        if (gapTarget > episodes) reasons.push("coverage-gap");
      }
    }

    const trained = record?.labels.includes(label) ?? false;
    let newSinceTraining: number | undefined;
    let retrainSuggested = false;
    if (record) {
      if (!trained) {
        if (episodes > 0) reasons.push("untrained");
        retrainSuggested = episodes >= minPlausibility;
      } else {
        const atTraining = trainedCount(record.scores, label);
        if (atTraining !== undefined) {
          newSinceTraining = Math.max(0, episodes - atTraining);
          retrainSuggested = newSinceTraining > 0 && newSinceTraining >= Math.max(1, atTraining * retrainFraction);
        }
      }
    }

    const needed = Math.max(0, target - episodes);
    const winnerKind = record?.routes?.[label]?.kind ?? (trained && record ? record.winner.kind : undefined);
    const segment = splitSegmentLabel(label);
    labels.push({
      label,
      episodes,
      target,
      needed,
      // "untrained" is informational; the other reasons only matter while demonstrations are missing.
      reasons: needed > 0 ? reasons : reasons.filter((r) => r === "untrained"),
      ...(segment ? { segment } : {}),
      ...(winnerKind ? { winnerKind } : {}),
      ...(uncertainty ? { uncertainty } : {}),
      ...(newSinceTraining !== undefined ? { newSinceTraining } : {}),
      retrainSuggested,
      ...(curve ? { learningCurve: summarizeCurve(curve) } : {}),
      ...(advice ? { advice } : {}),
      ...(coverageGaps ? { coverageGaps } : {}),
      ...(map?.supported ? { coveredFraction: map.coveredFraction } : {}),
      ...(gapClosure ? { gapClosure } : {}),
      ...(liveRefusals ? { liveRefusals } : {}),
    });
  }

  const recordCalls = buildRecordCalls(labels);
  const totalNeeded = labels.reduce((sum, l) => sum + l.needed, 0);
  const plan: DemonstrationPlan = {
    ...(record ? { modelName: record.name } : {}),
    folds,
    minPerFold,
    coverageTarget,
    labels,
    recordCalls,
    totalNeeded,
    ready: totalNeeded === 0,
    retrainSuggested: labels.some((l) => l.retrainSuggested),
    message: "",
  };
  plan.message = describePlan(plan);
  return plan;
}

/**
 * The gesture quota a recording of `base` should collect: the `needed`
 * counts of its `<base>/<kind>` labels. Undefined when nothing is needed.
 */
export function quotaForBaseLabel(plan: DemonstrationPlan, base: string): GestureQuota | undefined {
  const quota: GestureQuota = {};
  for (const l of plan.labels) {
    if (l.segment?.base === base && l.needed > 0) quota[l.segment.kind] = l.needed;
  }
  return Object.keys(quota).length > 0 ? quota : undefined;
}

export function describePlan(plan: DemonstrationPlan): string {
  const head = plan.modelName ? `${plan.modelName}: ` : "";
  if (plan.labels.length === 0) return `${head}no movement datasets yet; record demonstrations first.`;
  const retrain = plan.retrainSuggested
    ? ` Retrain suggested (${plan.labels
        .filter((l) => l.retrainSuggested)
        .map((l) => l.label)
        .join(", ")}).`
    : "";
  const gapCalls = plan.recordCalls.filter((c) => c.reason === "coverage-gap");
  const holes = gapCalls.length > 0 ? ` Coverage gaps: ${gapCalls.map((c) => c.prompt).join("; ")}.` : "";
  const stuck = plan.labels.filter((l) => l.advice === "try-another-kind").map((l) => l.label);
  const advice = stuck.length > 0 ? ` Plateaued — try another model kind (${stuck.join(", ")}).` : "";
  const closure = plan.labels
    .filter((l) => l.gapClosure && l.gapClosure.verdicts.length > 0)
    .map((l) => {
      const g = l.gapClosure!;
      const esc = g.escalate ? `, ${g.verdicts.filter((v) => v.escalate).length} resisted their demonstrations` : "";
      return `${l.label} ${g.closed} closed / ${g.shrunk} shrunk / ${g.open} open${esc}`;
    });
  const closed = closure.length > 0 ? ` Previous gaps: ${closure.join("; ")}.` : "";
  const blind = plan.labels
    .map((l) => ({ ...l, unplanned: (l.liveRefusals?.outsideGaps ?? 0) - (l.liveRefusals?.inLiveGaps ?? 0) }))
    .filter((l) => l.unplanned > 0)
    .map((l) => `${l.label} ${l.unplanned}/${l.liveRefusals!.total}`);
  const offMap =
    blind.length > 0
      ? ` Live refusals outside every mapped gap (${blind.join(", ")}): the coverage sweep misses them — widen the grid or tighten thresholds.`
      : "";
  if (plan.ready) {
    return `${head}all ${plan.labels.length} labels covered (${plan.folds}-fold CV, ≥${plan.minPerFold}/fold).${closed}${offMap}${retrain}${advice}`;
  }
  const parts = plan.labels
    .filter((l) => l.needed > 0)
    .map((l) => `${l.label} ${l.episodes}/${l.target} (+${l.needed}: ${l.reasons.join(", ")})`);
  return `${head}${plan.totalNeeded} more demonstrations needed — ${parts.join("; ")}.${holes}${closed}${offMap}${retrain}${advice}`;
}

function summarizeCurve(curve: LearningCurveAnalysis): LabelLearningCurveSummary {
  return {
    candidate: curve.candidate,
    verdict: curve.verdict,
    ...(curve.predictedErrorPx !== undefined ? { predictedErrorPx: curve.predictedErrorPx } : {}),
    ...(curve.asymptotePx !== undefined ? { asymptotePx: curve.asymptotePx } : {}),
    ...(curve.demonstrationsForTarget !== undefined ? { demonstrationsForTarget: curve.demonstrationsForTarget } : {}),
  };
}

type PolarRegion = Pick<CoverageGap, "centerDeg" | "spreadDeg" | "distanceRangePx">;

function toPlannedGap(gap: CoverageGap | LiveCoverageGap, liveRefusals?: number): PlannedCoverageGap {
  return {
    centerDeg: gap.centerDeg,
    spreadDeg: gap.spreadDeg,
    distanceRangePx: [gap.distanceRangePx[0], gap.distanceRangePx[1]],
    vector: { dx: gap.vector.dx, dy: gap.vector.dy },
    demonstrations: gap.demonstrations,
    worstSeverity: gap.worstSeverity,
    cells: gap.cells,
    ...(liveRefusals !== undefined ? { liveRefusals } : {}),
    ...("source" in gap ? { source: gap.source, probes: gap.probes } : {}),
    prompt: liveRefusals ? `${gap.description} — ${liveRefusals} live request${liveRefusals === 1 ? "" : "s"} refused here` : gap.description,
  };
}

function buildRecordCalls(labels: LabelDemonstrationPlan[]): PlannedRecordCall[] {
  const byBase = new Map<string, { quota: GestureQuota; needed: number }>();
  const calls: PlannedRecordCall[] = [];
  const gapCalls: PlannedRecordCall[] = [];
  for (const l of labels) {
    if (l.needed <= 0) continue;
    // Gap calls take their demonstrations first (in rank order); the count-quota call gets the rest.
    let remaining = l.needed;
    for (const gap of l.coverageGaps ?? []) {
      const n = Math.min(gap.demonstrations, remaining);
      if (n <= 0) break;
      remaining -= n;
      const params: PlannedRecordCall["params"] = l.segment
        ? { label: l.segment.base, until: { [l.segment.kind]: n } }
        : { label: l.label, segment: false };
      gapCalls.push({ method: "movement.record.start", params, needed: n, reason: "coverage-gap", prompt: gap.prompt, vector: gap.vector });
    }
    if (remaining <= 0) continue;
    if (l.segment) {
      const entry = byBase.get(l.segment.base) ?? { quota: {}, needed: 0 };
      entry.quota[l.segment.kind] = remaining;
      entry.needed += remaining;
      byBase.set(l.segment.base, entry);
    } else {
      // Unsegmented datasets hold whole recordings; a gesture quota cannot count them.
      calls.push({ method: "movement.record.start", params: { label: l.label, segment: false }, needed: remaining });
    }
  }
  for (const [base, { quota, needed }] of byBase) {
    calls.push({ method: "movement.record.start", params: { label: base, until: quota }, needed });
  }
  // Count-quota calls first (largest first), then gap calls in plan order (labels sorted, gaps ranked).
  return [...calls.sort((a, b) => b.needed - a.needed || a.params.label.localeCompare(b.params.label)), ...gapCalls];
}

/** Held-out count for a label at training time (each episode is held out exactly once in k-fold CV). */
function trainedCount(scores: MovementCandidateScore[], label: string): number | undefined {
  let best: number | undefined;
  for (const s of scores) {
    if (s.name === "mixture") continue;
    const n = s.perLabel?.[label]?.evaluated;
    if (n !== undefined) best = Math.max(best ?? 0, n);
  }
  return best;
}

function labelUncertainty(
  scores: MovementCandidateScore[],
  label: string,
): LabelDemonstrationPlan["uncertainty"] | undefined {
  const ranked = scores
    .filter((s) => s.name !== "mixture" && (s.perLabel?.[label]?.evaluated ?? 0) > 0)
    .map((s) => ({ name: s.name, error: s.perLabel![label]!.meanNormalizedError, sd: s.foldStdDev }))
    .sort((a, b) => a.error - b.error);
  if (ranked.length < 2) return undefined;
  const [best, runnerUp] = [ranked[0]!, ranked[1]!];
  const gap = runnerUp.error - best.error;
  const noise = Math.max(best.sd, runnerUp.sd);
  if (!(noise > 0) || gap >= noise) return undefined;
  return { best: best.name, runnerUp: runnerUp.name, gap, noise };
}
