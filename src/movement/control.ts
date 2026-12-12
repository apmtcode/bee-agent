import { assessMovementConfidence, type MovementConfidence } from "./confidence.js";
import { mapMovementCoverage, probeMovementCoverage, type CoverageMapOptions, type MovementCoverageMap } from "./coverage-map.js";
import { MovementCoverageLossError } from "./coverage-delta.js";
import {
  createActuationStack,
  guardedReplay,
  type ActuationProfileName,
  type GuardedReplayResult,
} from "./actuation-stack.js";
import { FileAuditSink, type AuditSink } from "./audit.js";
import {
  anchorAuditHead,
  tailAuditDir,
  verifyAuditTrail,
  type AuditAnchorRecord,
  type AuditHeadAnchor,
  type AuditTailResult,
  type AuditTrailVerification,
} from "./audit-guard.js";
import type { MovementEpisode, MovementEvent, Point } from "./events.js";
import { GovernorViolationError, type GovernorStats, type ScreenRegion } from "./governor.js";
import {
  fitPlausibilityProfile,
  ImplausibleEpisodeError,
  PLAUSIBILITY_FEATURES,
  type PlausibilityFeature,
  type PlausibilityProfile,
} from "./plausibility.js";
import { RecordingActuator, type InputActuator, type ReplayResult } from "./replay.js";
import {
  assessNewDemonstrations,
  compareDemonstrations,
  describeComparison,
  type DemonstrationComparison,
  type DemonstrationComparisonReport,
} from "./compare.js";
import { detectSessionDrift, type SessionDriftAssessment } from "./drift.js";
import type { SafeActuatorReleaseReport } from "./safe-actuator.js";
import type { MovementGenerateRequest, MovementModel } from "./model.js";
import {
  MOVEMENT_CANDIDATE_REGISTRY,
  resolveMovementCandidates,
  trainAndPromoteMovementModel,
  type MovementCandidate,
  type MovementPromotionRecord,
  type MovementPromotionRoute,
} from "./promotion.js";
import {
  MovementRecordingManager,
  type MovementRecordingStatus,
  type MovementRecordingSummary,
} from "./recording-session.js";
import type { InputEventSource } from "./source.js";
import type { MovementSegmentKind } from "./segment.js";
import type { GestureQuota } from "./gesture-counter.js";
import { parsePriorCoverageGap, type PriorCoverageGap } from "./gap-closure.js";
import {
  appendPlanHistory,
  DEFAULT_PLAN_HISTORY_KEEP,
  entryToPreviousPlan,
  previousFromHistory,
  summarizePlanHistory,
  toPlanHistoryEntry,
  type PlanHistory,
  type PlanHistoryEntry,
  type PlanHistorySummary,
} from "./plan-history.js";
import { planDemonstrations, quotaForBaseLabel, type DemonstrationPlan, type DemonstrationPlanOptions, type PreviousLabelPlan } from "./plan.js";
import { analyzeLearningCurve, type LearningCurveAnalysis, type LearningCurveOptions } from "./learning-curve.js";
import { measureGateStrength, type GateStrengthOptions, type GateStrengthReport } from "./gate-strength.js";
import {
  appendGateOutcome,
  assessGateDrift,
  classifyLiveOutcome,
  emptyGateDriftLedger,
  liveRefusalVectors,
  markGateDriftAlert,
  parseGateDriftLedger,
  type GateDriftLedger,
  type GateDriftOptions,
  type GateDriftReport,
} from "./gate-drift.js";
import {
  MovementConsentError,
  type FileMovementDatasetStore,
  type MovementPurgeResult,
  type RestoreQuarantineResult,
} from "./store.js";
import type { MovementQuarantineMark } from "./events.js";

/**
 * Control-plane facade for the movement-learning subsystem. The operator
 * server delegates every `movement.*` RPC here, so the server stays a thin
 * router and the subsystem stays testable without HTTP or a runtime.
 *
 * Input sources are resolved by name through `sources`; production registers
 * an OS adapter, tests register simulated sources.
 *
 * `movement.generate` returns an episode only. `movement.replay` sends a
 * generated episode (or a stored demonstration: `dataset` + `episode`)
 * through the full safety stack (plausibility gate,
 * governor, SafeActuator release guarantees). By default it targets the
 * built-in "dry-run" actuator on a virtual clock and reports exactly what
 * would have been performed. Real actuation requires all of: a registered
 * actuator, `allowLiveActuation` on the service, an audit sink, and
 * `live: true` on the request.
 */

export type MovementSourceFactory = () => InputEventSource;

export type MovementControlServiceOptions = {
  store: FileMovementDatasetStore;
  /** Named input sources. The first entry is the default for `movement.record.start`. */
  sources: Record<string, MovementSourceFactory>;
  manager?: MovementRecordingManager;
  now?: () => Date;
  /** Named real actuators (OS adapters). "dry-run" is reserved and always available. */
  actuators?: Record<string, () => InputActuator>;
  /** Master switch for non-dry-run replay. Default false. */
  allowLiveActuation?: boolean;
  /** Audit sink for live replay. Live replay is refused without one. */
  auditSink?: AuditSink;
  /** Install the SIGINT/SIGTERM release guard during live replay. Default true. */
  installSignalGuard?: boolean;
  /**
   * Head anchor stored outside the movement root. With a `FileAuditSink`, it is
   * updated after every live replay and checked before the next one, so
   * truncating the audit log refuses actuation.
   */
  auditAnchor?: AuditHeadAnchor;
  /**
   * Verify the audit chain (and anchor) before live replay when the sink is a
   * `FileAuditSink`. Default true. A broken chain refuses actuation (fail-closed).
   */
  verifyAuditBeforeLive?: boolean;
  /** Required anchor of the oldest audit day file. Default genesis; `"any"` when retention prunes. */
  auditFirstAnchor?: string | "any";
  /**
   * Track live confidence-gate outcomes of model generate/replay per label and
   * test them against the promotion record's cross-validated refusal rate
   * (`gate-drift.ts`). Default true.
   */
  trackGateDrift?: boolean;
  gateDrift?: GateDriftOptions;
  /** Called once per drift episode (`newlyDetected`), e.g. to publish `movement.gate.drift`. */
  onGateDrift?: (report: GateDriftReport) => void;
};

export const DRY_RUN_ACTUATOR = "dry-run";

/** Where a replayed episode came from. */
export type MovementReplaySource =
  | { kind: "model"; model: string }
  | {
      kind: "dataset";
      dataset: string;
      episodeId: string;
      /** Zero-based position of the episode in its dataset. */
      index: number;
      /** Which plausibility gate was applied to the demonstration. */
      gate: "model-profile" | "leave-one-out" | "skipped";
    };

export type MovementReplaySummary = {
  /** Model name, or the dataset label for stored demonstrations. */
  model: string;
  /** Model kind, or "demonstration" for stored demonstrations. */
  kind: string;
  source: MovementReplaySource;
  label: string;
  actuator: string;
  dryRun: boolean;
  profile: ActuationProfileName;
  replay: ReplayResult;
  governor: GovernorStats;
  plausibility: { plausible: true; worst?: { feature: PlausibilityFeature; score: number }; skipped?: true };
  /** Model replays whose model can estimate uncertainty: the confidence gate's verdict. */
  confidence?: MovementConfidence;
  /** Present when live gate refusals for this label are drifting above the CV rate. */
  gateDrift?: GateDriftReport;
  release: SafeActuatorReleaseReport;
  /** Live replay with a `FileAuditSink`: where the records went and the chain state around the replay. */
  audit?: MovementReplayAudit;
  /** Dry-run only: the events the actuator would have performed (after clamping), capped. */
  performed?: MovementEvent[];
  performedTruncated?: boolean;
  message: string;
};

export type MovementReplayAudit = {
  /** Day file the replay's records were appended to. */
  path: string;
  /** Chain head after the replay. */
  head?: string;
  /** Anchor written after the replay (absent without `auditAnchor`). */
  anchor?: AuditAnchorRecord;
  /** Saving the anchor failed (the replay result itself still stands). */
  anchorError?: string;
  /** Pre-flight verification, when it ran. */
  preflight?: { lines: number; anchored: boolean; unanchoredLines?: number };
};

export type MovementGenerateSummary = {
  model: string;
  kind: string;
  dryRun: true;
  episode: MovementEpisode;
  /** Present when the model can estimate per-request uncertainty. */
  confidence?: MovementConfidence;
  /** Present when live gate refusals for this label are drifting above the CV rate. */
  gateDrift?: GateDriftReport;
};

/** `movement.gate.drift`: live-vs-CV refusal drift per label of a model. */
export type MovementGateDriftSummary = {
  model: string;
  promotionCreatedAt?: string;
  labels: GateDriftReport[];
  drifting: string[];
  /** `reset: true` cleared the windows. */
  reset?: true;
  message: string;
};

export type MovementAuditTailSummary = AuditTailResult & { dir: string };

const MAX_REPORTED_EVENTS = 2000;
const DEFAULT_AUDIT_TAIL = 50;
const MAX_AUDIT_TAIL = 1000;
const AUDIT_KINDS: ReadonlySet<string> = new Set(["forwarded", "rejected", "clamped", "delayed", "release", "error"]);

const GESTURE_KINDS: ReadonlySet<string> = new Set<MovementSegmentKind>([
  "drag",
  "click",
  "move-to",
  "move",
  "scroll",
  "typing",
  "chord",
]);

/** Validate an `until` gesture quota: `{ drag: 20, click: 10 }` with known kinds and positive integers. */
function parseGestureQuota(value: unknown): GestureQuota | undefined {
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "object" || Array.isArray(value)) {
    throw new MovementControlError("INVALID_REQUEST", "until must be an object of gesture kind → count");
  }
  const quota: GestureQuota = {};
  for (const [kind, n] of Object.entries(value as Record<string, unknown>)) {
    if (!GESTURE_KINDS.has(kind)) {
      throw new MovementControlError(
        "INVALID_REQUEST",
        `until: unknown gesture kind "${kind}" (expected one of ${[...GESTURE_KINDS].join(", ")})`,
      );
    }
    if (typeof n !== "number" || !Number.isInteger(n) || n <= 0) {
      throw new MovementControlError("INVALID_REQUEST", `until.${kind} must be a positive integer`);
    }
    quota[kind as MovementSegmentKind] = n;
  }
  if (Object.keys(quota).length === 0) {
    throw new MovementControlError("INVALID_REQUEST", "until must name at least one gesture kind");
  }
  return quota;
}

export class MovementControlError extends Error {
  constructor(
    readonly code: "INVALID_REQUEST" | "NOT_FOUND" | "CONSENT_REQUIRED" | "AUDIT_TAMPERED",
    message: string,
  ) {
    super(message);
    this.name = "MovementControlError";
  }
}

export type MovementTrainSummary = {
  name: string;
  winner: MovementPromotionRecord["winner"];
  reason: MovementPromotionRecord["reason"];
  strategy: NonNullable<MovementPromotionRecord["strategy"]>;
  episodes: number;
  labels: string[];
  folds: number;
  regressed: boolean;
  routes?: Record<string, MovementPromotionRoute>;
  scores: Array<{ name: string; kind: string; evaluated: number; meanNormalizedError: number; meanErrorPx: number }>;
  modelPath: string;
  recordPath: string;
  /** Plausibility gate fitted on the training demonstrations (used by `movement.replay`). */
  plausibilityPath: string;
  /** Labels with enough demonstrations to be profiled; others cannot be replayed. */
  plausibilityLabels: string[];
  /** Quarantined demonstrations per trained label excluded from this run. */
  quarantined?: Record<string, number>;
  /** Coverage-delta check vs the incumbent (`coverageCheck: true`). */
  coverage?: MovementPromotionRecord["coverage"];
  /** Cross-validated confidence-gate strength of the winner (default on; `gateStrength: false` skips). */
  gate?: MovementPromotionRecord["gate"];
  gateError?: string;
  /** One-line, human-readable outcome for CLIs and chat channels. */
  message: string;
};

export type MovementConsentRevokedResult = {
  /** Sessions under the revoked grant, stopped and discarded without persisting. */
  discardedRecordings: string[];
  purge: MovementPurgeResult;
};

export const MOVEMENT_CONTROL_METHODS = [
  "movement.sources.list",
  "movement.datasets.list",
  "movement.record.start",
  "movement.record.status",
  "movement.record.stop",
  "movement.train",
  "movement.models.get",
  "movement.generate",
  "movement.replay",
  "movement.compare",
  "movement.plan",
  "movement.plan.history",
  "movement.learningCurve",
  "movement.coverage",
  "movement.gate.strength",
  "movement.gate.drift",
  "movement.quarantine.list",
  "movement.quarantine.restore",
  "movement.audit.verify",
  "movement.audit.tail",
] as const;

/** `movement.gate.strength`: cross-validated usefulness of the replay confidence gate. */
export type MovementGateStrengthSummary = Omit<GateStrengthReport, "samples"> & {
  /** Promotion record whose winner chose the candidate, if any. */
  modelName?: string;
  /** Per held-out request detail; only with `samples: true`. */
  samples?: GateStrengthReport["samples"];
};

export type MovementLearningCurveSummary = {
  /** Promotion record whose per-label winners chose the candidates, if any. */
  modelName?: string;
  curves: LearningCurveAnalysis[];
  /** Labels whose curve plateaued or cannot reach the target. */
  tryAnotherKind: string[];
  message: string;
};

export type MovementCompareSummary = DemonstrationComparisonReport & {
  dataset: string;
  /** Model whose generations were diffed against each demonstration, if any. */
  modelName?: string;
  /** True when `ranked` was cut to `top` entries. */
  truncated?: boolean;
  /** Present when `quarantine: true` was requested. */
  quarantine?: {
    /** Outlier episode ids moved to the label's quarantine file. */
    quarantined: string[];
    /** Why nothing was quarantined although outliers were flagged (e.g. the fraction cap). */
    skipped?: string;
  };
  message: string;
};

export type MovementHygieneMode = "report" | "quarantine";

export type MovementRecordingHygieneDataset = {
  dataset: string;
  /** Demonstrations this session appended to the dataset. */
  assessed: number;
  /** Pre-existing demonstrations the gate was fitted on. */
  baseline: number;
  profiled: number;
  outliers: number;
  /** Flagged new demonstrations, most suspicious first. */
  flagged: DemonstrationComparison[];
  /** Mode "quarantine": ids moved to the label's quarantine file. */
  quarantined?: string[];
  /** Mode "quarantine": why flagged demonstrations were left in place. */
  skipped?: string;
  /**
   * Present when most new demonstrations were flagged: "drift" (consistent
   * group shift — a different movement, with `suggestedLabel`) or "glitches".
   */
  drift?: SessionDriftAssessment;
};

export type MovementRecordingHygiene = {
  mode: MovementHygieneMode;
  maxScore: number;
  datasets: MovementRecordingHygieneDataset[];
  outliers: number;
  quarantined: number;
  message: string;
};

export type MovementRecordingStopSummary = MovementRecordingSummary & {
  /** Present when `hygiene` was requested on `movement.record.stop`. */
  hygiene?: MovementRecordingHygiene;
};

export type MovementQuarantineListResult = {
  datasets: Array<{
    label: string;
    episodes: Array<{ id: string; createdAt: string; mark?: MovementQuarantineMark }>;
  }>;
  total: number;
};

export type MovementCoverageSummary = MovementCoverageMap & { model: string; kind: string };

export type MovementQuarantineRestoreSummary = RestoreQuarantineResult & { message: string };

const DEFAULT_COMPARE_TOP = 20;
/**
 * `movement.compare { quarantine: true }` refuses to set aside more than this
 * fraction of a dataset: when that many demonstrations look abnormal, the
 * dataset is probably mislabeled or bimodal, and a human should look first.
 */
const DEFAULT_MAX_QUARANTINE_FRACTION = 0.3;

export type MovementControlMethod = (typeof MOVEMENT_CONTROL_METHODS)[number];

export function isMovementControlMethod(method: string): method is MovementControlMethod {
  return (MOVEMENT_CONTROL_METHODS as readonly string[]).includes(method);
}

type Params = Record<string, unknown> | undefined;

export class MovementControlService {
  readonly manager: MovementRecordingManager;
  private readonly store: FileMovementDatasetStore;
  private readonly sources: Record<string, MovementSourceFactory>;
  private readonly options: MovementControlServiceOptions;
  private liveReplayActive = false;
  /** Per-model serialization of gate-drift ledger read-modify-write. */
  private readonly gateDriftQueue = new Map<string, Promise<unknown>>();

  constructor(options: MovementControlServiceOptions) {
    if (options.actuators && DRY_RUN_ACTUATOR in options.actuators) {
      throw new Error(`actuator name "${DRY_RUN_ACTUATOR}" is reserved`);
    }
    this.options = options;
    this.store = options.store;
    this.sources = options.sources;
    this.manager = options.manager ?? new MovementRecordingManager({ store: options.store, now: options.now });
  }

  async handle(method: string, params?: Params): Promise<unknown> {
    try {
      return await this.dispatch(method, params);
    } catch (error) {
      if (error instanceof MovementConsentError) throw new MovementControlError("CONSENT_REQUIRED", error.message);
      throw error;
    }
  }

  private async dispatch(method: string, params: Params): Promise<unknown> {
    switch (method) {
      case "movement.sources.list":
        return Object.keys(this.sources).map((name, index) => ({ name, default: index === 0 }));
      case "movement.datasets.list":
        return await this.store.listDatasets();
      case "movement.record.start":
        return await this.startRecording(params);
      case "movement.record.status": {
        const id = optionalString(params, "id");
        if (id === undefined) return this.manager.list();
        const status = this.manager.status(id);
        if (!status) throw new MovementControlError("NOT_FOUND", `unknown movement recording: ${id}`);
        return status;
      }
      case "movement.record.stop":
        return await this.stopRecording(params);
      case "movement.train":
        return await this.train(params);
      case "movement.models.get": {
        const name = requiredString(params, "name");
        const record = await this.store.loadPromotionRecord<MovementPromotionRecord>(validModelName(this.store, name));
        if (!record) throw new MovementControlError("NOT_FOUND", `no promoted movement model: ${name}`);
        return record;
      }
      case "movement.generate":
        return await this.generate(params);
      case "movement.replay":
        return await this.replay(params);
      case "movement.compare":
        return await this.compare(params);
      case "movement.quarantine.list":
        return await this.listQuarantine(params);
      case "movement.quarantine.restore":
        return await this.restoreQuarantine(params);
      case "movement.plan":
        return await this.buildPlan(params);
      case "movement.plan.history":
        return await this.planHistory(params);
      case "movement.learningCurve":
        return await this.learningCurves(params);
      case "movement.coverage":
        return await this.coverage(params);
      case "movement.gate.strength":
        return await this.gateStrength(params);
      case "movement.gate.drift":
        return await this.gateDriftStatus(params);
      case "movement.audit.verify":
        return await this.verifyAudit();
      case "movement.audit.tail":
        return await this.tailAudit(params);
      default:
        throw new MovementControlError("INVALID_REQUEST", `unknown method: ${method}`);
    }
  }

  private async startRecording(params: Params): Promise<MovementRecordingStatus> {
    const label = requiredString(params, "label");
    const names = Object.keys(this.sources);
    const sourceName = optionalString(params, "source") ?? names[0];
    const factory = sourceName ? this.sources[sourceName] : undefined;
    if (!factory) {
      throw new MovementControlError(
        "INVALID_REQUEST",
        names.length === 0
          ? "no movement input sources are configured"
          : `unknown movement source: ${sourceName} (available: ${names.join(", ")})`,
      );
    }
    const segment = optionalBoolean(params, "segment");
    const until = params?.until === "auto" ? await this.autoQuota(label, params) : parseGestureQuota(params?.until);
    if (until && segment === false) {
      throw new MovementControlError("INVALID_REQUEST", "until requires segmentation (segment must not be false)");
    }
    try {
      return await this.manager.start({
        label,
        source: factory(),
        maxDurationMs: optionalPositive(params, "maxDurationMs"),
        maxEvents: optionalPositive(params, "maxEvents"),
        redactKeys: optionalBoolean(params, "redactKeys"),
        keepRaw: optionalBoolean(params, "keepRaw"),
        minSegmentEvents: optionalPositive(params, "minSegmentEvents"),
        ...(until ? { until } : {}),
        ...(segment === false ? { segment: false as const } : {}),
      });
    } catch (error) {
      if (error instanceof MovementConsentError) throw error;
      throw new MovementControlError("INVALID_REQUEST", error instanceof Error ? error.message : String(error));
    }
  }

  /**
   * Derive `until` from the demonstration plan: the missing counts of every
   * `<label>/<kind>` dataset (and of the model's labels when `model` names a
   * promotion record).
   */
  private async autoQuota(label: string, params: Params): Promise<GestureQuota> {
    const plan = await this.buildPlan(params);
    const quota = quotaForBaseLabel(plan, label);
    if (!quota) {
      const known = plan.labels.some((l) => l.segment?.base === label);
      throw new MovementControlError(
        "INVALID_REQUEST",
        known
          ? `until: "auto" — every ${label}/* dataset already meets its target; pass an explicit until to record more`
          : `until: "auto" — no ${label}/* datasets or model labels to plan from; pass an explicit until`,
      );
    }
    return quota;
  }

  /** Per-label demonstration targets from dataset sizes and (optionally) a promotion record. */
  private async buildPlan(params: Params): Promise<DemonstrationPlan> {
    const modelName = optionalString(params, "model");
    let record: MovementPromotionRecord | undefined;
    if (modelName !== undefined) {
      const name = validModelName(this.store, modelName);
      record = await this.store.loadPromotionRecord<MovementPromotionRecord>(name);
      if (!record) throw new MovementControlError("NOT_FOUND", `no promoted movement model: ${name}`);
    }
    const labels = optionalStringArray(params, "labels");
    for (const key of ["folds", "minPerFold", "maxTarget"] as const) {
      const v = optionalPositive(params, key);
      if (v !== undefined && !Number.isInteger(v)) {
        throw new MovementControlError("INVALID_REQUEST", `${key} must be a positive integer`);
      }
    }
    const folds = optionalPositive(params, "folds");
    if (folds !== undefined && folds < 2) throw new MovementControlError("INVALID_REQUEST", "folds must be ≥ 2");
    const retrainFraction = optionalNumber(params, "retrainFraction");
    if (retrainFraction !== undefined && retrainFraction < 0) {
      throw new MovementControlError("INVALID_REQUEST", "retrainFraction must be ≥ 0");
    }
    let datasets = (await this.store.listDatasets()).map(({ label, episodes }) => ({ label, episodes }));
    if (labels) {
      const wanted = new Set(labels);
      datasets = datasets.filter((d) => wanted.has(d.label));
      if (record) record = { ...record, labels: record.labels.filter((l) => wanted.has(l)) };
    }
    const withCurves = optionalBoolean(params, "learningCurve") === true;
    const curves = withCurves ? (await this.learningCurves(params, record, datasets.map((d) => d.label))).curves : undefined;
    const maxCoverageGaps = optionalNumber(params, "maxCoverageGaps");
    if (maxCoverageGaps !== undefined && !(Number.isInteger(maxCoverageGaps) && maxCoverageGaps >= 0)) {
      throw new MovementControlError("INVALID_REQUEST", "maxCoverageGaps must be a non-negative integer");
    }
    const minLiveGapRefusals = optionalPositive(params, "minLiveGapRefusals");
    if (minLiveGapRefusals !== undefined && !Number.isInteger(minLiveGapRefusals)) {
      throw new MovementControlError("INVALID_REQUEST", "minLiveGapRefusals must be a positive integer");
    }
    let previous = parsePreviousPlan(params?.previous);
    const planned = optionalBoolean(params, "coverage") === true ? await this.planCoverage(params, record, datasets) : undefined;
    const coverage = planned?.maps;
    // Plan history: coverage plans against a promoted model are persisted, and
    // `previous` defaults to the newest plan from an earlier model version.
    const useHistory = coverage !== undefined && record !== undefined && modelName !== undefined && optionalBoolean(params, "history") !== false;
    const historyKeep = optionalPositive(params, "historyKeep");
    if (historyKeep !== undefined && !Number.isInteger(historyKeep)) {
      throw new MovementControlError("INVALID_REQUEST", "historyKeep must be a positive integer");
    }
    let history: PlanHistory | undefined;
    let previousEntry: PlanHistoryEntry | undefined;
    if (useHistory && record && modelName !== undefined) {
      history = await this.store.loadPlanHistory(validModelName(this.store, modelName));
      if (!previous) {
        previousEntry = previousFromHistory(history, record.createdAt);
        if (previousEntry) previous = entryToPreviousPlan(previousEntry);
      }
    }
    // Drift-region capture: refused live requests steer which coverage gaps get planned first.
    let liveRefusals: ReturnType<typeof liveRefusalVectors> | undefined;
    if (coverage && record && modelName !== undefined && optionalBoolean(params, "liveRefusals") !== false) {
      const name = validModelName(this.store, modelName);
      liveRefusals = await this.withGateDriftLock(name, async () =>
        liveRefusalVectors(await this.loadGateDriftLedger(name, record!), coverage.map((m) => m.label)),
      );
    }
    const plan = planDemonstrations(datasets, record, {
      folds,
      minPerFold: optionalPositive(params, "minPerFold"),
      maxTarget: optionalPositive(params, "maxTarget"),
      retrainFraction,
      ...(curves ? { learningCurves: curves } : {}),
      ...(planned ? { coverage: planned.maps, probe: planned.probe } : {}),
      ...(minLiveGapRefusals !== undefined ? { minLiveGapRefusals } : {}),
      ...(maxCoverageGaps !== undefined ? { maxCoverageGaps } : {}),
      ...(previous ? { previous } : {}),
      ...(liveRefusals && liveRefusals.length > 0 ? { liveRefusals } : {}),
    });
    if (!useHistory || !history || !record || modelName === undefined) return plan;
    const now = (this.options.now ?? (() => new Date()))();
    const entry = toPlanHistoryEntry(plan, { createdAt: record.createdAt, winnerKind: record.winner.kind }, now.toISOString());
    const appended = appendPlanHistory(history, entry, historyKeep ?? DEFAULT_PLAN_HISTORY_KEEP);
    if (appended.saved || appended.mergedLiveGaps > 0) await this.store.savePlanHistory(validModelName(this.store, modelName), appended.history);
    return {
      ...plan,
      history: {
        previousFrom: params?.previous !== undefined ? "params" : previousEntry ? "history" : "none",
        ...(previousEntry ? { previousModelCreatedAt: previousEntry.modelCreatedAt } : {}),
        saved: appended.saved,
        ...(appended.mergedLiveGaps > 0 ? { mergedLiveGaps: appended.mergedLiveGaps } : {}),
        entries: appended.history.entries.length,
      },
    };
  }

  /** `movement.plan.history { model }`: covered-fraction trend per label across model versions. */
  private async planHistory(params: Params): Promise<PlanHistorySummary> {
    const name = validModelName(this.store, requiredString(params, "model"));
    return summarizePlanHistory(await this.store.loadPlanHistory(name));
  }

  /**
   * Coverage maps for `movement.plan { coverage: true }`: one per planned label
   * the saved model serves (default grid and gate thresholds, overridable with
   * the `movement.coverage` threshold params). Requires `model`.
   */
  private async planCoverage(
    params: Params,
    record: MovementPromotionRecord | undefined,
    datasets: Array<{ label: string }>,
  ): Promise<{ maps: MovementCoverageMap[]; probe: NonNullable<DemonstrationPlanOptions["probe"]> }> {
    const modelName = optionalString(params, "model");
    if (!record || modelName === undefined) throw new MovementControlError("INVALID_REQUEST", "coverage: true requires model");
    const name = validModelName(this.store, modelName);
    const model: MovementModel | undefined = await this.store.loadAnyModel(name);
    if (!model) throw new MovementControlError("NOT_FOUND", `no movement model: ${name}`);
    const options: CoverageMapOptions = {};
    for (const key of ["maxSpreadRatio", "maxExtrapolation", "maxNovelty"] as const) {
      const value = optionalPositive(params, key);
      if (value !== undefined) options[key] = value;
    }
    const served = new Set(model.labels());
    const labels = [...new Set([...datasets.map((d) => d.label), ...record.labels])].filter((l) => served.has(l)).sort();
    return {
      maps: labels.map((label) => mapMovementCoverage(model, label, options)),
      probe: (label, vector) => probeMovementCoverage(model, label, vector, options),
    };
  }

  /**
   * Nested-subsample learning curves per label (`learning-curve.ts`). The
   * candidate is `candidate` when given, else the label's promoted route (or
   * the record's winner) when `model` names a record, else "regression".
   * Gated by `allowTrainingExport` like training: it fits models on the data.
   */
  private async learningCurves(
    params: Params,
    preloadedRecord?: MovementPromotionRecord,
    preselectedLabels?: string[],
  ): Promise<MovementLearningCurveSummary> {
    let record = preloadedRecord;
    const modelName = optionalString(params, "model");
    if (!record && modelName !== undefined) {
      const name = validModelName(this.store, modelName);
      record = await this.store.loadPromotionRecord<MovementPromotionRecord>(name);
      if (!record) throw new MovementControlError("NOT_FOUND", `no promoted movement model: ${name}`);
    }
    const candidateName = optionalString(params, "candidate");
    let explicit: MovementCandidate | undefined;
    if (candidateName !== undefined) {
      try {
        explicit = resolveMovementCandidates([candidateName])[0];
      } catch (error) {
        throw new MovementControlError("INVALID_REQUEST", (error as Error).message);
      }
    }
    const fractions = params?.fractions;
    if (
      fractions !== undefined &&
      (!Array.isArray(fractions) ||
        fractions.length === 0 ||
        fractions.some((f) => typeof f !== "number" || !(f > 0) || f > 1))
    ) {
      throw new MovementControlError("INVALID_REQUEST", "fractions must be a non-empty array of numbers in (0, 1]");
    }
    const curveFolds = optionalPositive(params, "folds");
    if (curveFolds !== undefined && (!Number.isInteger(curveFolds) || curveFolds < 2)) {
      throw new MovementControlError("INVALID_REQUEST", "folds must be an integer ≥ 2");
    }
    const plateauFraction = optionalNumber(params, "plateauFraction");
    if (plateauFraction !== undefined && (plateauFraction < 0 || plateauFraction >= 1)) {
      throw new MovementControlError("INVALID_REQUEST", "plateauFraction must be in [0, 1)");
    }
    const options: LearningCurveOptions = {
      ...(fractions ? { fractions: fractions as number[] } : {}),
      ...(curveFolds !== undefined ? { folds: curveFolds } : {}),
      ...(plateauFraction !== undefined ? { plateauFraction } : {}),
      targetErrorPx: optionalPositive(params, "targetErrorPx"),
    };
    const labels = preselectedLabels ?? optionalStringArray(params, "labels");
    const episodes = await this.store.loadTrainingEpisodes(labels);
    const present = [...new Set(episodes.map((e) => e.label))].sort();
    const pick = (label: string): MovementCandidate => {
      if (explicit) return explicit;
      const names = [record?.routes?.[label]?.candidate, record?.winner.name, "regression"];
      for (const n of names) if (n && MOVEMENT_CANDIDATE_REGISTRY[n]) return MOVEMENT_CANDIDATE_REGISTRY[n]!;
      return MOVEMENT_CANDIDATE_REGISTRY.regression!;
    };
    const curves = present.map((label) => analyzeLearningCurve(pick(label), label, episodes, options));
    const tryAnotherKind = curves.filter((c) => c.verdict === "plateau" || c.verdict === "unreachable").map((c) => c.label);
    const message =
      curves.length === 0
        ? "no movement demonstrations to fit learning curves on"
        : curves.map((c) => c.message).join("\n");
    return { ...(record ? { modelName: record.name } : {}), curves, tryAnotherKind, message };
  }

  private async stopRecording(params: Params): Promise<MovementRecordingStopSummary> {
    const id = requiredString(params, "id");
    const hygieneRaw = optionalString(params, "hygiene");
    if (hygieneRaw !== undefined && hygieneRaw !== "report" && hygieneRaw !== "quarantine") {
      throw new MovementControlError("INVALID_REQUEST", `hygiene must be "report" or "quarantine"`);
    }
    const maxScore = optionalPositive(params, "maxScore") ?? 4;
    const maxFraction = optionalPositive(params, "maxQuarantineFraction") ?? DEFAULT_MAX_QUARANTINE_FRACTION;
    if (maxFraction > 1) throw new MovementControlError("INVALID_REQUEST", "maxQuarantineFraction must be in (0, 1]");
    if (!this.manager.status(id)) throw new MovementControlError("NOT_FOUND", `unknown movement recording: ${id}`);
    const summary: MovementRecordingStopSummary = await this.manager.stop(id);
    if (hygieneRaw === undefined) return summary;
    return { ...summary, hygiene: await this.recordingHygiene(summary, hygieneRaw, maxScore, maxFraction) };
  }

  /**
   * Score only the episodes a recording just appended, per dataset, against a
   * gate fitted on the dataset's pre-existing demonstrations, and optionally
   * quarantine the flagged ones. The fraction cap is per dataset over the new
   * episodes (at least one may always be set aside): a session where most new
   * demonstrations look abnormal is more likely a different movement than a
   * run of glitches, so it is reported, not quarantined.
   */
  private async recordingHygiene(
    summary: MovementRecordingSummary,
    mode: MovementHygieneMode,
    maxScore: number,
    maxFraction: number,
  ): Promise<MovementRecordingHygiene> {
    const newIds = new Map<string, Set<string>>();
    for (const item of summary.append?.appended ?? []) {
      const ids = newIds.get(item.label) ?? new Set<string>();
      ids.add(item.id);
      newIds.set(item.label, ids);
    }
    const datasets: MovementRecordingHygieneDataset[] = [];
    for (const [dataset, ids] of [...newIds].sort(([a], [b]) => a.localeCompare(b))) {
      const episodes = await this.store.readEpisodes(dataset);
      const baseline = episodes.filter((e) => !ids.has(e.id));
      const fresh = episodes.filter((e) => ids.has(e.id));
      if (fresh.length === 0) continue;
      const report = assessNewDemonstrations(baseline, fresh, { maxScore });
      const flagged = report.ranked.filter((c) => c.outlier);
      const entry: MovementRecordingHygieneDataset = {
        dataset,
        assessed: report.assessed,
        baseline: report.baseline,
        profiled: report.profiled,
        outliers: report.outliers,
        flagged,
      };
      const [drift] = detectSessionDrift(baseline, fresh, { maxScore, report });
      if (drift && (drift.verdict === "drift" || drift.verdict === "glitches")) entry.drift = drift;
      if (mode === "quarantine") {
        const limit = Math.max(1, Math.floor(fresh.length * maxFraction));
        if (flagged.length === 0) {
          entry.quarantined = [];
        } else if (flagged.length > limit) {
          entry.quarantined = [];
          entry.skipped =
            `${flagged.length}/${fresh.length} new demonstration(s) flagged exceeds maxQuarantineFraction ${maxFraction} ` +
            (entry.drift?.suggestedLabel
              ? `(session looks like a different movement; consider recording it as "${entry.drift.suggestedLabel}")`
              : "(session may be a different movement; inspect before quarantining)");
        } else {
          const result = await this.store.quarantine(
            dataset,
            flagged.map((c) => ({
              id: c.episodeId,
              reasons: c.reasons.length > 0 ? c.reasons : ["outlier"],
              ...(c.worst ? { worst: c.worst } : {}),
            })),
          );
          entry.quarantined = result.quarantined;
        }
      }
      datasets.push(entry);
    }
    const outliers = datasets.reduce((n, d) => n + d.outliers, 0);
    const quarantined = datasets.reduce((n, d) => n + (d.quarantined?.length ?? 0), 0);
    return { mode, maxScore, datasets, outliers, quarantined, message: describeRecordingHygiene(mode, datasets) };
  }

  private async train(params: Params): Promise<MovementTrainSummary> {
    const name = validModelName(this.store, requiredString(params, "name"));
    const strategyRaw = optionalString(params, "strategy");
    if (strategyRaw !== undefined && strategyRaw !== "single" && strategyRaw !== "per-label") {
      throw new MovementControlError("INVALID_REQUEST", `strategy must be "single" or "per-label"`);
    }
    const labels = optionalStringArray(params, "labels");
    const candidateNames = optionalStringArray(params, "candidates");
    let candidates: MovementCandidate[] | undefined;
    if (candidateNames) {
      try {
        candidates = resolveMovementCandidates(candidateNames);
      } catch (error) {
        throw new MovementControlError("INVALID_REQUEST", (error as Error).message);
      }
    }
    const maxCoverageLoss = optionalNumber(params, "maxCoverageLoss");
    if (maxCoverageLoss !== undefined && (maxCoverageLoss < 0 || maxCoverageLoss > 1)) {
      throw new MovementControlError("INVALID_REQUEST", "maxCoverageLoss must be in [0, 1]");
    }
    const acceptCoverageLoss = optionalBoolean(params, "acceptCoverageLoss");
    const coverageCheck =
      optionalBoolean(params, "coverageCheck") || maxCoverageLoss !== undefined || acceptCoverageLoss !== undefined
        ? {
            ...(maxCoverageLoss !== undefined ? { maxLossFraction: maxCoverageLoss } : {}),
            ...(acceptCoverageLoss !== undefined ? { acceptCoverageLoss } : {}),
          }
        : undefined;
    let result: Awaited<ReturnType<typeof trainAndPromoteMovementModel>>;
    try {
      result = await trainAndPromoteMovementModel(this.store, {
        name,
        ...(labels ? { labels } : {}),
        ...(strategyRaw ? { strategy: strategyRaw } : {}),
        ...(candidates ? { candidates } : {}),
        folds: optionalPositive(params, "folds"),
        minRelativeImprovement: optionalNumber(params, "minRelativeImprovement"),
        ...(coverageCheck ? { coverageCheck } : {}),
        gateStrength: optionalBoolean(params, "gateStrength") !== false,
      });
    } catch (error) {
      if (error instanceof MovementConsentError) throw error;
      if (error instanceof MovementCoverageLossError) {
        throw new MovementControlError("INVALID_REQUEST", `${name}: candidate not promoted — ${error.message}`);
      }
      if (error instanceof Error && /no training episodes/.test(error.message)) {
        throw new MovementControlError("INVALID_REQUEST", error.message);
      }
      throw error;
    }
    const { record } = result;
    // Fit the plausibility gate on the same demonstrations so `movement.replay`
    // can veto generated output that does not move like the human did.
    const profile = fitPlausibilityProfile(await this.store.loadTrainingEpisodes(labels));
    const plausibilityPath = await this.store.savePlausibilityProfile(name, profile);
    return {
      name,
      winner: record.winner,
      reason: record.reason,
      strategy: record.strategy ?? "single",
      episodes: record.episodes,
      labels: record.labels,
      folds: record.folds,
      regressed: record.regressed,
      ...(record.routes ? { routes: record.routes } : {}),
      scores: record.scores.map(({ name: n, kind, evaluated, meanNormalizedError, meanErrorPx }) => ({
        name: n,
        kind,
        evaluated,
        meanNormalizedError,
        meanErrorPx,
      })),
      modelPath: result.modelPath,
      recordPath: result.recordPath,
      plausibilityPath,
      plausibilityLabels: profile.labels.map((l) => l.label),
      ...(record.quarantined ? { quarantined: record.quarantined } : {}),
      ...(record.coverage ? { coverage: record.coverage } : {}),
      ...(record.gate ? { gate: record.gate } : {}),
      ...(record.gateError ? { gateError: record.gateError } : {}),
      message: describeTraining(record),
    };
  }

  /**
   * Sweep the confidence gate over a polar direction × distance grid for one
   * label of a saved model: which drags will be refused, grouped into ranked
   * gaps with targeted demonstration requests. Read-only.
   */
  /**
   * `movement.gate.strength { candidate?, model?, labels?, folds?, maxSpreadRatio?, maxExtrapolation?,
   * maxNovelty?, targetRefusalRate?, maxRefusalRate?, minLift?, samples? }`: cross-validate how often
   * the confidence gate refuses held-out demonstrations and whether the refused ones really have higher
   * error, plus data-driven threshold suggestions. The candidate defaults to `model`'s winner, else
   * `regression-bootstrap` (the cheapest gated kind). Read-only.
   */
  private async gateStrength(params: Params): Promise<MovementGateStrengthSummary> {
    let record: MovementPromotionRecord | undefined;
    const modelName = optionalString(params, "model");
    if (modelName !== undefined) {
      const name = validModelName(this.store, modelName);
      record = await this.store.loadPromotionRecord<MovementPromotionRecord>(name);
      if (!record) throw new MovementControlError("NOT_FOUND", `no promoted movement model: ${name}`);
    }
    const candidateName = optionalString(params, "candidate") ?? record?.winner.name ?? "regression-bootstrap";
    let candidate: MovementCandidate;
    try {
      candidate = resolveMovementCandidates([candidateName])[0]!;
    } catch (error) {
      throw new MovementControlError("INVALID_REQUEST", (error as Error).message);
    }
    const folds = optionalPositive(params, "folds");
    if (folds !== undefined && (!Number.isInteger(folds) || folds < 2)) {
      throw new MovementControlError("INVALID_REQUEST", "folds must be an integer ≥ 2");
    }
    const options: GateStrengthOptions = { ...(folds !== undefined ? { folds } : {}) };
    for (const key of ["maxSpreadRatio", "maxExtrapolation", "maxNovelty", "minLift"] as const) {
      const value = optionalPositive(params, key);
      if (value !== undefined) options[key] = value;
    }
    for (const key of ["targetRefusalRate", "maxRefusalRate"] as const) {
      const value = optionalPositive(params, key);
      if (value !== undefined && value >= 1) throw new MovementControlError("INVALID_REQUEST", `${key} must be in (0, 1)`);
      if (value !== undefined) options[key] = value;
    }
    const labels = optionalStringArray(params, "labels");
    const episodes = await this.store.loadTrainingEpisodes(labels);
    const { samples, ...report } = measureGateStrength(candidate, episodes, options);
    return {
      ...(record ? { modelName: record.name } : {}),
      ...report,
      ...(optionalBoolean(params, "samples") === true ? { samples } : {}),
    };
  }

  private async coverage(params: Params): Promise<MovementCoverageSummary> {
    const name = validModelName(this.store, requiredString(params, "model"));
    const label = requiredString(params, "label");
    const model: MovementModel | undefined = await this.store.loadAnyModel(name);
    if (!model) throw new MovementControlError("NOT_FOUND", `no movement model: ${name}`);
    if (!model.labels().includes(label)) {
      throw new MovementControlError(
        "INVALID_REQUEST",
        `model ${name} has no label "${label}" (known: ${model.labels().join(", ") || "none"})`,
      );
    }
    const options: CoverageMapOptions = {};
    for (const key of ["maxSpreadRatio", "maxExtrapolation", "maxNovelty", "minDistancePx", "maxDistancePx", "maxGapArcDeg"] as const) {
      const value = optionalPositive(params, key);
      if (value !== undefined) options[key] = value;
    }
    for (const key of ["directions", "distanceBins", "maxGaps", "demonstrationsPerGap"] as const) {
      const value = optionalNumber(params, key);
      if (value !== undefined) options[key] = value;
    }
    try {
      return { model: name, kind: model.kind, ...mapMovementCoverage(model, label, options) };
    } catch (error) {
      if (error instanceof RangeError) throw new MovementControlError("INVALID_REQUEST", error.message);
      throw error;
    }
  }

  private async generate(params: Params): Promise<MovementGenerateSummary> {
    const { name, model, episode, confidence, gateDrift } = await this.generateEpisode(params);
    return {
      model: name,
      kind: model.kind,
      dryRun: true,
      episode,
      ...(confidence.supported ? { confidence } : {}),
      ...(gateDrift ? { gateDrift } : {}),
    };
  }

  private withGateDriftLock<T>(name: string, fn: () => Promise<T>): Promise<T> {
    const prev = this.gateDriftQueue.get(name) ?? Promise.resolve();
    const next = prev.then(fn, fn);
    const settled = next.catch(() => undefined);
    this.gateDriftQueue.set(name, settled);
    void settled.then(() => {
      if (this.gateDriftQueue.get(name) === settled) this.gateDriftQueue.delete(name);
    });
    return next;
  }

  /** Load `name`'s ledger, starting over when it belongs to an older promotion. */
  private async loadGateDriftLedger(name: string, record: MovementPromotionRecord): Promise<GateDriftLedger> {
    let data: unknown;
    try {
      data = await this.store.loadGateDriftLedgerData(name);
    } catch {
      data = undefined; // corrupt file: start over
    }
    const parsed = parseGateDriftLedger(data, name);
    return parsed && parsed.promotionCreatedAt === record.createdAt ? parsed : emptyGateDriftLedger(name, record.createdAt);
  }

  /**
   * Record one live gate outcome and test the label's window. Returns the
   * report only when it says `drift`. Never throws: drift tracking must not
   * break generation.
   */
  private async trackGateOutcome(
    name: string,
    label: string,
    confidence: MovementConfidence,
    request?: { start?: Point; end?: Point },
  ): Promise<GateDriftReport | undefined> {
    if (this.options.trackGateDrift === false || !confidence.supported) return undefined;
    try {
      return await this.withGateDriftLock(name, async () => {
        const record = await this.store.loadPromotionRecord<MovementPromotionRecord>(name);
        const gate = record?.gate;
        if (!record || !gate?.perLabel[label]) return undefined;
        const at = (this.options.now?.() ?? new Date()).toISOString();
        const outcome = classifyLiveOutcome(confidence, gate.thresholds, at, request);
        if (!outcome) return undefined;
        const ledger = await this.loadGateDriftLedger(name, record);
        appendGateOutcome(ledger, label, outcome, this.options.gateDrift);
        const report = markGateDriftAlert(ledger, assessGateDrift(ledger, label, gate, this.options.gateDrift), at);
        await this.store.saveGateDriftLedgerData(name, ledger);
        if (report.verdict !== "drift") return undefined;
        if (report.newlyDetected) {
          try {
            this.options.onGateDrift?.(report);
          } catch {
            // listener failures are not the caller's problem
          }
        }
        return report;
      });
    } catch {
      return undefined;
    }
  }

  /** `movement.gate.drift { model, label?, reset? }`: live-vs-CV refusal drift report. */
  private async gateDriftStatus(params: Params): Promise<MovementGateDriftSummary> {
    const name = validModelName(this.store, requiredString(params, "model"));
    const only = optionalString(params, "label");
    const reset = optionalBoolean(params, "reset") === true;
    return await this.withGateDriftLock(name, async () => {
      const record = await this.store.loadPromotionRecord<MovementPromotionRecord>(name);
      if (!record) throw new MovementControlError("NOT_FOUND", `no promoted movement model: ${name}`);
      if (only !== undefined && !record.labels.includes(only)) {
        throw new MovementControlError(
          "INVALID_REQUEST",
          `model ${name} has no label "${only}" (known: ${record.labels.join(", ") || "none"})`,
        );
      }
      const ledger = reset ? emptyGateDriftLedger(name, record.createdAt) : await this.loadGateDriftLedger(name, record);
      if (reset) await this.store.saveGateDriftLedgerData(name, ledger);
      const labels = only !== undefined ? [only] : [...record.labels].sort();
      const reports = labels.map((label) => assessGateDrift(ledger, label, record.gate, this.options.gateDrift));
      const drifting = reports.filter((r) => r.verdict === "drift").map((r) => r.label);
      const message = reset
        ? `gate-drift windows reset for ${name}`
        : drifting.length > 0
          ? `${name}: live gate refusals drifting for ${drifting.join(", ")}`
          : `${name}: no live gate drift (${reports.reduce((n, r) => n + r.samples, 0)} live outcomes)`;
      return {
        model: name,
        promotionCreatedAt: record.createdAt,
        labels: reports,
        drifting,
        ...(reset ? { reset: true as const } : {}),
        message,
      };
    });
  }

  private async generateEpisode(
    params: Params,
  ): Promise<{
    name: string;
    model: MovementModel;
    episode: MovementEpisode;
    confidence: MovementConfidence;
    gateDrift?: GateDriftReport;
  }> {
    const maxSpreadRatio = optionalPositive(params, "maxSpreadRatio");
    const maxExtrapolation = optionalPositive(params, "maxExtrapolation");
    const maxNovelty = optionalPositive(params, "maxNovelty");
    const name = validModelName(this.store, requiredString(params, "model"));
    const label = requiredString(params, "label");
    const model: MovementModel | undefined = await this.store.loadAnyModel(name);
    if (!model) throw new MovementControlError("NOT_FOUND", `no movement model: ${name}`);
    if (!model.labels().includes(label)) {
      throw new MovementControlError(
        "INVALID_REQUEST",
        `model ${name} has no label "${label}" (known: ${model.labels().join(", ") || "none"})`,
      );
    }
    const request: MovementGenerateRequest = { label };
    const start = optionalPoint(params, "start");
    const end = optionalPoint(params, "end");
    if (start) request.start = start;
    if (end) request.end = end;
    const episode = model.generate(request);
    const confidence = assessMovementConfidence(model, request, {
      ...(maxSpreadRatio !== undefined ? { maxSpreadRatio } : {}),
      ...(maxExtrapolation !== undefined ? { maxExtrapolation } : {}),
      ...(maxNovelty !== undefined ? { maxNovelty } : {}),
    });
    const gateDrift = await this.trackGateOutcome(name, label, confidence, request);
    return { name, model, episode, confidence, ...(gateDrift ? { gateDrift } : {}) };
  }

  /**
   * Rank a dataset's demonstrations by how unlike their siblings they are
   * (leave-one-out plausibility z-scores + kinematic vetoes) and, with
   * `model`, diff each against a generation for the same endpoints (DTW path
   * distance, the generation's own plausibility scores). Read-only: nothing is
   * actuated or deleted.
   */
  private async compare(params: Params): Promise<MovementCompareSummary> {
    const dataset = requiredString(params, "dataset");
    const maxScore = optionalPositive(params, "maxScore");
    const top = optionalPositive(params, "top") ?? DEFAULT_COMPARE_TOP;
    if (!Number.isInteger(top)) throw new MovementControlError("INVALID_REQUEST", "top must be a positive integer");
    const quarantine = optionalBoolean(params, "quarantine") ?? false;
    const maxFraction = optionalPositive(params, "maxQuarantineFraction") ?? DEFAULT_MAX_QUARANTINE_FRACTION;
    if (maxFraction > 1) throw new MovementControlError("INVALID_REQUEST", "maxQuarantineFraction must be in (0, 1]");
    const episodes = await this.store.readEpisodes(dataset);
    if (episodes.length === 0) throw new MovementControlError("NOT_FOUND", `no movement dataset: ${dataset}`);

    const modelName = optionalString(params, "model");
    let model: MovementModel | undefined;
    let modelProfile: PlausibilityProfile | undefined;
    if (modelName !== undefined) {
      const name = validModelName(this.store, modelName);
      model = await this.store.loadAnyModel(name);
      if (!model) throw new MovementControlError("NOT_FOUND", `no movement model: ${name}`);
      if (!model.labels().includes(dataset)) {
        throw new MovementControlError(
          "INVALID_REQUEST",
          `model ${name} has no label "${dataset}" (known: ${model.labels().join(", ") || "none"})`,
        );
      }
      modelProfile = await this.store.loadPlausibilityProfile(name);
    }

    const report = compareDemonstrations(episodes, {
      ...(maxScore !== undefined ? { maxScore } : {}),
      ...(model ? { model } : {}),
      ...(modelProfile ? { modelProfile } : {}),
    });
    const summary: MovementCompareSummary = {
      dataset,
      ...(modelName !== undefined ? { modelName } : {}),
      ...report,
      ranked: report.ranked.slice(0, top),
      message: describeComparison(dataset, report),
    };
    if (report.ranked.length > top) summary.truncated = true;
    if (quarantine) {
      const outliers = report.ranked.filter((c) => c.outlier);
      const limit = Math.floor(report.episodes * maxFraction);
      if (outliers.length === 0) {
        summary.quarantine = { quarantined: [] };
      } else if (outliers.length > limit) {
        summary.quarantine = {
          quarantined: [],
          skipped:
            `${outliers.length}/${report.episodes} flagged exceeds maxQuarantineFraction ${maxFraction} ` +
            "(dataset may be mislabeled or bimodal; inspect before quarantining)",
        };
      } else {
        const result = await this.store.quarantine(
          dataset,
          outliers.map((c) => ({
            id: c.episodeId,
            reasons: c.reasons.length > 0 ? c.reasons : ["outlier"],
            ...(c.worst ? { worst: c.worst } : {}),
          })),
        );
        summary.quarantine = { quarantined: result.quarantined };
      }
      summary.message += summary.quarantine.skipped
        ? ` Quarantine skipped: ${summary.quarantine.skipped}.`
        : ` Quarantined ${summary.quarantine.quarantined.length}.`;
    }
    return summary;
  }

  private async listQuarantine(params: Params): Promise<MovementQuarantineListResult> {
    const dataset = optionalString(params, "dataset");
    const labels =
      dataset !== undefined ? [dataset] : (await this.store.listQuarantine()).map((summary) => summary.label);
    const datasets: MovementQuarantineListResult["datasets"] = [];
    for (const label of labels) {
      const episodes = await this.store.readQuarantined(label);
      if (episodes.length === 0) continue;
      datasets.push({
        label,
        episodes: episodes.map((e) => ({ id: e.id, createdAt: e.createdAt, ...(e.quarantine ? { mark: e.quarantine } : {}) })),
      });
    }
    return { datasets, total: datasets.reduce((n, d) => n + d.episodes.length, 0) };
  }

  private async restoreQuarantine(params: Params): Promise<MovementQuarantineRestoreSummary> {
    const dataset = requiredString(params, "dataset");
    const ids = optionalStringArray(params, "episodes");
    if (ids && ids.length === 0) throw new MovementControlError("INVALID_REQUEST", "episodes must not be empty when given");
    if ((await this.store.readQuarantined(dataset)).length === 0) {
      throw new MovementControlError("NOT_FOUND", `nothing quarantined for ${dataset}`);
    }
    const result = await this.store.restoreQuarantined(dataset, ids);
    const extra = [
      result.rejected.length > 0 ? `${result.rejected.length} kept (consent no longer active)` : "",
      result.missing.length > 0 ? `${result.missing.length} not found` : "",
    ].filter(Boolean);
    return {
      ...result,
      message: `${dataset}: restored ${result.restored.length} demonstration(s) to training${extra.length ? `; ${extra.join(", ")}` : ""}.`,
    };
  }

  private async replay(params: Params): Promise<MovementReplaySummary> {
    const actuatorName = optionalString(params, "actuator") ?? DRY_RUN_ACTUATOR;
    const live = optionalBoolean(params, "live") ?? false;
    const dryRun = actuatorName === DRY_RUN_ACTUATOR;
    const profileName = optionalString(params, "profile") ?? "strict";
    if (profileName !== "strict" && profileName !== "assisted") {
      throw new MovementControlError("INVALID_REQUEST", `profile must be "strict" or "assisted"`);
    }
    const speed = optionalPositive(params, "speed");
    const maxEvents = optionalPositive(params, "maxEvents");
    const window = optionalRegion(params, "window");
    const maxScore = optionalPositive(params, "maxScore");
    const ignore = optionalStringArray(params, "ignoreFeatures");
    if (ignore?.some((f) => !(PLAUSIBILITY_FEATURES as readonly string[]).includes(f))) {
      throw new MovementControlError(
        "INVALID_REQUEST",
        `ignoreFeatures must be drawn from: ${PLAUSIBILITY_FEATURES.join(", ")}`,
      );
    }

    let makeActuator: () => InputActuator;
    if (dryRun) {
      if (live) throw new MovementControlError("INVALID_REQUEST", `live: true requires a real actuator, not "${DRY_RUN_ACTUATOR}"`);
      makeActuator = () => new RecordingActuator();
    } else {
      const factory = this.options.actuators?.[actuatorName];
      if (!factory) {
        const known = [DRY_RUN_ACTUATOR, ...Object.keys(this.options.actuators ?? {})];
        throw new MovementControlError("INVALID_REQUEST", `unknown actuator: ${actuatorName} (available: ${known.join(", ")})`);
      }
      if (!this.options.allowLiveActuation) {
        throw new MovementControlError("INVALID_REQUEST", "live actuation is disabled on this server (allowLiveActuation)");
      }
      if (!this.options.auditSink) {
        throw new MovementControlError("INVALID_REQUEST", "live actuation requires an audit sink");
      }
      if (!live) {
        throw new MovementControlError("INVALID_REQUEST", `actuator ${actuatorName} touches real input; pass live: true to confirm`);
      }
      if (this.liveReplayActive) {
        throw new MovementControlError("INVALID_REQUEST", "a live movement replay is already running");
      }
      makeActuator = factory;
      // Claim the single live slot before any await so concurrent calls cannot both pass the check.
      this.liveReplayActive = true;
    }

    let os: InputActuator;
    let preflight: AuditTrailVerification | undefined;
    let resolved: Awaited<ReturnType<MovementControlService["resolveReplayEpisode"]>>;
    try {
      // Chain-verified start: refuse real input if the audit history was tampered
      // with, before the OS actuator is even constructed.
      preflight = dryRun ? undefined : await this.auditPreflight();
      resolved = await this.resolveReplayEpisode(params);
      os = makeActuator();
    } catch (error) {
      if (!dryRun) this.liveReplayActive = false;
      throw error;
    }
    const { name, kind, episode, profile: plausibility, source, confidence, gateDrift } = resolved;

    // Dry-run runs on a virtual clock: instant, deterministic, and the governor
    // still sees the episode's real timing.
    let virtualMs = 0;
    const clock = dryRun
      ? {
          now: () => virtualMs,
          sleep: async (ms: number) => {
            virtualMs += ms;
          },
          setTimer: () => undefined,
          clearTimer: () => undefined,
        }
      : undefined;
    let result: GuardedReplayResult;
    let release: SafeActuatorReleaseReport;
    let audit: MovementReplayAudit | undefined;
    try {
      const stack = createActuationStack(os, {
        profile: profileName,
        ...(window ? { window } : {}),
        ...(clock ?? {}),
        signalTarget: dryRun || this.options.installSignalGuard === false ? false : process,
        ...(!dryRun && this.options.auditSink ? { audit: { sink: this.options.auditSink } } : {}),
      });
      try {
        result = await guardedReplay(episode, stack, {
          ...(clock ? { sleep: clock.sleep } : {}),
          ...(speed !== undefined ? { speed } : {}),
          ...(maxEvents !== undefined ? { maxEvents } : {}),
          ...(plausibility
            ? {
                plausibility: {
                  profile: plausibility,
                  options: {
                    ...(maxScore !== undefined ? { maxScore } : {}),
                    ...(ignore ? { ignore: ignore as PlausibilityFeature[] } : {}),
                  },
                },
              }
            : { skipPlausibility: true }),
        });
      } finally {
        release = await stack.dispose();
        // Anchor whatever was appended, even when the replay was refused or stopped.
        if (!dryRun) audit = await this.anchorAfterReplay(preflight);
      }
    } catch (error) {
      if (error instanceof ImplausibleEpisodeError) {
        throw new MovementControlError("INVALID_REQUEST", `replay refused: ${error.message}`);
      }
      if (error instanceof GovernorViolationError) {
        throw new MovementControlError("INVALID_REQUEST", `replay stopped by governor: ${error.message}`);
      }
      throw error;
    } finally {
      if (!dryRun) this.liveReplayActive = false;
    }

    const worst = result.assessment?.worst;
    const summary: MovementReplaySummary = {
      model: name,
      kind,
      source,
      label: episode.label,
      actuator: actuatorName,
      dryRun,
      profile: profileName,
      replay: result.replay,
      governor: result.governor,
      plausibility: { plausible: true, ...(worst ? { worst } : {}), ...(plausibility ? {} : { skipped: true as const }) },
      ...(confidence ? { confidence } : {}),
      ...(gateDrift ? { gateDrift } : {}),
      release,
      ...(audit ? { audit } : {}),
      message: "",
    };
    if (dryRun && os instanceof RecordingActuator) {
      summary.performed = os.performed.slice(0, MAX_REPORTED_EVENTS);
      if (os.performed.length > MAX_REPORTED_EVENTS) summary.performedTruncated = true;
    }
    summary.message = describeReplay(summary);
    return summary;
  }

  /** The file-backed audit sink, when live replay is audited to disk. */
  private fileAuditSink(): FileAuditSink | undefined {
    return this.options.auditSink instanceof FileAuditSink ? this.options.auditSink : undefined;
  }

  private async verifyAuditTrailNow(): Promise<AuditTrailVerification> {
    const sink = this.fileAuditSink();
    if (!sink) throw new MovementControlError("INVALID_REQUEST", "no file-backed audit sink is configured");
    await sink.flush();
    return await verifyAuditTrail(sink.dir, {
      ...(this.options.auditAnchor ? { anchor: this.options.auditAnchor } : {}),
      ...(this.options.auditFirstAnchor !== undefined ? { firstAnchor: this.options.auditFirstAnchor } : {}),
    });
  }

  /** Fail-closed gate before live actuation. Undefined when there is nothing to verify. */
  private async auditPreflight(): Promise<AuditTrailVerification | undefined> {
    if (!this.fileAuditSink() || this.options.verifyAuditBeforeLive === false) return undefined;
    const verification = await this.verifyAuditTrailNow();
    if (!verification.ok) {
      throw new MovementControlError("AUDIT_TAMPERED", `refusing live actuation: ${verification.message}`);
    }
    return verification;
  }

  private async anchorAfterReplay(preflight: AuditTrailVerification | undefined): Promise<MovementReplayAudit | undefined> {
    const sink = this.fileAuditSink();
    if (!sink) return undefined;
    const head = await sink.head();
    const filePath = sink.currentPath();
    let anchor: AuditAnchorRecord | undefined;
    let anchorError: string | undefined;
    if (this.options.auditAnchor) {
      try {
        anchor = await anchorAuditHead(this.options.auditAnchor, head, filePath, this.options.now);
      } catch (error) {
        // Never mask the replay's own outcome; the next pre-flight reports the
        // stale anchor as unanchored lines rather than a break.
        anchorError = error instanceof Error ? error.message : String(error);
      }
    }
    return {
      path: filePath,
      ...(head ? { head } : {}),
      ...(anchor ? { anchor } : {}),
      ...(anchorError ? { anchorError } : {}),
      ...(preflight
        ? {
            preflight: {
              lines: preflight.lines,
              anchored: preflight.anchored,
              ...(preflight.unanchoredLines !== undefined ? { unanchoredLines: preflight.unanchoredLines } : {}),
            },
          }
        : {}),
    };
  }

  private async verifyAudit(): Promise<AuditTrailVerification> {
    return await this.verifyAuditTrailNow();
  }

  private async tailAudit(params: Params): Promise<MovementAuditTailSummary> {
    const sink = this.fileAuditSink();
    if (!sink) throw new MovementControlError("INVALID_REQUEST", "no file-backed audit sink is configured");
    const limitParam = optionalPositive(params, "limit");
    if (limitParam !== undefined && !Number.isInteger(limitParam)) {
      throw new MovementControlError("INVALID_REQUEST", "limit must be a positive integer");
    }
    const kind = optionalString(params, "kind");
    if (kind !== undefined && !AUDIT_KINDS.has(kind)) {
      throw new MovementControlError("INVALID_REQUEST", `kind must be one of: ${[...AUDIT_KINDS].join(", ")}`);
    }
    const episodeId = optionalString(params, "episode");
    await sink.flush();
    const tail = await tailAuditDir(sink.dir, {
      limit: Math.min(limitParam ?? DEFAULT_AUDIT_TAIL, MAX_AUDIT_TAIL),
      ...(kind !== undefined ? { kind: kind as MovementAuditTailSummary["records"][number]["kind"] } : {}),
      ...(episodeId !== undefined ? { episodeId } : {}),
    });
    return { dir: sink.dir, ...tail };
  }

  /**
   * Resolve the episode `movement.replay` should perform plus its plausibility
   * gate. Two mutually exclusive sources:
   * - `model` + `label` (+ `start`/`end`): a freshly generated episode, always
   *   gated by the model's trained plausibility profile.
   * - `dataset` + `episode` (index, negative from the end, or episode id): a
   *   stored human demonstration replayed verbatim. It must carry consent
   *   provenance whose grant is still active. It is gated by `model`'s profile
   *   when given, else by a leave-one-out profile fitted on the label's other
   *   demonstrations; `skipPlausibility: true` is honoured only here, since a
   *   verbatim human recording is plausible by construction.
   */
  private async resolveReplayEpisode(params: Params): Promise<{
    name: string;
    kind: string;
    episode: MovementEpisode;
    profile: PlausibilityProfile | undefined;
    source: MovementReplaySource;
    confidence?: MovementConfidence;
    gateDrift?: GateDriftReport;
  }> {
    const dataset = optionalString(params, "dataset");
    const skip = optionalBoolean(params, "skipPlausibility") ?? false;
    const allowUncertain = optionalBoolean(params, "allowUncertain") ?? false;
    if (dataset === undefined) {
      if (params?.episode !== undefined) {
        throw new MovementControlError("INVALID_REQUEST", "episode requires dataset (the demonstration's label)");
      }
      if (skip) {
        throw new MovementControlError(
          "INVALID_REQUEST",
          "skipPlausibility is only allowed when replaying a stored human demonstration (dataset + episode)",
        );
      }
      const { name, model, episode, confidence, gateDrift } = await this.generateEpisode(params);
      if (!confidence.confident && !allowUncertain) {
        throw new MovementControlError(
          "INVALID_REQUEST",
          `replay refused: model ${name} is not confident about this request — ${confidence.reasons.join("; ")} ` +
            `(record demonstrations covering it, or pass allowUncertain: true)` +
            (gateDrift ? `; gate drift: ${gateDrift.message}` : ""),
        );
      }
      const profile = await this.store.loadPlausibilityProfile(name);
      if (!profile) {
        throw new MovementControlError("INVALID_REQUEST", `no plausibility profile for model ${name}; run movement.train first`);
      }
      return {
        name,
        kind: model.kind,
        episode,
        profile,
        source: { kind: "model", model: name },
        ...(confidence.supported ? { confidence } : {}),
        ...(gateDrift ? { gateDrift } : {}),
      };
    }
    for (const key of ["allowUncertain", "maxSpreadRatio", "maxExtrapolation", "maxNovelty"] as const) {
      if (params?.[key] !== undefined) {
        throw new MovementControlError("INVALID_REQUEST", `${key} only applies to model replay (model + label)`);
      }
    }

    for (const key of ["label", "start", "end"] as const) {
      if (params?.[key] !== undefined) {
        throw new MovementControlError(
          "INVALID_REQUEST",
          `${key} does not apply to dataset replay (stored demonstrations replay verbatim)`,
        );
      }
    }
    if (dataset.trim() === "") throw new MovementControlError("INVALID_REQUEST", "dataset must be a non-empty string");
    const ref = params?.episode;
    if (ref === undefined) throw new MovementControlError("INVALID_REQUEST", "dataset replay requires episode (index or id)");
    if (!(typeof ref === "string" && ref.trim() !== "") && !(typeof ref === "number" && Number.isInteger(ref))) {
      throw new MovementControlError("INVALID_REQUEST", "episode must be an integer index or a non-empty episode id");
    }
    const episodes = await this.store.readEpisodes(dataset);
    if (episodes.length === 0) throw new MovementControlError("NOT_FOUND", `no movement dataset: ${dataset}`);
    const index =
      typeof ref === "number"
        ? ref < 0
          ? episodes.length + ref
          : ref
        : episodes.findIndex((candidate) => candidate.id === ref);
    const episode = index >= 0 ? episodes[index] : undefined;
    if (!episode) {
      throw new MovementControlError(
        "NOT_FOUND",
        typeof ref === "number"
          ? `episode index ${ref} out of range for ${dataset} (${episodes.length} episodes)`
          : `no episode ${ref} in ${dataset}`,
      );
    }
    if (!episode.consentGrantId) {
      throw new MovementControlError(
        "INVALID_REQUEST",
        `episode ${episode.id} has no consent provenance; only recorded demonstrations can be replayed`,
      );
    }
    if (!(await this.store.isGrantActive(episode.consentGrantId))) {
      throw new MovementControlError(
        "CONSENT_REQUIRED",
        `the consent grant that authorized episode ${episode.id} is no longer active`,
      );
    }

    const base = { kind: "dataset" as const, dataset, episodeId: episode.id, index };
    if (skip) {
      return { name: dataset, kind: "demonstration", episode, profile: undefined, source: { ...base, gate: "skipped" } };
    }
    const modelName = optionalString(params, "model");
    if (modelName !== undefined) {
      const name = validModelName(this.store, modelName);
      const profile = await this.store.loadPlausibilityProfile(name);
      if (!profile) {
        throw new MovementControlError("INVALID_REQUEST", `no plausibility profile for model ${name}; run movement.train first`);
      }
      return { name: dataset, kind: "demonstration", episode, profile, source: { ...base, gate: "model-profile" } };
    }
    const profile = fitPlausibilityProfile(episodes.filter((_, i) => i !== index));
    if (!profile.labels.some((entry) => entry.label === dataset)) {
      throw new MovementControlError(
        "INVALID_REQUEST",
        `too few other demonstrations of ${dataset} to fit a leave-one-out plausibility profile; ` +
          "pass model to use a trained profile, or skipPlausibility: true to replay the verbatim recording ungated",
      );
    }
    return { name: dataset, kind: "demonstration", episode, profile, source: { ...base, gate: "leave-one-out" } };
  }

  /**
   * Call after a consent grant is revoked. In-flight recordings authorized by
   * that grant are discarded (never re-stamped under another live grant), then
   * every stored episode it authorized is erased.
   */
  async onConsentRevoked(grantId: string): Promise<MovementConsentRevokedResult> {
    const affected = this.manager.list().filter((s) => s.grantId === grantId && s.state === "recording");
    await Promise.all(affected.map((s) => this.manager.discard(s.id)));
    const purge = await this.store.purgeByGrant(grantId);
    return { discardedRecordings: affected.map((s) => s.id), purge };
  }
}

export function describeRecordingHygiene(mode: MovementHygieneMode, datasets: MovementRecordingHygieneDataset[]): string {
  if (datasets.length === 0) return "Hygiene: nothing was appended, nothing to assess.";
  const parts = datasets.map((d) => {
    const top = d.flagged[0];
    const why = top ? ` (worst #${top.index}: ${top.worst ? `${top.worst.feature}=${top.worst.score.toFixed(1)}σ` : top.reasons[0] ?? "veto"})` : "";
    const action =
      mode !== "quarantine" || d.outliers === 0
        ? ""
        : d.skipped
          ? "; quarantine skipped (too many flagged)"
          : `; quarantined ${d.quarantined?.length ?? 0}`;
    const gate = d.profiled < d.assessed ? `, ${d.assessed - d.profiled} unprofiled` : "";
    const drift =
      d.drift?.verdict === "drift"
        ? `; drift → record as "${d.drift.suggestedLabel}"`
        : d.drift?.verdict === "glitches"
          ? "; scattered glitches"
          : "";
    return `${d.dataset}: ${d.outliers}/${d.assessed} new flagged vs ${d.baseline} prior${gate}${why}${action}${drift}`;
  });
  return `Hygiene: ${parts.join("; ")}.`;
}

export function describeTraining(record: MovementPromotionRecord): string {
  const winner = record.scores.find((s) => s.name === record.winner.name);
  const err = winner && winner.evaluated > 0 ? ` (CV error ${winner.meanErrorPx.toFixed(1)}px)` : "";
  const routes = record.routes
    ? ` routes: ${Object.entries(record.routes)
        .map(([label, r]) => `${label}→${r.kind}`)
        .join(", ")}.`
    : "";
  const warn = record.regressed ? " WARNING: regressed vs previous model." : "";
  const held = record.quarantined ? Object.values(record.quarantined).reduce((n, c) => n + c, 0) : 0;
  const quarantined = held > 0 ? ` ${held} quarantined demonstration(s) excluded.` : "";
  const coverage = record.coverage ? ` ${record.coverage.message}.` : "";
  const gate = record.gate ? ` ${record.gate.message}.` : "";
  return `${record.name}: ${record.winner.kind} selected (${record.reason}) on ${record.episodes} episodes / ${record.labels.length} labels${err}.${routes}${quarantined}${coverage}${gate}${warn}`;
}

export function describeReplay(summary: MovementReplaySummary): string {
  const mode = summary.dryRun ? "dry-run" : `LIVE via ${summary.actuator}`;
  const subject =
    summary.source.kind === "dataset"
      ? `demonstration ${summary.source.dataset}#${summary.source.index}`
      : `${summary.model}/${summary.label}`;
  const gate = summary.plausibility.skipped ? "; plausibility gate skipped (verbatim recording)" : "";
  const g = summary.governor;
  const adjusted = g.clamped + g.delayed > 0 ? `, governor clamped ${g.clamped}/delayed ${g.delayed}` : "";
  const cut = summary.replay.aborted ? " (stopped early)" : "";
  const worst = summary.plausibility.worst
    ? `; worst plausibility ${summary.plausibility.worst.feature}=${summary.plausibility.worst.score.toFixed(1)}σ`
    : "";
  const a = summary.audit;
  const auditNote = !a
    ? ""
    : a.anchorError
      ? `; audit anchor NOT saved (${a.anchorError})`
      : a.preflight?.unanchoredLines
        ? `; audit chain verified (${a.preflight.unanchoredLines} unanchored line(s) from an earlier interrupted replay)`
        : a.preflight
          ? "; audit chain verified"
          : "";
  const c = summary.confidence;
  const confidenceNote = !c?.uncertainty
    ? ""
    : c.confident
      ? `; confidence ok (${c.uncertainty.source}${c.uncertainty.spreadRatio !== undefined ? `, spread ${c.uncertainty.spreadRatio.toFixed(2)}×` : ""})`
      : `; LOW confidence accepted (allowUncertain): ${c.reasons.join("; ")}`;
  return `${subject} ${mode} [${summary.profile}]: ${summary.replay.performed} events over ${Math.round(summary.replay.sleptMs)}ms${adjusted}${cut}${worst}${gate}${confidenceNote}${auditNote}.`;
}

function validModelName(store: FileMovementDatasetStore, name: string): string {
  try {
    store.modelPath(name);
  } catch (error) {
    throw new MovementControlError("INVALID_REQUEST", error instanceof Error ? error.message : String(error));
  }
  return name;
}

function requiredString(params: Params, key: string): string {
  const value = params?.[key];
  if (typeof value !== "string" || value.trim() === "") {
    throw new MovementControlError("INVALID_REQUEST", `${key} must be a non-empty string`);
  }
  return value.trim();
}

/**
 * `movement.plan { previous }`: the previous plan's `labels` (or a slimmed
 * `{ label, episodes?, coverageGaps? }[]`) for gap-closure verification.
 */
function parsePreviousPlan(value: unknown): PreviousLabelPlan[] | undefined {
  if (value === undefined) return undefined;
  const list = Array.isArray(value) ? value : (value as { labels?: unknown } | null)?.labels;
  if (!Array.isArray(list)) {
    throw new MovementControlError("INVALID_REQUEST", "previous must be a plan, or its labels array");
  }
  return list.map((entry, i): PreviousLabelPlan => {
    const e = entry as Record<string, unknown> | null;
    if (!e || typeof e !== "object" || typeof e.label !== "string") {
      throw new MovementControlError("INVALID_REQUEST", `previous[${i}].label must be a string`);
    }
    if (e.episodes !== undefined && !(typeof e.episodes === "number" && Number.isInteger(e.episodes) && e.episodes >= 0)) {
      throw new MovementControlError("INVALID_REQUEST", `previous[${i}].episodes must be a non-negative integer`);
    }
    let coverageGaps: PriorCoverageGap[] | undefined;
    if (e.coverageGaps !== undefined) {
      if (!Array.isArray(e.coverageGaps)) {
        throw new MovementControlError("INVALID_REQUEST", `previous[${i}].coverageGaps must be an array`);
      }
      coverageGaps = e.coverageGaps.map((g, j) => {
        const parsed = parsePriorCoverageGap(g);
        if (!parsed) throw new MovementControlError("INVALID_REQUEST", `previous[${i}].coverageGaps[${j}] is malformed`);
        return parsed;
      });
    }
    return {
      label: e.label,
      ...(typeof e.episodes === "number" ? { episodes: e.episodes } : {}),
      ...(coverageGaps ? { coverageGaps } : {}),
    };
  });
}

function optionalString(params: Params, key: string): string | undefined {
  const value = params?.[key];
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "string") throw new MovementControlError("INVALID_REQUEST", `${key} must be a string`);
  return value;
}

function optionalBoolean(params: Params, key: string): boolean | undefined {
  const value = params?.[key];
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "boolean") throw new MovementControlError("INVALID_REQUEST", `${key} must be a boolean`);
  return value;
}

function optionalNumber(params: Params, key: string): number | undefined {
  const value = params?.[key];
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new MovementControlError("INVALID_REQUEST", `${key} must be a finite number`);
  }
  return value;
}

function optionalPositive(params: Params, key: string): number | undefined {
  const value = optionalNumber(params, key);
  if (value !== undefined && value <= 0) throw new MovementControlError("INVALID_REQUEST", `${key} must be > 0`);
  return value;
}

function optionalStringArray(params: Params, key: string): string[] | undefined {
  const value = params?.[key];
  if (value === undefined || value === null) return undefined;
  if (!Array.isArray(value) || value.some((v) => typeof v !== "string")) {
    throw new MovementControlError("INVALID_REQUEST", `${key} must be an array of strings`);
  }
  return value as string[];
}

function optionalPoint(params: Params, key: string): { x: number; y: number } | undefined {
  const value = params?.[key];
  if (value === undefined || value === null) return undefined;
  const point = value as { x?: unknown; y?: unknown };
  if (typeof point !== "object" || !Number.isFinite(point.x) || !Number.isFinite(point.y)) {
    throw new MovementControlError("INVALID_REQUEST", `${key} must be {x, y} with finite numbers`);
  }
  return { x: point.x as number, y: point.y as number };
}

function optionalRegion(params: Params, key: string): ScreenRegion | undefined {
  const value = params?.[key];
  if (value === undefined || value === null) return undefined;
  const r = value as Partial<Record<keyof ScreenRegion, unknown>>;
  const ok =
    typeof r === "object" &&
    [r.x, r.y, r.width, r.height].every((n) => typeof n === "number" && Number.isFinite(n)) &&
    (r.width as number) > 0 &&
    (r.height as number) > 0;
  if (!ok) throw new MovementControlError("INVALID_REQUEST", `${key} must be {x, y, width, height} with width/height > 0`);
  return { x: r.x as number, y: r.y as number, width: r.width as number, height: r.height as number };
}
