export {
  OperatorCliApp,
  parseSlashCommand,
  type OperatorCliAppOptions,
  type OperatorCliSlashCommand,
} from "./cli/app.js";
export {
  FileOperatorCliTeamStore,
  type OperatorCliTeamRecord,
  type OperatorCliTeammateRecord,
  type OperatorCliTeammateStatus,
} from "./cli/team-store.js";
export {
  OperatorCliConfigLoader,
  deepMergeConfig,
  resolveOperatorCliExecutionConfig,
  resolveOperatorCliStatusLineConfig,
  setProjectPermissionModeConfig,
  setProjectStatusLineConfig,
  type OperatorCliConfigEntry,
  type OperatorCliConfigObject,
  type OperatorCliConfigSource,
  type OperatorCliConfigValue,
  type OperatorCliExecutionConfig,
  type OperatorCliStatusLineConfig,
  type OperatorCliHookEvent,
  type OperatorCliPermissionMode,
  type OperatorCliRuntimeConfig,
} from "./cli/config.js";
export {
  buildOperatorExecutionFingerprint,
  evaluateOperatorExecutionAction,
  runOperatorCommandHooks,
  runOperatorHooks,
  runOperatorPreToolUseHooks,
  type OperatorExecutionAction,
  type OperatorExecutionActionKind,
  type OperatorExecutionPolicyDecision,
  type OperatorHookContext,
  type OperatorHookResult,
  type OperatorPreToolUseDecision,
  type OperatorPreToolUseHookParsedOutput,
  type OperatorPreToolUseHookResult,
  type OperatorPreToolUsePermissionDecision,
} from "./cli/execution-policy.js";
export {
  discoverPromptContext,
  type OperatorCliContextFile,
  type OperatorCliProjectContext,
  type OperatorCliPromptContext,
} from "./cli/prompt.js";
export {
  OperatorEventBus,
  type OperatorEvent,
  type OperatorEventFilter,
  type OperatorEventIteratorOptions,
} from "./kernel/event-bus.js";
export {
  FileBackgroundTaskStore,
  BackgroundTaskExecutionService,
  type BackgroundTaskExecution,
  type BackgroundTaskExecutionState,
  type BackgroundTaskKind,
  type BackgroundTaskRecord,
  type BackgroundTaskRecoveryReason,
  type BackgroundTaskRecoveryResult,
  type BackgroundTaskStatus,
  type BackgroundTaskStoreShape,
  type CompleteBackgroundTaskParams,
  type FailBackgroundTaskParams,
  type MarkBackgroundTaskStartedParams,
  type ReadBackgroundTaskOutputOptions,
  type SpawnBackgroundProcess,
  type StartBackgroundTaskParams,
  type StopBackgroundTaskParams,
} from "./harness/background-tasks.js";
export {
  FileSessionStore,
  type SessionStoreRecord,
  type SessionStoreShape,
} from "./harness/session-store.js";
export {
  JsonlTranscriptStore,
  type TranscriptAppendMessageParams,
  type TranscriptHeader,
  type TranscriptMessageRecord,
  type TranscriptRecord,
} from "./harness/transcript-store.js";
export type {
  OperatorModelSelectionSource,
  OperatorResolvedModelSelection,
  SessionMetadata,
  SessionRecord,
  SessionStatus,
  TranscriptMessageRole,
  WebhookChatReplyTarget,
  WebhookChatSessionMetadata,
} from "./harness/types.js";
export {
  FileApprovalStore,
  type ApprovalStoreShape,
} from "./control-plane/approval-store.js";
export {
  DEFAULT_APPROVAL_TIMEOUT_MS,
  InMemoryApprovalManager,
  type ApprovalDecision,
  type ApprovalRequest,
  type ApprovalRequestInput,
  type ApprovalResolution,
} from "./control-plane/approvals.js";
export {
  OperatorCronService,
} from "./control-plane/cron-service.js";
export {
  resolveAnthropicAuthConfig,
  buildAnthropicMessagesRequest,
  normalizeAnthropicMessagesPayload,
  forwardAnthropicMessagesRequest,
  forwardAnthropicMessagesStreamRequest,
  type AnthropicAuthConfig,
  type AnthropicHttpRequest,
  type AnthropicMessageForwardResponse,
  type AnthropicMessageStreamForwardResponse,
  type AnthropicPayloadNormalizeOptions,
  type EnvReader,
} from "./control-plane/anthropic-client.js";
export {
  OperatorDeliveryService,
  summarizeDeliveryResults,
  type BrowserPushDeliveryTarget,
  type CronDeliveryConfig,
  type CronTerminalDeliveryPayload,
  type PushNotificationDeliveryPayload,
  type DeliveryPayload,
  type DeliveryAttemptResult,
  type DeliveryAttemptStatus,
  type DeliverySummaryStatus,
  type DeliveryTarget,
} from "./control-plane/delivery.js";
export {
  FileCronStore,
  type CronJob,
  type CronJobModelSelection,
  type CronRun,
  type CronStoreShape,
} from "./control-plane/cron-store.js";
export {
  OperatorControlPlaneServer,
  type AnthropicProxyStats,
  type ControlPlaneFailure,
  type ControlPlaneHttpRequest,
  type ControlPlaneHttpResponse,
  type ControlPlaneRequest,
  type ControlPlaneResponse,
  type ControlPlaneServerOptions,
  type ControlPlaneSuccess,
  type GatewaySessionHealth,
  type PairingTicketCreateResult,
  type PairingTicketResolveResult,
  type SessionBootstrapResult,
  type SessionTaskPlan,
  type SessionTaskPlanEntry,
  type SessionRemoteControlState,
  type SessionRemoteInventoryItem,
  type SessionRemoteInventoryResult,
  type SessionRemoteQuarantine,
  type SessionRemoteRepairResult,
  type SessionRemoteStatusResult,
  type SessionPlatformControlResult,
  type SessionPlatformControlState,
  type SessionPlatformInventoryItem,
  type SessionPlatformInventoryResult,
  type SessionPlatformStatusResult,
  type SpawnSubagentResult,
} from "./control-plane/server.js";
export {
  FilePairingStore,
  PairingTicketError,
  type PairingStoreShape,
  type PairingTicket,
  type PairingTicketStatus,
} from "./control-plane/pairing-store.js";
export {
  FilePlatformBreakerStore,
  type PlatformBreakerRecord,
  type PlatformBreakerStoreShape,
} from "./control-plane/platform-breaker-store.js";
export {
  FilePushStore,
  type PushStoreShape,
  type PushSubscriptionRecord,
  type WebPushSubscriptionKeys,
  type WebPushSubscriptionPayload,
} from "./control-plane/push-store.js";
export {
  OperatorControlPlaneSessionStream,
  type SessionStreamBootstrapParams,
} from "./control-plane/session-stream.js";
export {
  normalizeWebhookChatPayload,
  buildWebhookChatRemoteId,
  buildWebhookChatSessionMetadata,
  hasWebhookChatDeliveryId,
  markWebhookChatReplyDelivered,
  buildWebhookChatReplyRequest,
  type WebhookChatInboundMessage,
  type WebhookChatPayload,
  type NormalizedWebhookChatPayload,
  type WebhookChatReplyRequest,
} from "./control-plane/webhook-chat.js";
export {
  OperatorGatewayTransportConnection,
  type GatewayClientMessage,
  type GatewayEventSubscription,
  type GatewayServerMessage,
  type GatewayTransport,
  type OperatorGatewayTransportConnectionOptions,
} from "./control-plane/gateway-transport.js";
export {
  buildRuntimeEventFilter,
  subscribeRuntimeEvents,
  type RuntimeEventFamily,
  type RuntimeEventSubscriptionOptions,
} from "./control-plane/subscriptions.js";
export {
  FileTrajectoryStore,
  type ReviewTrajectoryParams,
  type TrajectoryStoreShape,
} from "./capture/trajectory-store.js";
export {
  FileCaptureConsentStore,
  type CaptureConsentStoreShape,
} from "./capture/consent-store.js";
export {
  CaptureIngestionService,
  type CaptureIngestionServiceOptions,
  type CreateCaptureConsentParams,
} from "./capture/ingestion.js";
export {
  BrowserCaptureAdapter,
  type BrowserActionKind,
  type BrowserCaptureInput,
} from "./capture/browser-adapter.js";
export {
  DeviceCaptureAdapter,
  type DeviceCaptureInput,
  type DeviceGestureKind,
  type DevicePlatform,
} from "./capture/device-adapter.js";
export {
  OsCaptureObserver,
  type OsEventKind,
  type OsObservationInput,
} from "./capture/os-observer.js";
export {
  ConsentAwareCaptureRecorder,
  type CaptureRecorderInput,
  type CaptureRecorderOptions,
  type CaptureRecordResult,
} from "./capture/recorder.js";
export {
  buildReplayManifest,
  type ReplayManifest,
  type ReplayTimelineEvent,
} from "./capture/replay.js";
export {
  ReplayRuntimeService,
} from "./capture/replay-service.js";
export {
  CAPTURE_TIER_VALUES,
  DEFAULT_SENSITIVE_APP_DENYLIST,
  buildTrajectorySpan,
  defaultCapturePolicy,
  isConsentGrantActive,
  isSensitiveApp,
  normalizeCaptureTier,
  type CaptureConsentGrant,
  type CapturePolicy,
  type CaptureTier,
  type ReviewedTranscriptMessage,
  type ReviewedTrajectoryAction,
  type ReviewedTrajectoryObservation,
  type TrajectoryAction,
  type TrajectoryObservation,
  type TrajectoryReview,
  type TrajectoryReviewStatus,
  type TrajectorySpan,
} from "./capture/trajectory.js";
export {
  FileMemoryStore,
  type MemoryStoreShape,
} from "./memory/memory-store.js";
export type {
  ExecutableSkill,
  ExecutableSkillRun,
  ExecutableSkillStep,
  ExecutableSkillStepKind,
  ExecutableSkillStepResult,
  MemoryItem,
  MemoryItemType,
  MemoryRecallHit,
  PromotedSkill,
  RecallHit,
  RecallHitKind,
  RecallMatchReason,
  RecallReplayPreviewEvent,
  RecallSummary,
  SkillCandidate,
  SkillCandidateStatus,
  SkillRecallHit,
  SkillUsageStats,
  TrajectoryRecallHit,
} from "./memory/types.js";
export {
  buildExecutionGraph,
  type ExecutionGraphNode,
} from "./orchestrator/execution-graph.js";
export type {
  OperatorExecutableSkillStepHandler,
  OperatorPluginCapability,
  OperatorPluginManifest,
  OperatorPluginRuntime,
} from "./plugins/manifest.js";
export {
  FilePluginManifestRegistry,
  type PluginRegistryShape,
  type RegisterPluginParams,
  type RegisteredPluginRecord,
} from "./plugins/manifest-registry.js";
export {
  OperatorPluginRuntimeManager,
} from "./plugins/runtime.js";
export {
  FileRunStore,
  type OperatorRunRecord,
  type OperatorRunStatus,
  type RunStoreShape,
} from "./orchestrator/run-store.js";
export {
  FileMessageStore,
  type MessageStoreShape,
  type OperatorMessageRecord,
} from "./orchestrator/message-store.js";
export {
  FilePlanStore,
  type OperatorPlanApprovalRecord,
  type OperatorPlanRecord,
  type OperatorPlanStatus,
  type OperatorPlanVerificationRecord,
  type OperatorPlanVerificationStatus,
  type PlanStoreShape,
} from "./orchestrator/plan-store.js";
export {
  FileSubagentRegistry,
  type SubagentRunRecord,
  type SubagentRegistryShape,
} from "./orchestrator/subagent-registry.js";
export {
  StandaloneOperatorRuntime,
  type ApprovalPromptParams,
  type CreateCaptureConsentParams as RuntimeCreateCaptureConsentParams,
  type CreateTrainingJobParams as RuntimeCreateTrainingJobParams,
  type ListPluginsParams,
  type OperatorNotificationRecord,
  type OperatorRuntimeEventType,
  type RecoverBackgroundTasksParams,
  type RecordTurnParams,
  type RequestPlanApprovalParams,
  type RespondPlanApprovalParams,
  type ReviewTrajectoryParams as RuntimeReviewTrajectoryParams,
  type SendMessageParams,
  type SendNotificationParams,
  type UpdatePlanVerificationParams,
  type UpsertPlanParams,
  type SendTeammateMessageParams,
  type SendTeammateMessageResult,
  type SpawnSubagentParams,
  type SpawnSubagentResult as RuntimeSpawnSubagentResult,
  type StartSessionParams,
  type StartTeammateParams,
  type StartTeammateResult,
  type SessionLifecycleEventType,
  type StandaloneOperatorOptions,
  type TeammateStatus,
} from "./orchestrator/operator-runtime.js";
export {
  containsSecrets,
  findSecrets,
  maskSecret,
  redactSecrets,
  redactSecretsDeep,
  SENSITIVE_KEYS,
  type MaskOptions,
  type RedactDeepOptions,
  type RedactOptions,
  type SecretFinding,
  type SecretKind,
} from "./shared/redact.js";
export {
  classifyApiError,
  classifyHttpResponse,
  extractErrorHeaders,
  extractStatusCode,
  jitteredBackoff,
  parseRetryAfter,
  retryWithClassification,
  RetryExhaustedError,
  type BackoffOptions,
  type ClassifiedError,
  type ClassifyContext,
  type FailoverReason,
  type RetryOptions,
  type RetryPacing,
  type RetryPacingTracker,
} from "./shared/error-classifier.js";
export {
  appendToolGuardGuidance,
  canonicalJson,
  classifyToolFailure,
  decisionAllowsExecution,
  decisionShouldHalt,
  DEFAULT_TOOL_GUARDRAIL_CONFIG,
  fileMutationResultLanded,
  IDEMPOTENT_TOOL_NAMES,
  IterationBudget,
  MUTATING_TOOL_NAMES,
  ToolCallGuardrailController,
  toolCallSignature,
  toolGuardrailConfigFrom,
  toolGuardrailMetadata,
  toolGuardSyntheticResult,
  type AfterCallOptions,
  type ToolCallGuardrailConfig,
  type ToolCallSignature,
  type ToolGuardrailAction,
  type ToolGuardrailCode,
  type ToolGuardrailDecision,
} from "./shared/tool-guardrails.js";
export {
  AGENT_CREDENTIAL_FILES,
  AGENT_TOKEN_DIRS,
  AGENT_WRITE_PROTECTED_DIRS,
  BLOCKED_PROJECT_ENV_BASENAMES,
  checkFileAccess,
  classifySandboxMirrorTarget,
  FileSafetyPolicy,
  lenientRealpath,
  type CheckFileAccessOptions,
  type FileAccessOp,
  type FileSafetyCode,
  type FileSafetyOptions,
  type FileSafetyVerdict,
  type SandboxMirrorMatch,
} from "./shared/file-safety.js";
export {
  bucketSecondsUntilReset,
  bucketUsagePct,
  bucketUsed,
  formatRateLimitCompact,
  formatRateLimitDisplay,
  parseRateLimitHeaders,
  parseResetSeconds,
  RateLimitTracker,
  recommendDelay as recommendRateLimitDelay,
  type HeaderSource as RateLimitHeaderSource,
  type PacingDecision as RateLimitPacingDecision,
  type PacingRequest as RateLimitPacingRequest,
  type RateLimitBucket,
  type RateLimitBucketKey,
  type RateLimitState,
} from "./shared/rate-limit-tracker.js";
export {
  scrubThinkStream,
  splitThinkBlocks,
  StreamingThinkScrubber,
  stripThinkBlocks,
  THINK_TAG_NAMES,
  type StreamingThinkScrubberOptions,
  type StripThinkResult,
} from "./shared/think-scrubber.js";
export {
  applyAnthropicCacheControl,
  applyRoleListCacheControl,
  buildCacheMarker,
  countCacheBreakpoints,
  MAX_CACHE_BREAKPOINTS,
  summarizeCacheUsage,
  type ApplyCacheControlOptions,
  type CacheControlMarker,
  type CacheControlResult,
  type CacheTtl,
  type CacheUsageSummary,
  type RoleMessage as CacheRoleMessage,
} from "./shared/prompt-caching.js";
export {
  LocalTrainingExporter,
  type CreateReviewedExportParams,
  type LocalTrainingExporterOptions,
} from "./training/exporter.js";
export {
  LocalTrainingExecutionService,
} from "./training/execution-service.js";
export type {
  ReadTrainingJobLogOptions,
  TrainingExecutionState,
} from "./training/execution-service.js";
export {
  LocalAppleSiliconTrainingRunner,
} from "./training/runner.js";
export type {
  LocalTrainingRuntime,
  TrainingJobPlan,
} from "./training/runner.js";
export type {
  ExportedMemoryReference,
  ExportedPromotedSkill,
  ExportedReplayManifest,
  ExportedTrajectoryReference,
  ReviewedExportManifest,
  TrainingMode,
  TrainingTargetPlatform,
} from "./training/export-manifest.js";
export {
  createLocalTrainingExecution,
  createLocalTrainingJobManifest,
} from "./training/job-manifest.js";
export type {
  LocalTrainingExecution,
  LocalTrainingExecutionStep,
  LocalTrainingExecutionStepStatus,
  LocalTrainingJobManifest,
  LocalTrainingJobStatus,
  RlTrainingConfig,
  SftTrainingConfig,
} from "./training/job-manifest.js";
export {
  FileTrainingJobStore,
} from "./training/job-store.js";
export type {
  CompleteTrainingJobParams,
  CreateTrainingJobParams,
  FailTrainingJobParams,
  TrainingJobStoreShape,
} from "./training/job-store.js";
export {
  MOVEMENT_DATASET_VERSION,
  decodeMovementDataset,
  encodeMovementDataset,
  episodeDuration,
  isPointerEvent,
  pointerAnchors,
  validateMovementEpisode,
  validateMovementEvent,
} from "./movement/events.js";
export type {
  DecodedMovementDataset,
  KeyModifier,
  MovementDatasetHeader,
  MovementEpisode,
  MovementEvent,
  MovementEventType,
  MovementQuarantineMark,
  Point as MovementPoint,
  PointerButton,
  ScreenSize as MovementScreenSize,
} from "./movement/events.js";
export {
  SimulatedInputEventSource,
  recordEpisode,
  seededRandom,
  synthesizeDrag,
} from "./movement/source.js";
export type {
  InputEventSource,
  RawInputEvent,
  RecordEpisodeOptions,
  SynthesizeDragOptions,
} from "./movement/source.js";
export { TemplateMovementModel, evaluateMovementModel } from "./movement/model.js";
export type {
  MovementEvalResult,
  MovementGenerateRequest,
  MovementModel,
  MovementTrainingReport,
  SerializedTemplateModel,
} from "./movement/model.js";
export {
  RegressionMovementModel,
  benchmarkMovementModels,
  fitRidge as fitMovementRidge,
  solveLinearSystem as solveMovementLinearSystem,
} from "./movement/regression-model.js";
export type {
  MovementBenchmarkEntry,
  RegressionFitHook,
  RegressionMovementModelOptions,
  RegressionOutputAdjuster,
  RegressionTrainingReport,
  SerializedRegressionModel,
} from "./movement/regression-model.js";
export {
  FileMovementDatasetStore,
  MovementConsentError,
  deserializeMovementModel,
  movementLabelFileStem,
  revokeConsentAndPurgeMovement,
} from "./movement/store.js";
export {
  DEFAULT_MOVEMENT_CANDIDATES,
  MLP_MOVEMENT_CANDIDATE,
  MLP_ENSEMBLE_MOVEMENT_CANDIDATE,
  MOVEMENT_CANDIDATE_REGISTRY,
  MOVEMENT_PROMOTION_RECORD_VERSION,
  resolveMovementCandidates,
  assignMovementFolds,
  crossValidateMovementModels,
  selectMovementModel,
  selectPerLabelMovementModels,
  trainAndPromoteMovementModel,
} from "./movement/promotion.js";
export { MixtureMovementModel } from "./movement/mixture-model.js";
export { MlpMovementModel, fitResidualNet as fitMovementResidualNet } from "./movement/mlp-model.js";
export type {
  MlpMovementModelOptions,
  MlpCoverage,
  MlpNet,
  MlpSpreadCalibration,
  MlpTrainingReport,
  MlpWeights,
  MovementUncertainty,
  SerializedMlpModel,
} from "./movement/mlp-model.js";
export { MLP_INPUT_FEATURES, MIN_CALIBRATED_SPREAD } from "./movement/mlp-model.js";
export {
  MAX_COVERAGE_POINTS,
  MIN_COVERAGE_SPACING,
  fitCoverage as fitMovementCoverage,
  coverageNovelty as movementCoverageNovelty,
} from "./movement/mlp-model.js";
export {
  assessMovementConfidence,
  movementUncertainty,
  DEFAULT_MAX_SPREAD_RATIO,
  DEFAULT_MAX_EXTRAPOLATION,
  DEFAULT_MAX_NOVELTY,
} from "./movement/confidence.js";
export type { MovementConfidence, MovementConfidenceOptions } from "./movement/confidence.js";
export type { MixtureCandidateFactory, MixtureRoute, MixtureSubModel, SerializedMixtureModel } from "./movement/mixture-model.js";
export type {
  CrossValidationOptions,
  CrossValidationResult,
  MovementCandidate,
  MovementCandidateScore,
  MovementLabelScore,
  MovementPromotionRecord,
  MovementPromotionRoute,
  PerLabelSelection,
  PerLabelSelectionOptions,
  PromotionDecision,
  SelectMovementModelOptions,
  TrainAndPromoteOptions,
  TrainAndPromoteResult,
} from "./movement/promotion.js";
export type {
  AppendEpisodesResult,
  FileMovementDatasetStoreOptions,
  MovementConsentSource,
  MovementDatasetSummary,
  MovementProvenanceSummary,
  MovementPromotionRecordShape,
  MovementPurgeResult,
  PurgeInactiveOptions,
  QuarantineRequest,
  QuarantineResult,
  QuarantineSummary,
  RestoreQuarantineResult,
  RevocableConsentStore,
  SerializableMovementModel,
} from "./movement/store.js";
export { segmentEpisode } from "./movement/segment.js";
export type {
  MovementSegmentKind,
  SegmentEpisodeOptions,
  SegmentEpisodeResult,
} from "./movement/segment.js";
export { MovementRecordingManager, abortableInputSource } from "./movement/recording-session.js";
export type {
  MovementRecordingManagerOptions,
  MovementRecordingState,
  MovementRecordingStatus,
  MovementRecordingStore,
  MovementRecordingSummary,
  StartMovementRecordingOptions,
} from "./movement/recording-session.js";
export {
  IncrementalGestureCounter,
  describeGestureCounts,
  quotaMet,
  quotaRemaining,
} from "./movement/gesture-counter.js";
export type {
  GestureCounterOptions,
  GestureCounts,
  GestureQuota,
  GestureSnapshot,
} from "./movement/gesture-counter.js";
export { RecordingActuator, replayEpisode } from "./movement/replay.js";
export { SafeActuator } from "./movement/safe-actuator.js";
export { GovernedActuator, GovernorViolationError } from "./movement/governor.js";
export { ACTUATION_PROFILES, createActuationStack, guardedReplay } from "./movement/actuation-stack.js";
export {
  ACTUATION_AUDIT_VERSION,
  ActuationAuditLogger,
  AuditSinkFailedError,
  AuditingActuator,
  FileAuditSink,
  MemoryAuditSink,
  redactAuditEvent,
} from "./movement/audit.js";
export type {
  ActuationAuditLoggerOptions,
  ActuationAuditRecord,
  ActuationAuditRecordKind,
  AuditSink,
  AuditedEvent,
  FileAuditSinkOptions,
} from "./movement/audit.js";
export {
  AUDIT_CHAIN_GENESIS,
  auditLineHash,
  resolveChainPrev,
  verifyAuditChain,
  verifyAuditDir,
} from "./movement/audit-chain.js";
export type {
  AuditChainBreakReason,
  AuditChainVerification,
  AuditDirVerification,
  VerifyAuditChainOptions,
  VerifyAuditDirOptions,
} from "./movement/audit-chain.js";
export {
  AUDIT_ANCHOR_VERSION,
  AuditAnchorCorruptError,
  AuditTrailTamperedError,
  FileAuditHeadAnchor,
  MemoryAuditHeadAnchor,
  anchorAuditHead,
  assertAuditTrailIntact,
  tailAuditDir,
  verifyAuditTrail,
} from "./movement/audit-guard.js";
export type {
  AuditAnchorRecord,
  AuditHeadAnchor,
  AuditTailEntry,
  AuditTailOptions,
  AuditTailResult,
  AuditTrailBreakReason,
  AuditTrailVerification,
  VerifyAuditTrailOptions,
} from "./movement/audit-guard.js";
export type {
  ActuationProfileName,
  ActuationProfileSettings,
  ActuationStack,
  CreateActuationStackOptions,
  GuardedReplayOptions,
  GuardedReplayResult,
} from "./movement/actuation-stack.js";
export {
  ImplausibleEpisodeError,
  PLAUSIBILITY_FEATURES,
  assertPlausible,
  assessPlausibility,
  episodeKinematics,
  fitPlausibilityProfile,
  parsePlausibilityProfile,
} from "./movement/plausibility.js";
export type {
  AssessPlausibilityOptions,
  EpisodeKinematics,
  FeatureStats as PlausibilityFeatureStats,
  FitPlausibilityOptions,
  LabelPlausibilityProfile,
  PlausibilityAssessment,
  PlausibilityFeature,
  PlausibilityProfile,
} from "./movement/plausibility.js";
export {
  NoPlausibleCandidateError,
  generatePlausible,
  measurePlausibilityRejection,
  perturbEpisode,
  samplePerturbation,
} from "./movement/plausible-sampling.js";
export type {
  EpisodePerturbation,
  PerturbationRanges,
  PlausibilityRejectionReport,
  PlausibleCandidate,
  PlausibleGenerateOptions,
  PlausibleGenerateResult,
} from "./movement/plausible-sampling.js";
export type {
  GovernedActuatorOptions,
  GovernorStats,
  GovernorViolation,
  GovernorViolationKind,
  ScreenRegion,
} from "./movement/governor.js";
export type {
  HeldInputs,
  SafeActuatorOptions,
  SafeActuatorReleaseReason,
  SafeActuatorReleaseReport,
  SignalTarget,
} from "./movement/safe-actuator.js";
export type {
  InputActuator,
  ReplayOptions as MovementReplayOptions,
  ReplayResult as MovementReplayResult,
} from "./movement/replay.js";
export {
  analyzeBashCommand,
  checkDestructive,
  classifyCommand,
  describeBashRisks,
  tokenizeShellWords,
  validateBashCommand,
  validatePaths,
  validateReadOnly,
  validateWorkspaceScope,
  type BashCommandAnalysis,
  type BashRedirection,
  type BashSegment,
  type BashSegmentContext,
  type BashValidationMode,
  type BashValidationReport,
  type BashValidationResult,
  type CommandIntent,
  type DestructiveFinding,
} from "./shared/bash-validation.js";
export {
  firstThreatMessage,
  INVISIBLE_CHARS,
  scanContextContent,
  scanForThreats,
  threatPatternIds,
  type ThreatScope,
} from "./shared/threat-patterns.js";
export {
  DEFAULT_COMMAND_TOOLS as DEFAULT_HINT_COMMAND_TOOLS,
  DEFAULT_HINT_FILENAMES,
  DEFAULT_PATH_ARG_KEYS as DEFAULT_HINT_PATH_ARG_KEYS,
  nodeHintFileSystem,
  pathTokensFromCommand,
  SubdirectoryHintTracker,
  type BlockedHint,
  type DiscoveredHint,
  type HintFileSystem,
  type SubdirectoryHintTrackerOptions,
} from "./shared/subdirectory-hints.js";
export {
  closeTruncatedJson,
  escapeInvalidCharsInJsonStrings,
  IMAGE_REMOVED_PLACEHOLDER,
  LONE_SURROGATE_RE,
  MISSING_TOOL_RESULT_PLACEHOLDER,
  preflightSanitizeMessages,
  repairMessagesToolCallArguments,
  repairToolCallArguments,
  repairToolCallPairing,
  sanitizeMessagesNonAscii,
  sanitizeMessagesSurrogates,
  sanitizeStructureNonAscii,
  sanitizeStructureSurrogates,
  sanitizeSurrogates,
  stripImagesFromMessages,
  stripNonAscii,
  type ArgumentRepair,
  type ArgumentRepairKind,
  type ChatMessage as SanitizableChatMessage,
  type PairingRepair,
  type PreflightOptions as SanitizePreflightOptions,
  type PreflightReport as SanitizePreflightReport,
  type SanitizeResult,
  type ToolCallRepairReport,
} from "./shared/message-sanitization.js";
export {
  findAnthropicPairingViolations,
  repairAnthropicToolPairing,
  type AnthropicBlock as PairingAnthropicBlock,
  type AnthropicMessage as PairingAnthropicMessage,
  type AnthropicPairingRepair,
} from "./shared/anthropic-pairing.js";
export {
  displayWidth,
  isTableDivider,
  looksLikeTableRow,
  parseDividerAlignments,
  realignMarkdownTables,
  realignTableStream,
  renderTable,
  splitTableRow,
  StreamingTableRealigner,
  wrapToWidth,
  type ColumnAlignment,
  type RenderTableOptions,
  type StreamingTableRealignerOptions,
} from "./shared/markdown-tables.js";
export {
  estimateTokensRough,
  expandContextReferences,
  humanBytes,
  parseContextReferences,
  type ContextReference,
  type ContextReferenceKind,
  type ContextReferenceResult,
  type ExpandContextReferencesOptions,
  type GitRunResult,
  type GitRunner,
  type UrlFetcher,
} from "./shared/context-references.js";
export {
  autoTitleSession,
  buildTitleMessages,
  buildTitlePrompt,
  cleanGeneratedTitle,
  generateSessionTitle,
  heuristicTitle,
  shouldAutoTitle,
  truncateTitle,
  TITLE_MAX_LENGTH,
  TITLE_SNIPPET_CHARS,
  type AutoTitleOutcome,
  type AutoTitleParams,
  type GeneratedTitle,
  type GenerateTitleOptions,
  type SessionTitleStore,
  type TitleCompletion,
  type TitleCompletionRequest,
  type TitleSource,
} from "./shared/title-generator.js";
export {
  applyFuzzyEdits,
  detectEscapeDrift,
  findClosestLines,
  formatNoMatchHint,
  fuzzyFind,
  fuzzyFindAndReplace,
  reindentReplacement,
  similarityRatio,
  unicodeNormalize,
  FUZZY_STRATEGIES,
  SIMILARITY_STRATEGIES,
  UNICODE_MAP,
  type FuzzyEdit,
  type FuzzyEditsResult,
  type FuzzyMatchSpan,
  type FuzzyReplaceErrorKind,
  type FuzzyReplaceOptions,
  type FuzzyReplaceResult,
  type FuzzyStrategy,
} from "./shared/fuzzy-match.js";
export {
  decodeFileBuffer,
  describeFileEdit,
  encodeFileContent,
  sha256Text,
  FileEditor,
  FileReadTracker,
  DEFAULT_MAX_EDIT_FILE_BYTES,
  DEFAULT_UNATTENDED_MAX_STRATEGY,
  type AppliedFileEdit,
  type DecodedFile,
  type FileEditErrorKind,
  type FileEditRequest,
  type FileEditResult,
  type FileEditorOptions,
  type FileReadRecord,
} from "./shared/file-edit.js";
export {
  applyLinePatch,
  checkLinePatch,
  computeUndone,
  createLinePatch,
  createNodeJournalFileIO,
  describeUndoResult,
  DEFAULT_MAX_PATCH_BYTES,
  EditJournal,
  InMemoryEditJournalStore,
  invertLinePatch,
  JsonlEditJournalStore,
  recordV4AChanges,
  revertDepth,
  type EditJournalEntry,
  type EditJournalOptions,
  type EditJournalStore,
  type FileFormat,
  type HistoryItem,
  type JournalFileIO,
  type JournalFileState,
  type LinePatch,
  type LinePatchCheck,
  type LinePatchHunk,
  type RecordChangeInput,
  type UndoConflict,
  type UndoErrorKind,
  type UndoRequest,
  type UndoResult,
} from "./shared/edit-journal.js";
export {
  diffLines,
  splitDiffLines,
  unifiedDiff,
  type DiffHunk,
  type DiffOp,
  type UnifiedDiffOptions,
  type UnifiedDiffResult,
} from "./shared/unified-diff.js";
export {
  applyV4AHunks,
  applyV4APatch,
  countOccurrences as countV4AOccurrences,
  createMemoryV4AFileSystem,
  createNodeV4AFileSystem,
  describeV4AResult,
  normalizePatchPath,
  parseV4APatch,
  planV4APatch,
  type NodeV4AFileSystemOptions,
  type V4AApplyOptions,
  type V4AApplyResult,
  type V4AFileChange,
  type V4AFileSystem,
  type V4AHunk,
  type V4AHunkLine,
  type V4AHunkReport,
  type V4AHunksResult,
  type V4AOperation,
  type V4AOperationType,
  type V4AParseResult,
  type V4APlanOptions,
  type V4APlanResult,
} from "./shared/v4a-patch.js";
export {
  FILE_TOOL_METHODS,
  FileToolError,
  FileToolService,
  isFileToolMethod,
  type FileApplyPatchSummary,
  type FileHistorySummary,
  type FileReadSummary,
  type FileToolMethod,
  type FileToolServiceOptions,
  type PatchReadGateFailure,
} from "./control-plane/file-tools.js";
export {
  ALWAYS_BLOCKED_HOSTNAMES,
  RedirectPolicyError,
  UnsafeUrlError,
  checkUrlSafety,
  createSafeFetch,
  createSafeUrlFetcher,
  defaultHostResolver,
  isAlwaysBlockedIp,
  isAlwaysBlockedUrl,
  isBlockedIp,
  isSafeUrl,
  normalizeUrlForRequest,
  parseIpAddress,
  type HostResolver,
  type ResolvedAddress,
  type SafeFetch,
  type SafeFetchOptions,
  type SafeUrlFetcherOptions,
  type UrlSafetyOptions,
  type UrlSafetyReason,
  type UrlSafetyVerdict,
} from "./shared/url-safety.js";
export {
  COMPRESSED_SUMMARY_KEY,
  COMPRESSION_SYSTEM_NOTE,
  ContextCompressor,
  HISTORICAL_TASK_HEADING,
  PRESERVED_ANCHORS_HEADING,
  SUMMARY_END_MARKER,
  SUMMARY_PREFIX,
  alignBoundaryBackward,
  alignBoundaryForward,
  buildFallbackSummary,
  buildSummaryPrompt,
  computeSummaryBudget,
  computeThresholdTokens,
  deriveAutoFocusTopic,
  ensureAnchorCoverage,
  estimateMessageTokens as estimateCompressorMessageTokens,
  estimateMessagesTokens as estimateCompressorMessagesTokens,
  findTailCut,
  hasCompressedSummaryMetadata,
  isContextSummaryContent,
  pruneOldToolResults,
  sanitizeToolPairs,
  serializeForSummary,
  stripHistoricalMedia,
  stripSummaryPrefix,
  summarizeToolResult,
  truncateToolCallArgsJson,
  withSummaryPrefix,
  type AnchorCoverage,
  type CompressionResult,
  type CompressionStatus,
  type CompressOptions,
  type CompressorMessage,
  type CompressorToolCall,
  type ContextCompressorOptions,
  type SummaryCompletion,
  type SummaryRequest,
} from "./shared/context-compressor.js";
export {
  DEFAULT_PREVIEW_SIZE_CHARS as DEFAULT_TOOL_RESULT_PREVIEW_CHARS,
  DEFAULT_RESULT_SIZE_CHARS as DEFAULT_TOOL_RESULT_SIZE_CHARS,
  DEFAULT_TOOL_RESULT_BUDGET,
  DEFAULT_TURN_BUDGET_CHARS as DEFAULT_TOOL_TURN_BUDGET_CHARS,
  FileToolResultSink,
  MemoryToolResultSink,
  PERSISTED_OUTPUT_CLOSING_TAG,
  PERSISTED_OUTPUT_TAG,
  PINNED_TOOL_THRESHOLDS,
  budgetForContextWindow,
  buildPersistedMessage,
  createToolResultBudget,
  enforceTurnBudget,
  formatResultSize,
  generateToolResultPreview,
  isPersistedOutput,
  maybePersistToolResult,
  parsePersistedOutput,
  pruneToolResultDir,
  resolveToolThreshold,
  safeToolResultFileName,
  type EnforceTurnBudgetOptions,
  type PersistAction,
  type PersistedOutputReference,
  type PersistOutcome,
  type PersistToolResultOptions,
  type PruneToolResultsOptions,
  type PruneToolResultsReport,
  type ToolResultBudget,
  type ToolResultPreview,
  type ToolResultSink,
  type ToolThresholdRegistry,
  type TurnBudgetReport,
  type TurnToolResult,
} from "./shared/tool-result-storage.js";
export {
  classifySchemaRejection,
  detectToolFormat,
  recoverToolSchemas,
  sanitizeParameterSchema,
  sanitizeToolSchemas,
  stripPatternAndFormat,
  stripSlashEnums,
  type SanitizeOptions,
  type SanitizeResult as SchemaSanitizeResult,
  type SchemaFix,
  type SchemaFixKind,
  type SchemaRecovery,
  type SchemaRecoveryResult,
  type ToolFormat,
  type JsonValue as SchemaJsonValue,
} from "./shared/schema-sanitizer.js";
export {
  CACHE_READ_MULTIPLIER,
  CACHE_WRITE_MULTIPLIER,
  CLAUDE_PRICING,
  DEFAULT_PRICING,
  PRICING_AS_OF,
  UsageTracker,
  ZERO_USAGE,
  addUsage,
  estimateCost,
  formatUsd,
  normalizeModelId,
  normalizeUsage,
  promptTokens,
  ratesFor,
  resolveModelPricing,
  totalTokens,
  type BudgetEvent,
  type BudgetOptions,
  type CacheBreak,
  type CacheReport,
  type CostBreakdown,
  type ModelBucket,
  type ModelPricing,
  type PricingEntry,
  type RecordOptions as UsageRecordOptions,
  type ResolvedPricing,
  type TokenUsage,
  type TurnRecord,
  type UsageTrackerOptions,
} from "./shared/usage-tracker.js";
export {
  DRY_RUN_ACTUATOR,
  MOVEMENT_CONTROL_METHODS,
  MovementControlError,
  MovementControlService,
  describeRecordingHygiene,
  describeReplay,
  describeTraining,
  isMovementControlMethod,
} from "./movement/control.js";
export { assessNewDemonstrations, compareDemonstrations, describeComparison, dtwDistance } from "./movement/compare.js";
export { detectSessionDrift, suggestDriftLabel } from "./movement/drift.js";
export type { DetectSessionDriftOptions, DriftFeature, DriftVerdict, SessionDriftAssessment } from "./movement/drift.js";
export {
  PLAN_SEGMENT_KINDS,
  describePlan,
  planDemonstrations,
  quotaForBaseLabel,
  splitSegmentLabel,
} from "./movement/plan.js";
export type {
  DatasetCount,
  DemonstrationPlan,
  DemonstrationPlanOptions,
  DemonstrationPlanReason,
  LabelDemonstrationPlan,
  LabelLearningCurveSummary,
  PlannedRecordCall,
} from "./movement/plan.js";
export type {
  AssessNewDemonstrationsOptions,
  NewDemonstrationsReport,
  CompareDemonstrationsOptions,
  DemonstrationComparison,
  DemonstrationComparisonReport,
  DemonstrationModelDiff,
} from "./movement/compare.js";
export type {
  MovementCompareSummary,
  MovementControlServiceOptions,
  MovementQuarantineListResult,
  MovementHygieneMode,
  MovementQuarantineRestoreSummary,
  MovementRecordingHygiene,
  MovementRecordingHygieneDataset,
  MovementRecordingStopSummary,
  MovementReplaySummary,
  MovementGenerateSummary,
  MovementReplayAudit,
  MovementAuditTailSummary,
  MovementLearningCurveSummary,
  MovementTrainSummary,
} from "./movement/control.js";
export {
  DEFAULT_LEARNING_CURVE_FRACTIONS,
  analyzeLearningCurve,
  analyzeLearningCurves,
  demonstrationsForError,
  describeLearningCurve,
  fitPowerLaw,
  measureLearningCurve,
  predictPowerLaw,
} from "./movement/learning-curve.js";
export type {
  LearningCurveAnalysis,
  LearningCurveOptions,
  LearningCurvePoint,
  LearningCurveVerdict,
  PowerLawFit,
} from "./movement/learning-curve.js";
