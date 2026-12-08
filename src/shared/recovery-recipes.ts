/**
 * Recovery recipes — known automatic recoveries for common failure scenarios.
 *
 * Port of claw-code `runtime/src/recovery_recipes.rs`, adapted to bee-agent:
 *
 * - Scenarios are bee-agent's own failure modes (provider outages, rate
 *   limits, context overflow, rejected credentials, tool-schema rejections,
 *   MCP/plugin startup, stale branches, red builds, stale file reads).
 * - Steps are *executed* through injected async executors (one per step
 *   kind) instead of claw's `fail_at_step` simulation knob, so the engine is
 *   OS/provider agnostic and fully testable with stubs. A step kind with no
 *   executor fails with `no executor` — the engine never pretends to recover.
 * - Each scenario gets a bounded number of automatic attempts before
 *   escalation (claw: one attempt before escalation). Unlike claw, the
 *   attempt budget can *decay*: after `attemptWindowMs` without a new
 *   failure the counter resets, so a scenario that recovered yesterday is not
 *   escalated forever today.
 * - Every attempt is written to a per-scenario ledger and emitted as a
 *   structured event (attempted / succeeded / failed / escalated).
 * - `scenarioFromClassifiedError` bridges `classifyApiError` output into a
 *   scenario + recipe hints (e.g. a server-provided `retryAfterMs`).
 */
import type { ClassifiedError } from "./error-classifier.js";

export const RECOVERY_SCENARIOS = [
  "provider_failure",
  "rate_limited",
  "context_overflow",
  "credential_rejected",
  "schema_rejection",
  "mcp_handshake_failure",
  "partial_plugin_startup",
  "stale_branch",
  "compile_red",
  "stale_read",
  "tool_timeout",
] as const;

export type RecoveryScenario = (typeof RECOVERY_SCENARIOS)[number];

export type RecoveryStep =
  | { kind: "retry_after"; delayMs: number }
  | { kind: "compress_context" }
  | { kind: "rotate_credential" }
  | { kind: "sanitize_tool_schemas" }
  | { kind: "fallback_model" }
  | { kind: "retry_mcp_handshake"; timeoutMs: number }
  | { kind: "restart_plugin"; name?: string }
  | { kind: "rebase_branch" }
  | { kind: "clean_build" }
  | { kind: "reread_file"; path?: string }
  | { kind: "restart_worker" };

export type RecoveryStepKind = RecoveryStep["kind"];

/** What happens once automatic recovery is exhausted or fails outright. */
export type EscalationPolicy = "alert_human" | "log_and_continue" | "abort";

export type RecoveryRecipe = {
  scenario: RecoveryScenario;
  steps: RecoveryStep[];
  /** Automatic attempts allowed before escalation (>= 1). */
  maxAttempts: number;
  escalationPolicy: EscalationPolicy;
};

export type RecoveryResult =
  | { kind: "recovered"; stepsTaken: number }
  | { kind: "partial_recovery"; recovered: RecoveryStep[]; remaining: RecoveryStep[]; reason: string }
  | { kind: "escalation_required"; reason: string; policy: EscalationPolicy };

export type RecoveryAttemptState = "queued" | "running" | "succeeded" | "failed" | "exhausted";

export type RecoveryCommandResult = {
  step: RecoveryStep;
  status: "succeeded" | "failed";
  detail: string;
  durationMs: number;
};

export type RecoveryLedgerEntry = {
  recipeId: RecoveryScenario;
  trigger: RecoveryScenario;
  attemptCount: number;
  retryLimit: number;
  attemptsRemaining: number;
  state: RecoveryAttemptState;
  startedAt?: number;
  finishedAt?: number;
  /** Time of the most recent failure that triggered an attempt (or escalation). */
  lastTriggeredAt?: number;
  commandResults: RecoveryCommandResult[];
  result?: RecoveryResult;
  lastFailureSummary?: string;
  escalationReason?: string;
};

export type RecoveryStatusReport = {
  scenario: RecoveryScenario;
  attempted: boolean;
  state?: RecoveryAttemptState;
  attemptCount: number;
  retryLimit?: number;
  attemptsRemaining?: number;
  escalationReason?: string;
};

export type RecoveryEvent =
  | { type: "recovery_attempted"; scenario: RecoveryScenario; recipe: RecoveryRecipe; result: RecoveryResult; at: number }
  | { type: "recovery_succeeded"; scenario: RecoveryScenario; at: number }
  | { type: "recovery_failed"; scenario: RecoveryScenario; at: number }
  | { type: "escalated"; scenario: RecoveryScenario; policy: EscalationPolicy; reason: string; at: number };

/** Outcome a step executor reports. `ok: false` stops the recipe. */
export type StepOutcome = { ok: true; detail?: string } | { ok: false; detail: string };

export type RecoveryAttemptContext = {
  scenario: RecoveryScenario;
  attempt: number;
  /** The error that triggered recovery, if the caller passed one. */
  error?: ClassifiedError;
};

export type StepExecutor<K extends RecoveryStepKind = RecoveryStepKind> = (
  step: Extract<RecoveryStep, { kind: K }>,
  ctx: RecoveryAttemptContext,
) => Promise<StepOutcome | void> | StepOutcome | void;

export type StepExecutors = { [K in RecoveryStepKind]?: StepExecutor<K> };

/** Hints that tune a default recipe (e.g. a server-provided retry delay). */
export type RecipeHints = {
  retryAfterMs?: number;
  pluginName?: string;
  path?: string;
};

const DEFAULT_RETRY_DELAY_MS = 2_000;
const MAX_RETRY_DELAY_MS = 120_000;

function clampDelay(ms: number | undefined): number {
  if (ms === undefined || !Number.isFinite(ms) || ms < 0) return DEFAULT_RETRY_DELAY_MS;
  return Math.min(Math.round(ms), MAX_RETRY_DELAY_MS);
}

/** Returns the default recovery recipe for a scenario. */
export function recipeFor(scenario: RecoveryScenario, hints: RecipeHints = {}): RecoveryRecipe {
  const r = (steps: RecoveryStep[], escalationPolicy: EscalationPolicy, maxAttempts = 1): RecoveryRecipe => ({
    scenario,
    steps,
    maxAttempts,
    escalationPolicy,
  });
  switch (scenario) {
    case "provider_failure":
      return r([{ kind: "retry_after", delayMs: clampDelay(hints.retryAfterMs) }, { kind: "fallback_model" }], "alert_human");
    case "rate_limited":
      return r(
        [{ kind: "rotate_credential" }, { kind: "retry_after", delayMs: clampDelay(hints.retryAfterMs) }],
        "log_and_continue",
        2,
      );
    case "context_overflow":
      return r([{ kind: "compress_context" }], "abort", 2);
    case "credential_rejected":
      return r([{ kind: "rotate_credential" }], "alert_human");
    case "schema_rejection":
      // Never retry a schema rejection twice: one sanitize-and-retry, then a human.
      return r([{ kind: "sanitize_tool_schemas" }], "alert_human");
    case "mcp_handshake_failure":
      return r([{ kind: "retry_mcp_handshake", timeoutMs: 5_000 }], "abort");
    case "partial_plugin_startup":
      return r(
        [
          hints.pluginName === undefined ? { kind: "restart_plugin" } : { kind: "restart_plugin", name: hints.pluginName },
          { kind: "retry_mcp_handshake", timeoutMs: 3_000 },
        ],
        "log_and_continue",
      );
    case "stale_branch":
      return r([{ kind: "rebase_branch" }, { kind: "clean_build" }], "alert_human");
    case "compile_red":
      return r([{ kind: "clean_build" }], "alert_human");
    case "stale_read":
      return r([hints.path === undefined ? { kind: "reread_file" } : { kind: "reread_file", path: hints.path }], "alert_human", 2);
    case "tool_timeout":
      return r([{ kind: "retry_after", delayMs: clampDelay(hints.retryAfterMs) }], "log_and_continue");
  }
}

const SCHEMA_HINTS = ["schema", "input_schema", "parameters", "tools.", "tool definition", "json schema", "$ref", "anyof"];

/**
 * Map a classified provider error to a recovery scenario plus recipe hints.
 * Returns `undefined` for errors no automatic recipe should touch (policy
 * blocks, aborts, permanently revoked credentials, unknowns).
 */
export function scenarioFromClassifiedError(
  error: ClassifiedError,
): { scenario: RecoveryScenario; hints: RecipeHints } | undefined {
  const hints: RecipeHints = error.retryAfterMs === undefined ? {} : { retryAfterMs: error.retryAfterMs };
  switch (error.reason) {
    case "rate_limit":
    case "overloaded":
      return { scenario: "rate_limited", hints };
    case "server_error":
    case "model_not_found":
      return { scenario: "provider_failure", hints };
    case "timeout":
      return { scenario: "tool_timeout", hints };
    case "context_overflow":
    case "payload_too_large":
    case "long_context_tier":
      return { scenario: "context_overflow", hints };
    case "auth":
    case "billing":
      return { scenario: "credential_rejected", hints };
    case "format_error":
    case "llama_cpp_grammar_pattern": {
      const msg = error.message.toLowerCase();
      if (error.reason === "llama_cpp_grammar_pattern" || SCHEMA_HINTS.some((h) => msg.includes(h))) {
        return { scenario: "schema_rejection", hints };
      }
      return undefined;
    }
    default:
      return undefined;
  }
}

export type RecoveryEngineOptions = {
  executors?: StepExecutors;
  /** Override or replace default recipes per scenario. */
  recipes?: Partial<Record<RecoveryScenario, RecoveryRecipe>>;
  /**
   * Reset a scenario's attempt counter when its last trigger is older than
   * this many ms (default: never — claw semantics).
   */
  attemptWindowMs?: number;
  now?: () => number;
  onEvent?: (event: RecoveryEvent) => void;
  /** Max events kept in memory (oldest dropped). Default 500. */
  maxEvents?: number;
};

export type AttemptRecoveryOptions = {
  hints?: RecipeHints;
  error?: ClassifiedError;
};

function describeStep(step: RecoveryStep): string {
  switch (step.kind) {
    case "retry_after":
      return `retry_after(${step.delayMs}ms)`;
    case "retry_mcp_handshake":
      return `retry_mcp_handshake(${step.timeoutMs}ms)`;
    case "restart_plugin":
      return step.name === undefined ? "restart_plugin" : `restart_plugin(${step.name})`;
    case "reread_file":
      return step.path === undefined ? "reread_file" : `reread_file(${step.path})`;
    default:
      return step.kind;
  }
}

/**
 * Tracks per-scenario attempts, executes recipes through injected executors,
 * keeps a ledger, and emits structured events.
 */
export class RecoveryEngine {
  private readonly executors: StepExecutors;
  private readonly recipeOverrides: Partial<Record<RecoveryScenario, RecoveryRecipe>>;
  private readonly attemptWindowMs: number | undefined;
  private readonly now: () => number;
  private readonly onEvent: ((event: RecoveryEvent) => void) | undefined;
  private readonly maxEvents: number;
  private readonly ledger = new Map<RecoveryScenario, RecoveryLedgerEntry>();
  private readonly inFlight = new Map<RecoveryScenario, Promise<RecoveryResult>>();
  private eventLog: RecoveryEvent[] = [];

  constructor(options: RecoveryEngineOptions = {}) {
    this.executors = { ...options.executors };
    this.recipeOverrides = { ...options.recipes };
    for (const [scenario, recipe] of Object.entries(this.recipeOverrides)) {
      if (recipe && (!Number.isInteger(recipe.maxAttempts) || recipe.maxAttempts < 1)) {
        throw new RangeError(`recipe for ${scenario} must allow at least one attempt`);
      }
    }
    if (options.attemptWindowMs !== undefined && !(options.attemptWindowMs > 0)) {
      throw new RangeError("attemptWindowMs must be > 0");
    }
    this.attemptWindowMs = options.attemptWindowMs;
    this.now = options.now ?? Date.now;
    this.onEvent = options.onEvent;
    this.maxEvents = Math.max(1, options.maxEvents ?? 500);
  }

  recipe(scenario: RecoveryScenario, hints: RecipeHints = {}): RecoveryRecipe {
    return this.recipeOverrides[scenario] ?? recipeFor(scenario, hints);
  }

  events(): readonly RecoveryEvent[] {
    return this.eventLog;
  }

  attemptCount(scenario: RecoveryScenario): number {
    return this.ledger.get(scenario)?.attemptCount ?? 0;
  }

  ledgerEntry(scenario: RecoveryScenario): RecoveryLedgerEntry | undefined {
    const entry = this.ledger.get(scenario);
    return entry === undefined ? undefined : structuredClone(entry);
  }

  ledgerEntries(): RecoveryLedgerEntry[] {
    return [...this.ledger.values()]
      .sort((a, b) => a.recipeId.localeCompare(b.recipeId))
      .map((e) => structuredClone(e));
  }

  statusReport(scenario: RecoveryScenario): RecoveryStatusReport {
    const entry = this.ledger.get(scenario);
    if (entry === undefined) return { scenario, attempted: false, attemptCount: 0 };
    const report: RecoveryStatusReport = {
      scenario,
      attempted: entry.attemptCount > 0,
      state: entry.state,
      attemptCount: entry.attemptCount,
      retryLimit: entry.retryLimit,
      attemptsRemaining: entry.attemptsRemaining,
    };
    if (entry.escalationReason !== undefined) report.escalationReason = entry.escalationReason;
    return report;
  }

  /** Forget a scenario's attempts (e.g. after a human resolved it). */
  reset(scenario?: RecoveryScenario): void {
    if (scenario === undefined) this.ledger.clear();
    else this.ledger.delete(scenario);
  }

  /**
   * Attempt automatic recovery for `scenario`. Concurrent calls for the same
   * scenario share one in-flight attempt, so a burst of identical failures
   * spends one attempt, not N.
   */
  attempt(scenario: RecoveryScenario, options: AttemptRecoveryOptions = {}): Promise<RecoveryResult> {
    const pending = this.inFlight.get(scenario);
    if (pending !== undefined) return pending;
    const run = this.run(scenario, options).finally(() => this.inFlight.delete(scenario));
    this.inFlight.set(scenario, run);
    return run;
  }

  /**
   * Classify-and-recover convenience: maps a classified error to a scenario
   * and attempts it. Returns `undefined` when no recipe applies.
   */
  async attemptForError(error: ClassifiedError): Promise<{ scenario: RecoveryScenario; result: RecoveryResult } | undefined> {
    const mapped = scenarioFromClassifiedError(error);
    if (mapped === undefined) return undefined;
    const result = await this.attempt(mapped.scenario, { hints: mapped.hints, error });
    return { scenario: mapped.scenario, result };
  }

  private emit(event: RecoveryEvent): void {
    this.eventLog.push(event);
    if (this.eventLog.length > this.maxEvents) this.eventLog = this.eventLog.slice(-this.maxEvents);
    if (this.onEvent !== undefined) {
      try {
        this.onEvent(event);
      } catch {
        // listener failures must never break recovery
      }
    }
  }

  private async run(scenario: RecoveryScenario, options: AttemptRecoveryOptions): Promise<RecoveryResult> {
    const recipe = this.recipe(scenario, options.hints);
    const now = this.now();
    let entry = this.ledger.get(scenario);
    if (
      entry !== undefined &&
      this.attemptWindowMs !== undefined &&
      entry.lastTriggeredAt !== undefined &&
      now - entry.lastTriggeredAt >= this.attemptWindowMs
    ) {
      entry = undefined; // budget decayed: start fresh
    }
    if (entry === undefined) {
      entry = {
        recipeId: scenario,
        trigger: scenario,
        attemptCount: 0,
        retryLimit: recipe.maxAttempts,
        attemptsRemaining: recipe.maxAttempts,
        state: "queued",
        commandResults: [],
      };
      this.ledger.set(scenario, entry);
    }
    entry.retryLimit = recipe.maxAttempts;
    entry.lastTriggeredAt = now;

    if (entry.attemptCount >= recipe.maxAttempts) {
      const reason = `max recovery attempts (${recipe.maxAttempts}) exceeded for ${scenario}`;
      const result: RecoveryResult = { kind: "escalation_required", reason, policy: recipe.escalationPolicy };
      entry.attemptsRemaining = 0;
      entry.state = "exhausted";
      entry.finishedAt = now;
      entry.result = result;
      entry.lastFailureSummary = reason;
      entry.escalationReason = reason;
      this.emit({ type: "recovery_attempted", scenario, recipe, result, at: now });
      this.emit({ type: "escalated", scenario, policy: recipe.escalationPolicy, reason, at: now });
      return result;
    }

    entry.attemptCount += 1;
    entry.attemptsRemaining = Math.max(0, recipe.maxAttempts - entry.attemptCount);
    entry.state = "running";
    entry.startedAt = now;
    delete entry.finishedAt;
    entry.commandResults = [];
    delete entry.result;
    delete entry.lastFailureSummary;
    delete entry.escalationReason;

    const ctx: RecoveryAttemptContext = { scenario, attempt: entry.attemptCount };
    if (options.error !== undefined) ctx.error = options.error;
    const executed: RecoveryStep[] = [];
    const commandResults: RecoveryCommandResult[] = [];
    let failure: string | undefined;

    for (const [i, step] of recipe.steps.entries()) {
      const started = this.now();
      const executor = this.executors[step.kind] as StepExecutor | undefined;
      let outcome: StepOutcome;
      if (executor === undefined) {
        outcome = { ok: false, detail: `no executor for ${step.kind}` };
      } else {
        try {
          outcome = (await executor(step, ctx)) ?? { ok: true };
        } catch (err) {
          outcome = { ok: false, detail: err instanceof Error ? err.message : String(err) };
        }
      }
      const durationMs = Math.max(0, this.now() - started);
      if (outcome.ok) {
        executed.push(step);
        commandResults.push({
          step,
          status: "succeeded",
          detail: outcome.detail ?? `step ${i} ${describeStep(step)} succeeded`,
          durationMs,
        });
      } else {
        commandResults.push({ step, status: "failed", detail: outcome.detail, durationMs });
        failure = `step ${i} ${describeStep(step)} failed: ${outcome.detail}`;
        break;
      }
    }

    let result: RecoveryResult;
    if (failure === undefined) {
      result = { kind: "recovered", stepsTaken: recipe.steps.length };
    } else if (executed.length === 0) {
      result = { kind: "escalation_required", reason: failure, policy: recipe.escalationPolicy };
    } else {
      result = { kind: "partial_recovery", recovered: executed, remaining: recipe.steps.slice(executed.length), reason: failure };
    }

    const finishedAt = this.now();
    entry.finishedAt = finishedAt;
    entry.commandResults = commandResults;
    entry.result = result;
    if (result.kind === "recovered") {
      entry.state = "succeeded";
    } else if (result.kind === "partial_recovery") {
      entry.state = "failed";
      entry.lastFailureSummary = `${result.remaining.length} step(s) remaining after partial recovery: ${failure}`;
    } else {
      entry.state = "exhausted";
      entry.lastFailureSummary = result.reason;
      entry.escalationReason = result.reason;
    }

    this.emit({ type: "recovery_attempted", scenario, recipe, result, at: finishedAt });
    if (result.kind === "recovered") this.emit({ type: "recovery_succeeded", scenario, at: finishedAt });
    else if (result.kind === "partial_recovery") this.emit({ type: "recovery_failed", scenario, at: finishedAt });
    else this.emit({ type: "escalated", scenario, policy: result.policy, reason: result.reason, at: finishedAt });
    return result;
  }
}
