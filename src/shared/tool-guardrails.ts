/**
 * Tool-call loop guardrails + per-agent iteration budget.
 *
 * Port of hermes-agent `agent/tool_guardrails.py` and
 * `agent/iteration_budget.py`. The controller is side-effect free: it tracks
 * per-turn tool-call observations and returns decisions. The runtime decides
 * whether a decision becomes warning guidance appended to a tool result, a
 * synthetic tool result (block), or a controlled turn halt.
 *
 * Detected loops:
 *  - exact failure: same tool + identical (canonicalized) args failing repeatedly
 *  - same-tool failure: one tool failing repeatedly with any args
 *  - idempotent no-progress: a read-only tool returning the identical result
 *
 * Warnings are on by default and never prevent execution; hard stops are opt-in.
 * Signatures hash args (sha256) so decision metadata never leaks raw arguments.
 */

import { createHash } from "node:crypto";

export const IDEMPOTENT_TOOL_NAMES: ReadonlySet<string> = new Set([
  // hermes-agent tool names
  "read_file",
  "search_files",
  "web_search",
  "web_extract",
  "session_search",
  "browser_snapshot",
  "browser_console",
  "browser_get_images",
  "mcp_filesystem_read_file",
  "mcp_filesystem_read_text_file",
  "mcp_filesystem_read_multiple_files",
  "mcp_filesystem_list_directory",
  "mcp_filesystem_list_directory_with_sizes",
  "mcp_filesystem_directory_tree",
  "mcp_filesystem_get_file_info",
  "mcp_filesystem_search_files",
  // Claude Code-style tool names (bee-agent drives claude-code sessions)
  "Read",
  "Grep",
  "Glob",
  "LS",
  "WebFetch",
  "WebSearch",
]);

export const MUTATING_TOOL_NAMES: ReadonlySet<string> = new Set([
  "terminal",
  "execute_code",
  "write_file",
  "patch",
  "todo",
  "memory",
  "skill_manage",
  "browser_click",
  "browser_type",
  "browser_press",
  "browser_scroll",
  "browser_navigate",
  "send_message",
  "cronjob",
  "delegate_task",
  "process",
  "Bash",
  "Write",
  "Edit",
  "MultiEdit",
  "NotebookEdit",
  "Task",
  "Agent",
  "TodoWrite",
]);

export interface ToolCallGuardrailConfig {
  warningsEnabled: boolean;
  hardStopEnabled: boolean;
  exactFailureWarnAfter: number;
  exactFailureBlockAfter: number;
  sameToolFailureWarnAfter: number;
  sameToolFailureHaltAfter: number;
  noProgressWarnAfter: number;
  noProgressBlockAfter: number;
  idempotentTools: ReadonlySet<string>;
  mutatingTools: ReadonlySet<string>;
}

export const DEFAULT_TOOL_GUARDRAIL_CONFIG: Readonly<ToolCallGuardrailConfig> = Object.freeze({
  warningsEnabled: true,
  hardStopEnabled: false,
  exactFailureWarnAfter: 2,
  exactFailureBlockAfter: 5,
  sameToolFailureWarnAfter: 3,
  sameToolFailureHaltAfter: 8,
  noProgressWarnAfter: 2,
  noProgressBlockAfter: 5,
  idempotentTools: IDEMPOTENT_TOOL_NAMES,
  mutatingTools: MUTATING_TOOL_NAMES,
});

function asBool(value: unknown, fallback: boolean): boolean {
  if (value === undefined || value === null) return fallback;
  if (typeof value === "boolean") return value;
  if (typeof value === "number") return value !== 0;
  if (typeof value === "string") {
    const v = value.trim().toLowerCase();
    if (["1", "true", "yes", "on", "enabled"].includes(v)) return true;
    if (["0", "false", "no", "off", "disabled"].includes(v)) return false;
  }
  return fallback;
}

function positiveInt(value: unknown, fallback: number): number {
  if (value === undefined || value === null || typeof value === "boolean") return fallback;
  const n = typeof value === "number" ? value : typeof value === "string" ? Number(value.trim()) : NaN;
  if (!Number.isFinite(n)) return fallback;
  const i = Math.trunc(n);
  return i >= 1 ? i : fallback;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * Build a config from a loosely-typed settings section (e.g. the
 * `toolLoopGuardrails` block of a config file). Accepts both nested
 * `warnAfter` / `hardStopAfter` maps and flat keys; invalid values fall back
 * to defaults instead of throwing.
 */
export function toolGuardrailConfigFrom(data: unknown): ToolCallGuardrailConfig {
  const d = DEFAULT_TOOL_GUARDRAIL_CONFIG;
  if (!isRecord(data)) return { ...d };
  const warn = isRecord(data.warnAfter) ? data.warnAfter : {};
  const hard = isRecord(data.hardStopAfter) ? data.hardStopAfter : {};
  const pick = (nested: Record<string, unknown>, key: string, flat: string): unknown =>
    nested[key] !== undefined ? nested[key] : data[flat];
  return {
    warningsEnabled: asBool(data.warningsEnabled, d.warningsEnabled),
    hardStopEnabled: asBool(data.hardStopEnabled, d.hardStopEnabled),
    exactFailureWarnAfter: positiveInt(pick(warn, "exactFailure", "exactFailureWarnAfter"), d.exactFailureWarnAfter),
    sameToolFailureWarnAfter: positiveInt(
      pick(warn, "sameToolFailure", "sameToolFailureWarnAfter"),
      d.sameToolFailureWarnAfter,
    ),
    noProgressWarnAfter: positiveInt(pick(warn, "idempotentNoProgress", "noProgressWarnAfter"), d.noProgressWarnAfter),
    exactFailureBlockAfter: positiveInt(pick(hard, "exactFailure", "exactFailureBlockAfter"), d.exactFailureBlockAfter),
    sameToolFailureHaltAfter: positiveInt(
      pick(hard, "sameToolFailure", "sameToolFailureHaltAfter"),
      d.sameToolFailureHaltAfter,
    ),
    noProgressBlockAfter: positiveInt(
      pick(hard, "idempotentNoProgress", "noProgressBlockAfter"),
      d.noProgressBlockAfter,
    ),
    idempotentTools: d.idempotentTools,
    mutatingTools: d.mutatingTools,
  };
}

/** Canonical JSON: object keys sorted recursively, compact separators. */
export function canonicalJson(value: unknown): string {
  return JSON.stringify(sortKeysDeep(value, new WeakSet()));
}

function sortKeysDeep(value: unknown, seen: WeakSet<object>): unknown {
  if (typeof value === "bigint") return value.toString();
  if (typeof value !== "object" || value === null) return value;
  if (seen.has(value)) return "[Circular]";
  seen.add(value);
  try {
    if (Array.isArray(value)) return value.map((v) => sortKeysDeep(v, seen));
    if (value instanceof Date) return value.toISOString();
    const out: Record<string, unknown> = {};
    for (const key of Object.keys(value).sort()) {
      out[key] = sortKeysDeep((value as Record<string, unknown>)[key], seen);
    }
    return out;
  } finally {
    seen.delete(value);
  }
}

function sha256(value: string): string {
  return createHash("sha256").update(value, "utf8").digest("hex");
}

export interface ToolCallSignature {
  readonly toolName: string;
  readonly argsHash: string;
}

export function toolCallSignature(toolName: string, args: unknown): ToolCallSignature {
  return { toolName, argsHash: sha256(canonicalJson(isRecord(args) ? args : {})) };
}

function sigKey(sig: ToolCallSignature): string {
  return `${sig.toolName}\u0000${sig.argsHash}`;
}

export type ToolGuardrailAction = "allow" | "warn" | "block" | "halt";
export type ToolGuardrailCode =
  | "allow"
  | "repeated_exact_failure_warning"
  | "repeated_exact_failure_block"
  | "same_tool_failure_warning"
  | "same_tool_failure_halt"
  | "idempotent_no_progress_warning"
  | "idempotent_no_progress_block";

export interface ToolGuardrailDecision {
  readonly action: ToolGuardrailAction;
  readonly code: ToolGuardrailCode;
  readonly message: string;
  readonly toolName: string;
  readonly count: number;
  readonly signature?: ToolCallSignature;
}

/** `allow` and `warn` still execute the tool. */
export function decisionAllowsExecution(decision: ToolGuardrailDecision): boolean {
  return decision.action === "allow" || decision.action === "warn";
}

/** `block` and `halt` should end the turn in a controlled way. */
export function decisionShouldHalt(decision: ToolGuardrailDecision): boolean {
  return decision.action === "block" || decision.action === "halt";
}

function allow(toolName: string, signature: ToolCallSignature, count = 0): ToolGuardrailDecision {
  return { action: "allow", code: "allow", message: "", toolName, count, signature };
}

function safeJsonParse(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}

const FILE_MUTATING_TOOLS = new Set(["write_file", "patch"]);

/** True when a file-mutation result proves the write actually landed. */
export function fileMutationResultLanded(toolName: string, result: unknown): boolean {
  if (!FILE_MUTATING_TOOLS.has(toolName) || typeof result !== "string") return false;
  const data = safeJsonParse(result.trim());
  if (!isRecord(data) || data.error) return false;
  if (toolName === "write_file") return "bytes_written" in data;
  if (toolName === "patch") return data.success === true;
  return false;
}

/**
 * Fallback failure classifier used only when the caller doesn't pass an
 * explicit `failed`. Returns `[failed, tag]`.
 */
export function classifyToolFailure(toolName: string, result: string | null | undefined): [boolean, string] {
  if (result === null || result === undefined) return [false, ""];
  if (fileMutationResultLanded(toolName, result)) return [false, ""];

  if (toolName === "terminal" || toolName === "Bash") {
    const data = safeJsonParse(result);
    if (isRecord(data)) {
      const exit = data.exit_code ?? data.exitCode;
      if (exit !== undefined && exit !== null && exit !== 0) return [true, ` [exit ${String(exit)}]`];
      return [false, ""];
    }
    if (toolName === "terminal") return [false, ""];
  }

  if (toolName === "memory") {
    const data = safeJsonParse(result);
    if (isRecord(data) && data.success === false && String(data.error ?? "").includes("exceed the limit")) {
      return [true, " [full]"];
    }
  }

  const lower = result.slice(0, 500).toLowerCase();
  if (lower.includes('"error"') || lower.includes('"failed"') || result.startsWith("Error")) {
    return [true, " [error]"];
  }
  return [false, ""];
}

function resultHash(result: string | null | undefined): string {
  const text = result ?? "";
  const parsed = safeJsonParse(text);
  return sha256(parsed !== undefined ? canonicalJson(parsed) : text);
}

function failureRecoveryHint(toolName: string, count: number): string {
  const common =
    `${toolName} has failed ${count} times this turn. This looks like a loop. ` +
    "Do not switch to text-only replies; keep using tools, but diagnose before retrying. " +
    "First inspect the latest error/output and verify your assumptions. ";
  if (toolName === "terminal" || toolName === "Bash") {
    return (
      common +
      "For terminal failures, run a small diagnostic such as `pwd && ls -la` in the same tool, " +
      "then try an absolute path, a simpler command, a different working directory, or a " +
      "different tool such as a file read/write/edit tool."
    );
  }
  return (
    common +
    "Try different arguments, a narrower query/path, an absolute path when relevant, or a " +
    "different tool that can make progress. If the blocker is external, report the blocker " +
    "after one diagnostic attempt instead of repeating the same failing path."
  );
}

export interface AfterCallOptions {
  /** Explicit failure flag; when omitted, `classifyToolFailure` decides. */
  failed?: boolean;
}

/** Per-turn controller for repeated failed / non-progressing tool calls. */
export class ToolCallGuardrailController {
  readonly config: ToolCallGuardrailConfig;
  private exactFailures = new Map<string, number>();
  private sameToolFailures = new Map<string, number>();
  private noProgress = new Map<string, { hash: string; count: number }>();
  private halt: ToolGuardrailDecision | undefined;

  constructor(config: Partial<ToolCallGuardrailConfig> = {}) {
    this.config = { ...DEFAULT_TOOL_GUARDRAIL_CONFIG, ...config };
  }

  resetForTurn(): void {
    this.exactFailures.clear();
    this.sameToolFailures.clear();
    this.noProgress.clear();
    this.halt = undefined;
  }

  /** The block/halt decision that ended the turn, if any. */
  get haltDecision(): ToolGuardrailDecision | undefined {
    return this.halt;
  }

  private isIdempotent(toolName: string): boolean {
    if (this.config.mutatingTools.has(toolName)) return false;
    return this.config.idempotentTools.has(toolName);
  }

  beforeCall(toolName: string, args?: unknown): ToolGuardrailDecision {
    const signature = toolCallSignature(toolName, args);
    if (!this.config.hardStopEnabled) return allow(toolName, signature);
    const key = sigKey(signature);

    const exact = this.exactFailures.get(key) ?? 0;
    if (exact >= this.config.exactFailureBlockAfter) {
      return this.record({
        action: "block",
        code: "repeated_exact_failure_block",
        message:
          `Blocked ${toolName}: the same tool call failed ${exact} times with identical arguments. ` +
          "Stop retrying it unchanged; change strategy or explain the blocker.",
        toolName,
        count: exact,
        signature,
      });
    }

    if (this.isIdempotent(toolName)) {
      const rec = this.noProgress.get(key);
      if (rec && rec.count >= this.config.noProgressBlockAfter) {
        return this.record({
          action: "block",
          code: "idempotent_no_progress_block",
          message:
            `Blocked ${toolName}: this read-only call returned the same result ${rec.count} times. ` +
            "Stop repeating it unchanged; use the result already provided or try a different query.",
          toolName,
          count: rec.count,
          signature,
        });
      }
    }
    return allow(toolName, signature);
  }

  afterCall(
    toolName: string,
    args: unknown,
    result: string | null | undefined,
    options: AfterCallOptions = {},
  ): ToolGuardrailDecision {
    const signature = toolCallSignature(toolName, args);
    const key = sigKey(signature);
    const failed = options.failed ?? classifyToolFailure(toolName, result)[0];

    if (failed) {
      const exact = (this.exactFailures.get(key) ?? 0) + 1;
      this.exactFailures.set(key, exact);
      this.noProgress.delete(key);
      const same = (this.sameToolFailures.get(toolName) ?? 0) + 1;
      this.sameToolFailures.set(toolName, same);

      if (this.config.hardStopEnabled && same >= this.config.sameToolFailureHaltAfter) {
        return this.record({
          action: "halt",
          code: "same_tool_failure_halt",
          message:
            `Stopped ${toolName}: it failed ${same} times this turn. ` +
            "Stop retrying the same failing tool path and choose a different approach.",
          toolName,
          count: same,
          signature,
        });
      }
      if (this.config.warningsEnabled && exact >= this.config.exactFailureWarnAfter) {
        return {
          action: "warn",
          code: "repeated_exact_failure_warning",
          message:
            `${toolName} has failed ${exact} times with identical arguments. This looks like a loop; ` +
            "inspect the error and change strategy instead of retrying it unchanged.",
          toolName,
          count: exact,
          signature,
        };
      }
      if (this.config.warningsEnabled && same >= this.config.sameToolFailureWarnAfter) {
        return {
          action: "warn",
          code: "same_tool_failure_warning",
          message: failureRecoveryHint(toolName, same),
          toolName,
          count: same,
          signature,
        };
      }
      return allow(toolName, signature, exact);
    }

    this.exactFailures.delete(key);
    this.sameToolFailures.delete(toolName);

    if (!this.isIdempotent(toolName)) {
      this.noProgress.delete(key);
      return allow(toolName, signature);
    }

    const hash = resultHash(result);
    const prev = this.noProgress.get(key);
    const count = prev && prev.hash === hash ? prev.count + 1 : 1;
    this.noProgress.set(key, { hash, count });

    if (this.config.warningsEnabled && count >= this.config.noProgressWarnAfter) {
      return {
        action: "warn",
        code: "idempotent_no_progress_warning",
        message:
          `${toolName} returned the same result ${count} times. Use the result already provided ` +
          "or change the query instead of repeating it unchanged.",
        toolName,
        count,
        signature,
      };
    }
    return allow(toolName, signature, count);
  }

  private record(decision: ToolGuardrailDecision): ToolGuardrailDecision {
    this.halt = decision;
    return decision;
  }
}

/** Public metadata for a decision (no raw argument values). */
export function toolGuardrailMetadata(decision: ToolGuardrailDecision): Record<string, unknown> {
  const meta: Record<string, unknown> = {
    action: decision.action,
    code: decision.code,
    message: decision.message,
    tool_name: decision.toolName,
    count: decision.count,
  };
  if (decision.signature) {
    meta.signature = { tool_name: decision.signature.toolName, args_hash: decision.signature.argsHash };
  }
  return meta;
}

/** Synthetic tool-result content for a blocked call. */
export function toolGuardSyntheticResult(decision: ToolGuardrailDecision): string {
  return JSON.stringify({ error: decision.message, guardrail: toolGuardrailMetadata(decision) });
}

/** Append guidance to a tool result for warn/halt decisions; no-op otherwise. */
export function appendToolGuardGuidance(result: string | null | undefined, decision: ToolGuardrailDecision): string {
  const base = result ?? "";
  if ((decision.action !== "warn" && decision.action !== "halt") || !decision.message) return base;
  const label = decision.action === "halt" ? "Tool loop hard stop" : "Tool loop warning";
  return `${base}\n\n[${label}: ${decision.code}; count=${decision.count}; ${decision.message}]`;
}

/**
 * Per-agent iteration counter (hermes `IterationBudget`). Each agent — parent
 * or subagent — owns its own budget. JS is single-threaded so no lock is
 * needed; `consume` is atomic with respect to the event loop.
 */
export class IterationBudget {
  readonly maxTotal: number;
  private usedCount = 0;

  constructor(maxTotal: number) {
    if (!Number.isFinite(maxTotal) || maxTotal < 0) {
      throw new RangeError(`IterationBudget maxTotal must be a non-negative finite number, got ${maxTotal}`);
    }
    this.maxTotal = Math.trunc(maxTotal);
  }

  /** Try to consume one iteration; returns false when exhausted. */
  consume(): boolean {
    if (this.usedCount >= this.maxTotal) return false;
    this.usedCount += 1;
    return true;
  }

  /** Give back one iteration (e.g. for programmatic tool-calling turns). */
  refund(): void {
    if (this.usedCount > 0) this.usedCount -= 1;
  }

  get used(): number {
    return this.usedCount;
  }

  get remaining(): number {
    return Math.max(0, this.maxTotal - this.usedCount);
  }

  get exhausted(): boolean {
    return this.usedCount >= this.maxTotal;
  }
}
