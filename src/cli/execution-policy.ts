import { execFile } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import process from "node:process";
import { promisify } from "node:util";
import { describeBashRisks, validateBashCommand } from "../shared/bash-validation.js";
import type { MalwareScanReport, MalwareVerdict, PackageRef } from "../shared/package-malware.js";
import type {
  OperatorCliExecutionConfig,
  OperatorCliHookEvent,
  OperatorCliOsvCheckMode,
  OperatorCliPermissionMode,
} from "./config.js";

const execFileAsync = promisify(execFile);

export type OperatorExecutionActionKind = "background.start" | "skill.command";

export type OperatorExecutionAction = {
  kind: OperatorExecutionActionKind;
  sessionId?: string;
  cwd: string;
  command: string;
  title?: string;
  source: "cli" | "runtime" | "rpc";
};

export type OperatorExecutionPolicyDecision = {
  outcome: "allow" | "deny" | "request-approval";
  permissionMode: OperatorCliPermissionMode;
  fingerprint: string;
  dangerousReasons: string[];
  reason: string;
};

export type OperatorHookResult = {
  event: OperatorCliHookEvent;
  command: string;
  stdout: string;
  stderr: string;
};

export type OperatorPreToolUsePermissionDecision = "allow" | "deny" | "request-approval";

export type OperatorPreToolUseHookParsedOutput = {
  permissionDecision?: OperatorPreToolUsePermissionDecision;
  permissionDecisionReason?: string;
  updatedInput?: {
    command?: string;
    title?: string;
  };
  additionalContext?: string;
};

export type OperatorPreToolUseHookResult = OperatorHookResult & {
  parsed?: OperatorPreToolUseHookParsedOutput;
};

export type OperatorPreToolUseDecision = {
  outcome: "allow" | "deny" | "request-approval";
  reason?: string;
  additionalContext?: string;
  action: OperatorExecutionAction;
  results: OperatorPreToolUseHookResult[];
  /** OSV pre-flight result for the (hook-rewritten) command, when a scan ran. */
  malwareScan?: OperatorMalwareGateResult;
};

/** Anything that can scan a shell command line — `OsvMalwareChecker` or a test double. */
export type OperatorMalwareScanner = {
  checkShell(commandLine: string): Promise<MalwareScanReport>;
};

export type OperatorMalwareGateResult = {
  mode: OperatorCliOsvCheckMode;
  /** True when the command must not run under `mode`. */
  blocked: boolean;
  report: MalwareScanReport;
  /** Block message (blocked), approval prompt, or an advisory note (unchecked packages). */
  message?: string;
  /**
   * `fail-ask` only: packages OSV could not vouch for (and no live override
   * covers) — the command needs a human approval before it may run.
   */
  approvalRequired?: boolean;
  /** Override keys (`ecosystem:name@version`) of the unchecked packages, for approval metadata. */
  unchecked?: string[];
  /** Override keys granted by this call (the action was already approved). */
  overridden?: string[];
  /**
   * Overrides revoked because OSV now confirms the package as malware — with
   * the provenance (session/command) of everything that ran under them, so
   * those runs can be audited.
   */
  revokedOverrides?: OsvOverrideEntry[];
};

/** Ledger key for an OSV override: `ecosystem:name@version` (`@*` when unpinned). */
export function osvOverrideKey(pkg: Pick<PackageRef, "ecosystem" | "name" | "version">): string {
  return `${pkg.ecosystem}:${pkg.name}@${pkg.version ?? "*"}`;
}

/** Who/what an override was granted for — kept so a later revocation can be audited. */
export type OsvOverrideProvenance = {
  sessionId?: string;
  /** The (hook-rewritten) command that was approved to run unchecked. */
  command?: string;
};

export type OsvOverrideEntry = {
  key: string;
  grantedAt: number;
  expiresAt: number;
  /** Most recent commands (bounded) that ran under this override. */
  uses: Array<OsvOverrideProvenance & { at: number }>;
};

type OsvOverrideFileShape = { version: 1; overrides: OsvOverrideEntry[] };

const MAX_OVERRIDE_USES = 20;

/**
 * Remembers an operator's conscious "proceed although OSV could not check"
 * per package so the same package is not re-asked within the TTL. Only ever
 * covers *unknown* verdicts — confirmed malware ignores the ledger (and
 * revokes any override it finds, see `applyOsvCheckMode`).
 *
 * With `filePath` the ledger is persisted (atomic write, mode 0600) so
 * overrides survive a runtime restart; expired or malformed entries are
 * dropped on load, so the TTL is enforced across restarts too.
 */
export class OsvOverrideLedger {
  private readonly entries = new Map<string, OsvOverrideEntry>();
  private readonly ttlMs: number;
  private readonly now: () => number;
  private readonly filePath?: string;

  constructor(options: { ttlMs?: number; now?: () => number; filePath?: string } = {}) {
    this.ttlMs = options.ttlMs ?? 24 * 60 * 60 * 1000;
    this.now = options.now ?? Date.now;
    if (options.filePath) {
      this.filePath = options.filePath;
      this.load();
    }
  }

  grant(keys: Iterable<string>, provenance: OsvOverrideProvenance = {}): void {
    const at = this.now();
    const expiresAt = at + this.ttlMs;
    for (const key of keys) {
      const use = { ...cleanProvenance(provenance), at };
      this.entries.set(key, { key, grantedAt: at, expiresAt, uses: [use] });
    }
    this.persist();
  }

  /** Record that a command ran under an existing live override (provenance for audits). */
  recordUse(keys: Iterable<string>, provenance: OsvOverrideProvenance = {}): void {
    const at = this.now();
    let changed = false;
    for (const key of keys) {
      const entry = this.live(key);
      if (!entry) continue;
      entry.uses = [...entry.uses, { ...cleanProvenance(provenance), at }].slice(-MAX_OVERRIDE_USES);
      changed = true;
    }
    if (changed) this.persist();
  }

  has(key: string): boolean {
    return this.live(key) !== undefined;
  }

  get(key: string): OsvOverrideEntry | undefined {
    const entry = this.live(key);
    return entry ? cloneEntry(entry) : undefined;
  }

  /** Live overrides, soonest-expiring first. */
  list(): Array<{ key: string; expiresAt: number; grantedAt: number; uses: OsvOverrideEntry["uses"] }> {
    const live = [...this.entries.keys()].map((key) => this.live(key)).filter((e): e is OsvOverrideEntry => e !== undefined);
    return live.map(cloneEntry).sort((a, b) => a.expiresAt - b.expiresAt);
  }

  /** Remove an override; returns the removed entry (with its provenance) or undefined. */
  revokeEntry(key: string): OsvOverrideEntry | undefined {
    const entry = this.entries.get(key);
    if (!entry) return undefined;
    this.entries.delete(key);
    this.persist();
    return cloneEntry(entry);
  }

  revoke(key: string): boolean {
    return this.revokeEntry(key) !== undefined;
  }

  /** Remove every override; returns how many were live. */
  clear(): number {
    const count = this.list().length;
    this.entries.clear();
    this.persist();
    return count;
  }

  private live(key: string): OsvOverrideEntry | undefined {
    const entry = this.entries.get(key);
    if (!entry) return undefined;
    if (entry.expiresAt <= this.now()) {
      this.entries.delete(key);
      return undefined;
    }
    return entry;
  }

  private load(): void {
    if (!this.filePath) return;
    let parsed: unknown;
    try {
      parsed = JSON.parse(fs.readFileSync(this.filePath, "utf8"));
    } catch {
      return; // missing or corrupt → start empty (fail-safe: no override survives)
    }
    const overrides = (parsed as Partial<OsvOverrideFileShape> | null)?.overrides;
    if (!Array.isArray(overrides)) return;
    const now = this.now();
    for (const raw of overrides) {
      const entry = parseEntry(raw);
      if (entry && entry.expiresAt > now) this.entries.set(entry.key, entry);
    }
  }

  private persist(): void {
    if (!this.filePath) return;
    const body: OsvOverrideFileShape = { version: 1, overrides: this.list() };
    fs.mkdirSync(path.dirname(this.filePath), { recursive: true });
    const tmp = `${this.filePath}.${process.pid}.tmp`;
    fs.writeFileSync(tmp, `${JSON.stringify(body, null, 2)}\n`, { encoding: "utf8", mode: 0o600 });
    fs.renameSync(tmp, this.filePath);
  }
}

function cleanProvenance(p: OsvOverrideProvenance): OsvOverrideProvenance {
  return {
    ...(typeof p.sessionId === "string" && p.sessionId ? { sessionId: p.sessionId } : {}),
    ...(typeof p.command === "string" && p.command ? { command: p.command.slice(0, 500) } : {}),
  };
}

function cloneEntry(entry: OsvOverrideEntry): OsvOverrideEntry {
  return { key: entry.key, grantedAt: entry.grantedAt, expiresAt: entry.expiresAt, uses: entry.uses.map((u) => ({ ...u })) };
}

function parseEntry(raw: unknown): OsvOverrideEntry | undefined {
  if (!raw || typeof raw !== "object") return undefined;
  const r = raw as Record<string, unknown>;
  if (typeof r.key !== "string" || !/^[^:]+:.+@.+$/.test(r.key)) return undefined;
  if (typeof r.expiresAt !== "number" || !Number.isFinite(r.expiresAt)) return undefined;
  const grantedAt = typeof r.grantedAt === "number" && Number.isFinite(r.grantedAt) ? r.grantedAt : r.expiresAt;
  const uses = Array.isArray(r.uses)
    ? r.uses
        .filter((u): u is Record<string, unknown> => !!u && typeof u === "object")
        .map((u) => ({ ...cleanProvenance(u as OsvOverrideProvenance), at: typeof u.at === "number" ? u.at : grantedAt }))
        .slice(-MAX_OVERRIDE_USES)
    : [];
  return { key: r.key, grantedAt, expiresAt: r.expiresAt, uses };
}

export type OsvGateOptions = {
  /** The (hook-rewritten) action was already approved by a human this session. */
  approved?: boolean;
  /** Override ledger consulted (and, when `approved`, written) in `fail-ask` mode. */
  overrides?: OsvOverrideLedger;
  /** Recorded on the ledger entries this call grants or uses. */
  provenance?: OsvOverrideProvenance;
};

/**
 * Apply an OSV-check mode to a scan report. The mode — not the checker's own
 * `failClosed` flag — decides whether "could not check" blocks, so one shared
 * checker (and its TTL cache) can serve sessions with different policies.
 */
export function applyOsvCheckMode(
  report: MalwareScanReport,
  mode: OperatorCliOsvCheckMode,
  options: OsvGateOptions = {},
): OperatorMalwareGateResult {
  const malware = report.verdicts.filter((v): v is Extract<MalwareVerdict, { status: "malware" }> => v.status === "malware");
  const unknown = report.verdicts.filter((v): v is Extract<MalwareVerdict, { status: "unknown" }> => v.status === "unknown");
  // A package an operator once waved through as "unverifiable" is now
  // confirmed malware: the override must not outlive that verdict.
  const revokedOverrides: OsvOverrideEntry[] = [];
  if (options.overrides) {
    for (const v of malware) {
      for (const key of new Set([osvOverrideKey(v.package), osvOverrideKey({ ecosystem: v.package.ecosystem, name: v.package.name })])) {
        const revoked = options.overrides.revokeEntry(key);
        if (revoked) revokedOverrides.push(revoked);
      }
    }
  }
  const revokedPart = revokedOverrides.length > 0 ? { revokedOverrides } : {};
  const lines: string[] = [];
  if (malware.length > 0 && report.message) {
    lines.push(...report.message.split("\n").filter((line) => !line.startsWith("BLOCKED: Could not verify")));
  }
  if (mode === "fail-closed") {
    for (const v of unknown) {
      lines.push(`BLOCKED: Could not verify package '${v.package.name}' (${v.package.ecosystem}) against OSV: ${v.error}`);
    }
  }
  if (lines.length > 0) {
    return { mode, blocked: true, report, message: lines.join("\n"), ...revokedPart };
  }
  if (mode === "fail-ask" && unknown.length > 0) {
    const keys = [...new Set(unknown.map((v) => osvOverrideKey(v.package)))];
    const pending = keys.filter((key) => !options.overrides?.has(key));
    if (pending.length === 0) {
      options.overrides?.recordUse(keys, options.provenance);
      return { mode, blocked: false, report, unchecked: keys, message: `OSV malware check unavailable for ${keys.join(", ")}; proceeding on a prior operator override.` };
    }
    if (options.approved) {
      options.overrides?.grant(pending, options.provenance);
      return { mode, blocked: false, report, unchecked: keys, overridden: pending, message: `OSV malware check unavailable for ${pending.join(", ")}; proceeding on operator approval (override recorded).` };
    }
    const detail = unknown
      .filter((v) => pending.includes(osvOverrideKey(v.package)))
      .map((v) => `'${v.package.name}' (${v.package.ecosystem}): ${v.error}`)
      .join("; ");
    return {
      mode,
      blocked: false,
      report,
      approvalRequired: true,
      unchecked: pending,
      message: `APPROVAL REQUIRED: OSV could not verify ${detail}. Approve to proceed without a malware check.`,
    };
  }
  if (unknown.length > 0) {
    const names = unknown.map((v) => `${v.package.name} (${v.package.ecosystem})`).join(", ");
    return { mode, blocked: false, report, message: `OSV malware check unavailable for ${names}; proceeding (fail-open).` };
  }
  return { mode, blocked: false, report };
}

export type OperatorHookContext = {
  event: OperatorCliHookEvent;
  cwd: string;
  permissionMode: OperatorCliPermissionMode;
  sessionId?: string;
  runId?: string;
  approvalId?: string;
  actionKind?: OperatorExecutionActionKind;
  command?: string;
  title?: string;
  input?: Record<string, unknown>;
};

export function evaluateOperatorExecutionAction(params: {
  action: OperatorExecutionAction;
  config: OperatorCliExecutionConfig;
  approvedFingerprints?: ReadonlySet<string>;
}): OperatorExecutionPolicyDecision {
  const fingerprint = buildOperatorExecutionFingerprint(params.action);
  const dangerousReasons = detectDangerousCommandReasons(params.action.command);

  if (params.config.invalidPermissionMode) {
    return {
      outcome: "deny",
      permissionMode: params.config.permissionMode,
      fingerprint,
      dangerousReasons,
      reason: `Invalid permissionMode: ${params.config.invalidPermissionMode}`,
    };
  }

  if (params.approvedFingerprints?.has(fingerprint)) {
    return {
      outcome: "allow",
      permissionMode: params.config.permissionMode,
      fingerprint,
      dangerousReasons,
      reason: "Previously approved in this session.",
    };
  }

  if (params.config.permissionMode === "plan") {
    const readOnly = assessPlanModeReadOnly(params.action.command);
    if (readOnly.allowed) {
      return {
        outcome: "allow",
        permissionMode: params.config.permissionMode,
        fingerprint,
        dangerousReasons,
        reason: "Allowed in plan mode: command is read-only.",
      };
    }
    return {
      outcome: "deny",
      permissionMode: params.config.permissionMode,
      fingerprint,
      dangerousReasons,
      reason: `Execution is disabled while permissionMode=plan.${readOnly.why ? ` (${readOnly.why})` : ""}`,
    };
  }

  if (params.config.permissionMode === "bypassPermissions") {
    return {
      outcome: "allow",
      permissionMode: params.config.permissionMode,
      fingerprint,
      dangerousReasons,
      reason: "Allowed by bypassPermissions.",
    };
  }

  // default / acceptEdits behave like claw-code `workspace_write`: mutating
  // commands that reach system paths or escape the working directory go to
  // approval even when no legacy regex fires.
  for (const reason of describeWorkspaceScopeRisks(params.action.command, params.action.cwd)) {
    if (!dangerousReasons.includes(reason)) dangerousReasons.push(reason);
  }

  if (dangerousReasons.length > 0) {
    return {
      outcome: "request-approval",
      permissionMode: params.config.permissionMode,
      fingerprint,
      dangerousReasons,
      reason: dangerousReasons.join("; "),
    };
  }

  return {
    outcome: "allow",
    permissionMode: params.config.permissionMode,
    fingerprint,
    dangerousReasons,
    reason: "Allowed by policy.",
  };
}

export function buildOperatorExecutionFingerprint(action: OperatorExecutionAction): string {
  return [action.kind, action.cwd, action.command.trim()].join("|");
}

export async function runOperatorHooks(params: {
  config: OperatorCliExecutionConfig;
  context: OperatorHookContext;
}): Promise<OperatorHookResult[]> {
  const commands = params.config.hooks[params.context.event];
  const results: OperatorHookResult[] = [];
  for (const hookCommand of commands) {
    const { stdout, stderr } = await execFileAsync("bash", ["-lc", hookCommand], {
      cwd: params.context.cwd,
      env: {
        ...process.env,
        OPERATOR_HOOK_EVENT: params.context.event,
        OPERATOR_CWD: params.context.cwd,
        OPERATOR_PERMISSION_MODE: params.context.permissionMode,
        ...(params.context.sessionId ? { OPERATOR_SESSION_ID: params.context.sessionId } : {}),
        ...(params.context.runId ? { OPERATOR_RUN_ID: params.context.runId } : {}),
        ...(params.context.approvalId ? { OPERATOR_APPROVAL_ID: params.context.approvalId } : {}),
        ...(params.context.actionKind ? { OPERATOR_ACTION_KIND: params.context.actionKind } : {}),
        ...(params.context.command ? { OPERATOR_COMMAND: params.context.command } : {}),
        ...(params.context.title ? { OPERATOR_TITLE: params.context.title } : {}),
        ...(params.context.input ? { OPERATOR_HOOK_INPUT: JSON.stringify(params.context.input) } : {}),
      },
      maxBuffer: 1024 * 1024,
    });
    results.push({ event: params.context.event, command: hookCommand, stdout: stdout.trim(), stderr: stderr.trim() });
  }
  return results;
}

export async function runOperatorCommandHooks(params: {
  config: OperatorCliExecutionConfig;
  event: "PreCommand" | "PostCommand";
  action: OperatorExecutionAction;
}): Promise<OperatorHookResult[]> {
  return await runOperatorHooks({
    config: params.config,
    context: {
      event: params.event,
      cwd: params.action.cwd,
      permissionMode: params.config.permissionMode,
      ...(params.action.sessionId ? { sessionId: params.action.sessionId } : {}),
      actionKind: params.action.kind,
      command: params.action.command,
      ...(params.action.title ? { title: params.action.title } : {}),
      input: {
        source: params.action.source,
        action: params.action,
      },
    },
  });
}

export async function runOperatorPreToolUseHooks(params: {
  config: OperatorCliExecutionConfig;
  action: OperatorExecutionAction;
  /**
   * OSV package-malware pre-flight. Runs after the hooks, on the command the
   * hooks produced (a hook could rewrite `npx safe` into `npx evil`). Skipped
   * when absent, when `config.osvCheck` is `off`, or when a hook already denied.
   */
  malwareScanner?: OperatorMalwareScanner;
  /**
   * Fingerprints a human already approved. In `fail-ask` mode an approved
   * (hook-rewritten) action proceeds past "could not verify" and the unchecked
   * packages are written to `osvOverrides`.
   */
  approvedFingerprints?: ReadonlySet<string>;
  osvOverrides?: OsvOverrideLedger;
}): Promise<OperatorPreToolUseDecision> {
  const results = (await runOperatorHooks({
    config: params.config,
    context: {
      event: "PreToolUse",
      cwd: params.action.cwd,
      permissionMode: params.config.permissionMode,
      ...(params.action.sessionId ? { sessionId: params.action.sessionId } : {}),
      actionKind: params.action.kind,
      command: params.action.command,
      ...(params.action.title ? { title: params.action.title } : {}),
      input: {
        source: params.action.source,
        action: params.action,
      },
    },
  })) as OperatorPreToolUseHookResult[];

  let action: OperatorExecutionAction = { ...params.action };
  let outcome: OperatorPreToolUseDecision["outcome"] = "allow";
  let reason: string | undefined;
  let additionalContext: string | undefined;

  for (const result of results) {
    const parsed = parseOperatorPreToolUseHookOutput(result.stdout);
    result.parsed = parsed;
    if (parsed?.updatedInput) {
      action = {
        ...action,
        ...(parsed.updatedInput.command !== undefined ? { command: parsed.updatedInput.command } : {}),
        ...(parsed.updatedInput.title !== undefined ? { title: parsed.updatedInput.title } : {}),
      };
    }
    if (parsed?.additionalContext) {
      additionalContext = parsed.additionalContext;
    }
    if (parsed?.permissionDecision === "deny") {
      outcome = "deny";
      reason = parsed.permissionDecisionReason;
      continue;
    }
    if (outcome !== "deny" && parsed?.permissionDecision === "request-approval") {
      outcome = "request-approval";
      reason = parsed.permissionDecisionReason;
    }
  }

  let malwareScan: OperatorMalwareGateResult | undefined;
  const osvMode = params.config.osvCheck ?? "fail-open";
  if (params.malwareScanner && osvMode !== "off" && outcome !== "deny") {
    const approved = params.approvedFingerprints?.has(buildOperatorExecutionFingerprint(action)) ?? false;
    let report: MalwareScanReport;
    try {
      report = await params.malwareScanner.checkShell(action.command);
    } catch (error) {
      // A scanner crash is "could not check": the mode decides, never an uncaught throw.
      const detail = error instanceof Error ? error.message : String(error);
      report = { blocked: false, verdicts: [], message: detail };
      malwareScan = osvMode === "fail-closed"
        ? { mode: osvMode, blocked: true, report, message: `BLOCKED: OSV malware check failed: ${detail}` }
        : osvMode === "fail-ask" && !approved
          ? { mode: osvMode, blocked: false, report, approvalRequired: true, unchecked: [], message: `APPROVAL REQUIRED: OSV malware check failed (${detail}). Approve to proceed without a malware check.` }
          : { mode: osvMode, blocked: false, report, message: `OSV malware check failed (${detail}); proceeding (${osvMode === "fail-ask" ? "operator approval" : "fail-open"}).` };
    }
    if (malwareScan?.approvalRequired) {
      // The outer guard already excludes "deny", so the ask always applies.
      outcome = "request-approval";
      reason = reason ? `${reason}\n${malwareScan.message}` : malwareScan.message;
    } else if (malwareScan) {
      if (malwareScan.blocked) {
        outcome = "deny";
        reason = malwareScan.message;
      } else if (malwareScan.message) {
        additionalContext = additionalContext ? `${additionalContext}\n${malwareScan.message}` : malwareScan.message;
      }
    } else if (report.verdicts.length > 0) {
      malwareScan = applyOsvCheckMode(report, osvMode, {
        approved,
        ...(params.osvOverrides ? { overrides: params.osvOverrides } : {}),
        provenance: { ...(action.sessionId ? { sessionId: action.sessionId } : {}), command: action.command },
      });
      if (malwareScan.approvalRequired) {
        outcome = "request-approval";
        reason = reason ? `${reason}\n${malwareScan.message}` : malwareScan.message;
      } else if (malwareScan.blocked) {
        outcome = "deny";
        reason = malwareScan.message;
      } else if (malwareScan.message) {
        additionalContext = additionalContext ? `${additionalContext}\n${malwareScan.message}` : malwareScan.message;
      }
    }
  }

  return {
    outcome,
    ...(reason ? { reason } : {}),
    ...(additionalContext ? { additionalContext } : {}),
    action,
    results,
    ...(malwareScan ? { malwareScan } : {}),
  };
}

function parseOperatorPreToolUseHookOutput(stdout: string): OperatorPreToolUseHookParsedOutput | undefined {
  const trimmed = stdout.trim();
  if (!trimmed) {
    return undefined;
  }
  const lastLine = trimmed.split(/\r?\n/).at(-1)?.trim();
  if (!lastLine) {
    return undefined;
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(lastLine);
  } catch {
    return undefined;
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    return undefined;
  }
  const record = parsed as Record<string, unknown>;
  const permissionDecision =
    record.permissionDecision === "allow"
    || record.permissionDecision === "deny"
    || record.permissionDecision === "request-approval"
      ? record.permissionDecision
      : undefined;
  const permissionDecisionReason = typeof record.permissionDecisionReason === "string"
    ? record.permissionDecisionReason
    : undefined;
  const additionalContext = typeof record.additionalContext === "string"
    ? record.additionalContext
    : undefined;
  const updatedInput = isRecord(record.updatedInput)
    ? {
        ...(typeof record.updatedInput.command === "string" ? { command: record.updatedInput.command } : {}),
        ...(typeof record.updatedInput.title === "string" ? { title: record.updatedInput.title } : {}),
      }
    : undefined;
  if (!permissionDecision && !permissionDecisionReason && !additionalContext && !updatedInput) {
    return undefined;
  }
  return {
    ...(permissionDecision ? { permissionDecision } : {}),
    ...(permissionDecisionReason ? { permissionDecisionReason } : {}),
    ...(updatedInput ? { updatedInput } : {}),
    ...(additionalContext ? { additionalContext } : {}),
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

function detectDangerousCommandReasons(command: string): string[] {
  const reasons: string[] = [];
  const checks: Array<{ regex: RegExp; reason: string }> = [
    { regex: /(^|\s)rm(\s|$)/, reason: "contains rm" },
    { regex: /(^|\s)dd(\s|$)/, reason: "contains dd" },
    { regex: /(^|\s)chmod(\s|$)/, reason: "contains chmod" },
    { regex: /(^|\s)chown(\s|$)/, reason: "contains chown" },
    { regex: /git\s+reset\b/, reason: "contains git reset" },
    { regex: /git\s+clean\b/, reason: "contains git clean" },
    { regex: /git\s+checkout\s+--\b/, reason: "contains git checkout --" },
    { regex: /git\s+restore\b/, reason: "contains git restore" },
    { regex: /git\s+push\s+--force\b/, reason: "contains git push --force" },
    { regex: /(^|\s)sudo(\s|$)/, reason: "contains sudo" },
    { regex: /(^|\s)kill(\s|$)/, reason: "contains kill" },
    { regex: /(^|\s)pkill(\s|$)/, reason: "contains pkill" },
    { regex: /(curl|wget)[^|\n]*\|\s*(bash|sh)\b/, reason: "contains fetch-and-exec pipeline" },
    { regex: /(^|\s)>>?(\s|$)/, reason: "contains shell redirection" },
  ];
  for (const check of checks) {
    if (check.regex.test(command)) {
      reasons.push(check.reason);
    }
  }
  // Structural analysis catches what the regexes miss: commands hidden in
  // $(…), backticks, `sh -c`, eval, find -exec, xargs, and catastrophic
  // targets (rm -rf /, mkfs, raw-device writes, fork bombs).
  for (const reason of describeBashRisks(command)) {
    if (!reasons.includes(reason)) reasons.push(reason);
  }
  return reasons;
}

/**
 * Plan mode lets the agent investigate before proposing (claude-code parity):
 * a command runs only when every segment — including ones hidden in `$(…)`,
 * `sh -c`, eval, `find -exec` and xargs — is classified read-only, there are
 * no write redirections and no destructive findings. Unknown commands and
 * network access stay denied (fail closed).
 */
export function assessPlanModeReadOnly(command: string): { allowed: boolean; why?: string } {
  if (!command.trim()) return { allowed: false, why: "empty command" };
  const report = validateBashCommand(command, { mode: "read_only" });
  if (report.result.verdict === "block") return { allowed: false, why: report.result.reason };
  const { analysis } = report;
  if (analysis.segments.length === 0) return { allowed: false, why: "no recognisable command" };
  if (analysis.destructive.length > 0) {
    return { allowed: false, why: `destructive: ${analysis.destructive[0]!.message}` };
  }
  for (const seg of analysis.segments) {
    if (!seg.name) return { allowed: false, why: `unrecognised segment '${seg.text.trim()}'` };
    if (seg.intent !== "read_only") {
      return { allowed: false, why: `'${seg.name}' is ${seg.intent.replace("_", " ")}, not read-only` };
    }
    if (seg.elevated) return { allowed: false, why: `'${seg.name}' runs elevated` };
  }
  return { allowed: true };
}

/** `workspace_write` scope findings (system-path / outside-cwd writes) as policy reasons. */
export function describeWorkspaceScopeRisks(command: string, cwd: string): string[] {
  if (!cwd.startsWith("/")) return [];
  const report = validateBashCommand(command, { mode: "workspace_write", workspace: cwd, ...(process.env.HOME ? { home: process.env.HOME } : {}) });
  const reasons: string[] = [];
  for (const f of report.findings) {
    if (f.verdict === "warn" && (f.code === "system_path_write" || f.code === "outside_workspace_write")) {
      reasons.push(`workspace scope: ${f.message}`);
    }
  }
  return reasons;
}
