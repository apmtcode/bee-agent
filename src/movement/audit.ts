import fs from "node:fs";
import path from "node:path";
import { auditLineHash, resolveChainPrev } from "./audit-chain.js";
import type { MovementEvent } from "./events.js";
import type { GovernorViolation } from "./governor.js";
import type { InputActuator } from "./replay.js";
import type { SafeActuatorReleaseReport } from "./safe-actuator.js";

/**
 * Actuation audit log: one JSONL record per event that reached the OS
 * actuator, per governor violation (rejected / clamped / delayed), per
 * watchdog release, and per actuator error — so every real-OS actuation is
 * reviewable after the fact. Records never carry typed key values or window
 * titles unless redaction is explicitly disabled.
 */

export const ACTUATION_AUDIT_VERSION = 1 as const;

export type ActuationAuditRecordKind = "forwarded" | "rejected" | "clamped" | "delayed" | "release" | "error";

export type ActuationAuditRecord = {
  v: typeof ACTUATION_AUDIT_VERSION;
  /** Monotonic per-logger sequence number; gaps mean lost records. */
  seq: number;
  /** Wall-clock ISO timestamp. */
  ts: string;
  kind: ActuationAuditRecordKind;
  profile?: string;
  episodeId?: string;
  /** Redacted event (absent for release summaries). */
  event?: AuditedEvent;
  violation?: GovernorViolation["kind"];
  detail?: string;
  releaseReason?: SafeActuatorReleaseReport["reason"];
  released?: number;
  failed?: number;
  /**
   * sha256 of the previous JSONL line (hash chain, set by `FileAuditSink` when
   * chaining is on). See `verifyAuditChain`.
   */
  prev?: string;
};

/** A movement event with rounded coordinates and (by default) redacted key/title payloads. */
export type AuditedEvent = Record<string, unknown> & { type: MovementEvent["type"]; t: number };

export interface AuditSink {
  write(record: ActuationAuditRecord): void;
  /** Resolves once every accepted record is durable. */
  flush(): Promise<void>;
  /** First write failure, if any. A failed sink makes a fail-closed logger refuse new input. */
  failure?(): Error | undefined;
}

export class MemoryAuditSink implements AuditSink {
  readonly records: ActuationAuditRecord[] = [];
  write(record: ActuationAuditRecord): void {
    this.records.push(record);
  }
  async flush(): Promise<void> {}
}

export type FileAuditSinkOptions = {
  now?: () => Date;
  /**
   * Stamp each line with `prev` = sha256(previous line) so edits, deletions,
   * and reorderings are detectable by `verifyAuditChain` / `verifyAuditDir`.
   * Default true.
   */
  chain?: boolean;
};

/**
 * Appends records to `<root>/audit/<YYYY-MM-DD>.jsonl` (UTC day, mode 0600).
 * Writes are serialized; the first I/O failure is latched and reported via
 * `failure()` so the actuation path can fail closed.
 */
export class FileAuditSink implements AuditSink {
  private queue: Promise<void> = Promise.resolve();
  private error: Error | undefined;
  private readonly now: () => Date;
  private readonly chain: boolean;
  private chainFile: string | undefined;
  private chainHead: string | undefined;
  readonly dir: string;

  constructor(root: string, options: FileAuditSinkOptions = {}) {
    this.dir = path.join(root, "audit");
    this.now = options.now ?? (() => new Date());
    this.chain = options.chain ?? true;
  }

  /** The file a record written now would land in. */
  currentPath(): string {
    return path.join(this.dir, `${this.now().toISOString().slice(0, 10)}.jsonl`);
  }

  write(record: ActuationAuditRecord): void {
    const file = this.currentPath();
    this.queue = this.queue.then(async () => {
      if (this.error) return;
      try {
        await fs.promises.mkdir(this.dir, { recursive: true, mode: 0o700 });
        if (!this.chain) {
          await fs.promises.appendFile(file, `${JSON.stringify(record)}\n`, { encoding: "utf8", mode: 0o600 });
          return;
        }
        // Re-read the tail whenever the target file changes (day rollover, first write
        // after restart) so the chain links across files and processes.
        const prev = this.chainFile === file && this.chainHead ? this.chainHead : await resolveChainPrev(file);
        const line = JSON.stringify({ ...record, prev });
        await fs.promises.appendFile(file, `${line}\n`, { encoding: "utf8", mode: 0o600 });
        this.chainFile = file;
        this.chainHead = auditLineHash(line);
      } catch (error) {
        this.error = error instanceof Error ? error : new Error(String(error));
      }
    });
  }

  async flush(): Promise<void> {
    await this.queue;
  }

  /**
   * Hash of the last line this sink wrote (after pending writes settle).
   * Store it outside the audit dir to make tail truncation detectable via
   * `verifyAuditDir(dir, { expectedHead })`. Undefined when chaining is off or
   * nothing has been written yet.
   */
  async head(): Promise<string | undefined> {
    await this.queue;
    return this.chainHead;
  }

  failure(): Error | undefined {
    return this.error;
  }
}

export class AuditSinkFailedError extends Error {
  constructor(override readonly cause: Error) {
    super(`actuation audit sink failed; refusing input (${cause.message})`);
    this.name = "AuditSinkFailedError";
  }
}

export type ActuationAuditLoggerOptions = {
  profile?: string;
  /** Keep raw key names and window titles. Default false (they become "<key>" / "<title>"). */
  includeSensitive?: boolean;
  /**
   * Refuse non-release input once the sink reports a failure: no audit, no
   * actuation. Releases are always forwarded. Default true.
   */
  failClosed?: boolean;
  now?: () => Date;
};

/** Builds and writes audit records; shared by the auditing actuator and stack callbacks. */
export class ActuationAuditLogger {
  private seq = 0;
  private episodeId: string | undefined;
  private readonly now: () => Date;

  constructor(
    readonly sink: AuditSink,
    private readonly options: ActuationAuditLoggerOptions = {},
  ) {
    this.now = options.now ?? (() => new Date());
  }

  get failClosed(): boolean {
    return this.options.failClosed ?? true;
  }

  /** Tag subsequent records with an episode id (undefined clears it). */
  setEpisode(id: string | undefined): void {
    this.episodeId = id;
  }

  currentEpisode(): string | undefined {
    return this.episodeId;
  }

  log(kind: ActuationAuditRecordKind, fields: Partial<Omit<ActuationAuditRecord, "v" | "seq" | "ts" | "kind">> = {}): void {
    const record: ActuationAuditRecord = {
      v: ACTUATION_AUDIT_VERSION,
      seq: ++this.seq,
      ts: this.now().toISOString(),
      kind,
      ...(this.options.profile ? { profile: this.options.profile } : {}),
      ...(this.episodeId ? { episodeId: this.episodeId } : {}),
      ...fields,
    };
    this.sink.write(record);
  }

  event(kind: ActuationAuditRecordKind, event: MovementEvent, extra: Partial<ActuationAuditRecord> = {}): void {
    this.log(kind, { event: redactAuditEvent(event, this.options.includeSensitive ?? false), ...extra });
  }

  violation(violation: GovernorViolation): void {
    this.event(violation.action, violation.event, { violation: violation.kind, detail: violation.detail });
  }

  release(report: SafeActuatorReleaseReport): void {
    this.log("release", { releaseReason: report.reason, released: report.released.length, failed: report.failed.length });
  }

  failure(): Error | undefined {
    return this.sink.failure?.();
  }
}

/** Rounds coordinates to whole pixels and, unless `includeSensitive`, hides key values and window titles. */
export function redactAuditEvent(event: MovementEvent, includeSensitive = false): AuditedEvent {
  const out: AuditedEvent = { ...event };
  for (const field of ["x", "y", "t"] as const) {
    if (typeof out[field] === "number") out[field] = Math.round(out[field] as number);
  }
  if (!includeSensitive) {
    if (event.type === "key.down" || event.type === "key.up") out.key = "<key>";
    if (event.type === "window.focus" && event.title !== undefined) out.title = "<title>";
  }
  return out;
}

const isRelease = (event: MovementEvent) => event.type === "pointer.up" || event.type === "key.up";

/**
 * Innermost decorator: sits directly on the OS actuator so it records exactly
 * what reached the machine (including the SafeActuator's synthetic releases).
 */
export class AuditingActuator implements InputActuator {
  constructor(
    private readonly inner: InputActuator,
    readonly logger: ActuationAuditLogger,
  ) {}

  async perform(event: MovementEvent): Promise<void> {
    const failure = this.logger.failure();
    if (failure && this.logger.failClosed && !isRelease(event)) {
      throw new AuditSinkFailedError(failure);
    }
    try {
      await this.inner.perform(event);
    } catch (error) {
      this.logger.event("error", event, { detail: error instanceof Error ? error.message : String(error) });
      throw error;
    }
    this.logger.event("forwarded", event);
  }
}
