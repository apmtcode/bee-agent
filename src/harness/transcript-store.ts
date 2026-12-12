import fs from "node:fs";
import { randomUUID } from "node:crypto";
import path from "node:path";
import { ensureParentDir } from "../shared/fs.js";
import { findSecrets, redactSecrets, redactSecretsDeep, type SecretKind } from "../shared/redact.js";
import { analyzeTranscript, withTranscriptLock, type TranscriptCorruptionReport } from "./transcript-integrity.js";
import type { TranscriptMessageRole } from "./types.js";

export type TranscriptHeader = {
  type: "session";
  version: 1;
  id: string;
  timestamp: string;
  cwd?: string;
};

export type TranscriptMessageRecord = {
  role: TranscriptMessageRole;
  content: string;
  timestamp: number;
  metadata?: Record<string, unknown>;
  /**
   * Present when secrets were masked before this message reached disk. Counts
   * per secret kind only — never the values or their offsets.
   */
  redacted?: TranscriptRedactionMarker;
};

export type TranscriptRedactionMarker = {
  kinds: Partial<Record<SecretKind, number>>;
  /** True when a sensitive metadata key/value was masked as well. */
  metadata?: boolean;
};

export type TranscriptRedactionEvent = TranscriptRedactionMarker & {
  messageId: string;
  role: TranscriptMessageRole;
};

export type JsonlTranscriptStoreOptions = {
  /**
   * Mask secrets (API keys, tokens, PEM blocks, connection strings, …) in
   * message content and metadata before they are written. Default true —
   * transcripts are long-lived plaintext and get re-read into exports,
   * summaries and training sets.
   */
  redact?: boolean;
  /** Called once per appended message that needed masking. */
  onRedacted?: (event: TranscriptRedactionEvent) => void;
  /** Called on every read that had to skip or salvage damaged lines. */
  onCorruption?: (report: TranscriptCorruptionReport) => void;
};

export type TranscriptRepairOptions = {
  /** Report what a repair would do without touching any file. */
  dryRun?: boolean;
  /** Rebuild a missing session header with this id. */
  sessionId?: string;
};

export type TranscriptRepairResult = TranscriptCorruptionReport & {
  file: string;
  /** Intact records kept, including salvaged ones. */
  records: number;
  /** A lost session header was (or, on a dry run, would be) rebuilt. */
  headerRebuilt: boolean;
  /** True when the transcript was rewritten. */
  repaired: boolean;
  /** Lost fragments were appended here (secrets masked) before the rewrite. */
  quarantineFile?: string;
  /** Another process wrote to the file mid-repair, so it was left alone. */
  skipped?: "concurrent-write";
};

export type TranscriptScrubResult = {
  file: string;
  /** Message records examined. */
  scanned: number;
  /** Message records rewritten (including ones already marked). */
  redacted: number;
  kinds: Partial<Record<SecretKind, number>>;
  /** Unparseable lines preserved verbatim. */
  skippedLines: number;
  /** False when nothing needed masking (the file was not rewritten). */
  rewritten: boolean;
};

export type TranscriptRecord =
  | TranscriptHeader
  | {
      id: string;
      message: TranscriptMessageRecord;
    };

export type TranscriptAppendMessageParams = {
  role: TranscriptMessageRole;
  content: string;
  messageId?: string;
  timestamp?: number;
  metadata?: Record<string, unknown>;
};

export type TranscriptReadOptions = {
  limit?: number;
  reverse?: boolean;
  includeHeader?: boolean;
};

/**
 * Redact one transcript message. Returns the (possibly unchanged) content and
 * metadata plus a marker when anything was masked.
 */
export function redactTranscriptMessage(
  content: string,
  metadata?: Record<string, unknown>,
): { content: string; metadata?: Record<string, unknown>; marker?: TranscriptRedactionMarker } {
  const kinds: Partial<Record<SecretKind, number>> = {};
  for (const finding of findSecrets(content)) {
    kinds[finding.kind] = (kinds[finding.kind] ?? 0) + 1;
  }
  const nextContent = redactSecrets(content);
  let nextMetadata = metadata;
  let metadataChanged = false;
  if (metadata) {
    nextMetadata = redactSecretsDeep(metadata);
    metadataChanged = JSON.stringify(nextMetadata) !== JSON.stringify(metadata);
  }
  const contentChanged = nextContent !== content;
  if (!contentChanged && !metadataChanged) {
    return { content, ...(metadata ? { metadata } : {}) };
  }
  return {
    content: nextContent,
    ...(nextMetadata ? { metadata: nextMetadata } : {}),
    marker: { kinds, ...(metadataChanged ? { metadata: true } : {}) },
  };
}

function mergeKinds(
  into: Partial<Record<SecretKind, number>>,
  from: Partial<Record<SecretKind, number>>,
): Partial<Record<SecretKind, number>> {
  for (const [kind, count] of Object.entries(from) as Array<[SecretKind, number]>) {
    into[kind] = (into[kind] ?? 0) + count;
  }
  return into;
}

export class JsonlTranscriptStore {
  constructor(
    private readonly filePath: string,
    private readonly options: JsonlTranscriptStoreOptions = {},
  ) {}

  get redacting(): boolean {
    return this.options.redact !== false;
  }

  async ensureHeader(params: { sessionId: string; cwd?: string }): Promise<void> {
    if (fs.existsSync(this.filePath)) {
      return;
    }
    await ensureParentDir(this.filePath);
    const header: TranscriptHeader = {
      type: "session",
      version: 1,
      id: params.sessionId,
      timestamp: new Date().toISOString(),
      ...(params.cwd ? { cwd: params.cwd } : {}),
    };
    await fs.promises.writeFile(this.filePath, `${JSON.stringify(header)}\n`, {
      encoding: "utf8",
      mode: 0o600,
    });
  }

  async appendMessage(params: TranscriptAppendMessageParams): Promise<string> {
    const messageId = params.messageId ?? randomUUID();
    let content = params.content;
    let metadata = params.metadata;
    let marker: TranscriptRedactionMarker | undefined;
    if (this.redacting) {
      const redacted = redactTranscriptMessage(content, metadata);
      content = redacted.content;
      metadata = redacted.metadata;
      marker = redacted.marker;
    }
    const record: TranscriptRecord = {
      id: messageId,
      message: {
        role: params.role,
        content,
        timestamp: params.timestamp ?? Date.now(),
        ...(metadata ? { metadata } : {}),
        ...(marker ? { redacted: marker } : {}),
      },
    };
    await withTranscriptLock(this.filePath, async () => {
      // After a torn write, start a new line so the tear can't swallow this record.
      const separator = (await this.endsMidLine()) ? "\n" : "";
      await fs.promises.appendFile(this.filePath, `${separator}${JSON.stringify(record)}\n`, "utf8");
    });
    if (marker) {
      try {
        this.options.onRedacted?.({ messageId, role: params.role, ...marker });
      } catch {
        // Observers must never break a transcript write.
      }
    }
    return messageId;
  }

  /**
   * Retroactively mask secrets in an existing transcript (written before
   * redaction existed, or with `redact: false`). Rewrites atomically
   * (tmp + rename, 0600) only when something changed; unparseable lines are
   * kept verbatim so a scrub never loses data.
   */
  async scrub(): Promise<TranscriptScrubResult> {
    return await withTranscriptLock(this.filePath, () => this.scrubLocked());
  }

  private async scrubLocked(): Promise<TranscriptScrubResult> {
    const result: TranscriptScrubResult = {
      file: this.filePath,
      scanned: 0,
      redacted: 0,
      kinds: {},
      skippedLines: 0,
      rewritten: false,
    };
    let raw: string;
    try {
      raw = await fs.promises.readFile(this.filePath, "utf8");
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return result;
      throw error;
    }
    let changed = false;
    const out: string[] = [];
    for (const line of raw.split("\n")) {
      if (!line.trim()) continue;
      let parsed: unknown;
      try {
        parsed = JSON.parse(line);
      } catch {
        result.skippedLines += 1;
        // An unparseable line may still hold a secret in plain text.
        const masked = redactSecrets(line);
        if (masked !== line) changed = true;
        out.push(masked);
        continue;
      }
      const record = parsed as Partial<Extract<TranscriptRecord, { message: TranscriptMessageRecord }>>;
      if (!record || typeof record !== "object" || !record.message || typeof record.message.content !== "string") {
        out.push(line);
        continue;
      }
      result.scanned += 1;
      const redacted = redactTranscriptMessage(record.message.content, record.message.metadata);
      if (!redacted.marker) {
        out.push(line);
        continue;
      }
      changed = true;
      result.redacted += 1;
      mergeKinds(result.kinds, redacted.marker.kinds);
      const previous = record.message.redacted;
      const marker: TranscriptRedactionMarker = {
        kinds: mergeKinds({ ...(previous?.kinds ?? {}) }, redacted.marker.kinds),
        ...(redacted.marker.metadata || previous?.metadata ? { metadata: true } : {}),
      };
      out.push(
        JSON.stringify({
          ...record,
          message: {
            ...record.message,
            content: redacted.content,
            ...(redacted.metadata ? { metadata: redacted.metadata } : {}),
            redacted: marker,
          },
        }),
      );
    }
    if (!changed) return result;
    const tmp = this.tempPath();
    await fs.promises.writeFile(tmp, `${out.join("\n")}\n`, { encoding: "utf8", mode: 0o600 });
    await fs.promises.rename(tmp, this.filePath);
    result.rewritten = true;
    return result;
  }

  /**
   * Rewrite a damaged transcript so every line is one intact record. Intact
   * records are kept byte for byte, merged lines are split, and lost fragments
   * move to `<file>.corrupt.jsonl` (0600, secrets masked). A healthy file is
   * never rewritten.
   */
  async repair(options: TranscriptRepairOptions = {}): Promise<TranscriptRepairResult> {
    return await withTranscriptLock(this.filePath, () => this.repairLocked(options));
  }

  private async repairLocked(options: TranscriptRepairOptions): Promise<TranscriptRepairResult> {
    const result: TranscriptRepairResult = {
      file: this.filePath,
      records: 0,
      corruptLines: 0,
      salvagedRecords: 0,
      lostFragments: 0,
      tornTail: false,
      headerRebuilt: false,
      repaired: false,
    };
    let before: fs.Stats;
    let raw: string;
    try {
      before = await fs.promises.stat(this.filePath);
      raw = await fs.promises.readFile(this.filePath, "utf8");
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return result;
      throw error;
    }
    const { records, fragments, ...report } = analyzeTranscript(raw);
    Object.assign(result, report, { records: records.length });
    const lines = records.map((entry) => entry.text);
    if (options.sessionId && !records.some(({ record }) => "type" in record && record.type === "session")) {
      const firstMessage = records.find(({ record }) => "message" in record)?.record;
      const startedAt = new Date(firstMessage && "message" in firstMessage ? firstMessage.message.timestamp : Date.now());
      const header: TranscriptHeader = {
        type: "session",
        version: 1,
        id: options.sessionId,
        timestamp: (Number.isNaN(startedAt.getTime()) ? new Date() : startedAt).toISOString(),
      };
      lines.unshift(JSON.stringify(header));
      result.headerRebuilt = true;
    }
    if (options.dryRun || (result.corruptLines === 0 && !result.headerRebuilt)) return result;

    const tmp = this.tempPath();
    try {
      await fs.promises.writeFile(tmp, lines.map((line) => `${line}\n`).join(""), { encoding: "utf8", mode: 0o600 });
      const now = await fs.promises.stat(this.filePath);
      if (now.ino !== before.ino || now.size !== before.size || now.mtimeMs !== before.mtimeMs) {
        result.skipped = "concurrent-write";
        result.headerRebuilt = false;
        return result;
      }
      if (fragments.length > 0) {
        const quarantineFile = `${this.filePath}.corrupt.jsonl`;
        const quarantinedAt = new Date().toISOString();
        const entries = fragments.map(({ line, text }) =>
          JSON.stringify({ quarantinedAt, line, text: redactSecrets(text) }),
        );
        await fs.promises.appendFile(quarantineFile, `${entries.join("\n")}\n`, { encoding: "utf8", mode: 0o600 });
        result.quarantineFile = quarantineFile;
      }
      await fs.promises.rename(tmp, this.filePath);
      result.repaired = true;
      return result;
    } finally {
      await fs.promises.rm(tmp, { force: true });
    }
  }

  private tempPath(): string {
    return path.join(path.dirname(this.filePath), `.${path.basename(this.filePath)}.${randomUUID()}.tmp`);
  }

  private async endsMidLine(): Promise<boolean> {
    let handle: fs.promises.FileHandle;
    try {
      handle = await fs.promises.open(this.filePath, "r");
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return false;
      throw error;
    }
    try {
      const { size } = await handle.stat();
      if (size === 0) return false;
      const last = Buffer.alloc(1);
      await handle.read(last, 0, 1, size - 1);
      return last[0] !== 0x0a;
    } finally {
      await handle.close();
    }
  }

  async readAll(): Promise<TranscriptRecord[]> {
    return await this.read({ includeHeader: true });
  }

  async read(options: TranscriptReadOptions = {}): Promise<TranscriptRecord[]> {
    const records = await this.loadRecords();
    const includeHeader = options.includeHeader ?? true;
    const filtered = includeHeader ? records : records.filter((record) => "message" in record);
    const ordered = options.reverse ? [...filtered].reverse() : filtered;
    if (!options.limit || options.limit >= ordered.length) {
      return ordered;
    }
    return ordered.slice(0, options.limit);
  }

  async readMessages(options: TranscriptReadOptions = {}): Promise<Array<Extract<TranscriptRecord, { message: TranscriptMessageRecord }>>> {
    const records = await this.read({ ...options, includeHeader: false });
    return records.filter((record): record is Extract<TranscriptRecord, { message: TranscriptMessageRecord }> =>
      "message" in record,
    );
  }

  async readLatestAssistantText(): Promise<string | undefined> {
    const records = await this.readMessages({ reverse: true });
    for (const record of records) {
      if (record.message.role === "assistant") {
        const text = record.message.content.trim();
        if (text) {
          return text;
        }
      }
    }
    return undefined;
  }

  async readTail(limit: number): Promise<TranscriptRecord[]> {
    if (limit <= 0) {
      return [];
    }
    const records = await this.loadRecords();
    return records.slice(-limit);
  }

  /** Intact records only: damaged lines are salvaged or skipped, never fatal. */
  private async loadRecords(): Promise<TranscriptRecord[]> {
    let raw: string;
    try {
      raw = await withTranscriptLock(this.filePath, () => fs.promises.readFile(this.filePath, "utf8"));
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") {
        return [];
      }
      throw error;
    }
    const { records, fragments: _fragments, ...report } = analyzeTranscript(raw);
    if (report.corruptLines > 0) {
      try {
        this.options.onCorruption?.(report);
      } catch {
        // Observers must never break a transcript read.
      }
    }
    return records.map((entry) => entry.record);
  }
}
