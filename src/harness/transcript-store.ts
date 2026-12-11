import fs from "node:fs";
import { randomUUID } from "node:crypto";
import path from "node:path";
import { ensureParentDir } from "../shared/fs.js";
import { findSecrets, redactSecrets, redactSecretsDeep, type SecretKind } from "../shared/redact.js";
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
    await fs.promises.appendFile(this.filePath, `${JSON.stringify(record)}\n`, "utf8");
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
    const tmp = path.join(path.dirname(this.filePath), `.${path.basename(this.filePath)}.${randomUUID()}.tmp`);
    await fs.promises.writeFile(tmp, `${out.join("\n")}\n`, { encoding: "utf8", mode: 0o600 });
    await fs.promises.rename(tmp, this.filePath);
    result.rewritten = true;
    return result;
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

  private async loadRecords(): Promise<TranscriptRecord[]> {
    try {
      const raw = await fs.promises.readFile(this.filePath, "utf8");
      return raw
        .split("\n")
        .map((line) => line.trim())
        .filter(Boolean)
        .map((line) => JSON.parse(line) as TranscriptRecord);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") {
        return [];
      }
      throw error;
    }
  }
}
