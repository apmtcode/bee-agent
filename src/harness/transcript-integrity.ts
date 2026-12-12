import path from "node:path";
import type { TranscriptRecord } from "./transcript-store.js";

/**
 * Line-level integrity for append-only JSONL transcripts.
 *
 * A crash or a full disk can leave a half-written last line. The next append
 * used to land on that same line, so one tear destroyed two messages, and the
 * strict reader then refused the whole session. The helpers here recover every
 * complete record from such a line and isolate only the bytes that are really
 * lost.
 */

/** One intact record plus the exact source text it was parsed from. */
export type TranscriptLineRecord = { record: TranscriptRecord; text: string };

export type TranscriptLineAnalysis = {
  records: TranscriptLineRecord[];
  /** Unrecoverable text, in order. Empty for an intact line. */
  fragments: string[];
};

export type TranscriptCorruptionReport = {
  /** Lines that were not exactly one intact record. */
  corruptLines: number;
  /** Intact records recovered from those lines. */
  salvagedRecords: number;
  /** Unrecoverable pieces (roughly: lost messages). */
  lostFragments: number;
  /** The last line is damaged and has no newline: an interrupted append. */
  tornTail: boolean;
};

export type TranscriptAnalysis = TranscriptCorruptionReport & {
  records: TranscriptLineRecord[];
  fragments: Array<{ line: number; text: string }>;
};

/** Every record the store writes starts with one of these. */
const RECORD_START = /\{"(?:id":"|type":"session")/g;
/** Bounds the salvage work on one pathological line. */
const MAX_RECORD_STARTS = 64;

function parseRecord(text: string): TranscriptRecord | undefined {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    return undefined;
  }
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  if ("message" in value) {
    const message = value.message as { role?: unknown; content?: unknown } | null | undefined;
    if (!message || typeof message.role !== "string" || typeof message.content !== "string") return undefined;
  }
  // Objects without a message (header, future record types) pass through.
  return value as TranscriptRecord;
}

/**
 * Split one line into intact records and lost fragments.
 *
 * Quotes inside message text are escaped on disk, so text that merely looks
 * like a record never matches `RECORD_START`. A record-shaped object nested in
 * metadata does match, so starts in a JSON value position (after `:`, `[` or
 * `,`) are ignored: losing a fragment is better than inventing a message.
 */
export function analyzeTranscriptLine(line: string): TranscriptLineAnalysis {
  const trimmed = line.trim();
  if (!trimmed) return { records: [], fragments: [] };
  const whole = parseRecord(trimmed);
  if (whole) return { records: [{ record: whole, text: trimmed }], fragments: [] };

  const starts: number[] = [0];
  for (const match of trimmed.matchAll(RECORD_START)) {
    if (match.index === 0 || /[:[,]/.test(trimmed[match.index - 1]!)) continue;
    starts.push(match.index);
    if (starts.length >= MAX_RECORD_STARTS) break;
  }
  const bounds = [...starts, trimmed.length];
  const records: TranscriptLineRecord[] = [];
  const fragments: string[] = [];
  let lostFrom: number | undefined;
  const closeFragment = (end: number) => {
    if (lostFrom !== undefined) fragments.push(trimmed.slice(lostFrom, end));
    lostFrom = undefined;
  };
  let i = 0;
  while (i < starts.length) {
    let next = i + 1;
    let hit: TranscriptLineRecord | undefined;
    for (; next < bounds.length; next += 1) {
      const text = trimmed.slice(bounds[i], bounds[next]).trim();
      const record = parseRecord(text);
      if (record) {
        hit = { record, text };
        break;
      }
    }
    if (hit) {
      closeFragment(bounds[i]!);
      records.push(hit);
      i = next;
    } else {
      lostFrom ??= bounds[i]!;
      i += 1;
    }
  }
  closeFragment(trimmed.length);
  return { records, fragments };
}

export function analyzeTranscript(raw: string): TranscriptAnalysis {
  const analysis: TranscriptAnalysis = {
    records: [],
    fragments: [],
    corruptLines: 0,
    salvagedRecords: 0,
    lostFragments: 0,
    tornTail: false,
  };
  const lines = raw.split("\n");
  lines.forEach((line, index) => {
    const { records, fragments } = analyzeTranscriptLine(line);
    for (const entry of records) analysis.records.push(entry);
    if (fragments.length === 0 && records.length <= 1) return;
    analysis.corruptLines += 1;
    analysis.salvagedRecords += records.length;
    analysis.lostFragments += fragments.length;
    for (const text of fragments) analysis.fragments.push({ line: index + 1, text });
    // `split` leaves an empty last element when the file ends with a newline.
    if (index === lines.length - 1 && fragments.length > 0) analysis.tornTail = true;
  });
  return analysis;
}

const fileLocks = new Map<string, Promise<void>>();

/**
 * Serialize work on one file within this process, so a rewrite (tmp + rename)
 * can't discard a concurrent append. Not reentrant.
 */
export async function withTranscriptLock<T>(filePath: string, work: () => Promise<T>): Promise<T> {
  const key = path.resolve(filePath);
  const previous = fileLocks.get(key) ?? Promise.resolve();
  const run = previous.then(work);
  const settled = run.then(
    () => undefined,
    () => undefined,
  );
  fileLocks.set(key, settled);
  try {
    return await run;
  } finally {
    if (fileLocks.get(key) === settled) fileLocks.delete(key);
  }
}
