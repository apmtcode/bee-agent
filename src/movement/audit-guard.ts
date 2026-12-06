import fs from "node:fs";
import path from "node:path";
import type { ActuationAuditRecord, ActuationAuditRecordKind } from "./audit.js";
import {
  auditFileLines,
  auditLineHash,
  listAuditDayFiles,
  verifyAuditDir,
  type AuditChainBreakReason,
  type AuditChainVerification,
} from "./audit-chain.js";

/**
 * Chain-verified actuation start + external head anchoring.
 *
 * The hash chain (`audit-chain.ts`) catches edits, deletions and reorderings
 * anywhere in the actuation audit log, but not truncation of the newest
 * lines: a shorter chain is still a valid chain. An `AuditHeadAnchor` stores
 * the head hash outside the audit directory after every live replay.
 * `verifyAuditTrail` then requires that anchored line to still be in the
 * chain. The log is append-only, so the anchored line can never legitimately
 * disappear.
 *
 * The rule is "the anchor must be reachable", not "the anchor must be the
 * head". Lines appended after the last anchor save (a crash between replay
 * and anchoring, another process sharing the sink) are tolerated and reported
 * as `unanchoredLines`, so a crash doesn't lock the operator out. Removing
 * anchored history is always a break.
 */

export const AUDIT_ANCHOR_VERSION = 1 as const;

export type AuditAnchorRecord = {
  v: typeof AUDIT_ANCHOR_VERSION;
  /** sha256 of the newest audit line when the anchor was saved. */
  head: string;
  /** Day file (basename) that held the anchored line. */
  file?: string;
  updatedAt: string;
};

export interface AuditHeadAnchor {
  /** Undefined when nothing has been anchored yet. Throws `AuditAnchorCorruptError` on garbage. */
  load(): Promise<AuditAnchorRecord | undefined>;
  save(record: AuditAnchorRecord): Promise<void>;
}

export class AuditAnchorCorruptError extends Error {
  constructor(readonly location: string, detail: string) {
    super(`audit head anchor at ${location} is unreadable (${detail})`);
    this.name = "AuditAnchorCorruptError";
  }
}

const HEX64 = /^[0-9a-f]{64}$/;

function parseAnchor(text: string, location: string): AuditAnchorRecord {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    throw new AuditAnchorCorruptError(location, "not JSON");
  }
  const record = value as Partial<AuditAnchorRecord> | null;
  if (!record || typeof record !== "object" || record.v !== AUDIT_ANCHOR_VERSION) {
    throw new AuditAnchorCorruptError(location, "unknown version");
  }
  if (typeof record.head !== "string" || !HEX64.test(record.head)) {
    throw new AuditAnchorCorruptError(location, "head is not a sha256 hex digest");
  }
  if (typeof record.updatedAt !== "string") throw new AuditAnchorCorruptError(location, "missing updatedAt");
  if (record.file !== undefined && typeof record.file !== "string") {
    throw new AuditAnchorCorruptError(location, "file must be a string");
  }
  return {
    v: AUDIT_ANCHOR_VERSION,
    head: record.head,
    ...(record.file !== undefined ? { file: record.file } : {}),
    updatedAt: record.updatedAt,
  };
}

/**
 * Anchor persisted as a small JSON file, written atomically (tmp + rename,
 * mode 0600). Keep it **outside** the movement root (e.g.
 * `<configHome>/anchors/movement-audit-head.json`), because anyone who can
 * rewrite the audit dir and the anchor together can forge both.
 */
export class FileAuditHeadAnchor implements AuditHeadAnchor {
  constructor(readonly file: string) {}

  async load(): Promise<AuditAnchorRecord | undefined> {
    let text: string;
    try {
      text = await fs.promises.readFile(this.file, "utf8");
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
      throw error;
    }
    return parseAnchor(text, this.file);
  }

  async save(record: AuditAnchorRecord): Promise<void> {
    await fs.promises.mkdir(path.dirname(this.file), { recursive: true, mode: 0o700 });
    const tmp = `${this.file}.${process.pid}.${Date.now()}.tmp`;
    await fs.promises.writeFile(tmp, `${JSON.stringify(record)}\n`, { encoding: "utf8", mode: 0o600 });
    await fs.promises.rename(tmp, this.file);
  }
}

export class MemoryAuditHeadAnchor implements AuditHeadAnchor {
  record: AuditAnchorRecord | undefined;
  async load(): Promise<AuditAnchorRecord | undefined> {
    return this.record ? { ...this.record } : undefined;
  }
  async save(record: AuditAnchorRecord): Promise<void> {
    this.record = { ...record };
  }
}

export type AuditTrailBreakReason = AuditChainBreakReason | "anchor-unreachable" | "anchor-corrupt";

export type AuditTrailVerification = {
  ok: boolean;
  dir: string;
  /** Day files checked. */
  files: number;
  /** Chained lines verified across all files. */
  lines: number;
  /** Hash of the newest line. */
  head?: string;
  /** The anchor that was checked, when one exists. */
  anchor?: AuditAnchorRecord;
  /** True when an anchor exists and its line is still in the chain. */
  anchored: boolean;
  /** Lines appended after the anchored line (0 when the anchor is the head). */
  unanchoredLines?: number;
  reason?: AuditTrailBreakReason;
  /** The failing file's chain result, for chain breaks. */
  broken?: AuditChainVerification;
  message: string;
};

export type VerifyAuditTrailOptions = {
  anchor?: AuditHeadAnchor;
  /** Passed to `verifyAuditDir`. Default genesis; `"any"` when retention prunes old days. */
  firstAnchor?: string | "any";
};

/** Verifies the chain in `dir` and, when an anchor exists, that the anchored line is still in it. Never throws for tampering. */
export async function verifyAuditTrail(dir: string, options: VerifyAuditTrailOptions = {}): Promise<AuditTrailVerification> {
  let anchor: AuditAnchorRecord | undefined;
  try {
    anchor = await options.anchor?.load();
  } catch (error) {
    if (!(error instanceof AuditAnchorCorruptError)) throw error;
    return { ok: false, dir, files: 0, lines: 0, anchored: false, reason: "anchor-corrupt", message: error.message };
  }
  const chain = await verifyAuditDir(dir, options.firstAnchor !== undefined ? { firstAnchor: options.firstAnchor } : {});
  const lines = chain.files.reduce((sum, f) => sum + f.verified, 0);
  const base = { dir, files: chain.files.length, lines, ...(chain.head ? { head: chain.head } : {}), ...(anchor ? { anchor } : {}) };
  if (!chain.ok) {
    const broken = chain.broken!;
    return {
      ...base,
      ok: false,
      anchored: false,
      reason: broken.reason!,
      broken,
      message: `audit chain broken in ${path.basename(broken.file)} at line ${broken.line} (${broken.reason})`,
    };
  }
  if (!anchor) {
    return { ...base, ok: true, anchored: false, message: `audit chain intact: ${lines} line(s) in ${chain.files.length} file(s), no head anchor yet` };
  }
  const after = await linesAfterHash(dir, anchor.head);
  if (after === undefined) {
    return {
      ...base,
      ok: false,
      anchored: false,
      reason: "anchor-unreachable",
      message: `anchored audit line (${anchor.head.slice(0, 12)}…${anchor.file ? ` in ${anchor.file}` : ""}, ${anchor.updatedAt}) is missing: the log was truncated or replaced`,
    };
  }
  return {
    ...base,
    ok: true,
    anchored: true,
    unanchoredLines: after,
    message:
      after === 0
        ? `audit chain intact and anchored: ${lines} line(s) in ${chain.files.length} file(s)`
        : `audit chain intact; ${after} line(s) after the last anchor (interrupted replay?)`,
  };
}

/** Number of lines after the line hashing to `hash` (searching newest first), or undefined if absent. */
async function linesAfterHash(dir: string, hash: string): Promise<number | undefined> {
  const files = await listAuditDayFiles(dir);
  let after = 0;
  for (let f = files.length - 1; f >= 0; f--) {
    const lines = auditFileLines(await fs.promises.readFile(files[f]!, "utf8"));
    for (let i = lines.length - 1; i >= 0; i--) {
      if (auditLineHash(lines[i]!) === hash) return after;
      after += 1;
    }
  }
  return undefined;
}

export class AuditTrailTamperedError extends Error {
  constructor(readonly verification: AuditTrailVerification) {
    super(`refusing live actuation: ${verification.message}`);
    this.name = "AuditTrailTamperedError";
  }
}

/** `verifyAuditTrail` that throws `AuditTrailTamperedError` on any break: the fail-closed gate before real input. */
export async function assertAuditTrailIntact(dir: string, options: VerifyAuditTrailOptions = {}): Promise<AuditTrailVerification> {
  const result = await verifyAuditTrail(dir, options);
  if (!result.ok) throw new AuditTrailTamperedError(result);
  return result;
}

/** Saves `head` (when defined) as the new anchor. Returns the record written. */
export async function anchorAuditHead(
  anchor: AuditHeadAnchor,
  head: string | undefined,
  file: string | undefined,
  now: () => Date = () => new Date(),
): Promise<AuditAnchorRecord | undefined> {
  if (!head) return undefined;
  const record: AuditAnchorRecord = {
    v: AUDIT_ANCHOR_VERSION,
    head,
    ...(file ? { file: path.basename(file) } : {}),
    updatedAt: now().toISOString(),
  };
  await anchor.save(record);
  return record;
}

export type AuditTailEntry = ActuationAuditRecord & { file: string; line: number };

export type AuditTailOptions = {
  /** Max records returned (newest kept). Default 50. */
  limit?: number;
  kind?: ActuationAuditRecordKind;
  episodeId?: string;
};

export type AuditTailResult = {
  /** Oldest first. */
  records: AuditTailEntry[];
  /** True when more matching records exist beyond `limit`. */
  truncated: boolean;
  /** Lines that were not JSON (reported, not thrown: `audit.verify` explains them). */
  unparseable: number;
};

/** Reads the newest matching audit records across day files, newest file first, without loading more files than needed. */
export async function tailAuditDir(dir: string, options: AuditTailOptions = {}): Promise<AuditTailResult> {
  const limit = options.limit ?? 50;
  const files = await listAuditDayFiles(dir);
  const newestFirst: AuditTailEntry[] = [];
  let unparseable = 0;
  let truncated = false;
  outer: for (let f = files.length - 1; f >= 0; f--) {
    const file = files[f]!;
    const lines = auditFileLines(await fs.promises.readFile(file, "utf8"));
    for (let i = lines.length - 1; i >= 0; i--) {
      let record: ActuationAuditRecord;
      try {
        record = JSON.parse(lines[i]!) as ActuationAuditRecord;
      } catch {
        unparseable += 1;
        continue;
      }
      if (options.kind !== undefined && record.kind !== options.kind) continue;
      if (options.episodeId !== undefined && record.episodeId !== options.episodeId) continue;
      if (newestFirst.length >= limit) {
        truncated = true;
        break outer;
      }
      newestFirst.push({ ...record, file: path.basename(file), line: i + 1 });
    }
  }
  return { records: newestFirst.reverse(), truncated, unparseable };
}
