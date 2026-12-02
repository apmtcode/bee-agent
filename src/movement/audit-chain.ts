import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";

/**
 * Tamper-evident hash chain for the actuation audit log.
 *
 * Every chained JSONL line carries `prev` = sha256 of the previous line's exact
 * text (without the newline). The first line of a day file links to the last
 * line of the previous day file in the same directory (or the all-zero genesis
 * hash when there is none). Editing, deleting, or reordering any line breaks
 * the link of the line after it; deleting a whole middle day breaks the next
 * day's first link. Truncating the *tail* of the newest file is only
 * detectable against an externally stored head hash (`expectedHead`), which is
 * why `FileAuditSink.head()` exposes it for anchoring elsewhere (receipts,
 * control-plane responses, a remote log).
 */

export const AUDIT_CHAIN_GENESIS = "0".repeat(64);

export function auditLineHash(line: string): string {
  return createHash("sha256").update(line, "utf8").digest("hex");
}

/** Splits file text into non-empty lines (tolerates a missing trailing newline). */
export function auditFileLines(text: string): string[] {
  return text.split("\n").filter((line) => line.length > 0);
}

const DAY_FILE = /^\d{4}-\d{2}-\d{2}\.jsonl$/;

/** Day files in `dir`, sorted oldest first. Missing dir → []. */
export async function listAuditDayFiles(dir: string): Promise<string[]> {
  let names: string[];
  try {
    names = await fs.promises.readdir(dir);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return [];
    throw error;
  }
  return names.filter((name) => DAY_FILE.test(name)).sort().map((name) => path.join(dir, name));
}

/** Hash of the last line of `file`, or undefined when the file is missing or empty. */
export async function lastLineHash(file: string): Promise<string | undefined> {
  let text: string;
  try {
    text = await fs.promises.readFile(file, "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
    throw error;
  }
  const lines = auditFileLines(text);
  const last = lines[lines.length - 1];
  return last === undefined ? undefined : auditLineHash(last);
}

/**
 * The `prev` value the next line appended to `file` must carry: the hash of
 * the file's own last line, else the last line of the newest earlier day file
 * in the same directory, else genesis.
 */
export async function resolveChainPrev(file: string): Promise<string> {
  const own = await lastLineHash(file);
  if (own) return own;
  const base = path.basename(file);
  const earlier = (await listAuditDayFiles(path.dirname(file))).filter((f) => path.basename(f) < base);
  for (let i = earlier.length - 1; i >= 0; i--) {
    const hash = await lastLineHash(earlier[i]!);
    if (hash) return hash;
  }
  return AUDIT_CHAIN_GENESIS;
}

export type AuditChainBreakReason = "unparseable" | "missing-prev" | "prev-mismatch" | "anchor-mismatch" | "head-mismatch";

export type AuditChainVerification = {
  ok: boolean;
  file: string;
  /** Lines whose link verified before the first break (all lines when ok). */
  verified: number;
  /** `prev` of the first line (what this file is anchored to). */
  anchor?: string;
  /** Hash of the last line, i.e. what the next file / an external anchor should hold. */
  head?: string;
  /** 1-based line number of the first broken link. */
  line?: number;
  reason?: AuditChainBreakReason;
};

export type VerifyAuditChainOptions = {
  /** Required `prev` of the first line. Omit to accept any anchor. */
  anchor?: string;
  /** Required hash of the last line (detects tail truncation). */
  expectedHead?: string;
};

/** Verifies one day file's chain. Never throws for content problems; I/O errors propagate. */
export async function verifyAuditChain(file: string, options: VerifyAuditChainOptions = {}): Promise<AuditChainVerification> {
  const lines = auditFileLines(await fs.promises.readFile(file, "utf8"));
  let expectedPrev = options.anchor;
  let anchor: string | undefined;
  let head: string | undefined;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]!;
    let prev: unknown;
    try {
      prev = (JSON.parse(line) as { prev?: unknown }).prev;
    } catch {
      return { ok: false, file, verified: i, ...(anchor ? { anchor } : {}), line: i + 1, reason: "unparseable" };
    }
    if (typeof prev !== "string") {
      return { ok: false, file, verified: i, ...(anchor ? { anchor } : {}), line: i + 1, reason: "missing-prev" };
    }
    if (i === 0) anchor = prev;
    if (expectedPrev !== undefined && prev !== expectedPrev) {
      return { ok: false, file, verified: i, anchor, line: i + 1, reason: i === 0 ? "anchor-mismatch" : "prev-mismatch" };
    }
    head = auditLineHash(line);
    expectedPrev = head;
  }
  if (options.expectedHead !== undefined && head !== options.expectedHead) {
    return { ok: false, file, verified: lines.length, ...(anchor ? { anchor } : {}), ...(head ? { head } : {}), line: lines.length, reason: "head-mismatch" };
  }
  return { ok: true, file, verified: lines.length, ...(anchor ? { anchor } : {}), ...(head ? { head } : {}) };
}

export type AuditDirVerification = {
  ok: boolean;
  files: AuditChainVerification[];
  /** First failing file's result, when not ok. */
  broken?: AuditChainVerification;
  /** Head of the newest file. */
  head?: string;
};

export type VerifyAuditDirOptions = {
  /**
   * Required anchor of the oldest file. Default: genesis. Pass `"any"` when
   * older day files may have been pruned by retention.
   */
  firstAnchor?: string | "any";
  /** Required head of the newest file (detects tail truncation). */
  expectedHead?: string;
};

/**
 * Verifies every day file in an audit directory (`<root>/audit`) in order,
 * requiring each file to be anchored to the previous file's head.
 */
export async function verifyAuditDir(dir: string, options: VerifyAuditDirOptions = {}): Promise<AuditDirVerification> {
  const files = await listAuditDayFiles(dir);
  const results: AuditChainVerification[] = [];
  const firstAnchor = options.firstAnchor ?? AUDIT_CHAIN_GENESIS;
  let previousHead: string | undefined;
  for (let i = 0; i < files.length; i++) {
    const isFirstNonEmpty = previousHead === undefined;
    const anchor = isFirstNonEmpty ? (firstAnchor === "any" ? undefined : firstAnchor) : previousHead;
    const isLast = i === files.length - 1;
    const result = await verifyAuditChain(files[i]!, {
      ...(anchor !== undefined ? { anchor } : {}),
      ...(isLast && options.expectedHead !== undefined ? { expectedHead: options.expectedHead } : {}),
    });
    results.push(result);
    if (!result.ok) return { ok: false, files: results, broken: result };
    if (result.head) previousHead = result.head;
  }
  return { ok: true, files: results, ...(previousHead ? { head: previousHead } : {}) };
}
