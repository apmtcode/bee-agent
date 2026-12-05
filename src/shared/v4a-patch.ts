/**
 * V4A multi-file patches — the `*** Begin Patch` format emitted by codex,
 * cline and other coding agents. Port of hermes-agent `tools/patch_parser.py`.
 *
 *     *** Begin Patch
 *     *** Update File: src/app.ts
 *     *** Move to: src/main.ts          (optional rename while updating)
 *     @@ function greet @@               (optional context hint)
 *      context line
 *     -removed line
 *     +added line
 *     *** End of File                    (optional: hunk anchors at EOF)
 *     *** Add File: src/new.ts
 *     +content
 *     *** Delete File: src/old.ts
 *     *** Move File: a.ts -> b.ts
 *     *** End Patch
 *
 * Kept from hermes: tolerant markers (`***Begin Patch`, missing Begin), hunk
 * lines without a prefix read as context, `\ No newline` markers skipped,
 * hunk-less UPDATE / destination-less MOVE are parse errors, addition-only
 * hunks insert after a unique context hint (ambiguous hints refused), hunks
 * apply on the 9-strategy fuzzy chain, the hint narrows the search when the
 * whole-file match fails, and validate-before-write with "did you mean" hints.
 *
 * Beyond hermes:
 * - **One hunk engine.** Validation is a full in-memory simulation through a
 *   virtual overlay, so it cannot disagree with apply (hermes validated
 *   without the hint fallback, and appended at EOF on a missing hint during
 *   apply after refusing it during validation). Ops see earlier ops' effects:
 *   Add-then-Update works, Delete-then-Update is refused.
 * - **Net changes + rollback.** The plan collapses to one change per path;
 *   commit writes them in order and restores every touched file if any write
 *   fails, instead of "state may be inconsistent — run git diff".
 * - Codex directives: `*** Move to:` (rename during update) and
 *   `*** End of File` (hunk must match at the end of the file).
 * - Blank lines inside a hunk are kept as blank context (hermes dropped them,
 *   breaking the search block); CRLF patches are accepted.
 * - Path confinement (no absolute paths, no `..`), Add refuses to clobber an
 *   existing file unless `allowOverwrite`, a pre-commit `checkWrite` hook
 *   (FileSafetyPolicy in the Node adapter), and an ambiguous context hint
 *   is resolved only when exactly one occurrence yields a unique match.
 * - Node adapter keeps CRLF files CRLF and writes atomically (temp + rename).
 */

import fs from "node:fs";
import path from "node:path";

import type { FileSafetyPolicy } from "./file-safety.js";
import {
  formatNoMatchHint,
  fuzzyFindAndReplace,
  type FuzzyReplaceResult,
  type FuzzyStrategy,
} from "./fuzzy-match.js";
import { unifiedDiff } from "./unified-diff.js";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export type V4AOperationType = "add" | "update" | "delete" | "move";

export interface V4AHunkLine {
  prefix: " " | "-" | "+";
  content: string;
}

export interface V4AHunk {
  contextHint?: string;
  lines: V4AHunkLine[];
  /** `*** End of File`: the hunk must match (or append) at the end. */
  endOfFile?: boolean;
}

export interface V4AOperation {
  type: V4AOperationType;
  path: string;
  /** MOVE destination, or the `*** Move to:` target of an UPDATE. */
  newPath?: string;
  hunks: V4AHunk[];
}

export type V4AParseResult =
  | { ok: true; operations: V4AOperation[] }
  | { ok: false; error: string; errors: string[] };

/** Minimal file interface the planner and committer need. Paths are patch-relative. */
export interface V4AFileSystem {
  /** File content, or `undefined` when the file does not exist. */
  readFile(file: string): Promise<string | undefined>;
  writeFile(file: string, content: string): Promise<void>;
  deleteFile(file: string): Promise<void>;
  /** Pre-commit write check; return a reason to refuse the path. */
  checkWrite?(file: string): string | undefined;
}

export interface V4AHunkReport {
  contextHint?: string;
  /** Strategy that located the hunk; `"insert"` for addition-only hunks. */
  strategy: FuzzyStrategy | "insert";
  /** 1-based line in the content the hunk was applied to. */
  line: number;
  /** True when the whole-file search failed and the hint window resolved it. */
  viaHint: boolean;
}

export interface V4AFileChange {
  path: string;
  kind: "create" | "modify" | "delete";
  before: string | null;
  after: string | null;
  /** Set on the destination of a move. */
  movedFrom?: string;
  /** Set on the (deleted) source of a move. */
  movedTo?: string;
  hunks: V4AHunkReport[];
}

export interface V4APlanOptions {
  /** Last fuzzy strategy a hunk may use. Default `context_aware`. */
  maxStrategy?: FuzzyStrategy;
  /** Let Add File replace an existing file. Default false. */
  allowOverwrite?: boolean;
  /** Characters after a context hint searched when the whole-file match fails. Default 2000. */
  hintWindowChars?: number;
  /** Permit absolute / `..` paths (the file system is then responsible). Default false. */
  allowUnconfinedPaths?: boolean;
}

export type V4APlanResult =
  | { ok: true; changes: V4AFileChange[] }
  | { ok: false; errors: string[] };

export interface V4AApplyOptions extends V4APlanOptions {
  dryRun?: boolean;
}

export type V4AApplyResult =
  | {
      ok: true;
      dryRun: boolean;
      changes: V4AFileChange[];
      created: string[];
      modified: string[];
      deleted: string[];
      moved: Array<{ from: string; to: string }>;
      diff: string;
      additions: number;
      deletions: number;
    }
  | {
      ok: false;
      phase: "parse" | "validate" | "commit";
      error: string;
      errors: string[];
      /** Commit phase only: whether every already-written file was restored. */
      rolledBack?: boolean;
    };

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

const BEGIN_RE = /\*\*\*\s*Begin Patch/;
const END_RE = /\*\*\*\s*End Patch/;
const UPDATE_RE = /^\*\*\*\s*Update\s+File:\s*(.+)$/;
const ADD_RE = /^\*\*\*\s*Add\s+File:\s*(.+)$/;
const DELETE_RE = /^\*\*\*\s*Delete\s+File:\s*(.+)$/;
const MOVE_RE = /^\*\*\*\s*Move\s+File:\s*(.+?)\s*->\s*(.+)$/;
const MOVE_TO_RE = /^\*\*\*\s*Move\s+to:\s*(.+)$/;
const EOF_RE = /^\*\*\*\s*End\s+of\s+File\s*$/;
const HINT_RE = /^@@\s*(.+?)\s*@@/;

export function parseV4APatch(patchText: string): V4AParseResult {
  const lines = patchText.split(/\r?\n/);
  let start = -1;
  let end = lines.length;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]!;
    if (start === -1 && BEGIN_RE.test(line)) start = i;
    else if (END_RE.test(line)) {
      end = i;
      break;
    }
  }

  const operations: V4AOperation[] = [];
  let op: V4AOperation | undefined;
  let hunk: V4AHunk | undefined;
  const errors: string[] = [];

  const closeHunk = () => {
    if (hunk && op) {
      // Trailing blank lines are separators, not context.
      while (hunk.lines.length > 0) {
        const last = hunk.lines[hunk.lines.length - 1] as MarkedLine;
        if (last.prefix === " " && last.content === "" && !last.explicit) hunk.lines.pop();
        else break;
      }
      if (hunk.lines.length > 0 || hunk.endOfFile) op.hunks.push(stripMarks(hunk));
    }
    hunk = undefined;
  };
  const closeOp = () => {
    closeHunk();
    if (op) operations.push(op);
    op = undefined;
  };

  for (let i = start + 1; i < end; i++) {
    const line = lines[i]!;
    let m: RegExpMatchArray | null;
    if ((m = line.match(UPDATE_RE))) {
      closeOp();
      op = { type: "update", path: m[1]!.trim(), hunks: [] };
    } else if ((m = line.match(ADD_RE))) {
      closeOp();
      op = { type: "add", path: m[1]!.trim(), hunks: [] };
      hunk = { lines: [] };
    } else if ((m = line.match(DELETE_RE))) {
      closeOp();
      operations.push({ type: "delete", path: m[1]!.trim(), hunks: [] });
    } else if ((m = line.match(MOVE_RE))) {
      closeOp();
      operations.push({ type: "move", path: m[1]!.trim(), newPath: m[2]!.trim(), hunks: [] });
    } else if ((m = line.match(MOVE_TO_RE))) {
      if (op?.type === "update") op.newPath = m[1]!.trim();
      else errors.push(`"*** Move to:" outside an Update File section (line ${i + 1})`);
    } else if (EOF_RE.test(line)) {
      if (op) {
        hunk ??= { lines: [] };
        hunk.endOfFile = true;
        closeHunk();
      }
    } else if (line.startsWith("@@")) {
      if (op) {
        closeHunk();
        const hint = line.match(HINT_RE)?.[1];
        hunk = hint ? { contextHint: hint, lines: [] } : { lines: [] };
      }
    } else if (op) {
      hunk ??= { lines: [] };
      const lines = hunk.lines as MarkedLine[];
      if (line.startsWith("+")) lines.push({ prefix: "+", content: line.slice(1) });
      else if (line.startsWith("-")) lines.push({ prefix: "-", content: line.slice(1) });
      else if (line.startsWith(" ")) lines.push({ prefix: " ", content: line.slice(1), explicit: true });
      else if (line.startsWith("\\")) {
        // "\ No newline at end of file"
      } else if (op.type === "add") lines.push({ prefix: "+", content: line });
      else lines.push({ prefix: " ", content: line });
    }
  }
  closeOp();

  for (const o of operations) {
    if (!o.path) errors.push("Operation with empty file path");
    if (o.path.includes("\0") || o.newPath?.includes("\0")) errors.push(`${JSON.stringify(o.path)}: NUL byte in path`);
    if (o.type === "update" && o.hunks.length === 0) errors.push(`UPDATE ${JSON.stringify(o.path)}: no hunks found`);
    if (o.type === "move" && !o.newPath) {
      errors.push(`MOVE ${JSON.stringify(o.path)}: missing destination path (expected 'src -> dst')`);
    }
  }
  if (errors.length > 0) return { ok: false, error: "Parse error: " + errors.join("; "), errors };
  return { ok: true, operations };
}

type MarkedLine = V4AHunkLine & { explicit?: boolean };

function stripMarks(hunk: V4AHunk): V4AHunk {
  const out: V4AHunk = {
    lines: (hunk.lines as MarkedLine[]).map(({ prefix, content }) => ({ prefix, content })),
  };
  if (hunk.contextHint !== undefined) out.contextHint = hunk.contextHint;
  if (hunk.endOfFile) out.endOfFile = true;
  return out;
}

// ---------------------------------------------------------------------------
// Hunk engine (pure)
// ---------------------------------------------------------------------------

export function countOccurrences(text: string, pattern: string): number {
  if (!pattern) return 0;
  let count = 0;
  for (let pos = text.indexOf(pattern); pos !== -1; pos = text.indexOf(pattern, pos + 1)) count++;
  return count;
}

function occurrences(text: string, pattern: string): number[] {
  const out: number[] = [];
  for (let pos = text.indexOf(pattern); pos !== -1; pos = text.indexOf(pattern, pos + 1)) out.push(pos);
  return out;
}

function lineAt(text: string, offset: number): number {
  let line = 1;
  for (let i = 0; i < offset; i++) if (text.charCodeAt(i) === 10) line++;
  return line;
}

function lineStart(text: string, offset: number): number {
  return text.lastIndexOf("\n", offset - 1) + 1;
}

function appendAtEnd(content: string, insert: string): string {
  const trimmed = content.replace(/\n+$/, "");
  return trimmed === "" ? insert + "\n" : trimmed + "\n" + insert + "\n";
}

export type V4AHunksResult =
  | { ok: true; content: string; reports: V4AHunkReport[] }
  | { ok: false; error: string; hunkIndex: number };

/** Apply hunks in order to `content`. Pure; used for validation and apply alike. */
export function applyV4AHunks(
  content: string,
  hunks: readonly V4AHunk[],
  options: Pick<V4APlanOptions, "maxStrategy" | "hintWindowChars"> = {},
): V4AHunksResult {
  const maxStrategy = options.maxStrategy;
  const windowChars = Math.max(0, options.hintWindowChars ?? 2000);
  const reports: V4AHunkReport[] = [];
  let current = content;

  for (let h = 0; h < hunks.length; h++) {
    const hunk = hunks[h]!;
    const label = hunk.contextHint ? `'${hunk.contextHint}'` : `#${h + 1}`;
    const fail = (error: string): V4AHunksResult => ({ ok: false, error: `hunk ${label}: ${error}`, hunkIndex: h });
    const search = hunk.lines.filter((l) => l.prefix !== "+").map((l) => l.content);
    const replace = hunk.lines.filter((l) => l.prefix !== "-").map((l) => l.content);
    const base = hunk.contextHint === undefined ? {} : { contextHint: hunk.contextHint };

    if (search.length === 0) {
      if (replace.length === 0) continue; // bare `*** End of File`
      const insert = replace.join("\n");
      if (hunk.endOfFile || hunk.contextHint === undefined) {
        current = appendAtEnd(current, insert);
        reports.push({ ...base, strategy: "insert", line: lineAt(current, current.length - insert.length - 1), viaHint: false });
        continue;
      }
      const hits = occurrences(current, hunk.contextHint);
      if (hits.length === 0) return fail("context hint not found for addition-only hunk");
      if (hits.length > 1) {
        return fail(`context hint is ambiguous (${hits.length} occurrences) — provide a more unique hint`);
      }
      const eol = current.indexOf("\n", hits[0]!);
      const at = eol === -1 ? current.length : eol + 1;
      const prefix = eol === -1 ? current + "\n" : current.slice(0, at);
      current = prefix + insert + "\n" + current.slice(at);
      reports.push({ ...base, strategy: "insert", line: lineAt(current, prefix.length), viaHint: true });
      continue;
    }

    const pattern = search.join("\n");
    const replacement = replace.join("\n");

    if (hunk.endOfFile) {
      // Window = the last `search.length` lines (ignoring one trailing newline).
      const body = current.endsWith("\n") ? current.slice(0, -1) : current;
      const bodyLines = body.split("\n");
      const keep = Math.min(search.length, bodyLines.length);
      const from = bodyLines.slice(0, bodyLines.length - keep).reduce((n, l) => n + l.length + 1, 0);
      const tail = current.slice(from);
      const r = fuzzyFindAndReplace(tail, pattern, replacement, { maxStrategy });
      if (!r.ok) return fail(`does not match the end of the file — ${r.error}${formatNoMatchHint(r, pattern, current)}`);
      current = current.slice(0, from) + r.content;
      reports.push({ ...base, strategy: r.strategy, line: lineAt(current, from) + r.matches[0]!.startLine - 1, viaHint: false });
      continue;
    }

    const whole = fuzzyFindAndReplace(current, pattern, replacement, { maxStrategy });
    if (whole.ok) {
      current = whole.content;
      reports.push({ ...base, strategy: whole.strategy, line: whole.matches[0]!.startLine, viaHint: false });
      continue;
    }
    if (whole.errorKind === "identical") return fail("hunk makes no change (no + or - lines)");
    if (whole.errorKind === "escape_drift" || hunk.contextHint === undefined) {
      return fail(whole.error + formatNoMatchHint(whole, pattern, current));
    }

    // Narrow to a window starting at each hint occurrence's line.
    const resolved: Array<{ from: number; to: number; r: Extract<FuzzyReplaceResult, { ok: true }> }> = [];
    for (const pos of occurrences(current, hunk.contextHint)) {
      const from = lineStart(current, pos);
      const to = Math.min(current.length, pos + hunk.contextHint.length + windowChars);
      const r = fuzzyFindAndReplace(current.slice(from, to), pattern, replacement, { maxStrategy });
      if (r.ok) resolved.push({ from, to, r });
    }
    if (resolved.length === 1) {
      const { from, to, r } = resolved[0]!;
      current = current.slice(0, from) + r.content + current.slice(to);
      reports.push({ ...base, strategy: r.strategy, line: lineAt(current, from) + r.matches[0]!.startLine - 1, viaHint: true });
      continue;
    }
    if (resolved.length > 1) {
      return fail(`matches after ${resolved.length} occurrences of the context hint — make the hint or context more specific`);
    }
    return fail(whole.error + formatNoMatchHint(whole, pattern, current));
  }
  return { ok: true, content: current, reports };
}

// ---------------------------------------------------------------------------
// Planning (validate everything in memory)
// ---------------------------------------------------------------------------

/** Normalize a patch path; `undefined` when it escapes the patch root. */
export function normalizePatchPath(file: string): string | undefined {
  const p = file.trim().replace(/\\/g, "/");
  if (!p || p.includes("\0")) return undefined;
  if (p.startsWith("/") || /^[A-Za-z]:\//.test(p)) return undefined;
  const norm = path.posix.normalize(p);
  if (norm === "." || norm === ".." || norm.startsWith("../")) return undefined;
  return norm;
}

export async function planV4APatch(
  operations: readonly V4AOperation[],
  files: V4AFileSystem,
  options: V4APlanOptions = {},
): Promise<V4APlanResult> {
  const errors: string[] = [];
  const original = new Map<string, string | null>();
  const overlay = new Map<string, string | null>();
  const order: string[] = [];
  const reports = new Map<string, V4AHunkReport[]>();
  const movedFrom = new Map<string, string>();
  const movedTo = new Map<string, string>();

  const resolve = (raw: string): string | undefined => {
    if (options.allowUnconfinedPaths) return raw.trim();
    const norm = normalizePatchPath(raw);
    if (norm === undefined) errors.push(`${raw}: path escapes the patch root (absolute or '..')`);
    return norm;
  };
  const read = async (file: string): Promise<string | null | Error> => {
    if (overlay.has(file)) return overlay.get(file)!;
    try {
      const content = (await files.readFile(file)) ?? null;
      original.set(file, content);
      overlay.set(file, content);
      order.push(file);
      return content;
    } catch (error) {
      return error instanceof Error ? error : new Error(String(error));
    }
  };
  const set = (file: string, content: string | null) => {
    overlay.set(file, content);
  };
  const runHunks = (file: string, content: string, hunks: V4AHunk[]): string | undefined => {
    const r = applyV4AHunks(content, hunks, options);
    if (!r.ok) {
      errors.push(`${file}: ${r.error}`);
      return undefined;
    }
    reports.set(file, [...(reports.get(file) ?? []), ...r.reports]);
    return r.content;
  };
  const moveFile = async (from: string, to: string, content: string): Promise<boolean> => {
    if (from === to) {
      errors.push(`${from}: move source and destination are the same`);
      return false;
    }
    const dest = await read(to);
    if (dest instanceof Error) {
      errors.push(`${to}: ${dest.message}`);
      return false;
    }
    if (dest !== null) {
      errors.push(`${to}: destination already exists — move would overwrite`);
      return false;
    }
    set(from, null);
    set(to, content);
    const origin = movedFrom.get(from) ?? from;
    movedFrom.delete(from);
    movedFrom.set(to, origin);
    movedTo.set(origin, to);
    return true;
  };

  for (const op of operations) {
    const file = resolve(op.path);
    const dest = op.newPath === undefined ? undefined : resolve(op.newPath);
    if (file === undefined || (op.newPath !== undefined && dest === undefined)) continue;
    const current = await read(file);
    if (current instanceof Error) {
      errors.push(`${file}: ${current.message}`);
      continue;
    }

    if (op.type === "add") {
      if (current !== null && !options.allowOverwrite) {
        errors.push(`${file}: already exists — Add File would overwrite it (use Update File)`);
        continue;
      }
      const body = op.hunks.flatMap((h) => h.lines.filter((l) => l.prefix === "+").map((l) => l.content));
      set(file, body.length === 0 ? "" : body.join("\n") + "\n");
    } else if (op.type === "delete") {
      if (current === null) errors.push(`${file}: file not found for deletion`);
      else set(file, null);
    } else if (op.type === "move") {
      if (current === null) errors.push(`${file}: source file not found for move`);
      else await moveFile(file, dest!, current);
    } else {
      if (current === null) {
        errors.push(`${file}: file not found for update`);
        continue;
      }
      const next = runHunks(file, current, op.hunks);
      if (next === undefined) continue;
      set(file, next);
      if (dest !== undefined) {
        if (await moveFile(file, dest, next)) {
          reports.set(dest, reports.get(file) ?? []);
          reports.delete(file);
        }
      }
    }
  }

  const changes: V4AFileChange[] = [];
  for (const file of order) {
    const before = original.get(file) ?? null;
    const after = overlay.get(file) ?? null;
    if (before === after) continue;
    const kind = before === null ? "create" : after === null ? "delete" : "modify";
    const change: V4AFileChange = { path: file, kind, before, after, hunks: reports.get(file) ?? [] };
    const from = movedFrom.get(file);
    if (from !== undefined && from !== file) change.movedFrom = from;
    const to = movedTo.get(file);
    if (to !== undefined && kind === "delete") change.movedTo = to;
    const denied = files.checkWrite?.(file);
    if (denied) errors.push(`${file}: ${denied}`);
    changes.push(change);
  }

  if (errors.length > 0) return { ok: false, errors };
  return { ok: true, changes };
}

// ---------------------------------------------------------------------------
// Apply (validate, then commit with rollback)
// ---------------------------------------------------------------------------

function renderDiff(changes: readonly V4AFileChange[]): { text: string; additions: number; deletions: number } {
  const byPath = new Map(changes.map((c) => [c.path, c]));
  const parts: string[] = [];
  let additions = 0;
  let deletions = 0;
  for (const c of changes) {
    if (c.movedTo !== undefined && byPath.has(c.movedTo)) continue; // shown on the destination
    if (c.movedFrom !== undefined) {
      const source = byPath.get(c.movedFrom);
      const d = unifiedDiff(source?.before ?? "", c.after ?? "", { oldPath: `a/${c.movedFrom}`, newPath: `b/${c.path}` });
      parts.push(`# Moved: ${c.movedFrom} -> ${c.path}` + (d.text ? "\n" + d.text.replace(/\n$/, "") : ""));
      additions += d.additions;
      deletions += d.deletions;
      continue;
    }
    const d = unifiedDiff(c.before ?? "", c.after ?? "", {
      oldPath: c.before === null ? "/dev/null" : `a/${c.path}`,
      newPath: c.after === null ? "/dev/null" : `b/${c.path}`,
    });
    additions += d.additions;
    deletions += d.deletions;
    if (d.text) parts.push(d.text.replace(/\n$/, ""));
    else if (c.kind === "delete") parts.push(`# Deleted: ${c.path}`);
    else if (c.kind === "create") parts.push(`# Created (empty): ${c.path}`);
  }
  return { text: parts.join("\n"), additions, deletions };
}

function bullet(errors: readonly string[]): string {
  return errors.map((e) => `  • ${e}`).join("\n");
}

export async function applyV4APatch(
  patch: string | readonly V4AOperation[],
  files: V4AFileSystem,
  options: V4AApplyOptions = {},
): Promise<V4AApplyResult> {
  let operations: readonly V4AOperation[];
  if (typeof patch === "string") {
    const parsed = parseV4APatch(patch);
    if (!parsed.ok) return { ok: false, phase: "parse", error: parsed.error, errors: parsed.errors };
    operations = parsed.operations;
  } else operations = patch;

  const plan = await planV4APatch(operations, files, options);
  if (!plan.ok) {
    return {
      ok: false,
      phase: "validate",
      error: "Patch validation failed (no files were modified):\n" + bullet(plan.errors),
      errors: plan.errors,
    };
  }

  const dryRun = options.dryRun ?? false;
  if (!dryRun) {
    const done: V4AFileChange[] = [];
    for (const change of plan.changes) {
      try {
        if (change.after === null) await files.deleteFile(change.path);
        else await files.writeFile(change.path, change.after);
        done.push(change);
      } catch (error) {
        const message = `${change.path}: ${error instanceof Error ? error.message : String(error)}`;
        const restoreErrors: string[] = [];
        for (const prior of done.reverse()) {
          try {
            if (prior.before === null) await files.deleteFile(prior.path);
            else await files.writeFile(prior.path, prior.before);
          } catch (restoreError) {
            restoreErrors.push(
              `${prior.path}: rollback failed — ${restoreError instanceof Error ? restoreError.message : String(restoreError)}`,
            );
          }
        }
        const rolledBack = restoreErrors.length === 0;
        const errors = [message, ...restoreErrors];
        return {
          ok: false,
          phase: "commit",
          rolledBack,
          errors,
          error:
            (rolledBack
              ? "Patch commit failed; every written file was restored:\n"
              : "Patch commit failed and rollback was incomplete — inspect with `git diff`:\n") + bullet(errors),
        };
      }
    }
  }

  const diff = renderDiff(plan.changes);
  const moved = plan.changes
    .filter((c) => c.movedFrom !== undefined)
    .map((c) => ({ from: c.movedFrom!, to: c.path }));
  const movedPaths = new Set(moved.flatMap((m) => [m.from, m.to]));
  return {
    ok: true,
    dryRun,
    changes: plan.changes,
    created: plan.changes.filter((c) => c.kind === "create" && !movedPaths.has(c.path)).map((c) => c.path),
    modified: plan.changes.filter((c) => c.kind === "modify").map((c) => c.path),
    deleted: plan.changes.filter((c) => c.kind === "delete" && !movedPaths.has(c.path)).map((c) => c.path),
    moved,
    diff: diff.text,
    additions: diff.additions,
    deletions: diff.deletions,
  };
}

export function describeV4AResult(result: V4AApplyResult): string {
  if (!result.ok) return result.error;
  const parts: string[] = [];
  if (result.created.length) parts.push(`created ${result.created.join(", ")}`);
  if (result.modified.length) parts.push(`modified ${result.modified.join(", ")}`);
  if (result.deleted.length) parts.push(`deleted ${result.deleted.join(", ")}`);
  if (result.moved.length) parts.push(`moved ${result.moved.map((m) => `${m.from} -> ${m.to}`).join(", ")}`);
  const head = `${result.dryRun ? "Dry run: would have " : "Patch applied: "}${parts.join("; ") || "no changes"}`;
  return `${head} (+${result.additions} -${result.deletions})`;
}

// ---------------------------------------------------------------------------
// File-system adapters
// ---------------------------------------------------------------------------

/** In-memory file system (tests, previews). `files` is mutated by commits. */
export function createMemoryV4AFileSystem(initial: Record<string, string> = {}): V4AFileSystem & {
  files: Map<string, string>;
} {
  const files = new Map(Object.entries(initial));
  return {
    files,
    async readFile(file) {
      return files.get(file);
    },
    async writeFile(file, content) {
      files.set(file, content);
    },
    async deleteFile(file) {
      files.delete(file);
    },
  };
}

export interface NodeV4AFileSystemOptions {
  /** Checked for every read and every written/deleted path. */
  safety?: FileSafetyPolicy;
  /** Mode for newly created files. Default 0o644. */
  createMode?: number;
}

let tempCounter = 0;

/**
 * Real file system rooted at `root`. CRLF files are presented to the hunk
 * engine as LF and written back as CRLF; writes are atomic (temp + rename)
 * and keep the existing file mode.
 */
export function createNodeV4AFileSystem(root: string, options: NodeV4AFileSystemOptions = {}): V4AFileSystem {
  const base = path.resolve(root);
  const crlf = new Set<string>();
  const abs = (file: string) => path.resolve(base, file);
  const guard = (op: "read" | "write", file: string) => {
    const verdict = options.safety?.check(op, abs(file));
    if (verdict && !verdict.allowed) throw new Error(verdict.message ?? `${op} denied`);
  };
  return {
    async readFile(file) {
      guard("read", file);
      let raw: string;
      try {
        const stat = await fs.promises.stat(abs(file));
        if (stat.isDirectory()) throw new Error("is a directory");
        raw = await fs.promises.readFile(abs(file), "utf8");
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
        throw error;
      }
      if (raw.includes("\r\n")) {
        crlf.add(file);
        return raw.replace(/\r\n/g, "\n");
      }
      return raw;
    },
    async writeFile(file, content) {
      guard("write", file);
      const target = abs(file);
      await fs.promises.mkdir(path.dirname(target), { recursive: true });
      let mode = options.createMode ?? 0o644;
      try {
        mode = (await fs.promises.stat(target)).mode & 0o7777;
      } catch {
        // new file
      }
      const data = crlf.has(file) ? content.replace(/\r?\n/g, "\r\n") : content;
      tempCounter += 1;
      const temp = path.join(path.dirname(target), `.${path.basename(target)}.${process.pid}.${tempCounter}.bee-patch.tmp`);
      try {
        await fs.promises.writeFile(temp, data, { mode });
        await fs.promises.chmod(temp, mode);
        await fs.promises.rename(temp, target);
      } catch (error) {
        await fs.promises.rm(temp, { force: true });
        throw error;
      }
    },
    async deleteFile(file) {
      guard("write", file);
      await fs.promises.rm(abs(file));
    },
    checkWrite(file) {
      const verdict = options.safety?.check("write", abs(file));
      return verdict && !verdict.allowed ? (verdict.message ?? "write denied by file-safety policy") : undefined;
    },
  };
}
