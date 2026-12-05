/**
 * `file.edit` / `file.multiEdit` — a safe, fuzzy, atomic file-edit tool.
 *
 * Capability port of claude-code's `FileEditTool` (+ MultiEdit) built on
 * bee-agent's `applyFuzzyEdits`-style strategy chain (hermes `fuzzy_match`):
 *
 *   read-before-edit → FileSafetyPolicy (read + write) → size / notebook /
 *   binary guards → staleness check → ordered fuzzy edits (all-or-nothing) →
 *   atomic same-directory write (mode, BOM, encoding and CRLF preserved) →
 *   unified diff + per-edit strategy and line ranges.
 *
 * Behaviour carried over from claude-code:
 *   - edits require a prior full read of the file (`FileReadTracker`), and
 *     are refused when the file changed on disk since that read;
 *   - empty `oldString` on a missing file creates it; on a non-empty file it
 *     is refused ("file already exists");
 *   - `.ipynb` is refused (needs a notebook-aware editor);
 *   - files above `maxFileBytes` are refused;
 *   - a missing file gets a "did you mean" sibling suggestion.
 *
 * bee-agent additions:
 *   - staleness is judged by content hash, not mtime, so a touch / sync that
 *     doesn't change bytes never blocks an edit, and a same-mtime rewrite
 *     never slips through; it is re-checked right before the rename;
 *   - `maxStrategy` defaults to `unicode_normalized` (no similarity-based
 *     matching) for unattended runs; callers can opt into the full chain;
 *   - not-found failures carry a "did you mean" nearest-lines hint computed
 *     against the content the failing edit actually saw;
 *   - `dryRun` returns the diff without touching disk;
 *   - binary files (NUL in the first 8 KiB) are refused.
 */
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";

import type { EditJournal } from "./edit-journal.js";
import { FileSafetyPolicy } from "./file-safety.js";
import {
  findClosestLines,
  fuzzyFindAndReplace,
  type FuzzyEdit,
  type FuzzyMatchSpan,
  type FuzzyReplaceErrorKind,
  type FuzzyStrategy,
} from "./fuzzy-match.js";
import { unifiedDiff } from "./unified-diff.js";

export const DEFAULT_MAX_EDIT_FILE_BYTES = 16 * 1024 * 1024;
export const DEFAULT_UNATTENDED_MAX_STRATEGY: FuzzyStrategy = "unicode_normalized";

export function sha256Text(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

// ---------------------------------------------------------------------------
// Read tracking
// ---------------------------------------------------------------------------

export interface FileReadRecord {
  /** sha256 of the decoded, LF-normalized content the model saw. */
  sha256: string;
  /** True when the model saw only part of the file (offset/limit). */
  partial: boolean;
  readAt: number;
}

/**
 * Remembers which files the model has read (and what it saw), so edits can
 * require a prior full read and detect concurrent modification.
 */
export class FileReadTracker {
  private readonly records = new Map<string, FileReadRecord>();

  constructor(private readonly now: () => number = Date.now) {}

  /** Record that `absolutePath` was read with the given (decoded) content. */
  recordRead(absolutePath: string, content: string, options: { partial?: boolean } = {}): FileReadRecord {
    const record: FileReadRecord = {
      sha256: sha256Text(normalizeNewlines(content)),
      partial: options.partial ?? false,
      readAt: this.now(),
    };
    this.records.set(path.resolve(absolutePath), record);
    return record;
  }

  get(absolutePath: string): FileReadRecord | undefined {
    return this.records.get(path.resolve(absolutePath));
  }

  forget(absolutePath: string): void {
    this.records.delete(path.resolve(absolutePath));
  }

  get size(): number {
    return this.records.size;
  }
}

// ---------------------------------------------------------------------------
// Encoding helpers
// ---------------------------------------------------------------------------

export interface DecodedFile {
  content: string;
  encoding: "utf8" | "utf16le";
  bom: boolean;
  lineEnding: "\n" | "\r\n";
}

function normalizeNewlines(text: string): string {
  return text.replace(/\r\n/g, "\n");
}

export function decodeFileBuffer(buffer: Buffer): DecodedFile {
  let encoding: DecodedFile["encoding"] = "utf8";
  let bom = false;
  let raw: string;
  if (buffer.length >= 2 && buffer[0] === 0xff && buffer[1] === 0xfe) {
    encoding = "utf16le";
    bom = true;
    raw = buffer.subarray(2).toString("utf16le");
  } else if (buffer.length >= 3 && buffer[0] === 0xef && buffer[1] === 0xbb && buffer[2] === 0xbf) {
    bom = true;
    raw = buffer.subarray(3).toString("utf8");
  } else {
    raw = buffer.toString("utf8");
  }
  const crlf = (raw.match(/\r\n/g) ?? []).length;
  const lf = (raw.match(/\n/g) ?? []).length - crlf;
  return { content: normalizeNewlines(raw), encoding, bom, lineEnding: crlf > lf ? "\r\n" : "\n" };
}

export function encodeFileContent(content: string, format: Omit<DecodedFile, "content">): Buffer {
  const text = format.lineEnding === "\r\n" ? content.replace(/\n/g, "\r\n") : content;
  const body = Buffer.from(text, format.encoding);
  if (!format.bom) return body;
  const bom = format.encoding === "utf16le" ? Buffer.from([0xff, 0xfe]) : Buffer.from([0xef, 0xbb, 0xbf]);
  return Buffer.concat([bom, body]);
}

function looksBinary(buffer: Buffer): boolean {
  if (buffer.length >= 2 && buffer[0] === 0xff && buffer[1] === 0xfe) return false;
  return buffer.subarray(0, 8192).includes(0);
}

// ---------------------------------------------------------------------------
// Editor
// ---------------------------------------------------------------------------

export type FileEditErrorKind =
  | FuzzyReplaceErrorKind
  | "no_edits"
  | "denied"
  | "not_read"
  | "stale"
  | "file_not_found"
  | "file_exists"
  | "notebook"
  | "too_large"
  | "binary"
  | "is_directory";

export interface FileEditRequest {
  path: string;
  edits: readonly FuzzyEdit[];
  /** Last fuzzy strategy allowed. Defaults to the editor's `maxStrategy`. */
  maxStrategy?: FuzzyStrategy;
  /** Bypass soft (sandbox-mirror) file-safety guards after user direction. */
  allowSoft?: boolean;
  /** Compute the result and diff but do not write. */
  dryRun?: boolean;
}

export interface AppliedFileEdit {
  strategy: FuzzyStrategy;
  matchCount: number;
  /** Line ranges in the content this edit was applied to. */
  matches: Array<Pick<FuzzyMatchSpan, "startLine" | "endLine">>;
}

export type FileEditResult =
  | {
      ok: true;
      path: string;
      created: boolean;
      dryRun: boolean;
      applied: AppliedFileEdit[];
      /** True when any edit needed a non-exact strategy. */
      fuzzy: boolean;
      diff: string;
      additions: number;
      deletions: number;
      sha256Before: string | null;
      sha256After: string;
      /** Journal entry id when an `EditJournal` recorded the write (enables `file.undo`). */
      journalId?: string;
    }
  | {
      ok: false;
      path: string;
      errorKind: FileEditErrorKind;
      error: string;
      /** Index of the failing edit for match failures. */
      failedIndex?: number;
    };

export interface FileEditorOptions {
  policy?: FileSafetyPolicy;
  /** When set, edits require a prior full read recorded here. */
  tracker?: FileReadTracker;
  /** Base for relative paths. Default `process.cwd()`. */
  cwd?: string;
  maxStrategy?: FuzzyStrategy;
  maxFileBytes?: number;
  /** Mode for newly created files. Default 0o644. */
  createMode?: number;
  /** When set, every successful write is journaled for `file.undo` / `file.history`. */
  journal?: EditJournal;
  /** Tag journal entries with this run/session id. */
  runId?: string;
}

let tempCounter = 0;

export class FileEditor {
  private readonly policy: FileSafetyPolicy;
  private readonly cwd: string;
  private readonly maxStrategy: FuzzyStrategy;
  private readonly maxFileBytes: number;

  constructor(private readonly options: FileEditorOptions = {}) {
    this.cwd = path.resolve(options.cwd ?? process.cwd());
    this.policy = options.policy ?? new FileSafetyPolicy({ cwd: this.cwd });
    this.maxStrategy = options.maxStrategy ?? DEFAULT_UNATTENDED_MAX_STRATEGY;
    this.maxFileBytes = options.maxFileBytes ?? DEFAULT_MAX_EDIT_FILE_BYTES;
  }

  /** Read a file for the model and record it in the tracker. */
  async read(target: string): Promise<{ path: string; content: string }> {
    const absolute = path.resolve(this.cwd, target);
    const verdict = this.policy.check("read", absolute);
    if (!verdict.allowed) throw new Error(verdict.message ?? `Read denied: ${target}`);
    const decoded = decodeFileBuffer(await fs.promises.readFile(absolute));
    this.options.tracker?.recordRead(absolute, decoded.content);
    return { path: absolute, content: decoded.content };
  }

  async edit(request: FileEditRequest): Promise<FileEditResult> {
    const absolute = path.resolve(this.cwd, request.path);
    const fail = (errorKind: FileEditErrorKind, error: string, failedIndex?: number): FileEditResult => ({
      ok: false,
      path: absolute,
      errorKind,
      error,
      ...(failedIndex === undefined ? {} : { failedIndex }),
    });

    if (request.edits.length === 0) return fail("no_edits", "No edits provided.");

    for (const op of ["read", "write"] as const) {
      const verdict = this.policy.check(op, absolute, { allowSoft: request.allowSoft });
      if (!verdict.allowed) return fail("denied", verdict.message ?? `${op} denied: ${request.path}`);
    }
    if (absolute.toLowerCase().endsWith(".ipynb")) {
      return fail("notebook", "File is a Jupyter Notebook; use a notebook-aware editor instead.");
    }

    const loaded = await this.load(absolute);
    if (loaded.kind === "error") return fail(loaded.errorKind, loaded.error);

    // ---- creation path -------------------------------------------------
    if (loaded.kind === "missing") {
      const [first] = request.edits;
      if (request.edits.length !== 1 || first!.oldString !== "") {
        const suggestion = await suggestSibling(absolute);
        return fail(
          "file_not_found",
          `File does not exist: ${absolute}.${suggestion ? ` Did you mean ${suggestion}?` : ""}`,
        );
      }
      const content = first!.newString;
      return this.finish(absolute, request, null, content, [
        { strategy: "exact", matchCount: 1, matches: [] },
      ], { encoding: "utf8", bom: false, lineEnding: "\n" }, null);
    }

    const { decoded, mode } = loaded;
    const before = decoded.content;

    // ---- read-before-edit / staleness ---------------------------------
    const tracker = this.options.tracker;
    if (tracker) {
      const record = tracker.get(absolute);
      if (!record || record.partial) {
        return fail("not_read", "File has not been read yet (or only partially). Read it fully before editing it.");
      }
      if (record.sha256 !== sha256Text(before)) {
        return fail(
          "stale",
          "File has been modified since it was read, either by the user or by a linter. Read it again before editing it.",
        );
      }
    }

    // ---- empty file fill ------------------------------------------------
    if (request.edits.length === 1 && request.edits[0]!.oldString === "") {
      if (before.trim() !== "") {
        return fail("file_exists", "Cannot create file: it already exists and is not empty. Provide an oldString.");
      }
      return this.finish(absolute, request, before, request.edits[0]!.newString, [
        { strategy: "exact", matchCount: 1, matches: [] },
      ], decoded, mode);
    }

    // ---- ordered fuzzy edits (all-or-nothing) ---------------------------
    const maxStrategy = request.maxStrategy ?? this.maxStrategy;
    let current = before;
    const applied: AppliedFileEdit[] = [];
    for (let i = 0; i < request.edits.length; i++) {
      const edit = request.edits[i]!;
      const result = fuzzyFindAndReplace(current, edit.oldString, edit.newString, {
        replaceAll: edit.replaceAll,
        maxStrategy,
      });
      if (!result.ok) {
        const label = request.edits.length > 1 ? `edit ${i + 1}/${request.edits.length}: ` : "";
        let message = `${label}${result.error}`;
        if (result.errorKind === "not_found") {
          const hint = findClosestLines(edit.oldString, current);
          if (hint) message += `\n\nDid you mean one of these sections?\n${hint}`;
        }
        return fail(result.errorKind, message, i);
      }
      current = result.content;
      applied.push({
        strategy: result.strategy,
        matchCount: result.matchCount,
        matches: result.matches.map(({ startLine, endLine }) => ({ startLine, endLine })),
      });
    }
    if (current === before) {
      return fail("identical", "The edits produced no change to the file.");
    }
    return this.finish(absolute, request, before, current, applied, decoded, mode);
  }

  private async finish(
    absolute: string,
    request: FileEditRequest,
    before: string | null,
    after: string,
    applied: AppliedFileEdit[],
    format: Omit<DecodedFile, "content">,
    mode: number | null,
  ): Promise<FileEditResult> {
    const rel = path.relative(this.cwd, absolute) || path.basename(absolute);
    const relPosix = rel.split(path.sep).join("/");
    const diff = unifiedDiff(before ?? "", after, {
      oldPath: before === null ? "/dev/null" : `a/${relPosix}`,
      newPath: `b/${relPosix}`,
    });
    const sha256Before = before === null ? null : sha256Text(before);
    const sha256After = sha256Text(after);
    const dryRun = request.dryRun ?? false;
    let journalId: string | undefined;

    if (!dryRun) {
      // Narrow the race window: re-verify the on-disk content right before
      // the rename. Nothing async may sit between this check and the rename
      // except the temp-file write itself.
      const latest = await this.load(absolute);
      const latestSha = latest.kind === "ok" ? sha256Text(latest.decoded.content) : null;
      if (latest.kind === "error" || latestSha !== sha256Before) {
        return {
          ok: false,
          path: absolute,
          errorKind: "stale",
          error: "File changed on disk while the edit was being prepared. Read it again before editing it.",
        };
      }
      await fs.promises.mkdir(path.dirname(absolute), { recursive: true });
      tempCounter += 1;
      const temp = path.join(
        path.dirname(absolute),
        `.${path.basename(absolute)}.${process.pid}.${tempCounter}.bee-edit.tmp`,
      );
      try {
        await fs.promises.writeFile(temp, encodeFileContent(after, format), {
          mode: mode ?? this.options.createMode ?? 0o644,
        });
        if (mode !== null) await fs.promises.chmod(temp, mode);
        await fs.promises.rename(temp, absolute);
      } catch (error) {
        await fs.promises.rm(temp, { force: true });
        throw error;
      }
      this.options.tracker?.recordRead(absolute, after);
      if (this.options.journal) {
        const entry = await this.options.journal.record({
          path: absolute,
          before,
          after,
          source: "file.edit",
          format,
          mode: mode ?? this.options.createMode ?? 0o644,
          ...(this.options.runId ? { runId: this.options.runId } : {}),
        });
        if (entry) journalId = entry.id;
      }
    }

    return {
      ok: true,
      path: absolute,
      created: before === null,
      dryRun,
      applied,
      fuzzy: applied.some((a) => a.strategy !== "exact"),
      diff: diff.text,
      additions: diff.additions,
      deletions: diff.deletions,
      sha256Before,
      sha256After,
      ...(journalId ? { journalId } : {}),
    };
  }

  private async load(
    absolute: string,
  ): Promise<
    | { kind: "ok"; decoded: DecodedFile; mode: number }
    | { kind: "missing" }
    | { kind: "error"; errorKind: FileEditErrorKind; error: string }
  > {
    let stat: fs.Stats;
    try {
      stat = await fs.promises.stat(absolute);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return { kind: "missing" };
      throw error;
    }
    if (stat.isDirectory()) return { kind: "error", errorKind: "is_directory", error: `${absolute} is a directory.` };
    if (stat.size > this.maxFileBytes) {
      return {
        kind: "error",
        errorKind: "too_large",
        error: `File is too large to edit (${stat.size} bytes; limit ${this.maxFileBytes}).`,
      };
    }
    const buffer = await fs.promises.readFile(absolute);
    if (looksBinary(buffer)) return { kind: "error", errorKind: "binary", error: `${absolute} looks like a binary file.` };
    return { kind: "ok", decoded: decodeFileBuffer(buffer), mode: stat.mode & 0o7777 };
  }
}

/** A sibling with the same stem but a different extension, if one exists. */
async function suggestSibling(absolute: string): Promise<string | undefined> {
  const dir = path.dirname(absolute);
  const stem = path.basename(absolute, path.extname(absolute));
  try {
    const entries = await fs.promises.readdir(dir);
    const match = entries
      .filter((name) => name !== path.basename(absolute) && path.basename(name, path.extname(name)) === stem)
      .sort()[0];
    return match ? path.join(dir, match) : undefined;
  } catch {
    return undefined;
  }
}

/** Model-facing one-paragraph summary of an edit outcome. */
export function describeFileEdit(result: FileEditResult): string {
  if (!result.ok) return `Edit failed (${result.errorKind}): ${result.error}`;
  const verb = result.dryRun ? "Would update" : result.created ? "Created" : "Updated";
  const strategies = [...new Set(result.applied.map((a) => a.strategy))];
  const lines = result.applied
    .flatMap((a) => a.matches)
    .map((m) => (m.startLine === m.endLine ? `${m.startLine}` : `${m.startLine}-${m.endLine}`));
  const parts = [
    `${verb} ${result.path} (+${result.additions} -${result.deletions}, ${result.applied.length} edit${result.applied.length === 1 ? "" : "s"})`,
  ];
  if (lines.length > 0) parts.push(`lines ${lines.join(", ")}`);
  if (result.fuzzy) parts.push(`fuzzy match via ${strategies.join(", ")}; re-read the file to confirm the result`);
  return parts.join("; ") + ".";
}
