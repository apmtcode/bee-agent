/**
 * Control-plane facade for bee-agent's file-editing stack. The operator server
 * routes every `file.*` RPC here, so model-facing tools (read, fuzzy edit,
 * V4A multi-file patch, verifiable undo/redo) become reachable over the same
 * transport as everything else.
 *
 *   file.read        → decoded content (+ optional offset/limit window), recorded
 *                      in the session's FileReadTracker (partial when windowed)
 *   file.edit        → one fuzzy replace (FileEditor, read-before-edit gated)
 *   file.multiEdit   → ordered, all-or-nothing edits on one file
 *   file.applyPatch  → V4A `*** Begin Patch` across files; every modified or
 *                      deleted file must have been fully read and be unchanged
 *                      since (the same gate as file.edit), journaled as a batch
 *   file.undo / file.redo / file.history → the session's EditJournal
 *   file.conflicts   → files this session read that another session wrote since
 *
 * Sessions share one `FileStateRegistry` (hermes `file_state.py` port): every
 * edit/patch holds per-path async locks for its whole read→modify→write, so two
 * sessions can't interleave writes to one file; every write is attributed, so a
 * stale refusal names the sibling session that changed the file (`conflict` /
 * `writer`), and `file.conflicts` lists what changed under a session.
 *
 * State is per session (`sessionId` param, default "default"): one read
 * tracker and one edit journal each. With `stateDir` set the journal is
 * persisted at `<stateDir>/<sessionId>/edit-journal.jsonl`, so undo survives
 * a restart; otherwise it lives in memory.
 *
 * Every path is confined to `root`: lexically (no `..`/absolute escape) and
 * physically (the nearest existing ancestor's realpath must stay inside the
 * root's realpath, so a symlink cannot smuggle a read or write outside).
 * Writes additionally pass the FileSafetyPolicy, which by default is built
 * with `safeWriteRoot: root`.
 *
 * Tool-level failures (stale file, ambiguous match, conflicted undo) are
 * returned as `{ ok: false, errorKind, error }` results — the model needs them
 * — while malformed requests throw `FileToolError` and surface as RPC errors.
 */
import fs from "node:fs";
import path from "node:path";

import {
  EditJournal,
  InMemoryEditJournalStore,
  JsonlEditJournalStore,
  type EditJournalEntry,
  type HistoryItem,
  type UndoResult,
} from "../shared/edit-journal.js";
import {
  decodeFileBuffer,
  DEFAULT_MAX_EDIT_FILE_BYTES,
  DEFAULT_UNATTENDED_MAX_STRATEGY,
  FileEditor,
  FileReadTracker,
  sha256Text,
  type FileEditResult,
} from "../shared/file-edit.js";
import { FileSafetyPolicy } from "../shared/file-safety.js";
import { FileStateRegistry, type FileStaleVerdict, type SiblingWrite } from "../shared/file-state.js";
import { FUZZY_STRATEGIES, type FuzzyEdit, type FuzzyStrategy } from "../shared/fuzzy-match.js";
import { applyV4APatch, createNodeV4AFileSystem, type V4AApplyResult } from "../shared/v4a-patch.js";

export const FILE_TOOL_METHODS = [
  "file.read",
  "file.edit",
  "file.multiEdit",
  "file.applyPatch",
  "file.undo",
  "file.redo",
  "file.history",
  "file.conflicts",
] as const;

export type FileToolMethod = (typeof FILE_TOOL_METHODS)[number];

export function isFileToolMethod(method: string): method is FileToolMethod {
  return (FILE_TOOL_METHODS as readonly string[]).includes(method);
}

export class FileToolError extends Error {
  constructor(
    readonly code: "INVALID_REQUEST" | "NOT_FOUND",
    message: string,
  ) {
    super(message);
    this.name = "FileToolError";
  }
}

export type FileReadSummary = {
  path: string;
  /** Workspace-relative POSIX path. */
  relativePath: string;
  content: string;
  /** 1-based first line returned (0 for an empty file). */
  startLine: number;
  /** 1-based last line returned (0 for an empty file). */
  endLine: number;
  totalLines: number;
  /** True when only a window of the file was returned (edits stay gated until a full read). */
  partial: boolean;
  /** sha256 of the full decoded content. */
  sha256: string;
};

/** Read-gate failure for a V4A patch, reported per path. */
export type PatchReadGateFailure = {
  path: string;
  reason: "not_read" | "partial" | "stale";
  /** For `stale`: the sibling session whose write invalidated this session's read. */
  writer?: { agentId: string; at: number };
};

/** `FileEditResult` plus, on a stale refusal caused by another session, who wrote it. */
export type FileEditSummary = FileEditResult & { conflict?: FileStaleVerdict };

export type FileConflictsSummary = {
  sessionId: string;
  /** Files this session read whose last writer is another session (workspace-relative). */
  siblingWrites: SiblingWrite[];
  /** How many of those invalidated this session's view (`afterRead`). */
  staleCount: number;
};

export type FileApplyPatchSummary =
  | (Extract<V4AApplyResult, { ok: true }> & { batchId?: string; journalIds: string[] })
  | Extract<V4AApplyResult, { ok: false }>
  | { ok: false; phase: "read-gate"; error: string; errors: string[]; unread: PatchReadGateFailure[] };

export type FileHistorySummary = { sessionId: string; items: HistoryItem[] };

export type FileToolServiceOptions = {
  /** Workspace root. All paths are resolved and confined here. */
  root: string;
  /** Persist each session's edit journal under `<stateDir>/<sessionId>/`. Default: in memory. */
  stateDir?: string;
  /** Override the safety policy. Default: `cwd: root, safeWriteRoot: root`. */
  policy?: FileSafetyPolicy;
  /** Strategy used when a request names none. Default `unicode_normalized` (no similarity matching). */
  defaultMaxStrategy?: FuzzyStrategy;
  /** Hard ceiling: requests asking for a looser strategy are clamped to this. Default `context_aware`. */
  maxStrategyCeiling?: FuzzyStrategy;
  /** Require a prior full read before edits/patches. Default true. */
  requireRead?: boolean;
  maxFileBytes?: number;
  /** Characters of content returned by `file.read` before it is windowed. Default 256 KiB. */
  maxReadChars?: number;
  now?: () => number;
  /** Shared cross-session file state. Default: one registry per service. */
  fileState?: FileStateRegistry;
};

type Session = { tracker: FileReadTracker; journal: EditJournal; editor: FileEditor };
type Params = Record<string, unknown> | undefined;

const SESSION_ID_RE = /^[A-Za-z0-9._-]{1,128}$/;
const DEFAULT_MAX_READ_CHARS = 256 * 1024;

export class FileToolService {
  readonly root: string;
  private readonly realRoot: string;
  private readonly policy: FileSafetyPolicy;
  private readonly sessions = new Map<string, Session>();
  private readonly defaultMaxStrategy: FuzzyStrategy;
  private readonly ceiling: FuzzyStrategy;
  private readonly requireRead: boolean;
  private readonly maxFileBytes: number;
  private readonly maxReadChars: number;
  readonly fileState: FileStateRegistry;

  constructor(private readonly options: FileToolServiceOptions) {
    this.root = path.resolve(options.root);
    this.realRoot = safeRealpath(this.root);
    this.policy = options.policy ?? new FileSafetyPolicy({ cwd: this.root, safeWriteRoot: this.root });
    this.ceiling = options.maxStrategyCeiling ?? "context_aware";
    this.defaultMaxStrategy = clampStrategy(options.defaultMaxStrategy ?? DEFAULT_UNATTENDED_MAX_STRATEGY, this.ceiling);
    this.requireRead = options.requireRead ?? true;
    this.maxFileBytes = options.maxFileBytes ?? DEFAULT_MAX_EDIT_FILE_BYTES;
    this.maxReadChars = options.maxReadChars ?? DEFAULT_MAX_READ_CHARS;
    this.fileState = options.fileState ?? new FileStateRegistry(options.now ? { now: options.now } : {});
  }

  async handle(method: FileToolMethod, params: Params): Promise<unknown> {
    switch (method) {
      case "file.read":
        return this.read(params);
      case "file.edit": {
        const edit: FuzzyEdit = {
          oldString: requireString(params, "oldString", true),
          newString: requireString(params, "newString", true),
          ...(optionalBoolean(params, "replaceAll") ? { replaceAll: true } : {}),
        };
        return this.edit(params, [edit]);
      }
      case "file.multiEdit":
        return this.edit(params, parseEdits(params?.edits));
      case "file.applyPatch":
        return this.applyPatch(params);
      case "file.undo":
      case "file.redo":
        return this.undo(method, params);
      case "file.history":
        return this.history(params);
      case "file.conflicts":
        return this.conflicts(params);
    }
  }

  /** The session's state (created on first use). Exposed for tests and in-process callers. */
  session(sessionId = "default"): Session {
    if (!SESSION_ID_RE.test(sessionId)) {
      throw new FileToolError("INVALID_REQUEST", `invalid sessionId: ${JSON.stringify(sessionId)}`);
    }
    let session = this.sessions.get(sessionId);
    if (!session) {
      const now = this.options.now ?? Date.now;
      const tracker = new FileReadTracker(now);
      const store = this.options.stateDir
        ? new JsonlEditJournalStore(path.join(this.options.stateDir, sessionId, "edit-journal.jsonl"))
        : new InMemoryEditJournalStore();
      const journal = new EditJournal({ store, policy: this.policy, tracker, cwd: this.root, now });
      const editor = new FileEditor({
        policy: this.policy,
        cwd: this.root,
        maxStrategy: this.defaultMaxStrategy,
        maxFileBytes: this.maxFileBytes,
        journal,
        runId: sessionId,
        ...(this.requireRead ? { tracker } : {}),
      });
      session = { tracker, journal, editor };
      this.sessions.set(sessionId, session);
    }
    return session;
  }

  // ---- file.read ---------------------------------------------------------

  private async read(params: Params): Promise<FileReadSummary> {
    const sessionId = optionalString(params, "sessionId") ?? "default";
    const session = this.session(sessionId);
    const absolute = this.confine(requireString(params, "path"));
    const verdict = this.policy.check("read", absolute);
    if (!verdict.allowed) throw new FileToolError("INVALID_REQUEST", verdict.message ?? "read denied");
    const offset = optionalPositiveInt(params, "offset") ?? 1;
    const limit = optionalPositiveInt(params, "limit");

    let stat: fs.Stats;
    try {
      stat = await fs.promises.stat(absolute);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") {
        throw new FileToolError("NOT_FOUND", `file not found: ${this.relative(absolute)}`);
      }
      throw error;
    }
    if (stat.isDirectory()) throw new FileToolError("INVALID_REQUEST", `${this.relative(absolute)} is a directory`);
    if (stat.size > this.maxFileBytes) {
      throw new FileToolError("INVALID_REQUEST", `file too large to read (${stat.size} bytes; limit ${this.maxFileBytes})`);
    }
    const buffer = await fs.promises.readFile(absolute);
    if (!(buffer[0] === 0xff && buffer[1] === 0xfe) && buffer.subarray(0, 8192).includes(0)) {
      throw new FileToolError("INVALID_REQUEST", `${this.relative(absolute)} looks like a binary file`);
    }
    const full = decodeFileBuffer(buffer).content;
    const lines = splitLines(full);
    const totalLines = lines.length;

    let start = Math.min(offset, Math.max(totalLines, 1));
    let end = limit === undefined ? totalLines : Math.min(totalLines, start + limit - 1);
    let content = lines.slice(start - 1, end).join("");
    // Window oversized output so one read can't flood the context.
    if (content.length > this.maxReadChars) {
      let chars = 0;
      let lastLine = start - 1;
      for (let i = start - 1; i < end; i++) {
        if (chars + lines[i]!.length > this.maxReadChars && i > start - 1) break;
        chars += lines[i]!.length;
        lastLine = i + 1;
      }
      end = lastLine;
      content = lines.slice(start - 1, end).join("");
    }
    if (totalLines === 0) start = end = 0;
    const partial = totalLines > 0 && (start > 1 || end < totalLines);
    session.tracker.recordRead(absolute, full, { partial });
    const sha256 = sha256Text(full);
    this.fileState.recordRead(sessionId, absolute, { partial, sha256 });
    return {
      path: absolute,
      relativePath: this.relative(absolute),
      content,
      startLine: start,
      endLine: end,
      totalLines,
      partial,
      sha256,
    };
  }

  // ---- file.edit / file.multiEdit ----------------------------------------

  private async edit(params: Params, edits: FuzzyEdit[]): Promise<FileEditSummary> {
    const sessionId = optionalString(params, "sessionId") ?? "default";
    const session = this.session(sessionId);
    const absolute = this.confine(requireString(params, "path"));
    const maxStrategy = this.strategyFor(params);
    const dryRun = optionalBoolean(params, "dryRun") ?? false;
    return this.fileState.withPathLock(absolute, async (): Promise<FileEditSummary> => {
      const result = await session.editor.edit({ path: absolute, edits, maxStrategy, ...(dryRun ? { dryRun: true } : {}) });
      if (result.ok) {
        if (!result.dryRun) this.fileState.noteWrite(sessionId, absolute, { sha256: result.sha256After });
        return result;
      }
      if (result.errorKind === "stale") {
        const conflict = this.fileState.checkStale(sessionId, absolute);
        if (conflict?.kind === "sibling_write") {
          return { ...result, error: `${result.error}\n${conflict.message}`, conflict };
        }
      }
      return result;
    });
  }

  // ---- file.applyPatch -----------------------------------------------------

  private async applyPatch(params: Params): Promise<FileApplyPatchSummary> {
    const sessionId = optionalString(params, "sessionId") ?? "default";
    const session = this.session(sessionId);
    const patch = requireString(params, "patch");
    const dryRun = optionalBoolean(params, "dryRun") ?? false;
    const allowOverwrite = optionalBoolean(params, "allowOverwrite") ?? false;
    const maxStrategy = this.strategyFor(params);
    const files = createNodeV4AFileSystem(this.root, { safety: this.policy });
    const options = { maxStrategy, allowOverwrite };

    // Plan first: validates every hunk and tells us which files would change.
    const plan = await applyV4APatch(patch, files, { ...options, dryRun: true });
    if (!plan.ok) return plan;

    // Physical confinement (symlinks) for every touched path.
    const touched: string[] = [];
    for (const change of plan.changes) {
      touched.push(this.confine(change.path));
      if (change.movedFrom) touched.push(this.confine(change.movedFrom));
    }
    // Hold every touched path for the gate → apply → journal sequence; re-plan
    // under the locks so a write that landed while we waited is seen.
    return this.fileState.withPathLocks(touched, () =>
      this.applyPatchLocked(sessionId, session, patch, files, options, dryRun),
    );
  }

  private async applyPatchLocked(
    sessionId: string,
    session: Session,
    patch: string,
    files: ReturnType<typeof createNodeV4AFileSystem>,
    options: { maxStrategy: FuzzyStrategy; allowOverwrite: boolean },
    dryRun: boolean,
  ): Promise<FileApplyPatchSummary> {
    const plan = await applyV4APatch(patch, files, { ...options, dryRun: true });
    if (!plan.ok) return plan;

    if (this.requireRead) {
      const unread: PatchReadGateFailure[] = [];
      for (const change of plan.changes) {
        if (change.before === null) continue;
        const record = session.tracker.get(path.resolve(this.root, change.path));
        if (!record) unread.push({ path: change.path, reason: "not_read" });
        else if (record.partial) unread.push({ path: change.path, reason: "partial" });
        else if (record.sha256 !== sha256Text(change.before)) {
          const verdict = this.fileState.checkStale(sessionId, path.resolve(this.root, change.path));
          unread.push({
            path: change.path,
            reason: "stale",
            ...(verdict?.kind === "sibling_write" && verdict.writer ? { writer: verdict.writer } : {}),
          });
        }
      }
      if (unread.length > 0) {
        const errors = unread.map((u) =>
          u.reason === "stale"
            ? `${u.path}: modified since it was read${u.writer ? ` (by session "${u.writer.agentId}")` : ""}; read it again`
            : `${u.path}: ${u.reason === "partial" ? "only partially read" : "not read"}; read it fully before patching`,
        );
        return {
          ok: false,
          phase: "read-gate",
          error: "Patch refused (no files were modified):\n" + errors.map((e) => `  • ${e}`).join("\n"),
          errors,
          unread,
        };
      }
    }
    if (dryRun) return { ...plan, journalIds: [] };

    // Capture on-disk format (encoding/BOM/CRLF) and mode so undo restores bytes faithfully.
    const formats = new Map<string, { format: ReturnType<typeof formatOf>; mode: number }>();
    for (const change of plan.changes) {
      if (change.before === null) continue;
      const absolute = path.resolve(this.root, change.path);
      const [buffer, stat] = await Promise.all([fs.promises.readFile(absolute), fs.promises.stat(absolute)]);
      formats.set(change.path, { format: formatOf(buffer), mode: stat.mode & 0o7777 });
    }

    const applied = await applyV4APatch(patch, files, options);
    if (!applied.ok) return applied;

    const batchId = applied.changes.length > 1 ? session.journal.newBatchId() : undefined;
    const recorded: EditJournalEntry[] = [];
    for (const change of applied.changes) {
      const absolute = path.resolve(this.root, change.path);
      const captured = formats.get(change.path) ?? (change.movedFrom ? formats.get(change.movedFrom) : undefined);
      const entry = await session.journal.record({
        path: absolute,
        before: change.before,
        after: change.after,
        source: "file.applyPatch",
        runId: sessionId,
        ...(batchId ? { batchId } : {}),
        ...(captured ? { format: captured.format, mode: captured.mode } : {}),
      });
      if (entry) recorded.push(entry);
      if (change.after === null) session.tracker.forget(absolute);
      else session.tracker.recordRead(absolute, change.after);
      this.fileState.noteWrite(sessionId, absolute, change.after === null ? {} : { sha256: sha256Text(change.after) });
      if (change.movedFrom) this.fileState.noteWrite(sessionId, path.resolve(this.root, change.movedFrom));
    }
    return { ...applied, ...(batchId ? { batchId } : {}), journalIds: recorded.map((e) => e.id) };
  }

  // ---- file.undo / file.redo / file.history --------------------------------

  private async undo(method: "file.undo" | "file.redo", params: Params): Promise<UndoResult> {
    const session = this.session(optionalString(params, "sessionId"));
    const id = optionalString(params, "id");
    const batchId = optionalString(params, "batchId");
    const target = optionalString(params, "path");
    const request = {
      ...(id ? { id } : {}),
      ...(batchId ? { batchId } : {}),
      ...(target ? { path: this.confine(target) } : {}),
      ...(optionalBoolean(params, "dryRun") ? { dryRun: true } : {}),
    };
    const result = method === "file.undo" ? await session.journal.undo(request) : await session.journal.redo(request);
    if (result.ok && !result.dryRun) {
      const sessionId = optionalString(params, "sessionId") ?? "default";
      for (const entry of result.recorded) {
        this.fileState.noteWrite(sessionId, entry.path, entry.sha256After === null ? {} : { sha256: entry.sha256After });
      }
    }
    return result;
  }

  private conflicts(params: Params): FileConflictsSummary {
    const sessionId = optionalString(params, "sessionId") ?? "default";
    this.session(sessionId); // validates the id
    const siblingWrites = this.fileState
      .siblingWrites(sessionId)
      .filter((w) => isInside(this.root, w.path))
      .map((w) => ({ ...w, path: this.relative(w.path) }));
    return { sessionId, siblingWrites, staleCount: siblingWrites.filter((w) => w.afterRead).length };
  }

  private async history(params: Params): Promise<FileHistorySummary> {
    const sessionId = optionalString(params, "sessionId") ?? "default";
    const session = this.session(sessionId);
    const target = optionalString(params, "path");
    const limit = optionalPositiveInt(params, "limit");
    const includeUndone = optionalBoolean(params, "includeUndone");
    const items = await session.journal.history({
      ...(target ? { path: this.confine(target) } : {}),
      ...(limit !== undefined ? { limit } : {}),
      ...(includeUndone !== undefined ? { includeUndone } : {}),
    });
    return { sessionId, items };
  }

  // ---- helpers ---------------------------------------------------------------

  private strategyFor(params: Params): FuzzyStrategy {
    const requested = optionalString(params, "maxStrategy");
    if (requested !== undefined) {
      if (!(FUZZY_STRATEGIES as readonly string[]).includes(requested)) {
        throw new FileToolError(
          "INVALID_REQUEST",
          `unknown maxStrategy "${requested}" (expected one of ${FUZZY_STRATEGIES.join(", ")})`,
        );
      }
      return clampStrategy(requested as FuzzyStrategy, this.ceiling);
    }
    if (optionalBoolean(params, "fuzzy")) return this.ceiling;
    return this.defaultMaxStrategy;
  }

  /** Resolve `target` against the root and refuse anything that escapes it, lexically or via symlinks. */
  confine(target: string): string {
    if (target.includes("\0")) throw new FileToolError("INVALID_REQUEST", "path contains a NUL byte");
    const absolute = path.resolve(this.root, target);
    if (!isInside(this.root, absolute)) {
      throw new FileToolError("INVALID_REQUEST", `path escapes the workspace root: ${target}`);
    }
    // Walk up to the nearest existing ancestor and check where it really lives.
    let probe = absolute;
    for (;;) {
      try {
        const real = fs.realpathSync(probe);
        const rest = path.relative(probe, absolute);
        if (!isInside(this.realRoot, path.join(real, rest))) {
          throw new FileToolError("INVALID_REQUEST", `path resolves outside the workspace root via a symlink: ${target}`);
        }
        break;
      } catch (error) {
        if (error instanceof FileToolError) throw error;
        const parent = path.dirname(probe);
        if (parent === probe) break;
        probe = parent;
      }
    }
    return absolute;
  }

  private relative(absolute: string): string {
    return path.relative(this.root, absolute).split(path.sep).join("/") || ".";
  }
}

// ---------------------------------------------------------------------------
// Pure helpers
// ---------------------------------------------------------------------------

function clampStrategy(strategy: FuzzyStrategy, ceiling: FuzzyStrategy): FuzzyStrategy {
  return FUZZY_STRATEGIES.indexOf(strategy) > FUZZY_STRATEGIES.indexOf(ceiling) ? ceiling : strategy;
}

function isInside(root: string, candidate: string): boolean {
  const rel = path.relative(root, candidate);
  return rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel));
}

function safeRealpath(p: string): string {
  try {
    return fs.realpathSync(p);
  } catch {
    return p;
  }
}

function formatOf(buffer: Buffer) {
  const { encoding, bom, lineEnding } = decodeFileBuffer(buffer);
  return { encoding, bom, lineEnding };
}

/** Split keeping terminators, so `join("")` round-trips. A trailing newline does not add a line. */
export function splitLines(text: string): string[] {
  if (text === "") return [];
  const lines = text.match(/[^\n]*\n|[^\n]+$/g);
  return lines ?? [];
}

function requireString(params: Params, key: string, allowEmpty = false): string {
  const value = params?.[key];
  if (typeof value !== "string" || (!allowEmpty && value === "")) {
    throw new FileToolError("INVALID_REQUEST", `${key} must be a ${allowEmpty ? "" : "non-empty "}string`);
  }
  return value;
}

function optionalString(params: Params, key: string): string | undefined {
  const value = params?.[key];
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "string" || value === "") throw new FileToolError("INVALID_REQUEST", `${key} must be a non-empty string`);
  return value;
}

function optionalBoolean(params: Params, key: string): boolean | undefined {
  const value = params?.[key];
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "boolean") throw new FileToolError("INVALID_REQUEST", `${key} must be a boolean`);
  return value;
}

function optionalPositiveInt(params: Params, key: string): number | undefined {
  const value = params?.[key];
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "number" || !Number.isInteger(value) || value < 1) {
    throw new FileToolError("INVALID_REQUEST", `${key} must be a positive integer`);
  }
  return value;
}

function parseEdits(value: unknown): FuzzyEdit[] {
  if (!Array.isArray(value) || value.length === 0) {
    throw new FileToolError("INVALID_REQUEST", "edits must be a non-empty array");
  }
  return value.map((raw, i) => {
    if (typeof raw !== "object" || raw === null) {
      throw new FileToolError("INVALID_REQUEST", `edits[${i}] must be an object`);
    }
    const edit = raw as Record<string, unknown>;
    if (typeof edit.oldString !== "string" || typeof edit.newString !== "string") {
      throw new FileToolError("INVALID_REQUEST", `edits[${i}] needs string oldString and newString`);
    }
    if (edit.replaceAll !== undefined && typeof edit.replaceAll !== "boolean") {
      throw new FileToolError("INVALID_REQUEST", `edits[${i}].replaceAll must be a boolean`);
    }
    return {
      oldString: edit.oldString,
      newString: edit.newString,
      ...(edit.replaceAll ? { replaceAll: true } : {}),
    };
  });
}
