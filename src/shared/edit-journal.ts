/**
 * Edit journal + `file.undo` / `file.redo` / `file.history`.
 *
 * claude-code keeps per-session file history by snapshotting whole files
 * before each edit. bee-agent instead journals a *verifiable reverse line
 * patch* per change — `{at, removed, inserted}` hunks over the exact
 * `"\n"`-split lines — together with the content hashes on both sides:
 *
 *   - no full-file backups (a one-line edit costs one hunk);
 *   - undo is refused unless the file's current sha256 still equals the
 *     entry's `sha256After` — i.e. nobody (user, linter, another agent)
 *     touched it since — and the refusal names the hunks that no longer
 *     match, so the operator can see *where* the drift is;
 *   - the reconstructed content is re-hashed against `sha256Before` before
 *     anything is written, so a corrupt journal can never produce a wrong
 *     file;
 *   - an undo is itself a journal entry (`undoOf`), so redo is just "undo
 *     the undo", and the stack semantics fall out of the log;
 *   - multi-file changes (V4A patches) share a `batchId` and undo as a unit:
 *     every file is verified first, then written, and already-written files
 *     are restored if a later write fails;
 *   - creations and deletions are journaled too (undoing a creation deletes
 *     the file — only if it is still exactly what we created).
 *
 * Storage is pluggable: in-memory for tests, JSONL (append-only, one entry
 * per line, torn tail lines ignored) for sessions.
 */
import { randomUUID } from "node:crypto";
import fs from "node:fs";
import path from "node:path";

import { decodeFileBuffer, encodeFileContent, sha256Text, type DecodedFile, type FileReadTracker } from "./file-edit.js";
import type { FileSafetyPolicy } from "./file-safety.js";
import { diffLines, unifiedDiff } from "./unified-diff.js";

// ---------------------------------------------------------------------------
// Reverse patches
// ---------------------------------------------------------------------------

/** One hunk over exact `"\n"`-split lines: at line index `at` (0-based), `removed` is replaced by `inserted`. */
export interface LinePatchHunk {
  at: number;
  removed: string[];
  inserted: string[];
}

export interface LinePatch {
  hunks: LinePatchHunk[];
}

/** Exact line split (a trailing newline yields a trailing `""`), so join("\n") round-trips. */
function exactLines(text: string): string[] {
  return text.split("\n");
}

/**
 * Patch that turns `from` into `to`. Hunks reference line indices in `from`
 * and are sorted ascending and non-overlapping.
 */
export function createLinePatch(from: string, to: string): LinePatch {
  if (from === to) return { hunks: [] };
  const a = exactLines(from);
  const b = exactLines(to);
  // Same Myers O(ND) engine as unified-diff, but over exact lines so the
  // trailing-newline state survives the round trip.
  const ops = diffLines(a, b);
  const hunks: LinePatchHunk[] = [];
  let ai = 0;
  let current: LinePatchHunk | null = null;
  for (const op of ops) {
    if (op.kind === "equal") {
      if (current) {
        hunks.push(current);
        current = null;
      }
      ai++;
      continue;
    }
    if (!current) current = { at: ai, removed: [], inserted: [] };
    if (op.kind === "delete") {
      current.removed.push(op.line);
      ai++;
    } else {
      current.inserted.push(op.line);
    }
  }
  if (current) hunks.push(current);
  return { hunks };
}

export interface LinePatchCheck {
  ok: boolean;
  /** Indices of hunks whose `removed` lines are not at `at` in the text. */
  mismatched: number[];
}

/** Verify every hunk's `removed` lines are present at its position. */
export function checkLinePatch(text: string, patch: LinePatch): LinePatchCheck {
  const lines = exactLines(text);
  const mismatched: number[] = [];
  patch.hunks.forEach((hunk, index) => {
    if (hunk.at + hunk.removed.length > lines.length) {
      mismatched.push(index);
      return;
    }
    for (let i = 0; i < hunk.removed.length; i++) {
      if (lines[hunk.at + i] !== hunk.removed[i]) {
        mismatched.push(index);
        return;
      }
    }
  });
  return { ok: mismatched.length === 0, mismatched };
}

/** Apply a patch; throws if any hunk does not match. */
export function applyLinePatch(text: string, patch: LinePatch): string {
  const check = checkLinePatch(text, patch);
  if (!check.ok) throw new Error(`Patch hunks do not match: ${check.mismatched.map((i) => i + 1).join(", ")}`);
  const lines = exactLines(text);
  for (let i = patch.hunks.length - 1; i >= 0; i--) {
    const hunk = patch.hunks[i]!;
    lines.splice(hunk.at, hunk.removed.length, ...hunk.inserted);
  }
  return lines.join("\n");
}

/** Patch that undoes `patch` (applies to the patched text, yields the original). */
export function invertLinePatch(patch: LinePatch): LinePatch {
  let shift = 0;
  return {
    hunks: patch.hunks.map((hunk) => {
      const inverted = { at: hunk.at + shift, removed: [...hunk.inserted], inserted: [...hunk.removed] };
      shift += hunk.inserted.length - hunk.removed.length;
      return inverted;
    }),
  };
}

function patchBytes(patch: LinePatch): number {
  let bytes = 0;
  for (const hunk of patch.hunks) {
    for (const line of hunk.removed) bytes += line.length + 1;
    for (const line of hunk.inserted) bytes += line.length + 1;
  }
  return bytes;
}

// ---------------------------------------------------------------------------
// Journal entries + stores
// ---------------------------------------------------------------------------

export type FileFormat = Omit<DecodedFile, "content">;

export interface EditJournalEntry {
  id: string;
  seq: number;
  ts: number;
  /** Absolute path. */
  path: string;
  source: string;
  runId?: string;
  /** Shared by all entries of one multi-file change. */
  batchId?: string;
  /** Set when this entry reverts another entry. */
  undoOf?: string;
  /** `null` = file did not exist before. */
  sha256Before: string | null;
  /** `null` = file does not exist after (deletion). */
  sha256After: string | null;
  /** Turns the after-content (`""` when deleted) into the before-content (`""` when created). */
  reverse: LinePatch | null;
  /** Why `reverse` is null (e.g. patch exceeded `maxPatchBytes`). */
  unrecordedReason?: string;
  format?: FileFormat;
  mode?: number;
  additions: number;
  deletions: number;
}

export interface EditJournalStore {
  load(): Promise<EditJournalEntry[]>;
  append(entry: EditJournalEntry): Promise<void>;
}

export class InMemoryEditJournalStore implements EditJournalStore {
  readonly entries: EditJournalEntry[] = [];
  async load(): Promise<EditJournalEntry[]> {
    return this.entries.map((e) => structuredClone(e));
  }
  async append(entry: EditJournalEntry): Promise<void> {
    this.entries.push(structuredClone(entry));
  }
}

/** Append-only JSONL file. Malformed (e.g. torn) lines are skipped on load. */
export class JsonlEditJournalStore implements EditJournalStore {
  constructor(readonly filePath: string) {}

  async load(): Promise<EditJournalEntry[]> {
    let text: string;
    try {
      text = await fs.promises.readFile(this.filePath, "utf8");
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return [];
      throw error;
    }
    const entries: EditJournalEntry[] = [];
    for (const line of text.split("\n")) {
      if (!line.trim()) continue;
      try {
        const parsed = JSON.parse(line) as EditJournalEntry;
        if (typeof parsed?.id === "string" && typeof parsed.path === "string") entries.push(parsed);
      } catch {
        // torn write — ignore
      }
    }
    return entries;
  }

  async append(entry: EditJournalEntry): Promise<void> {
    await fs.promises.mkdir(path.dirname(this.filePath), { recursive: true });
    await fs.promises.appendFile(this.filePath, JSON.stringify(entry) + "\n", "utf8");
  }
}

// ---------------------------------------------------------------------------
// File IO used by undo
// ---------------------------------------------------------------------------

export interface JournalFileState {
  content: string;
  format: FileFormat;
  mode: number;
}

export interface JournalFileIO {
  /** `null` when the file does not exist. */
  read(absolute: string): Promise<JournalFileState | null>;
  write(absolute: string, content: string, format: FileFormat, mode: number | undefined): Promise<void>;
  remove(absolute: string): Promise<void>;
}

let ioTempCounter = 0;

/** Node implementation: decodes BOM/UTF-16/CRLF like `FileEditor`, writes via same-dir temp + rename. */
export function createNodeJournalFileIO(): JournalFileIO {
  return {
    async read(absolute) {
      try {
        const [buffer, stat] = await Promise.all([fs.promises.readFile(absolute), fs.promises.stat(absolute)]);
        const { content, ...format } = decodeFileBuffer(buffer);
        return { content, format, mode: stat.mode & 0o7777 };
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code === "ENOENT") return null;
        throw error;
      }
    },
    async write(absolute, content, format, mode) {
      await fs.promises.mkdir(path.dirname(absolute), { recursive: true });
      ioTempCounter += 1;
      const temp = path.join(
        path.dirname(absolute),
        `.${path.basename(absolute)}.${process.pid}.${ioTempCounter}.bee-undo.tmp`,
      );
      try {
        await fs.promises.writeFile(temp, encodeFileContent(content, format), { mode: mode ?? 0o644 });
        if (mode !== undefined) await fs.promises.chmod(temp, mode);
        await fs.promises.rename(temp, absolute);
      } catch (error) {
        await fs.promises.rm(temp, { force: true });
        throw error;
      }
    },
    async remove(absolute) {
      await fs.promises.rm(absolute, { force: true });
    },
  };
}

// ---------------------------------------------------------------------------
// Journal
// ---------------------------------------------------------------------------

export const DEFAULT_MAX_PATCH_BYTES = 4 * 1024 * 1024;
const DEFAULT_FORMAT: FileFormat = { encoding: "utf8", bom: false, lineEnding: "\n" };

export interface RecordChangeInput {
  path: string;
  /** `null` when the file did not exist. */
  before: string | null;
  /** `null` when the change deleted the file. */
  after: string | null;
  source?: string;
  runId?: string;
  batchId?: string;
  format?: FileFormat;
  mode?: number;
}

export type UndoErrorKind = "not_found" | "nothing_to_undo" | "not_undoable" | "conflict" | "denied" | "io";

export interface UndoConflict {
  path: string;
  expectedSha256: string | null;
  actualSha256: string | null;
  /** 1-based hunk numbers of the stored patch that no longer line up. */
  mismatchedHunks: number[];
}

export type UndoResult =
  | {
      ok: true;
      /** Entries that were reverted. */
      reverted: EditJournalEntry[];
      /** The new journal entries recording the revert. */
      recorded: EditJournalEntry[];
      diff: string;
      dryRun: boolean;
    }
  | {
      ok: false;
      errorKind: UndoErrorKind;
      error: string;
      conflicts?: UndoConflict[];
      /** Commit phase: whether files written before the failure were restored. */
      rolledBack?: boolean;
    };

export interface UndoRequest {
  /** Revert this exact entry (or every entry of its batch). */
  id?: string;
  /** Revert the latest live change to this path (absolute, or relative to `cwd`). */
  path?: string;
  /** Revert every entry of this batch. */
  batchId?: string;
  dryRun?: boolean;
  allowSoft?: boolean;
}

export interface HistoryItem {
  id: string;
  seq: number;
  ts: number;
  path: string;
  source: string;
  batchId?: string;
  undoOf?: string;
  kind: "create" | "modify" | "delete";
  additions: number;
  deletions: number;
  /** True when a later live entry reverted this one. */
  undone: boolean;
  /** False when no reverse patch was recorded. */
  undoable: boolean;
}

export interface EditJournalOptions {
  store?: EditJournalStore;
  io?: JournalFileIO;
  policy?: FileSafetyPolicy;
  /** Undo forgets reverted paths here so the model must re-read them before editing. */
  tracker?: FileReadTracker;
  cwd?: string;
  maxPatchBytes?: number;
  now?: () => number;
  idFactory?: () => string;
}

export class EditJournal {
  private entries: EditJournalEntry[] | null = null;
  private loading: Promise<EditJournalEntry[]> | null = null;
  private readonly store: EditJournalStore;
  private readonly io: JournalFileIO;
  private readonly cwd: string;
  private readonly maxPatchBytes: number;
  private readonly now: () => number;
  private readonly idFactory: () => string;
  /** Serializes record/undo so seq numbers and undo checks never interleave. */
  private queue: Promise<unknown> = Promise.resolve();

  constructor(private readonly options: EditJournalOptions = {}) {
    this.store = options.store ?? new InMemoryEditJournalStore();
    this.io = options.io ?? createNodeJournalFileIO();
    this.cwd = path.resolve(options.cwd ?? process.cwd());
    this.maxPatchBytes = options.maxPatchBytes ?? DEFAULT_MAX_PATCH_BYTES;
    this.now = options.now ?? Date.now;
    this.idFactory = options.idFactory ?? (() => randomUUID().slice(0, 12));
  }

  newBatchId(): string {
    return `batch-${this.idFactory()}`;
  }

  /** Record a change that has already been written. No-op (returns null) when before === after. */
  record(input: RecordChangeInput): Promise<EditJournalEntry | null> {
    return this.serialize(async () => this.recordUnlocked(input));
  }

  /** All entries in seq order (copies). */
  async entriesSnapshot(): Promise<EditJournalEntry[]> {
    return (await this.ensureLoaded()).map((e) => structuredClone(e));
  }

  async history(filter: { path?: string; limit?: number; includeUndone?: boolean } = {}): Promise<HistoryItem[]> {
    const entries = await this.ensureLoaded();
    const undone = computeUndone(entries);
    const target = filter.path === undefined ? undefined : path.resolve(this.cwd, filter.path);
    const items = entries
      .filter((e) => target === undefined || e.path === target)
      .map<HistoryItem>((e) => ({
        id: e.id,
        seq: e.seq,
        ts: e.ts,
        path: e.path,
        source: e.source,
        ...(e.batchId ? { batchId: e.batchId } : {}),
        ...(e.undoOf ? { undoOf: e.undoOf } : {}),
        kind: e.sha256Before === null ? "create" : e.sha256After === null ? "delete" : "modify",
        additions: e.additions,
        deletions: e.deletions,
        undone: undone.has(e.id),
        undoable: e.reverse !== null,
      }))
      .filter((item) => filter.includeUndone !== false || !item.undone)
      .reverse();
    return filter.limit === undefined ? items : items.slice(0, Math.max(0, filter.limit));
  }

  /** Revert the latest live non-undo change (by path, id or batch). */
  undo(request: UndoRequest): Promise<UndoResult> {
    return this.serialize(async () => {
      const entries = await this.ensureLoaded();
      const undone = computeUndone(entries);
      const selected = this.select(entries, undone, request, false);
      if ("error" in selected) return selected.error;
      return this.revert(selected.targets, request, "undo");
    });
  }

  /** Re-apply the most recently undone change (reverts the latest live undo entry). */
  redo(request: UndoRequest): Promise<UndoResult> {
    return this.serialize(async () => {
      const entries = await this.ensureLoaded();
      const undone = computeUndone(entries);
      const selected = this.select(entries, undone, request, true);
      if ("error" in selected) return selected.error;
      return this.revert(selected.targets, request, "redo");
    });
  }

  // ---- internals -------------------------------------------------------

  private serialize<T>(task: () => Promise<T>): Promise<T> {
    const run = this.queue.then(task, task);
    this.queue = run.catch(() => undefined);
    return run;
  }

  private async ensureLoaded(): Promise<EditJournalEntry[]> {
    if (this.entries) return this.entries;
    this.loading ??= this.store.load().then((loaded) => {
      this.entries = loaded.sort((x, y) => x.seq - y.seq);
      return this.entries;
    });
    return this.loading;
  }

  private async recordUnlocked(input: RecordChangeInput & { undoOf?: string }): Promise<EditJournalEntry | null> {
    if (input.before === input.after) return null;
    const entries = await this.ensureLoaded();
    const absolute = path.resolve(this.cwd, input.path);
    const forward = createLinePatch(input.before ?? "", input.after ?? "");
    let additions = 0;
    let deletions = 0;
    for (const hunk of forward.hunks) {
      additions += hunk.inserted.length;
      deletions += hunk.removed.length;
    }
    const reverse = invertLinePatch(forward);
    const tooLarge = patchBytes(reverse) > this.maxPatchBytes;
    const entry: EditJournalEntry = {
      id: this.idFactory(),
      seq: (entries[entries.length - 1]?.seq ?? 0) + 1,
      ts: this.now(),
      path: absolute,
      source: input.source ?? "file.edit",
      ...(input.runId ? { runId: input.runId } : {}),
      ...(input.batchId ? { batchId: input.batchId } : {}),
      ...(input.undoOf ? { undoOf: input.undoOf } : {}),
      sha256Before: input.before === null ? null : sha256Text(input.before),
      sha256After: input.after === null ? null : sha256Text(input.after),
      reverse: tooLarge ? null : reverse,
      ...(tooLarge ? { unrecordedReason: `reverse patch exceeds ${this.maxPatchBytes} bytes` } : {}),
      ...(input.format ? { format: input.format } : {}),
      ...(input.mode !== undefined ? { mode: input.mode } : {}),
      additions,
      deletions,
    };
    await this.store.append(entry);
    entries.push(entry);
    return structuredClone(entry);
  }

  private select(
    entries: EditJournalEntry[],
    undone: Set<string>,
    request: UndoRequest,
    redo: boolean,
  ): { targets: EditJournalEntry[] } | { error: UndoResult } {
    const fail = (errorKind: UndoErrorKind, error: string) => ({ error: { ok: false as const, errorKind, error } });
    const byId = new Map(entries.map((e) => [e.id, e]));
    const live = (e: EditJournalEntry) => !undone.has(e.id) && revertDepth(e, byId) % 2 === (redo ? 1 : 0);

    let batchId = request.batchId;
    if (request.id !== undefined) {
      const entry = entries.find((e) => e.id === request.id);
      if (!entry) return fail("not_found", `No journal entry with id ${request.id}.`);
      if (undone.has(entry.id)) return fail("nothing_to_undo", `Entry ${entry.id} has already been reverted.`);
      if (!entry.batchId) return { targets: [entry] };
      batchId = entry.batchId;
    }
    if (batchId !== undefined) {
      const members = entries.filter((e) => e.batchId === batchId && !undone.has(e.id));
      if (members.length === 0) return fail("nothing_to_undo", `Nothing left to revert in batch ${batchId}.`);
      return { targets: members };
    }
    if (request.path !== undefined) {
      const target = path.resolve(this.cwd, request.path);
      const latest = [...entries].reverse().find((e) => e.path === target && live(e));
      if (!latest) {
        return fail("nothing_to_undo", `No ${redo ? "undone change to redo" : "change to undo"} for ${target}.`);
      }
      // A batch member reverts with its whole batch.
      if (latest.batchId) return { targets: entries.filter((e) => e.batchId === latest.batchId && !undone.has(e.id)) };
      return { targets: [latest] };
    }
    const latest = [...entries].reverse().find(live);
    if (!latest) return fail("nothing_to_undo", redo ? "Nothing to redo." : "Nothing to undo.");
    if (latest.batchId) return { targets: entries.filter((e) => e.batchId === latest.batchId && !undone.has(e.id)) };
    return { targets: [latest] };
  }

  private async revert(targets: EditJournalEntry[], request: UndoRequest, verb: "undo" | "redo"): Promise<UndoResult> {
    // Revert newest-first so a path touched twice in one batch unwinds in order.
    const ordered = [...targets].sort((x, y) => y.seq - x.seq);
    for (const entry of ordered) {
      if (!entry.reverse) {
        return {
          ok: false,
          errorKind: "not_undoable",
          error: `Entry ${entry.id} (${entry.path}) cannot be reverted: ${entry.unrecordedReason ?? "no reverse patch"}.`,
        };
      }
      const policy = this.options.policy;
      if (policy) {
        for (const op of ["read", "write"] as const) {
          const verdict = policy.check(op, entry.path, { allowSoft: request.allowSoft });
          if (!verdict.allowed) {
            return { ok: false, errorKind: "denied", error: verdict.message ?? `${op} denied: ${entry.path}` };
          }
        }
      }
    }

    // ---- verify + plan (simulate sequential reverts per path) ------------
    const states = new Map<string, JournalFileState | null>();
    const originals = new Map<string, JournalFileState | null>();
    const conflicts: UndoConflict[] = [];
    const plans: Array<{ entry: EditJournalEntry; before: string | null; after: string | null; format: FileFormat; mode?: number }> = [];
    for (const entry of ordered) {
      if (!states.has(entry.path)) {
        const state = await this.io.read(entry.path);
        states.set(entry.path, state);
        originals.set(entry.path, state);
      }
      const state = states.get(entry.path)!;
      const actualSha = state === null ? null : sha256Text(state.content);
      if (actualSha !== entry.sha256After) {
        const mismatched =
          state === null ? entry.reverse!.hunks.map((_, i) => i + 1) : checkLinePatch(state.content, entry.reverse!).mismatched.map((i) => i + 1);
        conflicts.push({ path: entry.path, expectedSha256: entry.sha256After, actualSha256: actualSha, mismatchedHunks: mismatched });
        continue;
      }
      const restored = applyLinePatch(state?.content ?? "", entry.reverse!);
      const restoredSha = entry.sha256Before === null ? null : sha256Text(restored);
      if (entry.sha256Before !== null && restoredSha !== entry.sha256Before) {
        return {
          ok: false,
          errorKind: "conflict",
          error: `Journal entry ${entry.id} is corrupt: reconstructed content does not hash to sha256Before. Nothing was written.`,
        };
      }
      const format = state?.format ?? entry.format ?? DEFAULT_FORMAT;
      const mode = state?.mode ?? entry.mode;
      const next: JournalFileState | null = entry.sha256Before === null ? null : { content: restored, format, mode: mode ?? 0o644 };
      states.set(entry.path, next);
      plans.push({ entry, before: state?.content ?? null, after: next?.content ?? null, format, ...(mode !== undefined ? { mode } : {}) });
    }
    if (conflicts.length > 0) {
      const lines = conflicts.map(
        (c) =>
          `- ${c.path}: changed since it was journaled (expected ${short(c.expectedSha256)}, found ${short(c.actualSha256)})` +
          (c.mismatchedHunks.length > 0 ? `; hunks ${c.mismatchedHunks.join(", ")} no longer match` : "; hunks still line up"),
      );
      return {
        ok: false,
        errorKind: "conflict",
        error: `Refusing to ${verb}: the file${conflicts.length === 1 ? " was" : "s were"} modified after the change. Nothing was written.\n${lines.join("\n")}`,
        conflicts,
      };
    }

    const diff = [...states.entries()]
      .map(([file, finalState]) => {
        const original = originals.get(file) ?? null;
        const rel = path.relative(this.cwd, file).split(path.sep).join("/") || path.basename(file);
        return unifiedDiff(original?.content ?? "", finalState?.content ?? "", {
          oldPath: original === null ? "/dev/null" : `a/${rel}`,
          newPath: finalState === null ? "/dev/null" : `b/${rel}`,
        }).text;
      })
      .filter(Boolean)
      .join("");

    if (request.dryRun) return { ok: true, reverted: ordered.map((e) => structuredClone(e)), recorded: [], diff, dryRun: true };

    // ---- commit with rollback -------------------------------------------
    const written: string[] = [];
    try {
      for (const [file, finalState] of states) {
        if (finalState === originals.get(file)) continue;
        if (finalState === null) await this.io.remove(file);
        else await this.io.write(file, finalState.content, finalState.format, finalState.mode);
        written.push(file);
      }
    } catch (error) {
      const restoreErrors: string[] = [];
      for (const file of written.reverse()) {
        const original = originals.get(file) ?? null;
        try {
          if (original === null) await this.io.remove(file);
          else await this.io.write(file, original.content, original.format, original.mode);
        } catch (restoreError) {
          restoreErrors.push(`${file}: ${restoreError instanceof Error ? restoreError.message : String(restoreError)}`);
        }
      }
      return {
        ok: false,
        errorKind: "io",
        rolledBack: restoreErrors.length === 0,
        error:
          `${verb} failed: ${error instanceof Error ? error.message : String(error)}` +
          (restoreErrors.length ? `\nRollback incomplete:\n- ${restoreErrors.join("\n- ")}` : " (restored every written file)"),
      };
    }

    for (const file of states.keys()) this.options.tracker?.forget(file);

    const batchId = plans.length > 1 ? this.newBatchId() : undefined;
    const recorded: EditJournalEntry[] = [];
    for (const plan of plans) {
      const entry = await this.recordUnlocked({
        path: plan.entry.path,
        before: plan.before,
        after: plan.after,
        source: verb === "undo" ? "file.undo" : "file.redo",
        undoOf: plan.entry.id,
        format: plan.format,
        ...(plan.mode !== undefined ? { mode: plan.mode } : {}),
        ...(batchId ? { batchId } : {}),
        ...(plan.entry.runId ? { runId: plan.entry.runId } : {}),
      });
      if (entry) recorded.push(entry);
    }
    return { ok: true, reverted: ordered.map((e) => structuredClone(e)), recorded, diff, dryRun: false };
  }
}

/**
 * Ids whose effect is currently reverted. An entry is reverted iff some
 * entry that reverts it is itself still live, so arbitrarily long
 * undo → redo → undo chains resolve correctly.
 */
export function computeUndone(entries: readonly EditJournalEntry[]): Set<string> {
  const reverters = new Map<string, EditJournalEntry[]>();
  for (const entry of entries) {
    if (!entry.undoOf) continue;
    const list = reverters.get(entry.undoOf) ?? [];
    list.push(entry);
    reverters.set(entry.undoOf, list);
  }
  const undone = new Set<string>();
  // Reverters always have a higher seq, so descending order sees them first.
  for (const entry of [...entries].sort((x, y) => y.seq - x.seq)) {
    if ((reverters.get(entry.id) ?? []).some((r) => !undone.has(r.id))) undone.add(entry.id);
  }
  return undone;
}

/** Revert depth: 0 = original change, 1 = undo, 2 = redo, ... Even = forward effect. */
export function revertDepth(entry: EditJournalEntry, byId: ReadonlyMap<string, EditJournalEntry>): number {
  let depth = 0;
  let current: EditJournalEntry | undefined = entry;
  while (current?.undoOf && depth < 10_000) {
    depth++;
    current = byId.get(current.undoOf);
  }
  return depth;
}

function short(sha: string | null): string {
  return sha === null ? "<missing>" : sha.slice(0, 12);
}

/**
 * Journal every change of a successful (non-dry-run) V4A apply as one batch.
 * `resolve` maps patch-relative paths to absolute ones (usually the root the
 * V4A file system was created with).
 */
export async function recordV4AChanges(
  journal: EditJournal,
  changes: ReadonlyArray<{ path: string; before: string | null; after: string | null }>,
  options: { root: string; runId?: string; source?: string },
): Promise<EditJournalEntry[]> {
  const batchId = changes.length > 1 ? journal.newBatchId() : undefined;
  const recorded: EditJournalEntry[] = [];
  for (const change of changes) {
    const entry = await journal.record({
      path: path.resolve(options.root, change.path),
      before: change.before,
      after: change.after,
      source: options.source ?? "file.applyPatch",
      ...(options.runId ? { runId: options.runId } : {}),
      ...(batchId ? { batchId } : {}),
    });
    if (entry) recorded.push(entry);
  }
  return recorded;
}

/** Model-facing one-paragraph summary of an undo/redo outcome. */
export function describeUndoResult(result: UndoResult): string {
  if (!result.ok) return `Undo failed (${result.errorKind}): ${result.error}`;
  const verb = result.dryRun ? "Would revert" : "Reverted";
  const files = [...new Set(result.reverted.map((e) => e.path))];
  return `${verb} ${result.reverted.length} change${result.reverted.length === 1 ? "" : "s"} across ${files.length} file${files.length === 1 ? "" : "s"}: ${files.join(", ")}. Re-read before editing again.`;
}
