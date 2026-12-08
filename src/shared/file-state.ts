/**
 * Cross-agent file state coordination — port of hermes-agent
 * `tools/file_state.py`.
 *
 * bee-agent's `FileReadTracker` already makes edits read-before-write and
 * content-hash stale-checked *within one session*. What it cannot answer is
 * **who** changed a file under you when several sessions / subagents share a
 * workspace, and nothing stops two sessions from interleaving their
 * read → modify → write sequences on the same path (the per-session hash check
 * is a check-then-act race across async writers).
 *
 * `FileStateRegistry` is the shared coordinator:
 *
 *   - per-agent read stamps   { agentId → { path → ReadStamp } }
 *   - global last writer      { path → WriteStamp }
 *   - per-path async mutexes  (`withPathLocks` acquires several paths in sorted
 *                              order, so multi-file patches can't deadlock)
 *
 * Differences from hermes (deliberate):
 *   - Ordering uses a monotonic sequence number, not wall-clock timestamps, so
 *     a write in the same millisecond as a read is still ordered correctly.
 *     Wall-clock `at` is kept for messages only.
 *   - External-change detection compares a content hash supplied by the caller
 *     (bee-agent's convention: a touch that keeps bytes never blocks an edit),
 *     not mtime.
 *   - `checkStale` returns a typed verdict (`kind`, `writer`, `message`)
 *     instead of a bare string, so tools can attach attribution to results.
 *   - Locks are async (Promise chains) rather than threading locks.
 *
 * All recording/checking methods are no-ops when the registry is disabled.
 */

export type ReadStamp = {
  /** Monotonic event sequence of the read. */
  seq: number;
  /** Wall-clock ms of the read (messages only). */
  at: number;
  /** True when only a window of the file was seen. */
  partial: boolean;
  /** Content hash at read time, when known. */
  sha256?: string;
};

export type WriteStamp = {
  agentId: string;
  seq: number;
  at: number;
  sha256?: string;
};

export type FileStaleKind = "sibling_write" | "external_change" | "partial_read" | "not_read";

export type FileStaleVerdict = {
  kind: FileStaleKind;
  path: string;
  /** Present for `sibling_write`: the other agent that wrote last. */
  writer?: { agentId: string; at: number };
  /** Model-facing explanation. */
  message: string;
};

export type FileStateRegistryOptions = {
  now?: () => number;
  /** Per-agent read stamps retained (oldest dropped first). Default 4096. */
  maxPathsPerAgent?: number;
  /** Global last-writer entries retained. Default 4096. */
  maxWriters?: number;
  /** Disable all accounting (every check returns null). Default false. */
  disabled?: boolean;
};

export type SiblingWrite = {
  path: string;
  writer: string;
  at: number;
  /** True when the write happened after this agent's last read of the path. */
  afterRead: boolean;
};

export class FileStateRegistry {
  private readonly reads = new Map<string, Map<string, ReadStamp>>();
  private readonly lastWriter = new Map<string, WriteStamp>();
  private readonly lockTails = new Map<string, Promise<void>>();
  private readonly now: () => number;
  private readonly maxPathsPerAgent: number;
  private readonly maxWriters: number;
  private seq = 0;
  disabled: boolean;

  constructor(options: FileStateRegistryOptions = {}) {
    this.now = options.now ?? Date.now;
    this.maxPathsPerAgent = positive(options.maxPathsPerAgent, 4096, "maxPathsPerAgent");
    this.maxWriters = positive(options.maxWriters, 4096, "maxWriters");
    this.disabled = options.disabled ?? false;
  }

  // ---- accounting ----------------------------------------------------------

  recordRead(agentId: string, path: string, options: { partial?: boolean; sha256?: string } = {}): void {
    if (this.disabled) return;
    const stamp: ReadStamp = { seq: ++this.seq, at: this.now(), partial: options.partial ?? false };
    if (options.sha256 !== undefined) stamp.sha256 = options.sha256;
    this.setRead(agentId, path, stamp);
  }

  /**
   * Record a successful write (or delete, with `sha256` omitted). A write is an
   * implicit full read for the writer: its own view is now current.
   */
  noteWrite(agentId: string, path: string, options: { sha256?: string } = {}): void {
    if (this.disabled) return;
    const seq = ++this.seq;
    const at = this.now();
    const write: WriteStamp = { agentId, seq, at };
    if (options.sha256 !== undefined) write.sha256 = options.sha256;
    this.lastWriter.delete(path);
    this.lastWriter.set(path, write);
    capMap(this.lastWriter, this.maxWriters);
    const stamp: ReadStamp = { seq, at, partial: false };
    if (options.sha256 !== undefined) stamp.sha256 = options.sha256;
    this.setRead(agentId, path, stamp);
  }

  /** Forget this agent's view of a path (e.g. after it deleted the file). */
  forgetRead(agentId: string, path: string): void {
    this.reads.get(agentId)?.delete(path);
  }

  /**
   * Would a write by `agentId` to `path` be stale? Severity order:
   *   1. sibling_write  — another agent wrote after this agent's last read
   *                       (or this agent never read a file a sibling wrote)
   *   2. external_change — current content hash differs from the read hash
   *   3. partial_read   — last read was a window
   *   4. not_read       — the agent never read an existing, tracked file
   *
   * `currentSha256` is the file's present hash; `undefined` means unknown, and
   * `null` means the file does not exist (a create is never stale).
   * Returns null when the write is safe. Never throws.
   */
  checkStale(agentId: string, path: string, currentSha256?: string | null): FileStaleVerdict | null {
    if (this.disabled) return null;
    if (currentSha256 === null) return null;
    const stamp = this.reads.get(agentId)?.get(path);
    const writer = this.lastWriter.get(path);
    if (!stamp && !writer) return null;

    if (writer && writer.agentId !== agentId && (!stamp || writer.seq > stamp.seq)) {
      return {
        kind: "sibling_write",
        path,
        writer: { agentId: writer.agentId, at: writer.at },
        message: stamp
          ? `${path} was modified by sibling agent "${writer.agentId}" at ${fmt(writer.at)}, after this agent's last read at ${fmt(stamp.at)}. Re-read the file before writing.`
          : `${path} was modified by sibling agent "${writer.agentId}" but this agent never read it. Read the file before writing to avoid overwriting the sibling's changes.`,
      };
    }
    if (stamp) {
      if (currentSha256 !== undefined && stamp.sha256 !== undefined && stamp.sha256 !== currentSha256) {
        return {
          kind: "external_change",
          path,
          message: `${path} was modified since you last read it (external edit or unrecorded writer). Re-read the file before writing.`,
        };
      }
      if (stamp.partial) {
        return {
          kind: "partial_read",
          path,
          message: `${path} was last read with offset/limit (partial view). Re-read the whole file before overwriting it.`,
        };
      }
      return null;
    }
    return {
      kind: "not_read",
      path,
      message: `${path} was not read by this agent. Read the file first so you can write an informed edit.`,
    };
  }

  /** The last recorded writer of `path`, if any. */
  lastWriterOf(path: string): WriteStamp | undefined {
    const w = this.lastWriter.get(path);
    return w ? { ...w } : undefined;
  }

  /**
   * Writes by agents other than `excludeAgentId` at or after `sinceMs`,
   * grouped by writer. Restrict to `paths` when given (e.g. the parent's
   * known reads, for a "your subagent changed files you read" reminder).
   */
  writesSince(excludeAgentId: string, sinceMs: number, paths?: Iterable<string>): Record<string, string[]> {
    if (this.disabled) return {};
    const filter = paths ? new Set(paths) : undefined;
    const out: Record<string, string[]> = {};
    for (const [p, w] of this.lastWriter) {
      if (w.agentId === excludeAgentId || w.at < sinceMs) continue;
      if (filter && !filter.has(p)) continue;
      (out[w.agentId] ??= []).push(p);
    }
    return out;
  }

  /**
   * Every file this agent has read whose last writer is a different agent,
   * flagged `afterRead` when that write invalidated the agent's view. The
   * "what changed under me" query.
   */
  siblingWrites(agentId: string): SiblingWrite[] {
    if (this.disabled) return [];
    const mine = this.reads.get(agentId);
    if (!mine) return [];
    const out: SiblingWrite[] = [];
    for (const [p, stamp] of mine) {
      const w = this.lastWriter.get(p);
      if (!w || w.agentId === agentId) continue;
      out.push({ path: p, writer: w.agentId, at: w.at, afterRead: w.seq > stamp.seq });
    }
    return out.sort((a, b) => a.path.localeCompare(b.path));
  }

  knownReads(agentId: string): string[] {
    if (this.disabled) return [];
    return [...(this.reads.get(agentId)?.keys() ?? [])];
  }

  // ---- locking -------------------------------------------------------------

  /**
   * Run `fn` holding the async lock of every path in `paths`. Paths are
   * de-duplicated and acquired in sorted order, so two callers locking
   * overlapping sets cannot deadlock. Different paths proceed in parallel.
   * Locking works even when the registry is disabled (it is a safety
   * primitive, not accounting).
   */
  async withPathLocks<T>(paths: Iterable<string>, fn: () => Promise<T> | T): Promise<T> {
    const ordered = [...new Set(paths)].sort();
    const releases: Array<() => void> = [];
    try {
      for (const p of ordered) releases.push(await this.acquire(p));
      return await fn();
    } finally {
      for (const release of releases.reverse()) release();
    }
  }

  withPathLock<T>(path: string, fn: () => Promise<T> | T): Promise<T> {
    return this.withPathLocks([path], fn);
  }

  /** True while some caller holds or waits on `path`'s lock. */
  isLocked(path: string): boolean {
    return this.lockTails.has(path);
  }

  clear(): void {
    this.reads.clear();
    this.lastWriter.clear();
  }

  // ---- internals -----------------------------------------------------------

  private async acquire(path: string): Promise<() => void> {
    const previous = this.lockTails.get(path) ?? Promise.resolve();
    let release!: () => void;
    const held = new Promise<void>((resolve) => (release = resolve));
    const tail = previous.then(() => held);
    this.lockTails.set(path, tail);
    await previous;
    return () => {
      release();
      if (this.lockTails.get(path) === tail) this.lockTails.delete(path);
    };
  }

  private setRead(agentId: string, path: string, stamp: ReadStamp): void {
    let mine = this.reads.get(agentId);
    if (!mine) {
      mine = new Map();
      this.reads.set(agentId, mine);
    }
    mine.delete(path); // re-insert so the cap drops least-recently touched
    mine.set(path, stamp);
    capMap(mine, this.maxPathsPerAgent);
  }
}

function capMap<K, V>(map: Map<K, V>, limit: number): void {
  let over = map.size - limit;
  for (const key of map.keys()) {
    if (over-- <= 0) break;
    map.delete(key);
  }
}

function positive(value: number | undefined, fallback: number, name: string): number {
  if (value === undefined) return fallback;
  if (!Number.isInteger(value) || value < 1) throw new RangeError(`${name} must be a positive integer`);
  return value;
}

function fmt(ms: number): string {
  return new Date(ms).toISOString().slice(11, 19);
}
