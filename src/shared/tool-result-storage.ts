/**
 * Tool result persistence — preserve large outputs instead of truncating them.
 *
 * Port of hermes-agent `tools/tool_result_storage.py` + `tools/budget_config.py`.
 *
 * Defense against context-window overflow works at three levels:
 *
 * 1. Per-tool output caps (inside each tool) — not this module.
 * 2. Per-result persistence (`maybePersistToolResult`): a result larger than
 *    the tool's threshold is written to a {@link ToolResultSink} and the
 *    in-context content becomes a `<persisted-output>` block carrying a
 *    preview and the file path, so the model can page through the full output
 *    with a file-read tool.
 * 3. Per-turn aggregate budget (`enforceTurnBudget`): when all tool results of
 *    one assistant turn together exceed the turn budget, the largest
 *    not-yet-persisted results are spilled until the turn fits.
 *
 * Additions over the reference:
 * - Typed outcomes (`inline` | `persisted` | `truncated`) with sha256 and
 *   sizes instead of a bare string, and a non-mutating turn-budget report.
 * - Head + tail preview: long logs usually end with the interesting part (the
 *   error, the summary line), so the preview keeps the last lines too.
 * - Surrogate-safe cuts so previews never split an emoji / astral char.
 * - Path-safe file names: tool-use ids are sanitized (no traversal, no
 *   separators) with a hash suffix so distinct ids never collide.
 * - Content-addressed dedupe in the file sink: the same output persisted
 *   twice reuses the first file.
 * - Turn budget spares pinned (read) tools first, so a model paging through a
 *   persisted file is not immediately re-persisted — the persist → read →
 *   persist loop the reference pins `read_file` against.
 * - `parsePersistedOutput` lets other components (compressor, UIs) recognise
 *   persisted blocks, and `pruneToolResultDir` bounds disk usage by age and
 *   total size.
 */

import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";

export const PERSISTED_OUTPUT_TAG = "<persisted-output>";
export const PERSISTED_OUTPUT_CLOSING_TAG = "</persisted-output>";

export const DEFAULT_RESULT_SIZE_CHARS = 100_000;
export const DEFAULT_TURN_BUDGET_CHARS = 200_000;
export const DEFAULT_PREVIEW_SIZE_CHARS = 1_500;
/** Portion of the preview budget reserved for the tail of the output. */
export const DEFAULT_PREVIEW_TAIL_FRACTION = 0.25;

/**
 * Tools whose thresholds can never be overridden. Read tools are exempt from
 * persistence so reading a persisted file cannot persist it again.
 */
export const PINNED_TOOL_THRESHOLDS: Readonly<Record<string, number>> = Object.freeze({
  read_file: Number.POSITIVE_INFINITY,
  "file.read": Number.POSITIVE_INFINITY,
  Read: Number.POSITIVE_INFINITY,
});

export interface ToolResultBudget {
  /** Per-result threshold in chars (default 100K). */
  defaultResultSize: number;
  /** Aggregate chars allowed across one turn's tool results (default 200K). */
  turnBudget: number;
  /** Inline preview size after persistence (default 1.5K). */
  previewSize: number;
  /** Fraction of the preview given to the tail (0 disables the tail). */
  previewTailFraction: number;
  /** Per-tool thresholds; beat the registry, lose to pins. */
  toolOverrides: Readonly<Record<string, number>>;
}

export const DEFAULT_TOOL_RESULT_BUDGET: Readonly<ToolResultBudget> = Object.freeze({
  defaultResultSize: DEFAULT_RESULT_SIZE_CHARS,
  turnBudget: DEFAULT_TURN_BUDGET_CHARS,
  previewSize: DEFAULT_PREVIEW_SIZE_CHARS,
  previewTailFraction: DEFAULT_PREVIEW_TAIL_FRACTION,
  toolOverrides: Object.freeze({}),
});

/** Optional per-tool registry value (e.g. a tool's declared max result size). */
export type ToolThresholdRegistry = (toolName: string) => number | undefined;

export function createToolResultBudget(overrides: Partial<ToolResultBudget> = {}): ToolResultBudget {
  const budget: ToolResultBudget = {
    ...DEFAULT_TOOL_RESULT_BUDGET,
    ...overrides,
    toolOverrides: { ...(overrides.toolOverrides ?? {}) },
  };
  for (const key of ["defaultResultSize", "turnBudget", "previewSize"] as const) {
    const value = budget[key];
    if (!(typeof value === "number" && value >= 0 && !Number.isNaN(value))) {
      throw new RangeError(`${key} must be a non-negative number`);
    }
  }
  if (!(budget.previewTailFraction >= 0 && budget.previewTailFraction < 1)) {
    throw new RangeError("previewTailFraction must be in [0, 1)");
  }
  return budget;
}

/**
 * Threshold resolution: pinned → toolOverrides → registry (capped at
 * defaultResultSize so a context-scaled budget still constrains tools that
 * declare a large fixed size) → default.
 */
export function resolveToolThreshold(
  toolName: string,
  budget: ToolResultBudget = DEFAULT_TOOL_RESULT_BUDGET,
  registry?: ToolThresholdRegistry,
): number {
  if (Object.prototype.hasOwnProperty.call(PINNED_TOOL_THRESHOLDS, toolName)) {
    return PINNED_TOOL_THRESHOLDS[toolName]!;
  }
  if (Object.prototype.hasOwnProperty.call(budget.toolOverrides, toolName)) {
    return budget.toolOverrides[toolName]!;
  }
  const registered = registry?.(toolName);
  if (registered === undefined || Number.isNaN(registered)) {
    return budget.defaultResultSize;
  }
  if (registered === Number.POSITIVE_INFINITY) {
    return registered;
  }
  return Math.min(registered, budget.defaultResultSize);
}

const CHARS_PER_TOKEN = 4;
const PER_RESULT_WINDOW_FRACTION = 0.15;
const PER_TURN_WINDOW_FRACTION = 0.3;
const MIN_RESULT_SIZE_CHARS = 8_000;
const MIN_TURN_BUDGET_CHARS = 16_000;

/**
 * Scale the budget to a model's context window (tokens). Large models keep the
 * defaults (they act as a cap); small models shrink proportionally, floored so
 * a usable result always survives.
 */
export function budgetForContextWindow(
  contextLength: number | null | undefined,
  base: ToolResultBudget = DEFAULT_TOOL_RESULT_BUDGET,
): ToolResultBudget {
  if (!contextLength || !(contextLength > 0) || !Number.isFinite(contextLength)) {
    return createToolResultBudget(base);
  }
  const windowChars = contextLength * CHARS_PER_TOKEN;
  const perResult = Math.floor(windowChars * PER_RESULT_WINDOW_FRACTION);
  const perTurn = Math.floor(windowChars * PER_TURN_WINDOW_FRACTION);
  return createToolResultBudget({
    ...base,
    defaultResultSize: Math.max(MIN_RESULT_SIZE_CHARS, Math.min(perResult, DEFAULT_RESULT_SIZE_CHARS)),
    turnBudget: Math.max(MIN_TURN_BUDGET_CHARS, Math.min(perTurn, DEFAULT_TURN_BUDGET_CHARS)),
  });
}

/** Do not cut between the halves of a surrogate pair. */
function safeCut(text: string, index: number): number {
  if (index <= 0 || index >= text.length) {
    return Math.max(0, Math.min(index, text.length));
  }
  const code = text.charCodeAt(index - 1);
  return code >= 0xd800 && code <= 0xdbff ? index - 1 : index;
}

export interface ToolResultPreview {
  head: string;
  /** Last lines of the output; empty when the tail is disabled or not needed. */
  tail: string;
  hasMore: boolean;
  /** Characters neither in head nor tail. */
  omittedChars: number;
}

/**
 * Head preview cut at the last newline within budget (when that keeps at least
 * half), plus an optional tail starting at a line boundary.
 */
export function generateToolResultPreview(
  content: string,
  maxChars: number = DEFAULT_PREVIEW_SIZE_CHARS,
  tailFraction: number = 0,
): ToolResultPreview {
  if (content.length <= maxChars) {
    return { head: content, tail: "", hasMore: false, omittedChars: 0 };
  }
  const tailBudget = Math.floor(maxChars * Math.max(0, Math.min(tailFraction, 0.9)));
  const headBudget = maxChars - tailBudget;

  let headEnd = safeCut(content, headBudget);
  const lastNl = content.lastIndexOf("\n", headEnd - 1);
  if (lastNl >= 0 && lastNl + 1 > Math.floor(headBudget / 2)) {
    headEnd = lastNl + 1;
  }
  const head = content.slice(0, headEnd);

  let tail = "";
  if (tailBudget > 0) {
    let tailStart = safeCut(content, content.length - tailBudget);
    if (tailStart < headEnd) {
      tailStart = headEnd;
    }
    const nl = content.indexOf("\n", tailStart);
    // Start at a line boundary when that keeps at least half the tail budget.
    if (nl >= 0 && nl + 1 < content.length && content.length - (nl + 1) >= Math.floor(tailBudget / 2)) {
      tailStart = nl + 1;
    }
    tail = content.slice(tailStart);
  }
  const omittedChars = content.length - head.length - tail.length;
  return { head, tail, hasMore: omittedChars > 0, omittedChars };
}

export function formatResultSize(chars: number): string {
  const kb = chars / 1024;
  return kb >= 1024 ? `${(kb / 1024).toFixed(1)} MB` : `${kb.toFixed(1)} KB`;
}

export function buildPersistedMessage(preview: ToolResultPreview, originalChars: number, filePath: string): string {
  const lines = [
    PERSISTED_OUTPUT_TAG,
    `This tool result was too large (${originalChars.toLocaleString("en-US")} characters, ${formatResultSize(originalChars)}).`,
    `Full output saved to: ${filePath}`,
    "Use the read_file tool with offset and limit to access specific sections of this output.",
    "",
    `Preview (first ${preview.head.length} chars):`,
  ];
  let message = `${lines.join("\n")}\n${preview.head}`;
  if (preview.tail) {
    message += `\n... [${preview.omittedChars.toLocaleString("en-US")} chars omitted] ...\n`;
    message += `Last ${preview.tail.length} chars:\n${preview.tail}`;
  } else if (preview.hasMore) {
    message += "\n...";
  }
  return `${message}\n${PERSISTED_OUTPUT_CLOSING_TAG}`;
}

export interface PersistedOutputReference {
  path: string;
  originalChars: number;
}

/** Recognise a `<persisted-output>` block and pull out its file path and size. */
export function parsePersistedOutput(content: string): PersistedOutputReference | null {
  if (!content.startsWith(PERSISTED_OUTPUT_TAG) || !content.trimEnd().endsWith(PERSISTED_OUTPUT_CLOSING_TAG)) {
    return null;
  }
  const pathMatch = /^Full output saved to: (.+)$/m.exec(content);
  const sizeMatch = /^This tool result was too large \(([\d,]+) characters/m.exec(content);
  if (!pathMatch || !sizeMatch) {
    return null;
  }
  return { path: pathMatch[1]!, originalChars: Number(sizeMatch[1]!.replace(/,/g, "")) };
}

export function isPersistedOutput(content: string): boolean {
  return content.includes(PERSISTED_OUTPUT_TAG);
}

/** Where oversized results go. `write` returns the path the model should read. */
export interface ToolResultSink {
  write(toolUseId: string, content: string): Promise<string>;
}

const SAFE_ID_MAX = 80;

/**
 * Map an arbitrary tool-use id to a safe file name. Ids that are already safe
 * are kept verbatim; anything else is sanitized and suffixed with a hash of
 * the original id so two different ids cannot collide.
 */
export function safeToolResultFileName(toolUseId: string): string {
  const id = String(toolUseId);
  const safe = /^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(id) && id.length <= SAFE_ID_MAX && !id.includes("..");
  if (safe) {
    return `${id}.txt`;
  }
  const digest = createHash("sha256").update(id).digest("hex").slice(0, 12);
  const cleaned = id
    .replace(/[^A-Za-z0-9._-]+/g, "_")
    .replace(/\.{2,}/g, "_")
    .replace(/^[._-]+/, "")
    .slice(0, SAFE_ID_MAX - 13);
  return `${cleaned ? `${cleaned}-` : "result-"}${digest}.txt`;
}

export interface FileToolResultSinkOptions {
  /** Deduplicate identical content to a single file (default true). */
  dedupe?: boolean;
}

/** Writes results under `dir` (0700) as 0600 files, atomically. */
export class FileToolResultSink implements ToolResultSink {
  readonly dir: string;
  private readonly dedupe: boolean;
  private readonly byDigest = new Map<string, string>();
  private counter = 0;

  constructor(dir: string, options: FileToolResultSinkOptions = {}) {
    this.dir = path.resolve(dir);
    this.dedupe = options.dedupe ?? true;
  }

  async write(toolUseId: string, content: string): Promise<string> {
    const digest = createHash("sha256").update(content).digest("hex");
    if (this.dedupe) {
      const existing = this.byDigest.get(digest);
      if (existing && (await fileHasSize(existing, Buffer.byteLength(content)))) {
        return existing;
      }
    }
    await fs.promises.mkdir(this.dir, { recursive: true, mode: 0o700 });
    const target = path.join(this.dir, safeToolResultFileName(toolUseId));
    if (path.dirname(target) !== this.dir) {
      throw new Error(`refusing to write tool result outside ${this.dir}`);
    }
    this.counter += 1;
    const temp = `${target}.${process.pid}.${this.counter}.tmp`;
    await fs.promises.writeFile(temp, content, { encoding: "utf8", mode: 0o600 });
    await fs.promises.rename(temp, target);
    // The target may have held other content before: forget stale digests.
    for (const [key, value] of this.byDigest) {
      if (value === target) {
        this.byDigest.delete(key);
      }
    }
    this.byDigest.set(digest, target);
    return target;
  }
}

async function fileHasSize(filePath: string, bytes: number): Promise<boolean> {
  try {
    return (await fs.promises.stat(filePath)).size === bytes;
  } catch {
    return false;
  }
}

/** In-memory sink for tests and sandboxes without a writable disk. */
export class MemoryToolResultSink implements ToolResultSink {
  readonly files = new Map<string, string>();
  constructor(private readonly prefix = "/memory/tool-results") {}
  async write(toolUseId: string, content: string): Promise<string> {
    const target = `${this.prefix}/${safeToolResultFileName(toolUseId)}`;
    this.files.set(target, content);
    return target;
  }
}

export type PersistAction = "inline" | "persisted" | "truncated";

export interface PersistOutcome {
  /** What to place in context. */
  content: string;
  action: PersistAction;
  originalChars: number;
  threshold: number;
  path?: string;
  sha256?: string;
  /** Why persistence fell back to inline truncation. */
  error?: string;
}

export interface PersistToolResultOptions {
  content: string;
  toolName: string;
  toolUseId: string;
  sink?: ToolResultSink | null;
  budget?: ToolResultBudget;
  registry?: ToolThresholdRegistry;
  /** Explicit threshold; beats every other source (including pins). */
  threshold?: number;
}

/** Layer 2: persist an oversized result and return a preview + path reference. */
export async function maybePersistToolResult(options: PersistToolResultOptions): Promise<PersistOutcome> {
  const budget = options.budget ?? DEFAULT_TOOL_RESULT_BUDGET;
  const { content } = options;
  const threshold = options.threshold ?? resolveToolThreshold(options.toolName, budget, options.registry);
  const originalChars = content.length;
  if (threshold === Number.POSITIVE_INFINITY || originalChars <= threshold) {
    return { content, action: "inline", originalChars, threshold };
  }
  // Already a persisted block: never wrap it again.
  if (parsePersistedOutput(content)) {
    return { content, action: "inline", originalChars, threshold };
  }

  const preview = generateToolResultPreview(content, budget.previewSize, budget.previewTailFraction);
  const sha256 = createHash("sha256").update(content).digest("hex");
  let error: string | undefined;
  if (options.sink) {
    try {
      const filePath = await options.sink.write(options.toolUseId, content);
      return {
        content: buildPersistedMessage(preview, originalChars, filePath),
        action: "persisted",
        originalChars,
        threshold,
        path: filePath,
        sha256,
      };
    } catch (caught) {
      error = caught instanceof Error ? caught.message : String(caught);
    }
  } else {
    error = "no sink configured";
  }

  let truncated = preview.head;
  if (preview.tail) {
    truncated += `\n... [${preview.omittedChars.toLocaleString("en-US")} chars omitted] ...\n${preview.tail}`;
  }
  truncated += `\n\n[Truncated: tool response was ${originalChars.toLocaleString("en-US")} chars. Full output could not be saved.]`;
  return { content: truncated, action: "truncated", originalChars, threshold, sha256, error };
}

export interface TurnToolResult {
  content: string;
  toolCallId?: string;
  toolName?: string;
}

export interface TurnBudgetReport<T extends TurnToolResult> {
  results: T[];
  totalBefore: number;
  totalAfter: number;
  budget: number;
  /** Indices that were spilled, in spill order. */
  spilled: Array<{ index: number; toolCallId: string; action: PersistAction; before: number; after: number }>;
  /** True when spilling everything eligible still left the turn over budget. */
  overBudget: boolean;
}

export interface EnforceTurnBudgetOptions {
  sink?: ToolResultSink | null;
  budget?: ToolResultBudget;
}

/**
 * Layer 3: if the turn's tool results exceed the budget, persist the largest
 * not-yet-persisted results until it fits. Pinned (read) tools are spilled
 * only after everything else. Returns copies; inputs are not mutated.
 */
export async function enforceTurnBudget<T extends TurnToolResult>(
  results: readonly T[],
  options: EnforceTurnBudgetOptions = {},
): Promise<TurnBudgetReport<T>> {
  const budget = options.budget ?? DEFAULT_TOOL_RESULT_BUDGET;
  const out = results.map((result) => ({ ...result }));
  const totalBefore = out.reduce((sum, result) => sum + result.content.length, 0);
  let total = totalBefore;
  const spilled: TurnBudgetReport<T>["spilled"] = [];

  if (total > budget.turnBudget) {
    const isPinned = (name: string | undefined) =>
      name !== undefined && Object.prototype.hasOwnProperty.call(PINNED_TOOL_THRESHOLDS, name);
    const candidates = out
      .map((result, index) => ({ index, size: result.content.length, pinned: isPinned(result.toolName) }))
      .filter(({ index }) => !isPersistedOutput(out[index]!.content))
      .sort((a, b) => Number(a.pinned) - Number(b.pinned) || b.size - a.size || a.index - b.index);

    for (const { index, size } of candidates) {
      if (total <= budget.turnBudget) {
        break;
      }
      const result = out[index]!;
      const toolCallId = result.toolCallId ?? `budget_${index}`;
      const outcome = await maybePersistToolResult({
        content: result.content,
        toolName: "__budget_enforcement__",
        toolUseId: toolCallId,
        sink: options.sink,
        budget,
        threshold: 0,
      });
      if (outcome.content !== result.content && outcome.content.length < size) {
        total += outcome.content.length - size;
        result.content = outcome.content;
        spilled.push({ index, toolCallId, action: outcome.action, before: size, after: outcome.content.length });
      }
    }
  }

  return {
    results: out,
    totalBefore,
    totalAfter: total,
    budget: budget.turnBudget,
    spilled,
    overBudget: total > budget.turnBudget,
  };
}

export interface PruneToolResultsOptions {
  /** Delete files older than this (ms). */
  maxAgeMs?: number;
  /** Then delete oldest files until the directory is under this many bytes. */
  maxTotalBytes?: number;
  now?: number;
}

export interface PruneToolResultsReport {
  removed: string[];
  keptFiles: number;
  keptBytes: number;
}

/** Retention for a tool-result directory: age cutoff, then a size cap (oldest first). */
export async function pruneToolResultDir(dir: string, options: PruneToolResultsOptions = {}): Promise<PruneToolResultsReport> {
  const now = options.now ?? Date.now();
  let names: string[];
  try {
    names = await fs.promises.readdir(dir);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") {
      return { removed: [], keptFiles: 0, keptBytes: 0 };
    }
    throw error;
  }
  const files: Array<{ file: string; mtime: number; size: number }> = [];
  for (const name of names) {
    if (!name.endsWith(".txt")) {
      continue;
    }
    const file = path.join(dir, name);
    try {
      const stat = await fs.promises.lstat(file);
      if (stat.isFile()) {
        files.push({ file, mtime: stat.mtimeMs, size: stat.size });
      }
    } catch {
      // vanished between readdir and stat
    }
  }
  files.sort((a, b) => a.mtime - b.mtime || a.file.localeCompare(b.file));
  const removed: string[] = [];
  const remove = async (file: string) => {
    await fs.promises.rm(file, { force: true });
    removed.push(file);
  };
  let kept = files;
  if (options.maxAgeMs !== undefined) {
    const cutoff = now - options.maxAgeMs;
    const next: typeof files = [];
    for (const entry of kept) {
      if (entry.mtime < cutoff) {
        await remove(entry.file);
      } else {
        next.push(entry);
      }
    }
    kept = next;
  }
  let bytes = kept.reduce((sum, entry) => sum + entry.size, 0);
  if (options.maxTotalBytes !== undefined) {
    while (kept.length > 0 && bytes > options.maxTotalBytes) {
      const oldest = kept.shift()!;
      bytes -= oldest.size;
      await remove(oldest.file);
    }
  }
  return { removed, keptFiles: kept.length, keptBytes: bytes };
}
