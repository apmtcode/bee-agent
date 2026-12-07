/**
 * Automatic context-window compaction — port of hermes-agent
 * `agent/context_compressor.py`.
 *
 * Algorithm (one `compress()` call):
 *   1. Cheap pre-pass, no LLM: dedupe identical tool outputs, replace old tool
 *      results with informative one-liners (`[read_file] read a.ts from line 1
 *      (3,400 chars)`), strip old screenshots, shrink huge tool-call arguments
 *      *inside* the parsed JSON so they stay valid.
 *   2. Protect the head (system prompt + first N messages on the first
 *      compaction only — the head decays afterwards so early turns don't
 *      fossilize).
 *   3. Protect the tail by token budget (1.5× soft ceiling, bounded message
 *      floor), never splitting an assistant tool_call group, and always keeping
 *      the latest user message and the latest visible assistant reply.
 *   4. Summarize the middle with a structured "historical handoff" template
 *      through an injected completion; re-compactions update the previous
 *      summary iteratively instead of summarizing a summary.
 *   5. Insert the summary with a role that keeps user/assistant alternation (or
 *      merge it into the first tail message), add an end marker, repair
 *      orphaned tool pairs, strip historical images.
 *
 * Failure handling: an auth failure (401/403) always aborts and returns the
 * transcript unchanged; other failures abort when `abortOnSummaryFailure` is
 * set, otherwise a deterministic fallback summary (recent asks, tool actions,
 * files, errors) is inserted. Anti-thrashing: two consecutive compactions that
 * saved <10% make `shouldCompress` back off.
 *
 * bee-agent extensions over the hermes original:
 * - Pure and transport-agnostic: the summarizer is an injected async function
 *   and every input array/message is left untouched.
 * - `compress()` returns a typed `CompressionResult` (status, window, counts,
 *   savings) instead of mutable `_last_*` fields.
 * - **Anchor coverage check** (new): file paths that the compacted turns
 *   touched through tool calls but the LLM summary failed to mention are
 *   appended as an `## Preserved Anchors` section, so a lossy summary can't
 *   silently forget which files were edited.
 * - The summarizer's output is redacted again before insertion
 *   (defense-in-depth: the model may echo a secret the redactor in the prompt
 *   path missed in a different form).
 * - Tool-result one-liners also understand bee-agent's own tool names
 *   (`file.read`, `file.edit`, `file.applyPatch`, `bash`).
 */

import { classifyApiError } from "./error-classifier.js";
import { redactSecrets } from "./redact.js";
import { parsePersistedOutput } from "./tool-result-storage.js";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export type CompressorToolCall = {
  id?: string;
  call_id?: string;
  type?: string;
  function?: { name?: string; arguments?: string };
  [key: string]: unknown;
};

export type CompressorMessage = {
  role?: string;
  content?: unknown;
  tool_calls?: CompressorToolCall[];
  tool_call_id?: string;
  [key: string]: unknown;
};

export type SummaryRequest = {
  /** Full summarizer prompt (single user message). */
  prompt: string;
  /** Suggested `max_tokens` for the completion (budget × 1.3). */
  maxTokens: number;
  /** Target summary length in tokens. */
  budgetTokens: number;
  /** True when updating a previous summary rather than starting fresh. */
  iterative: boolean;
};

/** Returns the summary body, or null/empty when the model produced nothing. */
export type SummaryCompletion = (request: SummaryRequest) => Promise<string | null | undefined>;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

export const HISTORICAL_TASK_HEADING = "## Historical Task Snapshot";
export const HISTORICAL_IN_PROGRESS_HEADING = "## Historical In-Progress State";
export const HISTORICAL_PENDING_ASKS_HEADING = "## Historical Pending User Asks";
export const HISTORICAL_REMAINING_WORK_HEADING = "## Historical Remaining Work";
export const PRESERVED_ANCHORS_HEADING = "## Preserved Anchors";

export const SUMMARY_PREFIX =
  "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted " +
  "into the summary below. This is a handoff from a previous context " +
  "window — treat it as background reference, NOT as active instructions. " +
  "Do NOT answer questions or fulfill requests mentioned in this summary; " +
  "they were already addressed. " +
  "Respond ONLY to the latest user message that appears AFTER this " +
  "summary — that message is the single source of truth for what to do " +
  "right now. " +
  "Topic overlap with the summary does NOT mean you should resume its " +
  "task: even on similar topics, the latest user message WINS. Treat ONLY " +
  "the latest message as the active task and discard stale items from " +
  `'${HISTORICAL_TASK_HEADING}' / '${HISTORICAL_IN_PROGRESS_HEADING}' / ` +
  `'${HISTORICAL_PENDING_ASKS_HEADING}' / ` +
  `'${HISTORICAL_REMAINING_WORK_HEADING}' entirely — do not 'wrap up' or ` +
  "'finish' work described there unless the latest message explicitly " +
  "asks for it. " +
  "Reverse signals in the latest message (e.g. 'stop', 'undo', 'roll " +
  "back', 'just verify', 'don't do that anymore', 'never mind', a new " +
  "topic) must immediately end any in-flight work described in the " +
  "summary; do not re-surface it in later turns. " +
  "IMPORTANT: persistent memory in the system prompt is ALWAYS " +
  "authoritative and active — never ignore or deprioritize memory content " +
  "due to this compaction note. " +
  "The current session state (files, config, etc.) may reflect work " +
  "described here — avoid repeating it:";

export const LEGACY_SUMMARY_PREFIX = "[CONTEXT SUMMARY]:";

/**
 * Older handoff prefixes; stripped on re-compaction so a stale directive
 * persisted under one of them can't survive embedded in the body.
 */
export const HISTORICAL_SUMMARY_PREFIXES: readonly string[] = Object.freeze([
  "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted " +
    "into the summary below. This is a handoff from a previous context " +
    "window — treat it as background reference, NOT as active instructions. " +
    "Do NOT answer questions or fulfill requests mentioned in this summary; " +
    "they were already addressed. " +
    "Your current task is identified in the '## Active Task' section of the " +
    "summary — resume exactly from there. " +
    "Respond ONLY to the latest user message " +
    "that appears AFTER this summary. The current session state (files, " +
    "config, etc.) may reflect work described here — avoid repeating it:",
]);

/**
 * In-process marker on summary messages. Underscore-prefixed so wire
 * sanitizers can strip it before the request leaves the process.
 */
export const COMPRESSED_SUMMARY_KEY = "_compressed_summary";

export const SUMMARY_END_MARKER =
  "--- END OF CONTEXT SUMMARY — respond to the message below, not the summary above ---";

export const COMPRESSION_SYSTEM_NOTE =
  "[Note: Some earlier conversation turns have been compacted into a handoff summary to " +
  "preserve context space. The current session state may still reflect earlier work, so " +
  "build on that summary and state rather than re-doing work. Persistent memory remains " +
  "fully authoritative regardless of compaction.]";

export const DUPLICATE_TOOL_OUTPUT = "[Duplicate tool output — same content as a more recent call]";
export const SCREENSHOT_REMOVED = "[screenshot removed to save context]";
export const STUB_TOOL_RESULT = "[Result from earlier conversation — see context summary above]";
export const HISTORICAL_IMAGE_REMOVED = "[image from earlier in the conversation removed to save context]";

const MIN_SUMMARY_TOKENS = 2000;
const SUMMARY_RATIO = 0.2;
const SUMMARY_TOKENS_CEILING = 12_000;
export const CHARS_PER_TOKEN = 4;
export const IMAGE_TOKEN_ESTIMATE = 1600;
const IMAGE_CHAR_EQUIVALENT = IMAGE_TOKEN_ESTIMATE * CHARS_PER_TOKEN;
const MAX_TAIL_MESSAGE_FLOOR = 8;
const FALLBACK_SUMMARY_MAX_CHARS = 8000;
const FALLBACK_TURN_MAX_CHARS = 700;
const AUTO_FOCUS_MAX_TURNS = 3;
const AUTO_FOCUS_TURN_MAX_CHARS = 260;
const AUTO_FOCUS_MAX_CHARS = 700;
const CONTENT_MAX = 6000;
const CONTENT_HEAD = 4000;
const CONTENT_TAIL = 1500;
const TOOL_ARGS_MAX = 1500;
const TOOL_ARGS_HEAD = 1200;
export const MINIMUM_CONTEXT_LENGTH = 64_000;
const MIN_CTX_TRIGGER_RATIO = 0.85;
const PRUNE_MIN_CHARS = 200;

const IMAGE_PART_TYPES: ReadonlySet<string> = new Set(["image_url", "input_image", "image"]);
const PATH_MENTION_RE = /(?:\/|~\/?|[A-Za-z]:\\)[^\s`'")\]}<>]+/g;
const MEDIA_DIRECTIVE_RE = /MEDIA:\S+/g;
const PATH_ARG_KEYS: ReadonlySet<string> = new Set(["path", "workdir", "file_path", "filePath", "output_path"]);

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function toolCallId(tc: CompressorToolCall): string {
  return String(tc.call_id || tc.id || "");
}

function toolCallNameAndArgs(tc: CompressorToolCall): [string, string] {
  const fn = isRecord(tc.function) ? tc.function : {};
  return [String(fn.name || "unknown"), String(fn.arguments || "")];
}

function dedupeAppend(items: string[], value: string, limit: number): void {
  const v = value.trim();
  if (v && !items.includes(v) && items.length < limit) items.push(v);
}

function collectPathMentions(text: string, into: string[], limit = 12): void {
  for (const match of text.matchAll(PATH_MENTION_RE)) {
    dedupeAppend(into, match[0].replace(/[.,:;]+$/, ""), limit);
  }
}

function isImagePart(part: unknown): boolean {
  return isRecord(part) && typeof part.type === "string" && IMAGE_PART_TYPES.has(part.type);
}

/** Effective char length for budgeting: text parts + a flat cost per image. */
export function contentLengthForBudget(content: unknown): number {
  if (typeof content === "string") return content.length;
  if (!Array.isArray(content)) return content == null ? 0 : String(content).length;
  let total = 0;
  for (const part of content) {
    if (typeof part === "string") total += part.length;
    else if (!isRecord(part)) total += String(part).length;
    else if (isImagePart(part)) total += IMAGE_CHAR_EQUIVALENT;
    else total += typeof part.text === "string" ? part.text.length : 0;
  }
  return total;
}

/** Best-effort text view of message content (strings and text parts). */
export function contentText(content: unknown): string {
  if (content == null) return "";
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    const parts: string[] = [];
    for (const item of content) {
      if (typeof item === "string") parts.push(item);
      else if (isRecord(item) && typeof item.text === "string") parts.push(item.text);
    }
    return parts.filter(Boolean).join("\n");
  }
  return String(content);
}

function appendTextToContent(content: unknown, text: string, prepend = false): unknown {
  if (content == null) return text;
  if (typeof content === "string") return prepend ? text + content : content + text;
  if (Array.isArray(content)) {
    const block = { type: "text", text };
    return prepend ? [block, ...content] : [...content, block];
  }
  const rendered = String(content);
  return prepend ? text + rendered : rendered + text;
}

/** Rough token estimate for one message (content + tool-call args + 10 overhead). */
export function estimateMessageTokens(msg: CompressorMessage): number {
  let tokens = Math.floor(contentLengthForBudget(msg.content ?? "") / CHARS_PER_TOKEN) + 10;
  for (const tc of msg.tool_calls ?? []) {
    if (isRecord(tc)) tokens += Math.floor(toolCallNameAndArgs(tc)[1].length / CHARS_PER_TOKEN);
  }
  return tokens;
}

export function estimateMessagesTokens(messages: readonly CompressorMessage[]): number {
  let total = 0;
  for (const m of messages) total += estimateMessageTokens(m);
  return total;
}

function hashString(text: string): string {
  // FNV-1a 64-bit (two 32-bit lanes) — dedupe key only, not security relevant.
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ c, 0x5bd1e995) >>> 0;
  }
  return `${h1.toString(16)}:${h2.toString(16)}:${text.length}`;
}

function truncateMiddle(text: string): string {
  if (text.length <= CONTENT_MAX) return text;
  return `${text.slice(0, CONTENT_HEAD)}\n...[truncated]...\n${text.slice(-CONTENT_TAIL)}`;
}

function parseArgs(args: string): Record<string, unknown> {
  if (!args) return {};
  try {
    const parsed: unknown = JSON.parse(args);
    return isRecord(parsed) ? parsed : {};
  } catch {
    return {};
  }
}

function str(value: unknown, fallback = "?"): string {
  if (value === undefined || value === null || value === "") return fallback;
  return typeof value === "string" ? value : JSON.stringify(value);
}

function clip(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, max - 3)}...` : text;
}

const fmt = (n: number) => n.toLocaleString("en-US");

// ---------------------------------------------------------------------------
// Tool-result one-liners and argument shrinking
// ---------------------------------------------------------------------------

/**
 * Informative one-line description of a tool call + result, used when old
 * tool output is pruned (instead of a content-free placeholder).
 */
export function summarizeToolResult(toolName: string, toolArgs: string, toolContent: string): string {
  const args = parseArgs(toolArgs);
  const content = toolContent || "";
  const len = content.length;
  const lines = content.trim() ? content.split("\n").length : 0;

  switch (toolName) {
    case "terminal":
    case "bash":
    case "shell": {
      const cmd = clip(str(args.command, ""), 80);
      const exit = /"exit_?[cC]ode"\s*:\s*(-?\d+)/.exec(content)?.[1] ?? "?";
      return `[${toolName}] ran \`${cmd}\` -> exit ${exit}, ${lines} lines output`;
    }
    case "read_file":
    case "file.read":
      return `[${toolName}] read ${str(args.path ?? args.file_path)} from line ${str(args.offset, "1")} (${fmt(len)} chars)`;
    case "write_file":
    case "file.write": {
      const body = typeof args.content === "string" ? args.content : "";
      return `[${toolName}] wrote to ${str(args.path ?? args.file_path)} (${body ? body.split("\n").length : "?"} lines)`;
    }
    case "search_files":
    case "grep": {
      const count = /"total_count"\s*:\s*(\d+)/.exec(content)?.[1] ?? "?";
      return `[${toolName}] ${str(args.target, "content")} search for '${str(args.pattern)}' in ${str(args.path, ".")} -> ${count} matches`;
    }
    case "patch":
    case "file.edit":
    case "file.multiEdit":
      return `[${toolName}] ${str(args.mode, "replace")} in ${str(args.path ?? args.file_path)} (${fmt(len)} chars result)`;
    case "file.applyPatch":
      return `[${toolName}] applied V4A patch (${fmt(len)} chars result)`;
    case "web_search":
      return `[web_search] query='${str(args.query)}' (${fmt(len)} chars result)`;
    case "web_extract": {
      const urls = Array.isArray(args.urls) ? args.urls : [];
      let desc = urls.length ? String(urls[0]) : "?";
      if (urls.length > 1) desc += ` (+${urls.length - 1} more)`;
      return `[web_extract] ${desc} (${fmt(len)} chars)`;
    }
    case "delegate_task":
      return `[delegate_task] '${clip(str(args.goal, ""), 60)}' (${fmt(len)} chars result)`;
    case "execute_code": {
      const code = str(args.code, "");
      const preview = code.slice(0, 60).replace(/\n/g, " ") + (code.length > 60 ? "..." : "");
      return `[execute_code] \`${preview}\` (${lines} lines output)`;
    }
    case "memory":
      return `[memory] ${str(args.action)} on ${str(args.target)}`;
    case "todo":
      return "[todo] updated task list";
    case "clarify":
      return "[clarify] asked user a question";
    default:
      break;
  }
  if (toolName.startsWith("browser_")) {
    const detail = args.url ? ` ${str(args.url)}` : args.ref ? ` ref=${str(args.ref)}` : "";
    return `[${toolName}]${detail} (${fmt(len)} chars)`;
  }
  let first = "";
  for (const [k, v] of Object.entries(args).slice(0, 2)) first += ` ${k}=${str(v, "").slice(0, 40)}`;
  return `[${toolName}]${first} (${fmt(len)} chars result)`;
}

/**
 * Shrink long string leaves inside a tool-call arguments JSON blob while
 * keeping it valid JSON. Non-JSON arguments are returned unchanged (a byte
 * slice would produce an unterminated string providers reject with a 400).
 */
export function truncateToolCallArgsJson(args: string, headChars = 200): string {
  let parsed: unknown;
  try {
    parsed = JSON.parse(args);
  } catch {
    return args;
  }
  const shrink = (node: unknown): unknown => {
    if (typeof node === "string") return node.length > headChars ? `${node.slice(0, headChars)}...[truncated]` : node;
    if (Array.isArray(node)) return node.map(shrink);
    if (isRecord(node)) return Object.fromEntries(Object.entries(node).map(([k, v]) => [k, shrink(v)]));
    return node;
  };
  return JSON.stringify(shrink(parsed));
}

function stripImageParts(parts: unknown[], placeholder: string): unknown[] | null {
  let had = false;
  const out = parts.map((p) => {
    if (isImagePart(p)) {
      had = true;
      return { type: "text", text: placeholder };
    }
    return p;
  });
  return had ? out : null;
}

// ---------------------------------------------------------------------------
// Persisted-output pointers (bee-agent extension)
// ---------------------------------------------------------------------------

const PERSISTED_POINTER_RE = /^\[([^\]\n]*)\] full output persisted \(([\d,]+) chars\) at: (.+)$/;

export type PersistedPointer = { tool: string; path: string; originalChars: number };

/**
 * One-line replacement for a `<persisted-output>` block: keeps the tool name,
 * original size and — crucially — the path to the full output on disk.
 */
export function formatPersistedPointer(toolName: string, filePath: string, originalChars: number): string {
  const safePath = filePath.replace(/[\r\n]+/g, " ");
  return `[${toolName.replace(/[\]\n]/g, "")}] full output persisted (${fmt(originalChars)} chars) at: ${safePath}`;
}

/** Recognise a pointer produced by {@link formatPersistedPointer}. */
export function parsePersistedPointer(content: string): PersistedPointer | null {
  const m = PERSISTED_POINTER_RE.exec(content.trim());
  if (!m) return null;
  return { tool: m[1]!, path: m[3]!.trim(), originalChars: Number(m[2]!.replace(/,/g, "")) };
}

/**
 * Paths of full tool outputs persisted to disk, found in either raw
 * `<persisted-output>` blocks or collapsed pointers (deduped, capped).
 */
export function collectPersistedOutputPaths(turns: readonly CompressorMessage[], limit = 24): string[] {
  const paths: string[] = [];
  for (const msg of turns) {
    if (msg.role !== "tool" || typeof msg.content !== "string") continue;
    const ref = parsePersistedOutput(msg.content) ?? parsePersistedPointer(msg.content);
    if (ref) dedupeAppend(paths, ref.path, limit);
  }
  return paths;
}

// ---------------------------------------------------------------------------
// Phase 1: prune old tool results
// ---------------------------------------------------------------------------

export type PruneOptions = {
  /** Message-count floor for the protected tail. */
  protectTailCount: number;
  /** Token budget for the protected tail (takes priority; count is a floor). */
  protectTailTokens?: number;
};

export type PruneResult = { messages: CompressorMessage[]; pruned: number; boundary: number };

/**
 * Replace old tool outputs with one-line summaries, dedupe identical outputs
 * (newest copy kept), strip old screenshots and shrink large tool-call
 * arguments outside the protected tail. Never mutates the input.
 */
export function pruneOldToolResults(messages: readonly CompressorMessage[], options: PruneOptions): PruneResult {
  if (messages.length === 0) return { messages: [], pruned: 0, boundary: 0 };
  const result: CompressorMessage[] = messages.map((m) => ({ ...m }));
  const n = result.length;
  let pruned = 0;

  const callIndex = new Map<string, [string, string]>();
  for (const msg of result) {
    if (msg.role !== "assistant") continue;
    for (const tc of msg.tool_calls ?? []) {
      if (isRecord(tc)) callIndex.set(toolCallId(tc), toolCallNameAndArgs(tc));
    }
  }

  let boundary: number;
  const minProtect = Math.min(Math.max(0, options.protectTailCount), n);
  if (options.protectTailTokens !== undefined && options.protectTailTokens > 0) {
    let accumulated = 0;
    let budgetBoundary = n;
    for (let i = n - 1; i >= 0; i--) {
      const t = estimateMessageTokens(result[i]!);
      if (accumulated + t > options.protectTailTokens && n - i >= minProtect) break;
      accumulated += t;
      budgetBoundary = i;
    }
    // Apply the floor in count space (max of budget-protected and floor).
    boundary = n - Math.max(n - budgetBoundary, minProtect);
  } else {
    boundary = n - minProtect;
  }

  // Pass 1: dedupe identical (substantial, string) tool outputs; newest wins.
  const seen = new Set<string>();
  for (let i = n - 1; i >= 0; i--) {
    const msg = result[i]!;
    if (msg.role !== "tool" || typeof msg.content !== "string" || msg.content.length < PRUNE_MIN_CHARS) continue;
    const h = hashString(msg.content);
    if (seen.has(h)) {
      result[i] = { ...msg, content: DUPLICATE_TOOL_OUTPUT };
      pruned++;
    } else {
      seen.add(h);
    }
  }

  // Pass 2: summarize old tool results; strip old screenshots.
  for (let i = 0; i < boundary; i++) {
    const msg = result[i]!;
    if (msg.role !== "tool") continue;
    const content = msg.content;
    if (Array.isArray(content)) {
      const stripped = stripImageParts(content, SCREENSHOT_REMOVED);
      if (stripped) {
        result[i] = { ...msg, content: stripped };
        pruned++;
      }
      continue;
    }
    if (typeof content !== "string") continue;
    const persisted = parsePersistedOutput(content);
    if (persisted) {
      // Keep the pointer to the full output: a generic one-liner would drop
      // the only path the model can read to recover the exact result.
      const [name] = callIndex.get(String(msg.tool_call_id ?? "")) ?? ["unknown", ""];
      result[i] = { ...msg, content: formatPersistedPointer(name, persisted.path, persisted.originalChars) };
      pruned++;
      continue;
    }
    if (content.length <= PRUNE_MIN_CHARS) continue;
    if (content.startsWith("[Duplicate tool output")) continue;
    const [name, args] = callIndex.get(String(msg.tool_call_id ?? "")) ?? ["unknown", ""];
    result[i] = { ...msg, content: summarizeToolResult(name, args, content) };
    pruned++;
  }

  // Pass 3: shrink large tool-call arguments outside the tail (JSON-safe).
  for (let i = 0; i < boundary; i++) {
    const msg = result[i]!;
    if (msg.role !== "assistant" || !msg.tool_calls?.length) continue;
    let modified = false;
    const calls = msg.tool_calls.map((tc) => {
      if (!isRecord(tc) || !isRecord(tc.function)) return tc;
      const args = String(tc.function.arguments ?? "");
      if (args.length <= 500) return tc;
      const next = truncateToolCallArgsJson(args);
      if (next === args) return tc;
      modified = true;
      return { ...tc, function: { ...tc.function, arguments: next } };
    });
    if (modified) result[i] = { ...msg, tool_calls: calls };
  }

  return { messages: result, pruned, boundary };
}

// ---------------------------------------------------------------------------
// Summary prefix handling
// ---------------------------------------------------------------------------

/** Remove the current, legacy or historical handoff prefix and the end marker. */
export function stripSummaryPrefix(summary: string): string {
  let text = (summary || "").trim();
  for (const prefix of [SUMMARY_PREFIX, LEGACY_SUMMARY_PREFIX, ...HISTORICAL_SUMMARY_PREFIXES]) {
    if (text.startsWith(prefix)) {
      text = text.slice(prefix.length).trimStart();
      break;
    }
  }
  if (text.endsWith(SUMMARY_END_MARKER)) text = text.slice(0, -SUMMARY_END_MARKER.length).trimEnd();
  return text;
}

/** Normalize summary text to the current handoff format. */
export function withSummaryPrefix(summary: string): string {
  const body = stripSummaryPrefix(summary);
  return body ? `${SUMMARY_PREFIX}\n${body}` : SUMMARY_PREFIX;
}

export function isContextSummaryContent(content: unknown): boolean {
  const text = contentText(content).trimStart();
  return [SUMMARY_PREFIX, LEGACY_SUMMARY_PREFIX, ...HISTORICAL_SUMMARY_PREFIXES].some((p) => text.startsWith(p));
}

export function hasCompressedSummaryMetadata(message: unknown): boolean {
  return isRecord(message) && Boolean(message[COMPRESSED_SUMMARY_KEY]);
}

/** Compact focus hint from the most recent real user turns (redacted). */
export function deriveAutoFocusTopic(messages: readonly CompressorMessage[]): string | undefined {
  const candidates: string[] = [];
  for (let i = messages.length - 1; i >= 0 && candidates.length < AUTO_FOCUS_MAX_TURNS; i--) {
    const msg = messages[i]!;
    if (msg.role !== "user" || isContextSummaryContent(msg.content)) continue;
    let text = redactSecrets(contentText(msg.content).trim()).split(/\s+/).filter(Boolean).join(" ");
    if (!text) continue;
    if (text.length > AUTO_FOCUS_TURN_MAX_CHARS) text = `${text.slice(0, AUTO_FOCUS_TURN_MAX_CHARS - 1).trimEnd()}…`;
    candidates.push(text);
  }
  if (candidates.length === 0) return undefined;
  candidates.reverse();
  let focus = `Recent user focus:\n${candidates.map((c) => `- ${c}`).join("\n")}`;
  if (focus.length > AUTO_FOCUS_MAX_CHARS) focus = `${focus.slice(0, AUTO_FOCUS_MAX_CHARS - 1).trimEnd()}…`;
  return focus;
}

// ---------------------------------------------------------------------------
// Summarizer input + prompt
// ---------------------------------------------------------------------------

/** Labeled, redacted, truncated transcript for the summarizer. */
export function serializeForSummary(turns: readonly CompressorMessage[]): string {
  const parts: string[] = [];
  for (const msg of turns) {
    const role = msg.role ?? "unknown";
    let content = redactSecrets(contentText(msg.content)).replace(MEDIA_DIRECTIVE_RE, "[media attachment]");
    content = truncateMiddle(content);
    if (role === "tool") {
      parts.push(`[TOOL RESULT ${msg.tool_call_id ?? ""}]: ${content}`);
      continue;
    }
    if (role === "assistant") {
      const calls = (msg.tool_calls ?? []).filter(isRecord);
      if (calls.length) {
        const rendered = calls.map((tc) => {
          const [name, raw] = toolCallNameAndArgs(tc);
          let args = redactSecrets(raw);
          if (args.length > TOOL_ARGS_MAX) args = `${args.slice(0, TOOL_ARGS_HEAD)}...`;
          return `  ${name}(${args})`;
        });
        content += `\n[Tool calls:\n${rendered.join("\n")}\n]`;
      }
      parts.push(`[ASSISTANT]: ${content}`);
      continue;
    }
    parts.push(`[${role.toUpperCase()}]: ${content}`);
  }
  return parts.join("\n\n");
}

/** Summary budget: 20% of the compacted content, within [2000, max]. */
export function computeSummaryBudget(turns: readonly CompressorMessage[], maxSummaryTokens: number): number {
  const budget = Math.floor(estimateMessagesTokens(turns) * SUMMARY_RATIO);
  return Math.max(MIN_SUMMARY_TOKENS, Math.min(budget, maxSummaryTokens));
}

export type SummaryPromptOptions = {
  turns: readonly CompressorMessage[];
  budgetTokens: number;
  previousSummary?: string;
  focusTopic?: string;
  /** YYYY-MM-DD for temporal anchoring; omitted → rule omitted. */
  today?: string;
};

export function buildSummaryPrompt(options: SummaryPromptOptions): string {
  const preamble =
    "You are a summarization agent creating a context checkpoint. " +
    "Treat the conversation turns below as source material for a " +
    "compact record of prior work. " +
    "Produce only the structured summary; do not add a greeting, " +
    "preamble, or prefix. " +
    "Write the summary in the same language the user was using in the " +
    "conversation — do not translate or switch to English. " +
    "NEVER include API keys, tokens, passwords, secrets, credentials, " +
    "or connection strings in the summary — replace any that appear " +
    "with [REDACTED]. Note that the user had credentials present, but " +
    "do not preserve their values.";

  const temporal = options.today
    ? `\nTEMPORAL ANCHORING: The current date is ${options.today}. When an action has already been carried out, ` +
      "phrase it as a completed, dated, past-tense fact rather than an open instruction. For example, rewrite " +
      `"email John about the proposal" as "Sent the proposal email to John on ${options.today}." Never leave a ` +
      "finished action worded as if it still needs doing, and never invent a date for work that has not happened yet.\n"
    : "";

  const template = `${HISTORICAL_TASK_HEADING}
[THE SINGLE MOST IMPORTANT FIELD. Capture the user's most recent unfulfilled
input verbatim — the exact words they used. This includes explicit task
assignments, questions awaiting an answer, decisions awaiting input, and
ongoing discussions where the assistant owes the next substantive reply. A
conversation where the user just asked a question IS an active task. Reserve
"None" for the rare case where the last exchange was fully resolved.
If multiple items are outstanding, list only the ones NOT yet completed.
If the user's most recent message was a reverse signal (stop, undo, roll
back, never mind, just verify, change of topic) that supersedes earlier
work, write the reverse signal verbatim and DO NOT carry forward the
cancelled task.]

## Goal
[What the user is trying to accomplish overall]

## Constraints & Preferences
[User preferences, coding style, constraints, important decisions]

## Completed Actions
[Numbered list of concrete actions taken — include tool used, target, and outcome.
Format each as: N. ACTION target — outcome [tool: name]
Be specific with file paths, commands, line numbers, and results.]

## Active State
[Working directory and branch, modified/created files, test status, running
processes, environment details that matter]

${HISTORICAL_IN_PROGRESS_HEADING}
[Work currently underway — what was being done when compaction fired]

## Blocked
[Blockers, errors, or unresolved issues. Include exact error messages.]

## Key Decisions
[Important technical decisions and WHY they were made]

## Resolved Questions
[Questions ALREADY answered — include the answer so it is not repeated]

${HISTORICAL_PENDING_ASKS_HEADING}
[Requests from the compacted turns that were NOT yet answered. These are STALE —
reference only. If none, write "None."]

## Relevant Files
[Files read, modified, or created — with brief note on each]

${HISTORICAL_REMAINING_WORK_HEADING}
[What remains — framed as STALE context for reference only.]

## Critical Context
[Specific values, error messages, configuration details that would be lost
without explicit preservation. NEVER include credentials — write [REDACTED].]

Target ~${options.budgetTokens} tokens. Be CONCRETE — include file paths, command outputs, error messages, line numbers, and specific values.
${temporal}
Write only the summary body. Do not include any preamble or prefix.`;

  const content = serializeForSummary(options.turns);
  let prompt: string;
  if (options.previousSummary) {
    prompt = `${preamble}

You are updating a context compaction summary. A previous compaction produced the summary below. New conversation turns have occurred since then and need to be incorporated.

PREVIOUS SUMMARY:
${options.previousSummary}

NEW TURNS TO INCORPORATE:
${content}

Update the summary using this exact structure. PRESERVE all existing information that is still relevant. ADD new completed actions to the numbered list (continue numbering). Move items from "In Progress" to "Completed Actions" when done. Move answered questions to "Resolved Questions". Update "Active State" to reflect current state. Remove information only if it is clearly obsolete. CRITICAL: Update "${HISTORICAL_TASK_HEADING}" to reflect the user's most recent unfulfilled input.

${template}`;
  } else {
    prompt = `${preamble}

Create a structured checkpoint summary for the conversation after earlier turns are compacted. The summary should preserve enough detail for continuity without re-reading the original turns.

TURNS TO SUMMARIZE:
${content}

Use this exact structure:

${template}`;
  }
  if (options.focusTopic) {
    prompt += `

FOCUS TOPIC: "${options.focusTopic}"
This compaction should PRIORITISE preserving all information related to the focus topic above. For content related to the focus topic, include full detail — exact values, file paths, command outputs, error messages, and decisions. Summarise everything else more aggressively. Even for the focus topic, NEVER preserve credentials — use [REDACTED].`;
  }
  return prompt;
}

// ---------------------------------------------------------------------------
// Anchor coverage (bee-agent extension)
// ---------------------------------------------------------------------------

/** File paths the turns touched through tool-call arguments (deduped, capped). */
export function collectToolPathAnchors(turns: readonly CompressorMessage[], limit = 24): string[] {
  const paths: string[] = [];
  const walk = (node: unknown) => {
    if (Array.isArray(node)) node.forEach(walk);
    else if (isRecord(node)) {
      for (const [k, v] of Object.entries(node)) {
        if (PATH_ARG_KEYS.has(k) && typeof v === "string") dedupeAppend(paths, v, limit);
        else walk(v);
      }
    }
  };
  for (const msg of turns) {
    if (msg.role !== "assistant") continue;
    for (const tc of msg.tool_calls ?? []) {
      if (!isRecord(tc)) continue;
      const raw = toolCallNameAndArgs(tc)[1];
      try {
        walk(JSON.parse(raw));
      } catch {
        /* non-JSON args carry no structured paths */
      }
    }
  }
  return paths;
}

export type AnchorCoverage = {
  anchors: string[];
  missing: string[];
  /** Paths of full tool outputs persisted to disk in the compacted turns. */
  persisted: string[];
  /** Persisted-output paths the summary did not name verbatim (auto-added). */
  persistedMissing: string[];
  summary: string;
};

/**
 * Append an `## Preserved Anchors` section listing tool-touched paths the
 * summary failed to mention (by full path or basename) and persisted
 * tool-output files it failed to name verbatim (their names are opaque, so a
 * basename mention doesn't count).
 */
export function ensureAnchorCoverage(summary: string, turns: readonly CompressorMessage[]): AnchorCoverage {
  const anchors = collectToolPathAnchors(turns);
  const missing = anchors.filter((p) => {
    if (summary.includes(p)) return false;
    const base = p.split(/[\\/]/).filter(Boolean).pop();
    return !(base && base.length >= 3 && summary.includes(base));
  });
  const persisted = collectPersistedOutputPaths(turns);
  const persistedMissing = persisted.filter((p) => !summary.includes(p) && !missing.includes(p));
  if (missing.length === 0 && persistedMissing.length === 0) return { anchors, missing, persisted, persistedMissing, summary };
  const parts: string[] = [PRESERVED_ANCHORS_HEADING];
  if (missing.length) {
    parts.push(
      "Files touched by tools in the compacted turns but not named above (auto-added):\n" +
        missing.map((p) => `- ${p}`).join("\n"),
    );
  }
  if (persistedMissing.length) {
    parts.push(
      "Full tool outputs persisted to disk during the compacted turns (read the file to recover exact content):\n" +
        persistedMissing.map((p) => `- ${p}`).join("\n"),
    );
  }
  return { anchors, missing, persisted, persistedMissing, summary: `${summary.trimEnd()}\n\n${parts.join("\n")}` };
}

// ---------------------------------------------------------------------------
// Deterministic fallback summary
// ---------------------------------------------------------------------------

export function buildFallbackSummary(
  turns: readonly CompressorMessage[],
  options: { reason?: string; hadPreviousSummary?: boolean } = {},
): string {
  const userAsks: string[] = [];
  const assistantActions: string[] = [];
  const toolActions: string[] = [];
  const files: string[] = [];
  const blockers: string[] = [];
  const lastDropped: string[] = [];

  const compact = (value: unknown) => {
    let text = redactSecrets(contentText(value)).replace(/\s+/g, " ").trim();
    if (text.length > FALLBACK_TURN_MAX_CHARS) text = `${text.slice(0, FALLBACK_TURN_MAX_CHARS - 15).trimEnd()} ...[truncated]`;
    return text;
  };

  const callIndex = new Map<string, [string, string]>();
  for (const msg of turns) {
    if (msg.role !== "assistant") continue;
    for (const tc of msg.tool_calls ?? []) {
      if (!isRecord(tc)) continue;
      const [name, raw] = toolCallNameAndArgs(tc);
      const id = toolCallId(tc);
      if (id) callIndex.set(id, [name, redactSecrets(raw)]);
    }
  }
  for (const p of collectToolPathAnchors(turns, 12)) dedupeAppend(files, p, 12);
  const persistedOutputs = collectPersistedOutputPaths(turns, 8);

  for (const msg of turns) {
    const role = msg.role ?? "unknown";
    let text = compact(msg.content);
    collectPathMentions(text, files);
    const names = (msg.tool_calls ?? []).filter(isRecord).map((tc) => toolCallNameAndArgs(tc)[0]);
    let turnText = text;
    if (role === "assistant" && names.length) {
      const prefix = `tool calls: ${names.slice(0, 6).join(", ")}`;
      turnText = turnText ? `${prefix}; ${turnText}` : prefix;
    }
    if (turnText) {
      lastDropped.push(`${role.toUpperCase()}: ${turnText}`);
      if (lastDropped.length > 8) lastDropped.shift();
    }
    if (text.length > 600) text = `${text.slice(0, 420).trimEnd()} ... ${text.slice(-160).trimStart()}`;
    if (role === "user" && text) userAsks.push(text);
    else if (role === "assistant") {
      if (names.length) assistantActions.push(`Called tool(s): ${names.slice(0, 6).join(", ")}`);
      else if (text) assistantActions.push(text);
    } else if (role === "tool") {
      const [name, args] = callIndex.get(String(msg.tool_call_id ?? "")) ?? ["unknown", ""];
      toolActions.push(summarizeToolResult(name, args, text));
      if (/\b(error|failed|exception|traceback|timeout|timed out|fatal)\b/i.test(text)) blockers.push(text.slice(0, 500));
    }
  }

  const bullets = (items: string[], limit = 8) => {
    const unique = [...new Set(items.map((i) => i.trim()).filter(Boolean))].slice(0, limit);
    return unique.length ? unique.map((i) => `- ${i}`).join("\n") : "None.";
  };
  const completed = [...assistantActions, ...toolActions].slice(0, 12).map((item, i) => `${i + 1}. ${item}`);
  const activeTask = userAsks.length
    ? `User asked: ${JSON.stringify(userAsks[userAsks.length - 1])}`
    : "Unknown from deterministic fallback.";
  const prevNote = options.hadPreviousSummary
    ? "\n\nPrevious compaction summary was present and should still be treated as background continuity context, but the latest LLM summary update failed."
    : "";
  const reasonText = options.reason ? ` Summary failure reason: ${options.reason}.` : "";

  const body = `${HISTORICAL_TASK_HEADING}
${activeTask}

## Goal
Recovered from a deterministic fallback because the LLM context summarizer was unavailable. Continue from the protected recent messages after this summary and use current file/system state for exact details.${prevNote}

## Constraints & Preferences
- This fallback was generated locally without an LLM summary call.
- Secrets and credentials were redacted before preservation.
- The summary may be incomplete; verify current files, git state, processes, and test results instead of assuming omitted details.

## Completed Actions
${completed.length ? completed.join("\n") : "None recoverable from compacted turns."}

## Active State
Unknown from deterministic fallback. Inspect current repository/session state if needed.

${HISTORICAL_IN_PROGRESS_HEADING}
Unknown from deterministic fallback — the latest user ask is recorded once under "${HISTORICAL_TASK_HEADING}" as historical context only. Do NOT treat it as an unfulfilled instruction to re-answer.

## Blocked
${bullets(blockers, 5)}

${HISTORICAL_PENDING_ASKS_HEADING}
None recoverable from deterministic fallback.

## Relevant Files
${bullets(files, 12)}${
    persistedOutputs.length
      ? `\n\nFull tool outputs persisted to disk (read to recover exact content):\n${bullets(persistedOutputs, 8)}`
      : ""
  }

${HISTORICAL_REMAINING_WORK_HEADING}
Continue from the most recent unfulfilled user ask and protected tail messages. Verify state with tools before making claims.

## Last Dropped Turns
${bullets(lastDropped, 8)}

## Critical Context
Summary generation was unavailable, so this is a best-effort deterministic fallback for ${turns.length} compacted message(s).${reasonText}`;

  let summary = withSummaryPrefix(redactSecrets(body.trim()));
  if (summary.length > FALLBACK_SUMMARY_MAX_CHARS) {
    summary = `${summary.slice(0, FALLBACK_SUMMARY_MAX_CHARS - 42).trimEnd()}\n...[fallback summary truncated]`;
  }
  return summary;
}

// ---------------------------------------------------------------------------
// Boundaries
// ---------------------------------------------------------------------------

/** Push a compress-start boundary past leading tool results. */
export function alignBoundaryForward(messages: readonly CompressorMessage[], idx: number): number {
  while (idx < messages.length && messages[idx]!.role === "tool") idx++;
  return idx;
}

/** Pull a compress-end boundary before an assistant tool_call group it would split. */
export function alignBoundaryBackward(messages: readonly CompressorMessage[], idx: number): number {
  if (idx <= 0 || idx >= messages.length) return idx;
  let check = idx - 1;
  while (check >= 0 && messages[check]!.role === "tool") check--;
  if (check >= 0 && messages[check]!.role === "assistant" && messages[check]!.tool_calls?.length) return check;
  return idx;
}

function lastUserIndex(messages: readonly CompressorMessage[], headEnd: number): number {
  for (let i = messages.length - 1; i >= headEnd; i--) if (messages[i]!.role === "user") return i;
  return -1;
}

function lastAssistantIndex(messages: readonly CompressorMessage[], headEnd: number): number {
  let lastAny = -1;
  for (let i = messages.length - 1; i >= headEnd; i--) {
    const msg = messages[i]!;
    if (msg.role !== "assistant") continue;
    if (lastAny < 0) lastAny = i;
    if (contentText(msg.content).trim()) return i;
  }
  return lastAny;
}

export type TailCutOptions = {
  headEnd: number;
  tokenBudget: number;
  protectLastN: number;
};

/**
 * Index where the protected tail starts. Token budget first (1.5× soft
 * ceiling), bounded message floor, never inside a tool group, and always
 * keeping the latest user message and latest visible assistant reply.
 */
export function findTailCut(messages: readonly CompressorMessage[], options: TailCutOptions): number {
  const { headEnd, tokenBudget, protectLastN } = options;
  const n = messages.length;
  const availableTail = Math.max(0, n - headEnd - 1);
  const minTailFloor = Math.max(3, Math.min(protectLastN, MAX_TAIL_MESSAGE_FLOOR));
  const compressibleTailCap = Math.max(3, availableTail - 2);
  const minTail = availableTail > 1 ? Math.min(minTailFloor, compressibleTailCap, availableTail) : 0;
  const softCeiling = Math.floor(tokenBudget * 1.5);

  let accumulated = 0;
  let cut = n;
  for (let i = n - 1; i >= headEnd; i--) {
    const t = estimateMessageTokens(messages[i]!);
    if (accumulated + t > softCeiling && n - i >= minTail) break;
    accumulated += t;
    cut = i;
  }

  // Whole transcript fits the soft ceiling: re-walk with the raw budget so the
  // compaction still summarizes a worthwhile middle (avoids no-op loops).
  if (cut <= headEnd && accumulated > 0 && accumulated <= softCeiling) {
    let raw = 0;
    for (let j = n - 1; j >= headEnd; j--) {
      const t = estimateMessageTokens(messages[j]!);
      if (raw + t > tokenBudget && n - j >= minTail) {
        cut = j;
        break;
      }
      raw += t;
      cut = j;
    }
  }

  const fallbackCut = n - minTail;
  cut = Math.min(cut, fallbackCut);
  if (cut <= headEnd) cut = Math.max(fallbackCut, headEnd + 1);
  cut = alignBoundaryBackward(messages, cut);

  const lastUser = lastUserIndex(messages, headEnd);
  if (lastUser >= 0 && lastUser < cut) cut = Math.max(lastUser, headEnd + 1);

  const lastAsst = lastAssistantIndex(messages, headEnd);
  if (lastAsst >= 0 && lastAsst < cut) cut = Math.max(alignBoundaryBackward(messages, lastAsst), headEnd + 1);

  return Math.max(cut, headEnd + 1);
}

/** Remove orphaned tool results and stub missing ones (set-based, post-compaction). */
export function sanitizeToolPairs(messages: readonly CompressorMessage[]): {
  messages: CompressorMessage[];
  removedResults: number;
  stubbedResults: number;
} {
  const callIds = new Set<string>();
  const resultIds = new Set<string>();
  for (const m of messages) {
    if (m.role === "assistant") for (const tc of m.tool_calls ?? []) if (isRecord(tc) && toolCallId(tc)) callIds.add(toolCallId(tc));
    if (m.role === "tool" && m.tool_call_id) resultIds.add(m.tool_call_id);
  }
  let out = [...messages];
  let removedResults = 0;
  const orphaned = new Set([...resultIds].filter((id) => !callIds.has(id)));
  if (orphaned.size) {
    out = out.filter((m) => {
      const drop = m.role === "tool" && m.tool_call_id !== undefined && orphaned.has(m.tool_call_id);
      if (drop) removedResults++;
      return !drop;
    });
  }
  let stubbedResults = 0;
  const missing = new Set([...callIds].filter((id) => !resultIds.has(id)));
  if (missing.size) {
    const patched: CompressorMessage[] = [];
    for (const m of out) {
      patched.push(m);
      if (m.role !== "assistant") continue;
      for (const tc of m.tool_calls ?? []) {
        const id = isRecord(tc) ? toolCallId(tc) : "";
        if (id && missing.has(id)) {
          patched.push({ role: "tool", content: STUB_TOOL_RESULT, tool_call_id: id });
          stubbedResults++;
        }
      }
    }
    out = patched;
  }
  return { messages: out, removedResults, stubbedResults };
}

/** Replace image parts in every message before the newest image-bearing user turn. */
export function stripHistoricalMedia(messages: readonly CompressorMessage[]): CompressorMessage[] {
  let newest = -1;
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i]!;
    if (m.role === "user" && Array.isArray(m.content) && m.content.some(isImagePart)) {
      newest = i;
      break;
    }
  }
  if (newest <= 0) return [...messages];
  return messages.map((m, i) => {
    if (i >= newest || !Array.isArray(m.content)) return m;
    const stripped = stripImageParts(m.content, HISTORICAL_IMAGE_REMOVED);
    return stripped ? { ...m, content: stripped } : m;
  });
}

// ---------------------------------------------------------------------------
// ContextCompressor
// ---------------------------------------------------------------------------

export type ContextCompressorOptions = {
  /** Model context window in tokens. */
  contextLength: number;
  summarize: SummaryCompletion;
  /** Trigger fraction of the context window (default 0.5, floored at 64K). */
  thresholdPercent?: number;
  /** Non-system messages protected at the head on the FIRST compaction (default 3). */
  protectFirstN?: number;
  /** Tail message floor (capped at 8 internally; default 20). */
  protectLastN?: number;
  /** Tail budget as a fraction of the threshold (clamped 0.1–0.8; default 0.2). */
  summaryTargetRatio?: number;
  /** Abort (leave transcript unchanged) instead of inserting a fallback summary. */
  abortOnSummaryFailure?: boolean;
  /** Cooldown after a non-auth summary failure (default 60s). */
  failureCooldownMs?: number;
  /** Disable the Preserved Anchors coverage check. */
  anchorCoverage?: boolean;
  now?: () => number;
  /** YYYY-MM-DD for temporal anchoring; return undefined to omit. */
  today?: () => string | undefined;
};

export type CompressionStatus =
  /** Middle replaced by an LLM summary. */
  | "compressed"
  /** Middle replaced by the deterministic fallback summary. */
  | "fallback"
  /** Nothing to compact (too few messages / window empty). */
  | "skipped"
  /** Summary failed and policy (auth failure or abortOnSummaryFailure) kept the transcript. */
  | "aborted";

export type CompressionResult = {
  status: CompressionStatus;
  messages: CompressorMessage[];
  /** [start, end) of the summarized window in the pruned transcript. */
  window?: { start: number; end: number };
  summarizedCount: number;
  prunedToolResults: number;
  tokensBefore: number;
  tokensAfter: number;
  savingsPct: number;
  /** Role of the inserted summary, or "merged" when prepended to the first tail message. */
  summaryPlacement?: "user" | "assistant" | "merged";
  /** Paths auto-added by the anchor coverage check. */
  anchorsAdded: string[];
  error?: string;
  authFailure?: boolean;
};

export type CompressOptions = {
  /** Current prompt tokens (provider-reported); estimated when omitted. */
  currentTokens?: number;
  /** Guided compaction topic (`/compact <topic>`); auto-derived when omitted. */
  focusTopic?: string;
  /** Manual compaction: clears the failure cooldown first. */
  force?: boolean;
};

export class ContextCompressor {
  readonly contextLength: number;
  readonly thresholdTokens: number;
  readonly tailTokenBudget: number;
  readonly maxSummaryTokens: number;
  readonly protectFirstN: number;
  readonly protectLastN: number;
  compressionCount = 0;
  lastPromptTokens = 0;

  private readonly summarize: SummaryCompletion;
  private readonly abortOnSummaryFailure: boolean;
  private readonly failureCooldownMs: number;
  private readonly anchorCoverage: boolean;
  private readonly now: () => number;
  private readonly today: () => string | undefined;
  private previousSummary: string | undefined;
  private ineffectiveCount = 0;
  private cooldownUntil = 0;

  constructor(options: ContextCompressorOptions) {
    if (!Number.isFinite(options.contextLength) || options.contextLength <= 0) {
      throw new RangeError("contextLength must be a positive number");
    }
    this.contextLength = Math.floor(options.contextLength);
    this.summarize = options.summarize;
    this.protectFirstN = Math.max(0, options.protectFirstN ?? 3);
    this.protectLastN = Math.max(0, options.protectLastN ?? 20);
    this.abortOnSummaryFailure = options.abortOnSummaryFailure ?? false;
    this.failureCooldownMs = Math.max(0, options.failureCooldownMs ?? 60_000);
    this.anchorCoverage = options.anchorCoverage ?? true;
    this.now = options.now ?? Date.now;
    this.today = options.today ?? (() => new Date(this.now()).toISOString().slice(0, 10));
    this.thresholdTokens = computeThresholdTokens(this.contextLength, options.thresholdPercent ?? 0.5);
    const ratio = Math.max(0.1, Math.min(options.summaryTargetRatio ?? 0.2, 0.8));
    this.tailTokenBudget = Math.floor(this.thresholdTokens * ratio);
    this.maxSummaryTokens = Math.min(Math.floor(this.contextLength * 0.05), SUMMARY_TOKENS_CEILING);
  }

  /** Record provider usage after a response. */
  updateFromUsage(usage: { prompt_tokens?: number; input_tokens?: number }): void {
    this.lastPromptTokens = usage.prompt_tokens ?? usage.input_tokens ?? 0;
  }

  /** True above the threshold, unless the last two compactions each saved <10%. */
  shouldCompress(promptTokens?: number): boolean {
    const tokens = promptTokens ?? this.lastPromptTokens;
    if (tokens < this.thresholdTokens) return false;
    return this.ineffectiveCount < 2;
  }

  /** Current iterative-summary state (body without prefix), if any. */
  get currentSummary(): string | undefined {
    return this.previousSummary;
  }

  /** Forget iterative state (new session). */
  reset(): void {
    this.previousSummary = undefined;
    this.compressionCount = 0;
    this.ineffectiveCount = 0;
    this.cooldownUntil = 0;
    this.lastPromptTokens = 0;
  }

  private headSize(messages: readonly CompressorMessage[]): number {
    const system = messages[0]?.role === "system" ? 1 : 0;
    // protectFirstN decays after the first compaction so early turns don't fossilize.
    const decayed = this.compressionCount >= 1 || this.previousSummary ? 0 : this.protectFirstN;
    return system + decayed;
  }

  /** Window that `compress` would summarize (on the un-pruned transcript). */
  compressionWindow(messages: readonly CompressorMessage[]): { start: number; end: number } {
    const start = alignBoundaryForward(messages, this.headSize(messages));
    const end = findTailCut(messages, { headEnd: start, tokenBudget: this.tailTokenBudget, protectLastN: this.protectLastN });
    return { start, end };
  }

  hasContentToCompress(messages: readonly CompressorMessage[]): boolean {
    if (messages.length <= this.headSize(messages) + 4) return false;
    const { start, end } = this.compressionWindow(messages);
    return start < end;
  }

  async compress(input: readonly CompressorMessage[], options: CompressOptions = {}): Promise<CompressionResult> {
    if (options.force) this.cooldownUntil = 0;
    const n = input.length;
    const tokensBefore = options.currentTokens ?? (this.lastPromptTokens || estimateMessagesTokens(input));
    const skipped = (prunedToolResults = 0): CompressionResult => ({
      status: "skipped",
      messages: [...input],
      summarizedCount: 0,
      prunedToolResults,
      tokensBefore,
      tokensAfter: tokensBefore,
      savingsPct: 0,
      anchorsAdded: [],
    });
    if (n <= this.headSize(input) + 4) return skipped();

    const pruned = pruneOldToolResults(input, { protectTailCount: this.protectLastN, protectTailTokens: this.tailTokenBudget });
    const messages = pruned.messages;
    const { start, end } = this.compressionWindow(messages);
    if (start >= end) {
      this.ineffectiveCount++;
      return skipped(pruned.pruned);
    }

    // Rehydrate iterative state from a persisted handoff inside the window.
    let turns = messages.slice(start, end);
    const searchFrom = messages[0]?.role === "system" ? 1 : 0;
    let summaryIdx = -1;
    for (let i = end - 1; i >= searchFrom; i--) {
      if (isContextSummaryContent(messages[i]!.content)) {
        summaryIdx = i;
        break;
      }
    }
    if (summaryIdx >= 0) {
      const body = stripSummaryPrefix(contentText(messages[summaryIdx]!.content));
      if (body && !this.previousSummary) this.previousSummary = body;
      turns = messages.slice(Math.max(start, summaryIdx + 1), end);
    } else if (this.previousSummary) {
      // State from another session/lineage must not leak into this one.
      this.previousSummary = undefined;
    }

    const focusTopic = options.focusTopic ?? deriveAutoFocusTopic(messages);
    const generated = await this.generateSummary(turns, focusTopic);
    let summary = generated.summary;
    let status: CompressionStatus = "compressed";
    let anchorsAdded: string[] = [];

    if (!summary) {
      if (generated.authFailure || this.abortOnSummaryFailure) {
        return {
          status: "aborted",
          messages: [...input],
          window: { start, end },
          summarizedCount: 0,
          prunedToolResults: 0,
          tokensBefore,
          tokensAfter: tokensBefore,
          savingsPct: 0,
          anchorsAdded: [],
          error: generated.error,
          authFailure: generated.authFailure,
        };
      }
      status = "fallback";
      summary = buildFallbackSummary(turns, { reason: generated.error, hadPreviousSummary: Boolean(this.previousSummary) });
    } else {
      if (this.anchorCoverage) {
        const coverage = ensureAnchorCoverage(summary, turns);
        summary = coverage.summary;
        anchorsAdded = [...coverage.missing, ...coverage.persistedMissing];
      }
      this.previousSummary = summary;
      summary = withSummaryPrefix(summary);
    }

    // Assemble: head (+ system note), summary, tail.
    const out: CompressorMessage[] = [];
    for (let i = 0; i < start; i++) {
      const msg = { ...messages[i]! };
      if (i === 0 && msg.role === "system" && !contentText(msg.content).includes(COMPRESSION_SYSTEM_NOTE)) {
        const existing = msg.content;
        msg.content = appendTextToContent(
          existing,
          typeof existing === "string" && existing ? `\n\n${COMPRESSION_SYSTEM_NOTE}` : COMPRESSION_SYSTEM_NOTE,
        );
      }
      out.push(msg);
    }

    const lastHeadRole = start > 0 ? messages[start - 1]!.role ?? "user" : "user";
    const firstTailRole = end < messages.length ? messages[end]!.role ?? "user" : "user";
    let role: "user" | "assistant" = lastHeadRole === "assistant" || lastHeadRole === "tool" ? "user" : "assistant";
    let merge = false;
    if (role === firstTailRole) {
      const flipped = role === "user" ? "assistant" : "user";
      if (flipped !== lastHeadRole) role = flipped;
      else merge = true;
    }

    if (!merge) out.push({ role, content: `${summary}\n\n${SUMMARY_END_MARKER}`, [COMPRESSED_SUMMARY_KEY]: true });
    for (let i = end; i < messages.length; i++) {
      const msg = { ...messages[i]! };
      if (merge && i === end) {
        msg.content = appendTextToContent(msg.content, `${summary}\n\n${SUMMARY_END_MARKER}\n\n`, true);
        msg[COMPRESSED_SUMMARY_KEY] = true;
      }
      out.push(msg);
    }

    this.compressionCount++;
    const final = stripHistoricalMedia(sanitizeToolPairs(out).messages);
    const tokensAfter = estimateMessagesTokens(final);
    const savingsPct = tokensBefore > 0 ? ((tokensBefore - tokensAfter) / tokensBefore) * 100 : 0;
    this.ineffectiveCount = savingsPct < 10 ? this.ineffectiveCount + 1 : 0;

    return {
      status,
      messages: final,
      window: { start, end },
      summarizedCount: end - start,
      prunedToolResults: pruned.pruned,
      tokensBefore,
      tokensAfter,
      savingsPct,
      summaryPlacement: merge ? "merged" : role,
      anchorsAdded,
      ...(status === "fallback" && generated.error ? { error: generated.error } : {}),
    };
  }

  private async generateSummary(
    turns: readonly CompressorMessage[],
    focusTopic: string | undefined,
  ): Promise<{ summary?: string; error?: string; authFailure?: boolean }> {
    if (this.now() < this.cooldownUntil) return { error: "summary failure cooldown active" };
    const budgetTokens = computeSummaryBudget(turns, this.maxSummaryTokens);
    const prompt = buildSummaryPrompt({
      turns,
      budgetTokens,
      previousSummary: this.previousSummary,
      focusTopic,
      today: this.today(),
    });
    try {
      const raw = await this.summarize({
        prompt,
        maxTokens: Math.floor(budgetTokens * 1.3),
        budgetTokens,
        iterative: Boolean(this.previousSummary),
      });
      const body = stripSummaryPrefix(redactSecrets(typeof raw === "string" ? raw : ""));
      if (!body) {
        this.cooldownUntil = this.now() + this.failureCooldownMs;
        return { error: "summarizer returned empty content" };
      }
      this.cooldownUntil = 0;
      return { summary: body };
    } catch (error) {
      const classified = classifyApiError(error);
      const authFailure = classified.reason === "auth" || classified.reason === "auth_permanent";
      if (!authFailure) this.cooldownUntil = this.now() + this.failureCooldownMs;
      return { error: classified.message || String(error), authFailure };
    }
  }
}

/**
 * Trigger threshold: `contextLength × percent`, floored at 64K — but when the
 * floor would meet/exceed the window (small models) trigger at 85% instead,
 * so compaction can still fire before the provider rejects the request.
 */
export function computeThresholdTokens(contextLength: number, thresholdPercent: number): number {
  const floored = Math.max(Math.floor(contextLength * thresholdPercent), MINIMUM_CONTEXT_LENGTH);
  if (contextLength > 0 && floored >= contextLength) {
    return Math.max(1, Math.min(Math.floor(contextLength * MIN_CTX_TRIGGER_RATIO), contextLength - 1));
  }
  return floored;
}
