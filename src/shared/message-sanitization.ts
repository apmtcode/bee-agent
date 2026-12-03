/**
 * Message and tool-payload sanitization — port of hermes-agent
 * `agent/message_sanitization.py`.
 *
 * Repairs OpenAI-format message lists (and nested structured payloads) that
 * would otherwise fail serialization or be rejected upstream:
 *
 * - Lone UTF-16 surrogates → U+FFFD. In JS every non-BMP char is a surrogate
 *   *pair*, so unlike the Python original we only replace unpaired halves;
 *   emoji survive. Lone halves come from byte-level reasoning models and from
 *   `slice()`-truncated strings, and break `TextEncoder`/strict JSON peers.
 * - Malformed tool-call argument JSON (truncation, trailing commas, Python
 *   `None`, raw control chars in strings) → valid JSON, or `"{}"` as the last
 *   resort so one bad call doesn't crash the session.
 * - Non-ASCII stripping as an ASCII-only-locale fallback.
 * - Image-part stripping for text-only servers, preserving tool_call linkage.
 *
 * bee-agent extensions over the hermes original:
 * - Truncation repair is string- and nesting-aware: `{"a":[1,"x` becomes
 *   `{"a":[1,"x"]}` (hermes counts braces naively, so it appends closers in
 *   the wrong order and miscounts braces inside strings).
 * - A dangling `"key":` gets `null` so the object still parses.
 * - Non-object results (`null`, arrays, scalars) normalize to `"{}"`,
 *   because providers require tool arguments to be a JSON object.
 * - `repairToolCallPairing` (new): inserts placeholder tool results for
 *   assistant tool_calls that were never answered, and drops orphan tool
 *   messages whose tool_call_id has no preceding call. Both shapes cause
 *   HTTP 400s after interrupted turns or aggressive compaction.
 *
 * All functions are pure: inputs are deep-copied, never mutated.
 */

type Json = Record<string, unknown>;

export type ChatMessage = Json & { role?: string; content?: unknown };

function isRecord(value: unknown): value is Json {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function clone<T>(value: T): T {
  return structuredClone(value);
}

// ---------------------------------------------------------------------------
// Lone surrogates
// ---------------------------------------------------------------------------

/** Matches an unpaired high or low surrogate (paired halves are left alone). */
export const LONE_SURROGATE_RE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g;

function hasLoneSurrogate(text: string): boolean {
  LONE_SURROGATE_RE.lastIndex = 0;
  const found = LONE_SURROGATE_RE.test(text);
  LONE_SURROGATE_RE.lastIndex = 0;
  return found;
}

/** Replace unpaired surrogate code units with U+FFFD. No-op fast path. */
export function sanitizeSurrogates(text: string): string {
  if (!hasLoneSurrogate(text)) return text;
  return text.replace(LONE_SURROGATE_RE, "�");
}

/** Strip every non-ASCII character (last resort for ASCII-only locales). */
export function stripNonAscii(text: string): string {
  return text.replace(/[^\x00-\x7F]/g, "");
}

export type SanitizeResult<T> = { value: T; changed: number };

/**
 * Apply `fix` to every string leaf of an arbitrary JSON-like structure.
 * `skipKeys` are skipped at the top level only (e.g. `role`).
 */
function mapStrings(
  node: unknown,
  fix: (text: string) => string,
  counter: { n: number },
  skipKeys?: ReadonlySet<string>,
): unknown {
  if (typeof node === "string") {
    const fixed = fix(node);
    if (fixed !== node) counter.n++;
    return fixed;
  }
  if (Array.isArray(node)) return node.map((item) => mapStrings(item, fix, counter));
  if (isRecord(node)) {
    const out: Json = {};
    for (const [key, value] of Object.entries(node)) {
      out[key] = skipKeys?.has(key) ? value : mapStrings(value, fix, counter);
    }
    return out;
  }
  return node;
}

/** Replace lone surrogates anywhere in a nested payload. */
export function sanitizeStructureSurrogates<T>(payload: T): SanitizeResult<T> {
  const counter = { n: 0 };
  const value = mapStrings(clone(payload), sanitizeSurrogates, counter) as T;
  return { value, changed: counter.n };
}

/** Strip non-ASCII from anything in a nested payload (e.g. a tools array). */
export function sanitizeStructureNonAscii<T>(payload: T): SanitizeResult<T> {
  const counter = { n: 0 };
  const value = mapStrings(clone(payload), stripNonAscii, counter) as T;
  return { value, changed: counter.n };
}

const ROLE_ONLY = new Set(["role"]);

/**
 * Sanitize lone surrogates in every string field of every message: content
 * (string or parts), name, tool_calls (id / function name / arguments), and
 * extra fields such as `reasoning_content` / `reasoning_details`. `role` is
 * never touched.
 */
export function sanitizeMessagesSurrogates(messages: readonly ChatMessage[]): SanitizeResult<ChatMessage[]> {
  const counter = { n: 0 };
  const value = messages.map((msg) =>
    isRecord(msg) ? (mapStrings(clone(msg), sanitizeSurrogates, counter, ROLE_ONLY) as ChatMessage) : msg,
  );
  return { value, changed: counter.n };
}

/** Strip non-ASCII from every string field of every message (except `role`). */
export function sanitizeMessagesNonAscii(messages: readonly ChatMessage[]): SanitizeResult<ChatMessage[]> {
  const counter = { n: 0 };
  const value = messages.map((msg) =>
    isRecord(msg) ? (mapStrings(clone(msg), stripNonAscii, counter, ROLE_ONLY) as ChatMessage) : msg,
  );
  return { value, changed: counter.n };
}

// ---------------------------------------------------------------------------
// Tool-call argument repair
// ---------------------------------------------------------------------------

/**
 * Escape literal control characters (U+0000–U+001F) that appear inside JSON
 * string values as `\uXXXX`. Existing escape sequences pass through.
 */
export function escapeInvalidCharsInJsonStrings(raw: string): string {
  let out = "";
  let inString = false;
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i]!;
    if (inString) {
      if (ch === "\\" && i + 1 < raw.length) {
        out += ch + raw[i + 1];
        i++;
        continue;
      }
      if (ch === '"') {
        inString = false;
        out += ch;
      } else if (ch.charCodeAt(0) < 0x20) {
        out += `\\u${ch.charCodeAt(0).toString(16).padStart(4, "0")}`;
      } else {
        out += ch;
      }
    } else {
      if (ch === '"') inString = true;
      out += ch;
    }
  }
  return out;
}

/** Remove commas that directly precede a closer, ignoring string contents. */
function stripTrailingCommas(raw: string): string {
  let out = "";
  let inString = false;
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i]!;
    if (inString) {
      out += ch;
      if (ch === "\\" && i + 1 < raw.length) {
        out += raw[++i];
      } else if (ch === '"') {
        inString = false;
      }
      continue;
    }
    if (ch === '"') {
      inString = true;
      out += ch;
      continue;
    }
    if (ch === ",") {
      let j = i + 1;
      while (j < raw.length && /\s/.test(raw[j]!)) j++;
      if (j >= raw.length || raw[j] === "}" || raw[j] === "]") continue;
    }
    out += ch;
  }
  return out;
}

/**
 * Close a truncated JSON document: terminate an open string, give a dangling
 * `"key":` a `null` value, drop a dangling comma, and append the missing
 * closers in correct nesting order. Excess closers are trimmed.
 */
export function closeTruncatedJson(raw: string): string {
  const stack: string[] = [];
  let inString = false;
  let out = "";
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i]!;
    if (inString) {
      out += ch;
      if (ch === "\\" && i + 1 < raw.length) {
        out += raw[++i];
      } else if (ch === '"') {
        inString = false;
      }
      continue;
    }
    if (ch === '"') inString = true;
    else if (ch === "{") stack.push("}");
    else if (ch === "[") stack.push("]");
    else if (ch === "}" || ch === "]") {
      if (stack[stack.length - 1] !== ch) continue; // excess / mismatched closer
      stack.pop();
    }
    out += ch;
  }
  if (inString) {
    if (out.endsWith("\\")) out = out.slice(0, -1);
    out += '"';
  }
  let tail = out.trimEnd();
  if (stack.length > 0) {
    if (tail.endsWith(",")) tail = tail.slice(0, -1);
    if (tail.endsWith(":")) tail += "null";
    // An object member cut before its colon (`{"a":1,"b"`) — drop the key.
    else if (stack[stack.length - 1] === "}" && /[{,]\s*"(?:[^"\\]|\\.)*"$/.test(tail)) {
      tail = tail.replace(/,?\s*"(?:[^"\\]|\\.)*"$/, "");
    }
  }
  return tail + stack.reverse().join("");
}

function tryParse(raw: string): { ok: true; value: unknown } | { ok: false } {
  try {
    return { ok: true, value: JSON.parse(raw) };
  } catch {
    return { ok: false };
  }
}

export type ArgumentRepairKind =
  | "valid"
  | "empty"
  | "python-none"
  | "control-chars"
  | "structural"
  | "non-object"
  | "unrepairable";

export type ArgumentRepair = { arguments: string; repair: ArgumentRepairKind };

function finish(value: unknown, repair: ArgumentRepairKind): ArgumentRepair {
  if (!isRecord(value)) return { arguments: "{}", repair: "non-object" };
  return { arguments: JSON.stringify(value), repair };
}

/**
 * Repair malformed tool-call argument JSON. Always returns a JSON object
 * string; `repair` says what was done ("valid" means untouched apart from
 * whitespace-free re-serialization).
 */
export function repairToolCallArguments(rawArgs: unknown): ArgumentRepair {
  const raw = typeof rawArgs === "string" ? rawArgs.trim() : "";
  if (!raw) return { arguments: "{}", repair: "empty" };
  if (raw === "None") return { arguments: "{}", repair: "python-none" };

  const direct = tryParse(raw);
  if (direct.ok) {
    if (!isRecord(direct.value)) return finish(direct.value, "valid");
    return { arguments: raw, repair: "valid" };
  }

  const escaped = escapeInvalidCharsInJsonStrings(raw);
  if (escaped !== raw) {
    const parsed = tryParse(escaped);
    if (parsed.ok) return finish(parsed.value, "control-chars");
  }

  const structural = closeTruncatedJson(stripTrailingCommas(escaped));
  const parsedStructural = tryParse(stripTrailingCommas(structural));
  if (parsedStructural.ok) return finish(parsedStructural.value, "structural");

  return { arguments: "{}", repair: "unrepairable" };
}

export type ToolCallRepairReport = { toolCallId?: string; toolName?: string; repair: ArgumentRepairKind };

/**
 * Run `repairToolCallArguments` over every assistant `tool_calls[].function
 * .arguments`. Returns the repaired copy and one report per changed call.
 */
export function repairMessagesToolCallArguments(messages: readonly ChatMessage[]): {
  value: ChatMessage[];
  repairs: ToolCallRepairReport[];
} {
  const repairs: ToolCallRepairReport[] = [];
  const value = messages.map((msg) => {
    if (!isRecord(msg) || !Array.isArray(msg.tool_calls)) return msg;
    const copy = clone(msg);
    for (const call of copy.tool_calls as unknown[]) {
      if (!isRecord(call) || !isRecord(call.function)) continue;
      const fn = call.function;
      const result = repairToolCallArguments(fn.arguments);
      if (result.repair === "valid") continue;
      fn.arguments = result.arguments;
      repairs.push({
        toolCallId: typeof call.id === "string" ? call.id : undefined,
        toolName: typeof fn.name === "string" ? fn.name : undefined,
        repair: result.repair,
      });
    }
    return copy;
  });
  return { value, repairs };
}

// ---------------------------------------------------------------------------
// Images
// ---------------------------------------------------------------------------

const IMAGE_PART_TYPES = new Set(["image_url", "image", "input_image"]);

export const IMAGE_REMOVED_PLACEHOLDER = "[image content removed — server does not support images]";

/**
 * Remove image parts from every message. Tool messages left empty get a
 * placeholder so their `tool_call_id` linkage survives; other messages left
 * empty (synthetic image-only attachments) are dropped.
 */
export function stripImagesFromMessages(messages: readonly ChatMessage[]): {
  value: ChatMessage[];
  removed: number;
} {
  let removed = 0;
  const value: ChatMessage[] = [];
  for (const msg of messages) {
    if (!isRecord(msg) || !Array.isArray(msg.content)) {
      value.push(msg);
      continue;
    }
    const kept = msg.content.filter((part) => !(isRecord(part) && IMAGE_PART_TYPES.has(part.type as string)));
    const dropped = msg.content.length - kept.length;
    if (dropped === 0) {
      value.push(clone(msg));
      continue;
    }
    removed += dropped;
    if (kept.length > 0) value.push({ ...clone(msg), content: clone(kept) });
    else if (msg.role === "tool") value.push({ ...clone(msg), content: IMAGE_REMOVED_PLACEHOLDER });
  }
  return { value, removed };
}

// ---------------------------------------------------------------------------
// Tool-call / tool-result pairing (bee-agent extension)
// ---------------------------------------------------------------------------

export const MISSING_TOOL_RESULT_PLACEHOLDER = "[tool result unavailable — the call was interrupted before it returned]";

export type PairingRepair = {
  value: ChatMessage[];
  insertedResults: string[];
  droppedOrphans: string[];
};

function toolCallIds(msg: ChatMessage): string[] {
  if (msg.role !== "assistant" || !Array.isArray(msg.tool_calls)) return [];
  return (msg.tool_calls as unknown[])
    .map((call) => (isRecord(call) && typeof call.id === "string" ? call.id : undefined))
    .filter((id): id is string => id !== undefined);
}

/**
 * Ensure every assistant tool_call is answered by a `tool` message before the
 * next non-tool message, and every `tool` message answers a pending call.
 * Unanswered calls get a placeholder result inserted directly after the
 * assistant's tool-result block; orphan / duplicate tool results are dropped.
 */
export function repairToolCallPairing(messages: readonly ChatMessage[]): PairingRepair {
  const value: ChatMessage[] = [];
  const insertedResults: string[] = [];
  const droppedOrphans: string[] = [];
  let pending: string[] = [];

  const flushPending = () => {
    for (const id of pending) {
      value.push({ role: "tool", tool_call_id: id, content: MISSING_TOOL_RESULT_PLACEHOLDER });
      insertedResults.push(id);
    }
    pending = [];
  };

  for (const msg of messages) {
    if (isRecord(msg) && msg.role === "tool") {
      const id = typeof msg.tool_call_id === "string" ? msg.tool_call_id : "";
      const at = pending.indexOf(id);
      if (at === -1) {
        droppedOrphans.push(id);
        continue;
      }
      pending.splice(at, 1);
      value.push(clone(msg));
      continue;
    }
    flushPending();
    value.push(isRecord(msg) ? clone(msg) : msg);
    if (isRecord(msg)) pending = toolCallIds(msg);
  }
  flushPending();
  return { value, insertedResults, droppedOrphans };
}

// ---------------------------------------------------------------------------
// One-shot pre-flight
// ---------------------------------------------------------------------------

export type PreflightOptions = {
  /** Strip non-ASCII (ASCII-only locale fallback). Default false. */
  asciiOnly?: boolean;
  /** Strip image parts (text-only server). Default false. */
  stripImages?: boolean;
};

export type PreflightReport = {
  surrogatesReplaced: number;
  argumentRepairs: ToolCallRepairReport[];
  insertedResults: string[];
  droppedOrphans: string[];
  imagesRemoved: number;
  nonAsciiStripped: number;
  changed: boolean;
};

/**
 * Run every repair in a safe order before sending a request: surrogates →
 * tool argument JSON → (optional) images → tool pairing → (optional) ASCII.
 */
export function preflightSanitizeMessages(
  messages: readonly ChatMessage[],
  options: PreflightOptions = {},
): { messages: ChatMessage[]; report: PreflightReport } {
  const surrogates = sanitizeMessagesSurrogates(messages);
  const args = repairMessagesToolCallArguments(surrogates.value);
  let current = args.value;
  let imagesRemoved = 0;
  if (options.stripImages) {
    const stripped = stripImagesFromMessages(current);
    current = stripped.value;
    imagesRemoved = stripped.removed;
  }
  const pairing = repairToolCallPairing(current);
  current = pairing.value;
  let nonAsciiStripped = 0;
  if (options.asciiOnly) {
    const ascii = sanitizeMessagesNonAscii(current);
    current = ascii.value;
    nonAsciiStripped = ascii.changed;
  }
  const report: PreflightReport = {
    surrogatesReplaced: surrogates.changed,
    argumentRepairs: args.repairs,
    insertedResults: pairing.insertedResults,
    droppedOrphans: pairing.droppedOrphans,
    imagesRemoved,
    nonAsciiStripped,
    changed: false,
  };
  report.changed =
    report.surrogatesReplaced > 0 ||
    report.argumentRepairs.length > 0 ||
    report.insertedResults.length > 0 ||
    report.droppedOrphans.length > 0 ||
    report.imagesRemoved > 0 ||
    report.nonAsciiStripped > 0;
  return { messages: current, report };
}
