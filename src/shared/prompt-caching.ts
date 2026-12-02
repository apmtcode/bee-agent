/**
 * Anthropic prompt caching — port of hermes-agent `agent/prompt_caching.py`
 * ("system_and_3" layout) adapted to bee-agent's native Anthropic payloads.
 *
 * Places up to 4 `cache_control` breakpoints: the system prompt plus the last
 * N non-system messages, all at one TTL ("5m" or "1h"). On multi-turn sessions
 * this cuts input-token cost by roughly 75%.
 *
 * bee-agent extensions over the hermes original:
 * - Native Anthropic shape (top-level `system`, string or block array) in
 *   addition to the OpenAI-style role list hermes uses.
 * - Breakpoint budget is aware of markers the caller already placed (tools,
 *   system, messages). Anthropic rejects requests with more than 4, so we
 *   only add `max - existing`.
 * - Never marks `thinking` / `redacted_thinking` blocks (the API rejects
 *   cache_control on them) — the marker goes on the last cacheable block.
 * - `summarizeCacheUsage` turns a response `usage` object into hit rate and
 *   an estimated cost relative to an uncached request.
 *
 * All functions are pure: inputs are deep-copied, never mutated.
 */

export type CacheTtl = "5m" | "1h";

export type CacheControlMarker = { type: "ephemeral"; ttl?: "1h" };

export const MAX_CACHE_BREAKPOINTS = 4;

export function buildCacheMarker(ttl: CacheTtl = "5m"): CacheControlMarker {
  return ttl === "1h" ? { type: "ephemeral", ttl: "1h" } : { type: "ephemeral" };
}

type Json = Record<string, unknown>;

const UNCACHEABLE_BLOCK_TYPES = new Set(["thinking", "redacted_thinking"]);

function isRecord(value: unknown): value is Json {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function clone<T>(value: T): T {
  return structuredClone(value);
}

/** Count existing `cache_control` markers anywhere in a value tree. */
export function countCacheBreakpoints(value: unknown): number {
  if (Array.isArray(value)) {
    return value.reduce((sum: number, item) => sum + countCacheBreakpoints(item), 0);
  }
  if (!isRecord(value)) {
    return 0;
  }
  let count = isRecord(value.cache_control) ? 1 : 0;
  for (const [key, child] of Object.entries(value)) {
    if (key !== "cache_control") {
      count += countCacheBreakpoints(child);
    }
  }
  return count;
}

/**
 * Put a marker on the last cacheable block of a content value. Returns the new
 * content, or `undefined` when nothing could carry a marker.
 */
function markContent(content: unknown, marker: CacheControlMarker): unknown[] | undefined {
  if (typeof content === "string") {
    return content.length === 0 ? undefined : [{ type: "text", text: content, cache_control: marker }];
  }
  if (!Array.isArray(content)) {
    return undefined;
  }
  for (let i = content.length - 1; i >= 0; i -= 1) {
    const block = content[i];
    if (!isRecord(block)) {
      continue;
    }
    if (typeof block.type === "string" && UNCACHEABLE_BLOCK_TYPES.has(block.type)) {
      continue;
    }
    if (isRecord(block.cache_control)) {
      return undefined; // already a breakpoint here; don't spend another
    }
    const next = content.slice();
    next[i] = { ...block, cache_control: marker };
    return next;
  }
  return undefined;
}

export type ApplyCacheControlOptions = {
  ttl?: CacheTtl;
  /** Total breakpoints allowed in the request (Anthropic max is 4). */
  maxBreakpoints?: number;
  /** Mark the system prompt (default true). */
  cacheSystem?: boolean;
};

export type CacheControlResult<T> = {
  payload: T;
  /** Breakpoints added by this call. */
  added: number;
  /** Breakpoints present before this call. */
  existing: number;
};

/**
 * Apply system_and_3 caching to a native Anthropic Messages payload
 * (`{ system?, messages, tools? }`). Unknown fields pass through untouched.
 */
export function applyAnthropicCacheControl<T extends Json>(
  payload: T,
  options: ApplyCacheControlOptions = {},
): CacheControlResult<T> {
  const out = clone(payload) as Json;
  const marker = buildCacheMarker(options.ttl);
  const max = Math.min(options.maxBreakpoints ?? MAX_CACHE_BREAKPOINTS, MAX_CACHE_BREAKPOINTS);
  const existing = countCacheBreakpoints(out.tools) + countCacheBreakpoints(out.system) + countCacheBreakpoints(out.messages);
  let budget = Math.max(0, max - existing);
  let added = 0;

  if (budget > 0 && options.cacheSystem !== false && out.system !== undefined) {
    const marked = markContent(out.system, marker);
    if (marked) {
      out.system = marked;
      budget -= 1;
      added += 1;
    }
  }

  if (budget > 0 && Array.isArray(out.messages)) {
    const messages = out.messages.slice();
    for (let i = messages.length - 1; i >= 0 && budget > 0; i -= 1) {
      const message = messages[i];
      if (!isRecord(message) || message.role === "system") {
        continue;
      }
      const marked = markContent(message.content, marker);
      if (marked) {
        messages[i] = { ...message, content: marked };
        budget -= 1;
        added += 1;
      }
    }
    out.messages = messages;
  }

  return { payload: out as T, added, existing };
}

export type RoleMessage = Json & { role?: unknown; content?: unknown };

/**
 * Direct port of hermes `apply_anthropic_cache_control` for OpenAI-style
 * role lists (system as messages[0], `tool` role messages). `nativeAnthropic`
 * marks tool messages at the message level, as hermes does.
 */
export function applyRoleListCacheControl(
  messages: readonly RoleMessage[],
  options: { ttl?: CacheTtl; nativeAnthropic?: boolean } = {},
): RoleMessage[] {
  const out = clone(messages as RoleMessage[]);
  if (out.length === 0) {
    return out;
  }
  const marker = buildCacheMarker(options.ttl);
  const apply = (msg: RoleMessage): void => {
    if (msg.role === "tool") {
      if (options.nativeAnthropic) {
        msg.cache_control = marker;
      }
      return;
    }
    const content = msg.content;
    if (content === undefined || content === null || content === "") {
      msg.cache_control = marker;
      return;
    }
    if (typeof content === "string") {
      msg.content = [{ type: "text", text: content, cache_control: marker }];
      return;
    }
    if (Array.isArray(content) && content.length > 0) {
      const last = content[content.length - 1];
      if (isRecord(last)) {
        last.cache_control = marker;
      }
    }
  };

  let used = 0;
  if (out[0].role === "system") {
    apply(out[0]);
    used += 1;
  }
  const remaining = MAX_CACHE_BREAKPOINTS - used;
  const nonSystem = out.map((m, i) => (m.role === "system" ? -1 : i)).filter((i) => i >= 0);
  for (const index of nonSystem.slice(-remaining)) {
    apply(out[index]);
  }
  return out;
}

export type CacheUsageSummary = {
  inputTokens: number;
  cacheReadTokens: number;
  cacheWriteTokens: number;
  /** Total prompt tokens = uncached input + cache reads + cache writes. */
  promptTokens: number;
  /** Fraction of prompt tokens served from cache (0..1). */
  hitRate: number;
  /**
   * Cost of this request's prompt relative to sending it fully uncached
   * (1 = no savings, 0.1 = 90% saved, >1 = paid a cache-write premium).
   */
  relativeCost: number;
};

const CACHE_READ_MULTIPLIER = 0.1;
const CACHE_WRITE_MULTIPLIER: Record<CacheTtl, number> = { "5m": 1.25, "1h": 2 };

function nonNegative(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : 0;
}

/** Summarize an Anthropic response `usage` object's cache effectiveness. */
export function summarizeCacheUsage(usage: unknown, ttl: CacheTtl = "5m"): CacheUsageSummary {
  const u = isRecord(usage) ? usage : {};
  const inputTokens = nonNegative(u.input_tokens);
  const cacheReadTokens = nonNegative(u.cache_read_input_tokens);
  const cacheWriteTokens = nonNegative(u.cache_creation_input_tokens);
  const promptTokens = inputTokens + cacheReadTokens + cacheWriteTokens;
  if (promptTokens === 0) {
    return { inputTokens, cacheReadTokens, cacheWriteTokens, promptTokens, hitRate: 0, relativeCost: 1 };
  }
  const cost =
    inputTokens + cacheReadTokens * CACHE_READ_MULTIPLIER + cacheWriteTokens * CACHE_WRITE_MULTIPLIER[ttl];
  return {
    inputTokens,
    cacheReadTokens,
    cacheWriteTokens,
    promptTokens,
    hitRate: cacheReadTokens / promptTokens,
    relativeCost: cost / promptTokens,
  };
}
