/**
 * Provider rate-limit tracking.
 *
 * Port of hermes-agent `agent/rate_limit_tracker.py` (x-ratelimit-* header
 * capture + /usage display), extended with:
 *  - Anthropic `anthropic-ratelimit-*` headers (RFC 3339 reset timestamps,
 *    separate input/output token buckets),
 *  - OpenAI-style Go-duration reset values ("6m0s", "20ms", "1h2m3.5s"),
 *  - `RateLimitTracker`: per-provider latest state plus `recommendDelayMs`,
 *    a pre-flight pacing hint so callers wait for a window reset instead of
 *    sending a request that will certainly 429.
 *
 * Everything is pure and clock-injectable (`now` in ms) so it tests hermetically.
 */

export type RateLimitBucketKey =
  | "requests/min"
  | "requests/hr"
  | "tokens/min"
  | "tokens/hr"
  | "input-tokens/min"
  | "output-tokens/min";

export type RateLimitBucket = {
  limit: number;
  remaining: number;
  /** Seconds until the window resets, as of `capturedAt`. */
  resetSeconds: number;
  /** Epoch ms when the headers were captured. */
  capturedAt: number;
};

export type RateLimitState = {
  provider: string;
  capturedAt: number;
  buckets: Partial<Record<RateLimitBucketKey, RateLimitBucket>>;
};

export type HeaderSource =
  | Record<string, string | string[] | undefined | null>
  | { forEach(cb: (value: string, key: string) => void): void }
  | Iterable<readonly [string, string]>;

const BUCKET_LABELS: Record<RateLimitBucketKey, string> = {
  "requests/min": "Requests/min",
  "requests/hr": "Requests/hr",
  "tokens/min": "Tokens/min",
  "tokens/hr": "Tokens/hr",
  "input-tokens/min": "Input tok/min",
  "output-tokens/min": "Output tok/min",
};

const DISPLAY_ORDER: RateLimitBucketKey[] = [
  "requests/min",
  "requests/hr",
  "tokens/min",
  "tokens/hr",
  "input-tokens/min",
  "output-tokens/min",
];

// ── Bucket math ─────────────────────────────────────────────────────────

export function bucketUsed(bucket: RateLimitBucket): number {
  return Math.max(0, bucket.limit - bucket.remaining);
}

export function bucketUsagePct(bucket: RateLimitBucket): number {
  if (bucket.limit <= 0) return 0;
  return (bucketUsed(bucket) / bucket.limit) * 100;
}

/** Seconds until reset, adjusted for time elapsed since capture. */
export function bucketSecondsUntilReset(bucket: RateLimitBucket, now: number = Date.now()): number {
  const elapsed = (now - bucket.capturedAt) / 1000;
  return Math.max(0, bucket.resetSeconds - elapsed);
}

// ── Parsing ─────────────────────────────────────────────────────────────

function normalizeHeaders(headers: HeaderSource): Map<string, string> {
  const out = new Map<string, string>();
  const put = (k: string, v: unknown) => {
    if (v === undefined || v === null) return;
    const value = Array.isArray(v) ? v[0] : v;
    if (value === undefined || value === null) return;
    out.set(k.toLowerCase(), String(value).trim());
  };
  if (typeof (headers as { forEach?: unknown }).forEach === "function" && !Array.isArray(headers)) {
    (headers as { forEach(cb: (v: string, k: string) => void): void }).forEach((v, k) => put(k, v));
  } else if (typeof (headers as Iterable<unknown>)[Symbol.iterator] === "function") {
    for (const [k, v] of headers as Iterable<readonly [string, string]>) put(k, v);
  } else {
    for (const [k, v] of Object.entries(headers)) put(k, v);
  }
  return out;
}

function safeInt(value: string | undefined): number {
  if (value === undefined || value === "") return 0;
  const n = Number(value);
  return Number.isFinite(n) ? Math.trunc(n) : 0;
}

const DURATION_UNIT_SECONDS: Record<string, number> = {
  h: 3600,
  m: 60,
  s: 1,
  ms: 0.001,
  us: 0.000001,
  µs: 0.000001,
  ns: 0.000000001,
};

/**
 * Parse a reset value into seconds-from-now. Accepts plain seconds ("58",
 * "1.5"), Go durations ("6m0s", "20ms", "1h2m3.5s"), or an absolute RFC 3339 /
 * HTTP date (Anthropic style), resolved against `now`.
 */
export function parseResetSeconds(value: string | undefined, now: number = Date.now()): number {
  if (value === undefined) return 0;
  const raw = value.trim();
  if (raw === "") return 0;
  if (/^-?\d+(\.\d+)?$/.test(raw)) return Math.max(0, Number(raw));
  if (/^(\d+(\.\d+)?(h|ms|m|s|us|µs|ns))+$/.test(raw)) {
    let total = 0;
    for (const match of raw.matchAll(/(\d+(?:\.\d+)?)(h|ms|m|s|us|µs|ns)/g)) {
      total += Number(match[1]) * DURATION_UNIT_SECONDS[match[2]!]!;
    }
    return total;
  }
  const at = Date.parse(raw);
  if (Number.isFinite(at)) return Math.max(0, (at - now) / 1000);
  return 0;
}

/**
 * Parse rate-limit headers into a `RateLimitState`. Returns `undefined` when
 * no recognised rate-limit header is present.
 *
 * Supported families:
 *  - `x-ratelimit-{limit,remaining,reset}-{requests,tokens}[-1h]` (Nous Portal,
 *    OpenRouter, OpenAI-compatible)
 *  - `anthropic-ratelimit-{requests,tokens,input-tokens,output-tokens}-{limit,remaining,reset}`
 */
export function parseRateLimitHeaders(
  headers: HeaderSource,
  options: { provider?: string; now?: number } = {},
): RateLimitState | undefined {
  const h = normalizeHeaders(headers);
  const now = options.now ?? Date.now();
  const buckets: RateLimitState["buckets"] = {};

  const make = (limit?: string, remaining?: string, reset?: string): RateLimitBucket | undefined => {
    if (limit === undefined && remaining === undefined && reset === undefined) return undefined;
    return {
      limit: safeInt(limit),
      remaining: safeInt(remaining),
      resetSeconds: parseResetSeconds(reset, now),
      capturedAt: now,
    };
  };

  const xr: Array<[RateLimitBucketKey, string]> = [
    ["requests/min", "requests"],
    ["requests/hr", "requests-1h"],
    ["tokens/min", "tokens"],
    ["tokens/hr", "tokens-1h"],
  ];
  for (const [key, tag] of xr) {
    const b = make(
      h.get(`x-ratelimit-limit-${tag}`),
      h.get(`x-ratelimit-remaining-${tag}`),
      h.get(`x-ratelimit-reset-${tag}`),
    );
    if (b) buckets[key] = b;
  }

  const ar: Array<[RateLimitBucketKey, string]> = [
    ["requests/min", "requests"],
    ["tokens/min", "tokens"],
    ["input-tokens/min", "input-tokens"],
    ["output-tokens/min", "output-tokens"],
  ];
  for (const [key, tag] of ar) {
    const b = make(
      h.get(`anthropic-ratelimit-${tag}-limit`),
      h.get(`anthropic-ratelimit-${tag}-remaining`),
      h.get(`anthropic-ratelimit-${tag}-reset`),
    );
    if (b && !buckets[key]) buckets[key] = b;
  }

  if (Object.keys(buckets).length === 0) return undefined;
  return { provider: options.provider ?? "", capturedAt: now, buckets };
}

// ── Formatting ──────────────────────────────────────────────────────────

/** 7999856 -> "8.0M", 33599 -> "33.6K", 799 -> "799". */
export function formatCount(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return String(n);
}

/** Seconds -> "58s", "2m 14s", "58m", "1h 2m". */
export function formatDuration(seconds: number): string {
  const s = Math.max(0, Math.trunc(seconds));
  if (s < 60) return `${s}s`;
  if (s < 3600) {
    const m = Math.floor(s / 60);
    const sec = s % 60;
    return sec ? `${m}m ${sec}s` : `${m}m`;
  }
  const hr = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return m ? `${hr}h ${m}m` : `${hr}h`;
}

function bar(pct: number, width = 20): string {
  const filled = Math.max(0, Math.min(width, Math.trunc((pct / 100) * width)));
  return `[${"█".repeat(filled)}${"░".repeat(width - filled)}]`;
}

function bucketLine(label: string, bucket: RateLimitBucket | undefined, now: number): string {
  const padded = label.padEnd(14);
  if (!bucket || bucket.limit <= 0) return `  ${padded}  (no data)`;
  const pct = bucketUsagePct(bucket);
  return (
    `  ${padded} ${bar(pct)} ${pct.toFixed(1).padStart(5)}%  ` +
    `${formatCount(bucketUsed(bucket))}/${formatCount(bucket.limit)} used  ` +
    `(${formatCount(bucket.remaining)} left, resets in ${formatDuration(bucketSecondsUntilReset(bucket, now))})`
  );
}

function titleCase(s: string): string {
  return s.replace(/\b\w/g, (c) => c.toUpperCase());
}

/** Multi-line display for a `/usage`-style command. */
export function formatRateLimitDisplay(
  state: RateLimitState | undefined,
  options: { now?: number; warnAtPct?: number } = {},
): string {
  if (!state || state.capturedAt <= 0) return "No rate limit data yet — make an API request first.";
  const now = options.now ?? Date.now();
  const warnAt = options.warnAtPct ?? 80;
  const age = Math.max(0, (now - state.capturedAt) / 1000);
  const freshness = age < 5 ? "just now" : age < 60 ? `${Math.trunc(age)}s ago` : `${formatDuration(age)} ago`;
  const provider = state.provider ? titleCase(state.provider) : "Provider";

  const lines = [
    `${provider} Rate Limits (captured ${freshness}):`,
    "",
    bucketLine(BUCKET_LABELS["requests/min"], state.buckets["requests/min"], now),
    bucketLine(BUCKET_LABELS["requests/hr"], state.buckets["requests/hr"], now),
    "",
    bucketLine(BUCKET_LABELS["tokens/min"], state.buckets["tokens/min"], now),
    bucketLine(BUCKET_LABELS["tokens/hr"], state.buckets["tokens/hr"], now),
  ];
  for (const extra of ["input-tokens/min", "output-tokens/min"] as const) {
    if (state.buckets[extra]) lines.push(bucketLine(BUCKET_LABELS[extra], state.buckets[extra], now));
  }

  const warnings: string[] = [];
  for (const key of DISPLAY_ORDER) {
    const b = state.buckets[key];
    if (b && b.limit > 0 && bucketUsagePct(b) >= warnAt) {
      warnings.push(
        `  ⚠ ${key} at ${Math.round(bucketUsagePct(b))}% — resets in ${formatDuration(bucketSecondsUntilReset(b, now))}`,
      );
    }
  }
  if (warnings.length) lines.push("", ...warnings);
  return lines.join("\n");
}

const COMPACT_TAGS: Record<RateLimitBucketKey, string> = {
  "requests/min": "RPM",
  "requests/hr": "RPH",
  "tokens/min": "TPM",
  "tokens/hr": "TPH",
  "input-tokens/min": "ITPM",
  "output-tokens/min": "OTPM",
};

/** One-line summary for status bars. */
export function formatRateLimitCompact(state: RateLimitState | undefined, options: { now?: number } = {}): string {
  if (!state || state.capturedAt <= 0) return "No rate limit data.";
  const now = options.now ?? Date.now();
  const parts: string[] = [];
  for (const key of DISPLAY_ORDER) {
    const b = state.buckets[key];
    if (!b || b.limit <= 0) continue;
    let part = `${COMPACT_TAGS[key]}: ${formatCount(b.remaining)}/${formatCount(b.limit)}`;
    if (key.endsWith("/hr")) part += ` (resets ${formatDuration(bucketSecondsUntilReset(b, now))})`;
    parts.push(part);
  }
  return parts.join(" | ");
}

// ── Tracker + pre-flight pacing ─────────────────────────────────────────

export type PacingRequest = {
  /** Requests this call will consume (default 1). */
  requests?: number;
  /** Estimated total tokens (input + max output). */
  tokens?: number;
  inputTokens?: number;
  outputTokens?: number;
  /** Keep this fraction of each limit in reserve (0..1, default 0). */
  reserveFraction?: number;
};

export type PacingDecision = {
  delayMs: number;
  /** The bucket that forces the wait, when `delayMs > 0`. */
  blockedBy?: RateLimitBucketKey;
  /** Highest usage % across known buckets after this request. */
  projectedPeakPct: number;
};

/**
 * Pure pacing decision: given the last observed state, how long should a
 * caller wait before sending a request of the given size? A bucket blocks when
 * its (time-adjusted) remaining capacity can't cover the request plus the
 * reserve and its window hasn't reset yet. Stale states (window already reset)
 * never block. Returns the longest required wait.
 */
export function recommendDelay(
  state: RateLimitState | undefined,
  req: PacingRequest = {},
  now: number = Date.now(),
): PacingDecision {
  if (!state) return { delayMs: 0, projectedPeakPct: 0 };
  const reserve = Math.min(1, Math.max(0, req.reserveFraction ?? 0));
  const need: Partial<Record<RateLimitBucketKey, number>> = {
    "requests/min": req.requests ?? 1,
    "requests/hr": req.requests ?? 1,
    "tokens/min": req.tokens ?? (req.inputTokens ?? 0) + (req.outputTokens ?? 0),
    "tokens/hr": req.tokens ?? (req.inputTokens ?? 0) + (req.outputTokens ?? 0),
    "input-tokens/min": req.inputTokens ?? 0,
    "output-tokens/min": req.outputTokens ?? 0,
  };

  let delayMs = 0;
  let blockedBy: RateLimitBucketKey | undefined;
  let peak = 0;
  for (const key of DISPLAY_ORDER) {
    const b = state.buckets[key];
    if (!b || b.limit <= 0) continue;
    const untilReset = bucketSecondsUntilReset(b, now);
    if (untilReset <= 0) continue; // window rolled over since capture: assume fresh
    const want = need[key] ?? 0;
    const projectedUsed = bucketUsed(b) + want;
    peak = Math.max(peak, (projectedUsed / b.limit) * 100);
    const available = b.remaining - Math.ceil(b.limit * reserve);
    if (want > 0 && want > available) {
      const wait = Math.ceil(untilReset * 1000);
      if (wait > delayMs) {
        delayMs = wait;
        blockedBy = key;
      }
    }
  }
  return { delayMs, blockedBy, projectedPeakPct: peak };
}

/**
 * Keeps the latest rate-limit state per provider. Feed it every response's
 * headers with `observe`; read it back for `/usage` displays or ask
 * `recommendDelayMs` before sending.
 */
export class RateLimitTracker {
  private readonly states = new Map<string, RateLimitState>();
  private readonly clock: () => number;

  constructor(options: { now?: () => number } = {}) {
    this.clock = options.now ?? Date.now;
  }

  /** Record headers from a response. Returns the parsed state, or undefined if none were present. */
  observe(provider: string, headers: HeaderSource): RateLimitState | undefined {
    const state = parseRateLimitHeaders(headers, { provider, now: this.clock() });
    if (state) this.states.set(provider, state);
    return state;
  }

  get(provider: string): RateLimitState | undefined {
    return this.states.get(provider);
  }

  providers(): string[] {
    return [...this.states.keys()].sort();
  }

  recommendDelay(provider: string, req: PacingRequest = {}): PacingDecision {
    return recommendDelay(this.states.get(provider), req, this.clock());
  }

  display(provider: string): string {
    return formatRateLimitDisplay(this.states.get(provider), { now: this.clock() });
  }

  compact(provider: string): string {
    return formatRateLimitCompact(this.states.get(provider), { now: this.clock() });
  }

  clear(provider?: string): void {
    if (provider === undefined) this.states.clear();
    else this.states.delete(provider);
  }
}
