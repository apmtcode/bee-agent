import { describe, expect, it } from "vitest";
import {
  bucketSecondsUntilReset,
  bucketUsagePct,
  formatCount,
  formatDuration,
  formatRateLimitCompact,
  formatRateLimitDisplay,
  parseRateLimitHeaders,
  parseResetSeconds,
  RateLimitTracker,
  recommendDelay,
} from "./rate-limit-tracker.js";

const T0 = Date.UTC(2026, 11, 2, 12, 0, 0);

const NOUS_HEADERS = {
  "X-RateLimit-Limit-Requests": "800",
  "x-ratelimit-limit-requests-1h": "33600",
  "x-ratelimit-limit-tokens": "8000000",
  "x-ratelimit-limit-tokens-1h": "336000000",
  "x-ratelimit-remaining-requests": "799",
  "x-ratelimit-remaining-requests-1h": "33599",
  "x-ratelimit-remaining-tokens": "7999856",
  "x-ratelimit-remaining-tokens-1h": "335999856",
  "x-ratelimit-reset-requests": "58",
  "x-ratelimit-reset-requests-1h": "3538",
  "x-ratelimit-reset-tokens": "58",
  "x-ratelimit-reset-tokens-1h": "3538",
};

describe("parseResetSeconds", () => {
  it("handles plain seconds, Go durations, and absolute timestamps", () => {
    expect(parseResetSeconds("58")).toBe(58);
    expect(parseResetSeconds("1.5")).toBe(1.5);
    expect(parseResetSeconds("6m0s")).toBe(360);
    expect(parseResetSeconds("20ms")).toBeCloseTo(0.02);
    expect(parseResetSeconds("1h2m3.5s")).toBeCloseTo(3723.5);
    expect(parseResetSeconds("2026-12-02T12:00:30Z", T0)).toBe(30);
    expect(parseResetSeconds("2026-12-02T11:59:00Z", T0)).toBe(0); // already past
    expect(parseResetSeconds("garbage")).toBe(0);
    expect(parseResetSeconds(undefined)).toBe(0);
  });
});

describe("parseRateLimitHeaders", () => {
  it("returns undefined without rate-limit headers", () => {
    expect(parseRateLimitHeaders({ "content-type": "application/json" })).toBeUndefined();
  });

  it("parses the x-ratelimit family case-insensitively", () => {
    const state = parseRateLimitHeaders(NOUS_HEADERS, { provider: "nous", now: T0 })!;
    expect(state.provider).toBe("nous");
    expect(state.buckets["requests/min"]).toEqual({ limit: 800, remaining: 799, resetSeconds: 58, capturedAt: T0 });
    expect(state.buckets["tokens/hr"]!.limit).toBe(336000000);
    expect(bucketUsagePct(state.buckets["requests/min"]!)).toBeCloseTo(0.125);
  });

  it("parses Anthropic headers with RFC 3339 resets and split token buckets", () => {
    const headers = new Headers({
      "anthropic-ratelimit-requests-limit": "50",
      "anthropic-ratelimit-requests-remaining": "10",
      "anthropic-ratelimit-requests-reset": "2026-12-02T12:00:20Z",
      "anthropic-ratelimit-input-tokens-limit": "40000",
      "anthropic-ratelimit-input-tokens-remaining": "1000",
      "anthropic-ratelimit-input-tokens-reset": "2026-12-02T12:00:45Z",
    });
    const state = parseRateLimitHeaders(headers, { provider: "anthropic", now: T0 })!;
    expect(state.buckets["requests/min"]).toMatchObject({ limit: 50, remaining: 10, resetSeconds: 20 });
    expect(state.buckets["input-tokens/min"]).toMatchObject({ limit: 40000, remaining: 1000, resetSeconds: 45 });
    expect(state.buckets["tokens/hr"]).toBeUndefined();
  });

  it("accepts Map and array-valued header records", () => {
    const fromMap = parseRateLimitHeaders(new Map([["x-ratelimit-limit-requests", "5"]]), { now: T0 });
    expect(fromMap!.buckets["requests/min"]!.limit).toBe(5);
    const fromArr = parseRateLimitHeaders({ "x-ratelimit-remaining-tokens": ["7", "9"] }, { now: T0 });
    expect(fromArr!.buckets["tokens/min"]!.remaining).toBe(7);
  });
});

describe("formatting", () => {
  it("formats counts and durations like hermes", () => {
    expect(formatCount(7999856)).toBe("8.0M");
    expect(formatCount(33599)).toBe("33.6K");
    expect(formatCount(799)).toBe("799");
    expect(formatDuration(58)).toBe("58s");
    expect(formatDuration(134)).toBe("2m 14s");
    expect(formatDuration(120)).toBe("2m");
    expect(formatDuration(3720)).toBe("1h 2m");
  });

  it("renders the full display with freshness, time-adjusted resets, and hot-bucket warnings", () => {
    const state = parseRateLimitHeaders(
      { ...NOUS_HEADERS, "x-ratelimit-remaining-requests": "100" },
      { provider: "nous", now: T0 },
    )!;
    const out = formatRateLimitDisplay(state, { now: T0 + 10_000 });
    expect(out).toContain("Nous Rate Limits (captured 10s ago):");
    expect(out).toMatch(/Requests\/min .*87\.5%\s+700\/800 used\s+\(100 left, resets in 48s\)/);
    expect(out).toContain("⚠ requests/min at 88% — resets in 48s");
    expect(out).not.toContain("⚠ tokens/min");
    expect(formatRateLimitDisplay(undefined)).toMatch(/No rate limit data yet/);
  });

  it("renders a compact one-liner", () => {
    const state = parseRateLimitHeaders(NOUS_HEADERS, { now: T0 })!;
    expect(formatRateLimitCompact(state, { now: T0 })).toBe(
      "RPM: 799/800 | RPH: 33.6K/33.6K (resets 58m 58s) | TPM: 8.0M/8.0M | TPH: 336.0M/336.0M (resets 58m 58s)",
    );
  });
});

describe("recommendDelay / RateLimitTracker", () => {
  it("does not delay when capacity remains", () => {
    const state = parseRateLimitHeaders(NOUS_HEADERS, { now: T0 })!;
    expect(recommendDelay(state, { tokens: 5000 }, T0).delayMs).toBe(0);
    expect(recommendDelay(undefined).delayMs).toBe(0);
  });

  it("waits for the reset of the bucket that cannot cover the request", () => {
    const state = parseRateLimitHeaders(
      {
        "anthropic-ratelimit-requests-limit": "50",
        "anthropic-ratelimit-requests-remaining": "5",
        "anthropic-ratelimit-requests-reset": "2026-12-02T12:00:20Z",
        "anthropic-ratelimit-input-tokens-limit": "40000",
        "anthropic-ratelimit-input-tokens-remaining": "1000",
        "anthropic-ratelimit-input-tokens-reset": "2026-12-02T12:00:45Z",
      },
      { now: T0 },
    )!;
    const d = recommendDelay(state, { inputTokens: 2000 }, T0 + 5_000);
    expect(d.blockedBy).toBe("input-tokens/min");
    expect(d.delayMs).toBe(40_000);
    expect(d.projectedPeakPct).toBeCloseTo(102.5);

    // reserve: 5 requests left but 20% of 50 = 10 held back
    const r = recommendDelay(state, { reserveFraction: 0.2 }, T0);
    expect(r.blockedBy).toBe("requests/min");
    expect(r.delayMs).toBe(20_000);

    // after the window has reset, stale state never blocks
    expect(recommendDelay(state, { inputTokens: 2000 }, T0 + 60_000).delayMs).toBe(0);
  });

  it("tracks the latest state per provider with an injected clock", () => {
    let now = T0;
    const tracker = new RateLimitTracker({ now: () => now });
    expect(tracker.observe("openai", { "content-type": "x" })).toBeUndefined();
    tracker.observe("openai", { "x-ratelimit-limit-requests": "3", "x-ratelimit-remaining-requests": "0", "x-ratelimit-reset-requests": "6m0s" });
    tracker.observe("nous", NOUS_HEADERS);
    expect(tracker.providers()).toEqual(["nous", "openai"]);
    now += 60_000;
    expect(tracker.recommendDelay("openai")).toMatchObject({ delayMs: 300_000, blockedBy: "requests/min" });
    expect(tracker.compact("openai")).toBe("RPM: 0/3");
    expect(tracker.display("openai")).toContain("Openai Rate Limits (captured 1m ago):");
    expect(bucketSecondsUntilReset(tracker.get("openai")!.buckets["requests/min"]!, now)).toBe(300);
    tracker.clear("openai");
    expect(tracker.get("openai")).toBeUndefined();
    tracker.clear();
    expect(tracker.providers()).toEqual([]);
  });
});
