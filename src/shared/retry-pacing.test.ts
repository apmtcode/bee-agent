import { describe, expect, it, vi } from "vitest";
import { extractErrorHeaders, retryWithClassification, RetryExhaustedError } from "./error-classifier.js";
import { RateLimitTracker } from "./rate-limit-tracker.js";

const NOW = Date.parse("2026-12-02T12:00:00Z");

function rateLimited(resetSeconds: number, extra: Record<string, string> = {}): Error {
  return Object.assign(new Error("Too many requests"), {
    status: 429,
    headers: {
      "x-ratelimit-limit-requests": "60",
      "x-ratelimit-remaining-requests": "0",
      "x-ratelimit-reset-requests": `${resetSeconds}s`,
      ...extra,
    },
  });
}

describe("extractErrorHeaders", () => {
  it("reads headers from error.headers, error.response.headers, and Headers objects", () => {
    expect(extractErrorHeaders({ headers: { a: "1" } })).toEqual({ a: "1" });
    expect(extractErrorHeaders({ response: { headers: { b: "2" } } })).toEqual({ b: "2" });
    const h = new Headers({ c: "3" });
    expect(extractErrorHeaders({ headers: h })).toBe(h);
    expect(extractErrorHeaders(new Error("x"))).toBeUndefined();
    expect(extractErrorHeaders("nope")).toBeUndefined();
  });
});

describe("retryWithClassification pacing", () => {
  it("sleeps until the observed window resets instead of exponential backoff", async () => {
    const tracker = new RateLimitTracker({ now: () => NOW });
    const sleep = vi.fn(async (_ms: number) => {});
    const onRetry = vi.fn();
    let calls = 0;
    const out = await retryWithClassification(
      async () => {
        calls += 1;
        if (calls === 1) throw rateLimited(2);
        return "ok";
      },
      { sleep, onRetry, random: () => 0, baseDelayMs: 30_000, pacing: { tracker, provider: "openai" } },
    );
    expect(out).toBe("ok");
    // 2s reset, not the 30s exponential base.
    expect(sleep.mock.calls.map((c) => c[0])).toEqual([2000]);
    expect(onRetry.mock.calls[0]?.[0]).toMatchObject({ paced: true, blockedBy: "requests/min", delayMs: 2000 });
    expect(tracker.get("openai")).toBeDefined();
  });

  it("adds bounded jitter to paced waits and still honours a longer Retry-After", async () => {
    const tracker = new RateLimitTracker({ now: () => NOW });
    const sleep = vi.fn(async (_ms: number) => {});
    let calls = 0;
    await retryWithClassification(
      async () => {
        calls += 1;
        if (calls === 1) throw rateLimited(4);
        if (calls === 2) throw rateLimited(1, { "retry-after": "9" });
        return "ok";
      },
      { sleep, random: () => 1, maxAttempts: 3, pacing: { tracker, provider: "p" } },
    );
    // attempt 1: 4000 + min(1000, 400) jitter; attempt 2: Retry-After 9s beats 1s reset.
    expect(sleep.mock.calls.map((c) => c[0])).toEqual([4400, 9000]);
  });

  it("waits pre-flight when the last observed state says the request would be throttled", async () => {
    const tracker = new RateLimitTracker({ now: () => NOW });
    tracker.observe("anthropic", {
      "anthropic-ratelimit-requests-limit": "50",
      "anthropic-ratelimit-requests-remaining": "0",
      "anthropic-ratelimit-requests-reset": new Date(NOW + 3000).toISOString(),
    });
    const sleep = vi.fn(async (_ms: number) => {});
    const onPreflight = vi.fn();
    const fn = vi.fn(async () => "ok");
    await retryWithClassification(fn, { sleep, pacing: { tracker, provider: "anthropic", onPreflight } });
    expect(sleep.mock.calls.map((c) => c[0])).toEqual([3000]);
    expect(onPreflight).toHaveBeenCalledWith({ delayMs: 3000, blockedBy: "requests/min" });
    expect(fn).toHaveBeenCalledTimes(1);

    sleep.mockClear();
    await retryWithClassification(fn, { sleep, pacing: { tracker, provider: "anthropic", preflight: false } });
    expect(sleep).not.toHaveBeenCalled();
  });

  it("caps paced waits at maxWaitMs and falls back to backoff for non-rate-limit errors", async () => {
    const tracker = new RateLimitTracker({ now: () => NOW });
    const sleep = vi.fn(async (_ms: number) => {});
    let calls = 0;
    await retryWithClassification(
      async () => {
        calls += 1;
        if (calls === 1) throw rateLimited(3600);
        if (calls === 2) throw Object.assign(new Error("boom"), { status: 500 });
        return "ok";
      },
      { sleep, random: () => 0, baseDelayMs: 10, maxWaitMs: 60_000, maxAttempts: 3, pacing: { tracker, provider: "x", preflight: false } },
    );
    // First wait capped to maxWait; second is a server_error, but the tracker still says
    // requests/min is exhausted, so the wait respects the window (capped) rather than 20ms.
    expect(sleep.mock.calls.map((c) => c[0])).toEqual([60_000, 60_000]);
  });

  it("still throws RetryExhaustedError and records headers from the final failure", async () => {
    const tracker = new RateLimitTracker({ now: () => NOW });
    const sleep = vi.fn(async (_ms: number) => {});
    const err = await retryWithClassification(
      async () => {
        throw rateLimited(1);
      },
      { sleep, random: () => 0, maxAttempts: 2, pacing: { tracker, provider: "y" } },
    ).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(RetryExhaustedError);
    expect((err as RetryExhaustedError).attempts).toBe(2);
    expect(tracker.get("y")?.buckets["requests/min"]?.remaining).toBe(0);
  });

  it("behaves exactly as before without pacing", async () => {
    const sleep = vi.fn(async (_ms: number) => {});
    let calls = 0;
    await retryWithClassification(
      async () => {
        calls += 1;
        if (calls === 1) throw rateLimited(2);
        return "ok";
      },
      { sleep, random: () => 0, baseDelayMs: 50 },
    );
    expect(sleep.mock.calls.map((c) => c[0])).toEqual([50]);
  });
});
