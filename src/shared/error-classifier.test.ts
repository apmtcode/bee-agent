import { describe, expect, it, vi } from "vitest";
import {
  classifyApiError,
  classifyHttpResponse,
  extractStatusCode,
  jitteredBackoff,
  parseRetryAfter,
  retryWithClassification,
  RetryExhaustedError,
} from "./error-classifier.js";

function httpError(status: number, message: string, extra: Record<string, unknown> = {}): Error {
  return Object.assign(new Error(message), { status, ...extra });
}

describe("classifyApiError", () => {
  it("maps core status codes to reasons and recovery hints", () => {
    expect(classifyApiError(httpError(401, "nope"))).toMatchObject({
      reason: "auth",
      retryable: false,
      shouldRotateCredential: true,
      shouldFallback: true,
    });
    expect(classifyApiError(httpError(429, "slow down"))).toMatchObject({ reason: "rate_limit", retryable: true });
    expect(classifyApiError(httpError(529, "Overloaded"))).toMatchObject({ reason: "overloaded", retryable: true });
    expect(classifyApiError(httpError(500, "boom"))).toMatchObject({ reason: "server_error", retryable: true });
    expect(classifyApiError(httpError(413, "too big"))).toMatchObject({ reason: "payload_too_large", shouldCompress: true });
    expect(classifyApiError(httpError(422, "bad"))).toMatchObject({ reason: "format_error", retryable: false });
  });

  it("disambiguates 402 transient usage limits from billing exhaustion", () => {
    expect(classifyApiError(httpError(402, "Usage limit reached, try again in 5 minutes")).reason).toBe("rate_limit");
    expect(classifyApiError(httpError(402, "Insufficient credits")).reason).toBe("billing");
  });

  it("treats 403 key-limit as billing and generic 404 as unknown, not model_not_found", () => {
    expect(classifyApiError(httpError(403, "Key limit exceeded")).reason).toBe("billing");
    expect(classifyApiError(httpError(404, "Not Found")).reason).toBe("unknown");
    expect(classifyApiError(httpError(404, "model foo does not exist")).reason).toBe("model_not_found");
    expect(
      classifyApiError(httpError(404, "No endpoints available matching your guardrail restrictions and data policy")),
    ).toMatchObject({ reason: "provider_policy_blocked", retryable: false, shouldFallback: false });
  });

  it("does not misroute an unsupported max_tokens parameter into context overflow", () => {
    const err = httpError(400, "Unsupported parameter: 'max_tokens' is not supported with this model.");
    expect(classifyApiError(err)).toMatchObject({ reason: "format_error", retryable: false });
    expect(classifyApiError(httpError(400, "prompt is too long: 250000 tokens")).reason).toBe("context_overflow");
  });

  it("fails fast on 5xx request-validation errors instead of retry-flooding", () => {
    expect(classifyApiError(httpError(502, "Unknown parameter: foo"))).toMatchObject({
      reason: "format_error",
      retryable: false,
    });
  });

  it("recognises provider-specific signatures before status rules", () => {
    expect(classifyApiError(httpError(400, "Invalid signature in thinking block")).reason).toBe("thinking_signature");
    expect(
      classifyApiError(httpError(429, "Extra usage is required for long context requests")),
    ).toMatchObject({ reason: "long_context_tier", shouldCompress: true });
    expect(classifyApiError(new Error("Your request was flagged by our system"))).toMatchObject({
      reason: "content_policy_blocked",
      retryable: false,
      shouldFallback: true,
    });
  });

  it("reads structured bodies, nested codes and OpenRouter metadata.raw", () => {
    const anthropicStyle = {
      status: 400,
      message: "400",
      body: { type: "error", error: { type: "invalid_request_error", message: "prompt is too long" } },
    };
    expect(classifyApiError(anthropicStyle).reason).toBe("context_overflow");

    const openrouter = {
      message: "Provider returned error",
      body: {
        error: {
          message: "Provider returned error",
          metadata: { raw: JSON.stringify({ error: { message: "context length exceeded" } }) },
        },
      },
    };
    expect(classifyApiError(openrouter).reason).toBe("context_overflow");

    expect(classifyApiError({ message: "x", body: { error: { code: "insufficient_quota" } } }).reason).toBe("billing");
  });

  it("classifies 400 bare errors on huge sessions as context overflow", () => {
    const bare = httpError(400, "Error", { body: { error: { message: "Error" } } });
    expect(classifyApiError(bare, { approxTokens: 150_000 }).reason).toBe("context_overflow");
    expect(classifyApiError(bare, { approxTokens: 1000 }).reason).toBe("format_error");
  });

  it("handles transport, SSL, disconnect and abort errors", () => {
    expect(classifyApiError(Object.assign(new Error("read ECONNRESET"), { code: "ECONNRESET" })).reason).toBe("timeout");
    expect(classifyApiError(new TypeError("fetch failed")).reason).toBe("timeout");
    expect(classifyApiError(new Error("[SSL: BAD_RECORD_MAC] bad record mac")).reason).toBe("timeout");
    expect(classifyApiError(new Error("socket hang up")).reason).toBe("timeout");
    expect(classifyApiError(new Error("Server disconnected"), { approxTokens: 190_000 }).reason).toBe("context_overflow");
    const abort = Object.assign(new Error("aborted"), { name: "AbortError" });
    expect(classifyApiError(abort)).toMatchObject({ reason: "aborted", retryable: false });
    expect(classifyApiError(new Error("something odd"))).toMatchObject({ reason: "unknown", retryable: true });
  });

  it("walks the cause chain for status codes and extracts Retry-After", () => {
    const inner = httpError(429, "rate limited", { headers: { "Retry-After": "7" } });
    const outer = new Error("wrapped", { cause: inner });
    expect(extractStatusCode(outer)).toBe(429);
    expect(classifyApiError(inner).retryAfterMs).toBe(7000);
    expect(classifyApiError(httpError(429, "x", { headers: new Headers({ "retry-after": "2" }) })).retryAfterMs).toBe(2000);
  });

  it("carries provider/model context and truncates messages", () => {
    const c = classifyApiError(new Error("z".repeat(900)), { provider: "anthropic", model: "claude-opus-5-5" });
    expect(c.provider).toBe("anthropic");
    expect(c.model).toBe("claude-opus-5-5");
    expect(c.message).toHaveLength(500);
  });
});

describe("classifyHttpResponse", () => {
  it("returns undefined for success and classifies Anthropic error bodies", () => {
    expect(classifyHttpResponse({ status: 200, body: "{}" })).toBeUndefined();
    const c = classifyHttpResponse({
      status: 529,
      headers: { "retry-after": "3" },
      body: JSON.stringify({ type: "error", error: { type: "overloaded_error", message: "Overloaded" } }),
    });
    expect(c).toMatchObject({ reason: "overloaded", retryable: true, retryAfterMs: 3000, errorCode: "overloaded_error" });
    expect(classifyHttpResponse({ status: 400, body: "not json, prompt is too long" })?.reason).toBe("context_overflow");
  });
});

describe("parseRetryAfter", () => {
  it("parses seconds and HTTP dates, rejects garbage", () => {
    expect(parseRetryAfter("1.5")).toBe(1500);
    expect(parseRetryAfter(new Date(10_000).toUTCString(), 4_000)).toBe(6_000);
    expect(parseRetryAfter(new Date(0).toUTCString(), 4_000)).toBe(0);
    expect(parseRetryAfter("soon")).toBeUndefined();
    expect(parseRetryAfter(undefined)).toBeUndefined();
  });
});

describe("jitteredBackoff", () => {
  it("grows exponentially, caps, and adds bounded jitter", () => {
    const zero = () => 0;
    const one = () => 0.999999;
    expect(jitteredBackoff(1, { random: zero })).toBe(5000);
    expect(jitteredBackoff(3, { random: zero })).toBe(20_000);
    expect(jitteredBackoff(50, { random: zero })).toBe(120_000);
    expect(jitteredBackoff(1000, { random: zero })).toBe(120_000);
    expect(jitteredBackoff(1, { random: one })).toBeCloseTo(7500, 0);
    expect(jitteredBackoff(2, { baseDelayMs: 0, maxDelayMs: 9, random: zero })).toBe(9);
  });
});

describe("retryWithClassification", () => {
  const noJitter = { random: () => 0, baseDelayMs: 10 };

  it("retries retryable errors and returns the eventual result", async () => {
    const sleep = vi.fn(async (_ms: number) => {});
    const onRetry = vi.fn();
    let calls = 0;
    const out = await retryWithClassification(
      async () => {
        calls += 1;
        if (calls < 3) throw httpError(503, "unavailable");
        return "ok";
      },
      { ...noJitter, sleep, onRetry, maxAttempts: 5 },
    );
    expect(out).toBe("ok");
    expect(sleep.mock.calls.map((c) => c[0])).toEqual([10, 20]);
    expect(onRetry).toHaveBeenCalledTimes(2);
    expect(onRetry.mock.calls[0]?.[0].classified.reason).toBe("overloaded");
  });

  it("does not retry deterministic failures and exposes the classification", async () => {
    const sleep = vi.fn(async (_ms: number) => {});
    const fn = vi.fn(async () => {
      throw httpError(400, "Unsupported parameter: temperature");
    });
    const err = await retryWithClassification(fn, { ...noJitter, sleep }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(RetryExhaustedError);
    expect((err as RetryExhaustedError).classified.reason).toBe("format_error");
    expect((err as RetryExhaustedError).attempts).toBe(1);
    expect(fn).toHaveBeenCalledTimes(1);
    expect(sleep).not.toHaveBeenCalled();
  });

  it("honours Retry-After when longer than backoff, capped by maxWaitMs", async () => {
    const sleep = vi.fn(async (_ms: number) => {});
    let calls = 0;
    await retryWithClassification(
      async () => {
        calls += 1;
        if (calls === 1) throw httpError(429, "rate", { headers: { "retry-after": "30" } });
        if (calls === 2) throw httpError(429, "rate", { headers: { "retry-after": "9999" } });
        return 1;
      },
      { ...noJitter, sleep, maxWaitMs: 60_000 },
    );
    expect(sleep.mock.calls.map((c) => c[0])).toEqual([30_000, 60_000]);
  });

  it("stops after maxAttempts and on abort", async () => {
    const sleep = vi.fn(async (_ms: number) => {});
    const fn = vi.fn(async () => {
      throw httpError(500, "boom");
    });
    const err = await retryWithClassification(fn, { ...noJitter, sleep, maxAttempts: 2 }).catch((e: unknown) => e);
    expect((err as RetryExhaustedError).attempts).toBe(2);
    expect(fn).toHaveBeenCalledTimes(2);

    const controller = new AbortController();
    controller.abort(new Error("cancelled"));
    await expect(retryWithClassification(fn, { signal: controller.signal })).rejects.toThrow("cancelled");
  });

  it("uses a real abortable sleep by default", async () => {
    const controller = new AbortController();
    const pending = retryWithClassification(
      async () => {
        throw httpError(503, "x");
      },
      { baseDelayMs: 60_000, random: () => 0, signal: controller.signal },
    );
    await new Promise((r) => setTimeout(r, 5));
    controller.abort(new Error("stop"));
    await expect(pending).rejects.toThrow("stop");
  });
});
