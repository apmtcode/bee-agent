import { describe, expect, it } from "vitest";
import {
  DEFAULT_PRICING,
  UsageTracker,
  estimateCost,
  formatUsd,
  normalizeModelId,
  normalizeUsage,
  ratesFor,
  resolveModelPricing,
  totalTokens,
  type TokenUsage,
} from "./usage-tracker.js";

const u = (i: number, o: number, w = 0, r = 0): TokenUsage => ({
  inputTokens: i,
  outputTokens: o,
  cacheCreationInputTokens: w,
  cacheReadInputTokens: r,
});

describe("normalizeModelId / resolveModelPricing", () => {
  it("strips provider prefixes, snapshot dates and version suffixes", () => {
    expect(normalizeModelId("us.anthropic.claude-opus-4-1-20250805-v1:0")).toBe("claude-opus-4-1");
    expect(normalizeModelId("claude-opus-4-5@20251101")).toBe("claude-opus-4-5");
    expect(normalizeModelId("anthropic/Claude-Sonnet-4-5")).toBe("claude-sonnet-4-5");
    expect(normalizeModelId("claude-opus-5-5-fast")).toBe("claude-opus-5-5");
  });

  it("prefers the exact id, then the longest delimited prefix", () => {
    expect(resolveModelPricing("claude-opus-5-5").matched).toBe("claude-opus-5-5");
    expect(resolveModelPricing("claude-opus-5").matched).toBe("claude-opus-5");
    expect(resolveModelPricing("claude-opus-4-1-20250805").matched).toBe("claude-opus-4-1");
    expect(resolveModelPricing("claude-opus-4-20250514").matched).toBe("claude-opus-4");
    // "claude-opus-5" must not swallow "claude-opus-5-5" variants
    expect(resolveModelPricing("global.anthropic.claude-opus-5-5").entry.pricing.input).toBe(4);
  });

  it("flags unknown models as estimated and uses the default", () => {
    const r = resolveModelPricing("gpt-x");
    expect(r.estimated).toBe(true);
    expect(r.matched).toBeNull();
    expect(r.entry.pricing).toEqual(DEFAULT_PRICING);
    expect(resolveModelPricing(undefined).estimated).toBe(true);
  });

  it("consults overrides before the built-in table", () => {
    const r = resolveModelPricing("claude-opus-5-5", [
      { id: "claude-opus-5-5", pricing: { input: 1, output: 2, cacheWrite: 3, cacheRead: 4 } },
    ]);
    expect(r.entry.pricing.input).toBe(1);
  });
});

describe("pricing", () => {
  it("derives cache rates and honours explicit cache-read prices", () => {
    const sonnet45 = resolveModelPricing("claude-sonnet-4-5").entry.pricing;
    expect(sonnet45).toEqual({ input: 3, output: 15, cacheWrite: 3.75, cacheRead: 0.3 });
    expect(resolveModelPricing("claude-opus-5-5").entry.pricing.cacheRead).toBe(0.2);
  });

  it("applies fast-mode and long-prompt tiers", () => {
    const opus = resolveModelPricing("claude-opus-5-5").entry;
    expect(ratesFor(opus, u(10, 10), "fast").input).toBe(8);
    expect(ratesFor(opus, u(10, 10), "standard").input).toBe(4);
    const haiku = resolveModelPricing("claude-haiku-5-5").entry;
    expect(ratesFor(haiku, u(50_000, 10, 0, 50_000)).input).toBe(0.1);
    expect(ratesFor(haiku, u(50_000, 10, 0, 50_001)).input).toBe(0.5);
  });

  it("estimates a cost breakdown (claw-code parity)", () => {
    const cost = estimateCost(u(1_000_000, 500_000, 100_000, 200_000), {
      input: 15,
      output: 75,
      cacheWrite: 18.75,
      cacheRead: 1.5,
    });
    expect(cost.inputUsd).toBeCloseTo(15);
    expect(cost.outputUsd).toBeCloseTo(37.5);
    expect(cost.cacheWriteUsd).toBeCloseTo(1.875);
    expect(cost.cacheReadUsd).toBeCloseTo(0.3);
    expect(formatUsd(cost.totalUsd)).toBe("$54.6750");
  });
});

describe("normalizeUsage", () => {
  it("reads Anthropic snake_case usage", () => {
    expect(
      normalizeUsage({
        input_tokens: 10,
        output_tokens: 4,
        cache_creation_input_tokens: 2,
        cache_read_input_tokens: 1,
        speed: "fast",
      }),
    ).toEqual(u(10, 4, 2, 1));
  });

  it("splits cached tokens out of OpenAI prompt_tokens", () => {
    expect(
      normalizeUsage({ prompt_tokens: 100, completion_tokens: 7, prompt_tokens_details: { cached_tokens: 60 } }),
    ).toEqual(u(40, 7, 0, 60));
    // cached > prompt is clamped
    expect(
      normalizeUsage({ prompt_tokens: 10, completion_tokens: 0, prompt_tokens_details: { cached_tokens: 99 } }),
    ).toEqual(u(0, 0, 0, 10));
  });

  it("accepts camelCase, sanitizes junk and rejects unknown shapes", () => {
    expect(normalizeUsage({ inputTokens: 3.9, outputTokens: -2, cacheReadInputTokens: Number.NaN })).toEqual(
      u(3, 0, 0, 0),
    );
    expect(normalizeUsage({ foo: 1 })).toBeNull();
    expect(normalizeUsage(null)).toBeNull();
    expect(normalizeUsage([1, 2])).toBeNull();
  });
});

describe("UsageTracker", () => {
  it("tracks latest and true cumulative usage", () => {
    const t = new UsageTracker();
    t.record(u(10, 4, 2, 1), { model: "claude-sonnet-4-5" });
    t.record({ input_tokens: 20, output_tokens: 6, cache_creation_input_tokens: 3, cache_read_input_tokens: 2 }, {
      model: "claude-sonnet-4-5",
    });
    expect(t.turns()).toBe(2);
    expect(t.currentTurnUsage()).toEqual(u(20, 6, 3, 2));
    expect(t.cumulativeUsage()).toEqual(u(30, 10, 5, 3));
    expect(totalTokens(t.cumulativeUsage())).toBe(48);
  });

  it("splits cost per model and marks estimated pricing", () => {
    const t = new UsageTracker();
    t.record(u(1_000_000, 0), { model: "claude-opus-5-5" });
    t.record(u(1_000_000, 0), { model: "claude-haiku-4-5" });
    t.record(u(1_000_000, 0), { model: "mystery-model" });
    const buckets = t.byModel();
    expect(buckets.map((b) => b.model)).toEqual(["claude-opus-5-5", "mystery-model", "claude-haiku-4-5"]);
    expect(buckets[0]!.costUsd).toBeCloseTo(4);
    expect(buckets[2]!.costUsd).toBeCloseTo(1);
    expect(buckets[1]!.estimatedPricing).toBe(true);
    expect(t.totalCostUsd()).toBeCloseTo(9);
    expect(t.summaryLines().join("\n")).toContain("model=mystery-model turns=1 cost=$4.0000 pricing=estimated-default");
  });

  it("uses fast-mode rates when speed is fast", () => {
    const t = new UsageTracker();
    const rec = t.record(u(1_000_000, 1_000_000), { model: "claude-opus-5-5", speed: "fast" });
    expect(rec.cost.totalUsd).toBeCloseTo(48);
  });

  it("reports cache hit ratio and net savings", () => {
    const t = new UsageTracker();
    // turn 1 writes 100k to cache, turn 2 reads it
    t.record(u(1_000, 100, 100_000, 0), { model: "claude-sonnet-4-5" });
    t.record(u(1_000, 100, 0, 100_000), { model: "claude-sonnet-4-5" });
    const report = t.cacheReport();
    expect(report.hitRatio).toBeCloseTo(100_000 / 202_000);
    // baseline: 200k tokens @ $3 = $0.60; actual: 100k@3.75 + 100k@0.3 = $0.405
    expect(report.uncachedBaselineUsd).toBeCloseTo(0.6);
    expect(report.cachedSpendUsd).toBeCloseTo(0.405);
    expect(report.netSavingsUsd).toBeCloseTo(0.195);
  });

  it("reports negative savings when cache writes are never read", () => {
    const t = new UsageTracker();
    t.record(u(0, 0, 100_000, 0), { model: "claude-sonnet-4-5" });
    expect(t.cacheReport().netSavingsUsd).toBeCloseTo(-0.075);
  });

  it("detects a cache break after earlier cache reads, per model", () => {
    const t = new UsageTracker();
    t.record(u(500, 10, 20_000, 0), { model: "claude-opus-5-5" });
    expect(t.record(u(500, 10, 0, 20_000), { model: "claude-opus-5-5" }).cacheBreak).toBeNull();
    // a different model never read the cache → no break
    expect(t.record(u(30_000, 10), { model: "claude-haiku-4-5" }).cacheBreak).toBeNull();
    // tiny prompt → ignored
    expect(t.record(u(200, 10), { model: "claude-opus-5-5" }).cacheBreak).toBeNull();
    const rec = t.record(u(21_000, 10, 0, 0), { model: "claude-opus-5-5" });
    expect(rec.cacheBreak).toEqual({ turn: 5, model: "claude-opus-5-5", previousCacheRead: 20_000, promptTokens: 21_000 });
    expect(t.cacheBreaks()).toHaveLength(1);
    expect(t.summaryLines()[1]).toContain("breaks=1");
  });

  it("fires budget warnings once each, then exceeded once", () => {
    const t = new UsageTracker({ budget: { limitUsd: 12, warnAt: [0.8, 0.5] } });
    const turn = () => t.record(u(1_000_000, 0), { model: "claude-opus-5-5" }).budgetEvents; // $4 each
    expect(turn()).toEqual([]); // $4
    expect(turn().map((e) => e.kind === "warn" && e.fraction)).toEqual([0.5]); // $8
    expect(t.wouldExceed(4)).toBe(false);
    expect(t.wouldExceed(4.5)).toBe(true);
    expect(turn().map((e) => e.kind === "warn" && e.fraction)).toEqual([0.8]); // $12, not over
    expect(turn().map((e) => e.kind)).toEqual(["exceeded"]); // $16
    expect(turn()).toEqual([]);
    expect(t.remainingUsd()).toBe(0);
  });

  it("rejects a non-positive budget and reports no budget otherwise", () => {
    expect(() => new UsageTracker({ budget: { limitUsd: 0 } })).toThrow(RangeError);
    const t = new UsageTracker();
    expect(t.wouldExceed(1e9)).toBe(false);
    expect(t.remainingUsd()).toBeNull();
  });

  it("rebuilds from transcript entries, skipping entries without usage", () => {
    const t = UsageTracker.fromEntries([
      { usage: { input_tokens: 5, output_tokens: 1 }, model: "claude-opus-5-5" },
      { usage: undefined },
      { usage: { prompt_tokens: 10, completion_tokens: 2 }, model: "claude-sonnet-5-5" },
    ]);
    expect(t.turns()).toBe(2);
    expect(t.cumulativeUsage()).toEqual(u(15, 3, 0, 0));
  });
});
