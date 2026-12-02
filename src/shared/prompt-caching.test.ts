import { describe, expect, it } from "vitest";
import {
  applyAnthropicCacheControl,
  applyRoleListCacheControl,
  buildCacheMarker,
  countCacheBreakpoints,
  summarizeCacheUsage,
} from "./prompt-caching.js";

const EPH = { type: "ephemeral" };

function conversation(turns: number) {
  return Array.from({ length: turns }, (_, i) => ({
    role: i % 2 === 0 ? "user" : "assistant",
    content: `turn ${i}`,
  }));
}

describe("buildCacheMarker", () => {
  it("omits ttl for 5m and sets it for 1h", () => {
    expect(buildCacheMarker()).toEqual(EPH);
    expect(buildCacheMarker("1h")).toEqual({ type: "ephemeral", ttl: "1h" });
  });
});

describe("applyAnthropicCacheControl", () => {
  it("marks system plus the last 3 messages and leaves the input untouched", () => {
    const payload = { model: "m", system: "be helpful", messages: conversation(6) };
    const snapshot = structuredClone(payload);
    const { payload: out, added, existing } = applyAnthropicCacheControl(payload);
    expect(payload).toEqual(snapshot);
    expect(existing).toBe(0);
    expect(added).toBe(4);
    expect(out.system).toEqual([{ type: "text", text: "be helpful", cache_control: EPH }]);
    const marked = (out.messages as Array<{ content: unknown }>).map((m) => typeof m.content !== "string");
    expect(marked).toEqual([false, false, false, true, true, true]);
    expect(countCacheBreakpoints(out)).toBe(4);
    expect(out.model).toBe("m");
  });

  it("uses all 4 breakpoints on messages when there is no system prompt", () => {
    const { payload: out, added } = applyAnthropicCacheControl({ messages: conversation(5) });
    expect(added).toBe(4);
    expect(countCacheBreakpoints(out.messages)).toBe(4);
  });

  it("respects breakpoints the caller already placed (never exceeds 4)", () => {
    const payload = {
      tools: [{ name: "a", input_schema: {} }, { name: "b", input_schema: {}, cache_control: EPH }],
      system: [{ type: "text", text: "sys", cache_control: EPH }],
      messages: conversation(6),
    };
    const { payload: out, added, existing } = applyAnthropicCacheControl(payload);
    expect(existing).toBe(2);
    expect(added).toBe(2);
    expect(countCacheBreakpoints(out)).toBe(4);
  });

  it("adds nothing when the request is already at the limit", () => {
    const payload = {
      system: [
        { type: "text", text: "a", cache_control: EPH },
        { type: "text", text: "b", cache_control: EPH },
      ],
      messages: [
        { role: "user", content: [{ type: "text", text: "x", cache_control: EPH }] },
        { role: "user", content: [{ type: "text", text: "y", cache_control: EPH }] },
      ],
    };
    const { added } = applyAnthropicCacheControl(payload);
    expect(added).toBe(0);
  });

  it("skips thinking blocks and marks the last cacheable block", () => {
    const payload = {
      messages: [
        {
          role: "assistant",
          content: [
            { type: "text", text: "answer" },
            { type: "thinking", thinking: "hmm", signature: "s" },
          ],
        },
      ],
    };
    const { payload: out } = applyAnthropicCacheControl(payload);
    const content = (out.messages as Array<{ content: Array<Record<string, unknown>> }>)[0].content;
    expect(content[0].cache_control).toEqual(EPH);
    expect(content[1].cache_control).toBeUndefined();
  });

  it("skips empty and thinking-only messages without spending budget", () => {
    const payload = {
      messages: [
        { role: "user", content: "q1" },
        { role: "assistant", content: [{ type: "redacted_thinking", data: "x" }] },
        { role: "user", content: "" },
      ],
    };
    const { payload: out, added } = applyAnthropicCacheControl(payload, { cacheSystem: false });
    expect(added).toBe(1);
    expect((out.messages as Array<{ content: unknown }>)[0].content).toEqual([
      { type: "text", text: "q1", cache_control: EPH },
    ]);
  });

  it("honours ttl and a lower maxBreakpoints", () => {
    const { payload: out, added } = applyAnthropicCacheControl(
      { system: "s", messages: conversation(4) },
      { ttl: "1h", maxBreakpoints: 2 },
    );
    expect(added).toBe(2);
    expect((out.system as unknown as Array<Record<string, unknown>>)[0].cache_control).toEqual({ type: "ephemeral", ttl: "1h" });
  });

  it("clamps maxBreakpoints above the API limit", () => {
    const { added } = applyAnthropicCacheControl({ messages: conversation(10) }, { maxBreakpoints: 9 });
    expect(added).toBe(4);
  });
});

describe("applyRoleListCacheControl (hermes port)", () => {
  it("marks system + last 3 non-system messages", () => {
    const messages = [{ role: "system", content: "sys" }, ...conversation(5)];
    const out = applyRoleListCacheControl(messages);
    expect(out[0].content).toEqual([{ type: "text", text: "sys", cache_control: EPH }]);
    expect(out.slice(1).map((m) => typeof m.content !== "string")).toEqual([false, false, true, true, true]);
    expect(messages[0].content).toBe("sys");
  });

  it("marks tool messages only in native-anthropic mode", () => {
    const messages = [{ role: "user", content: "q" }, { role: "tool", content: "result" }];
    expect(applyRoleListCacheControl(messages)[1].cache_control).toBeUndefined();
    expect(applyRoleListCacheControl(messages, { nativeAnthropic: true })[1].cache_control).toEqual(EPH);
  });

  it("puts the marker on the message when content is empty, and on the last block of arrays", () => {
    const out = applyRoleListCacheControl([
      { role: "assistant", content: null, tool_calls: [] },
      { role: "user", content: [{ type: "text", text: "a" }, { type: "text", text: "b" }] },
    ]);
    expect(out[0].cache_control).toEqual(EPH);
    const blocks = out[1].content as Array<Record<string, unknown>>;
    expect(blocks[0].cache_control).toBeUndefined();
    expect(blocks[1].cache_control).toEqual(EPH);
  });

  it("returns an empty list unchanged", () => {
    expect(applyRoleListCacheControl([])).toEqual([]);
  });
});

describe("summarizeCacheUsage", () => {
  it("computes hit rate and relative cost", () => {
    const s = summarizeCacheUsage({ input_tokens: 100, cache_read_input_tokens: 900, cache_creation_input_tokens: 0 });
    expect(s.promptTokens).toBe(1000);
    expect(s.hitRate).toBeCloseTo(0.9);
    expect(s.relativeCost).toBeCloseTo((100 + 90) / 1000);
  });

  it("reports a write premium on a cold cache", () => {
    expect(summarizeCacheUsage({ input_tokens: 0, cache_creation_input_tokens: 1000 }).relativeCost).toBeCloseTo(1.25);
    expect(summarizeCacheUsage({ cache_creation_input_tokens: 1000 }, "1h").relativeCost).toBeCloseTo(2);
  });

  it("tolerates missing or junk usage", () => {
    expect(summarizeCacheUsage(undefined)).toMatchObject({ promptTokens: 0, hitRate: 0, relativeCost: 1 });
    expect(summarizeCacheUsage({ input_tokens: -5, cache_read_input_tokens: "x" }).promptTokens).toBe(0);
  });
});
