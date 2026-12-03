import { describe, expect, it } from "vitest";
import {
  IMAGE_REMOVED_PLACEHOLDER,
  MISSING_TOOL_RESULT_PLACEHOLDER,
  closeTruncatedJson,
  escapeInvalidCharsInJsonStrings,
  preflightSanitizeMessages,
  repairMessagesToolCallArguments,
  repairToolCallArguments,
  repairToolCallPairing,
  sanitizeMessagesNonAscii,
  sanitizeMessagesSurrogates,
  sanitizeStructureNonAscii,
  sanitizeStructureSurrogates,
  sanitizeSurrogates,
  stripImagesFromMessages,
  stripNonAscii,
  type ChatMessage,
} from "./message-sanitization.js";

const LONE_HIGH = "\uD83D";
const LONE_LOW = "\uDE00";

describe("surrogate sanitization", () => {
  it("replaces only unpaired surrogates and keeps emoji", () => {
    expect(sanitizeSurrogates(`a${LONE_HIGH}b`)).toBe("a�b");
    expect(sanitizeSurrogates(`a${LONE_LOW}`)).toBe("a�");
    expect(sanitizeSurrogates(`end${LONE_HIGH}`)).toBe("end�");
    expect(sanitizeSurrogates("ok 😀")).toBe("ok 😀");
    // A truncated emoji followed by a full one.
    expect(sanitizeSurrogates(`${LONE_HIGH}😀`)).toBe("�😀");
    // The result is well-formed (round-trips through UTF-8).
    const fixed = sanitizeSurrogates(`x${LONE_LOW}${LONE_HIGH}y`);
    expect(new TextDecoder().decode(new TextEncoder().encode(fixed))).toBe(fixed);
  });

  it("walks every message field except role, without mutating input", () => {
    const messages: ChatMessage[] = [
      { role: "user", content: [{ type: "text", text: `hi${LONE_HIGH}` }] },
      {
        role: "assistant",
        content: null,
        reasoning_content: `think${LONE_LOW}`,
        reasoning_details: [{ summary: `s${LONE_HIGH}` }],
        tool_calls: [{ id: `c${LONE_LOW}`, type: "function", function: { name: "f", arguments: `{"q":"${LONE_HIGH}"}` } }],
      },
    ];
    const snapshot = structuredClone(messages);
    const { value, changed } = sanitizeMessagesSurrogates(messages);
    expect(changed).toBe(5);
    expect(messages).toEqual(snapshot);
    expect(JSON.stringify(value)).not.toMatch(/\\ud8|\\udc|\\ude/i);
    const assistant = value[1] as any;
    expect(assistant.reasoning_details[0].summary).toBe("s�");
    expect(assistant.tool_calls[0].function.arguments).toBe('{"q":"�"}');
  });

  it("sanitizes nested structures", () => {
    const { value, changed } = sanitizeStructureSurrogates({ a: [`x${LONE_HIGH}`, { b: "fine" }] });
    expect(changed).toBe(1);
    expect(value).toEqual({ a: ["x�", { b: "fine" }] });
  });
});

describe("non-ASCII fallback", () => {
  it("strips non-ASCII from messages and tool schemas", () => {
    expect(stripNonAscii("café → ok")).toBe("caf  ok");
    const { value, changed } = sanitizeMessagesNonAscii([{ role: "user", content: "naïve", name: "zoë" }]);
    expect(changed).toBe(2);
    expect(value[0]).toEqual({ role: "user", content: "nave", name: "zo" });
    const tools = sanitizeStructureNonAscii([{ function: { description: "résumé" } }]);
    expect(tools.value).toEqual([{ function: { description: "rsum" } }]);
  });
});

describe("tool-call argument repair", () => {
  it("passes valid objects through untouched", () => {
    expect(repairToolCallArguments('{"a": 1}')).toEqual({ arguments: '{"a": 1}', repair: "valid" });
  });

  it("handles empty, Python None and non-object payloads", () => {
    expect(repairToolCallArguments("   ").repair).toBe("empty");
    expect(repairToolCallArguments(undefined).arguments).toBe("{}");
    expect(repairToolCallArguments("None")).toEqual({ arguments: "{}", repair: "python-none" });
    expect(repairToolCallArguments("null")).toEqual({ arguments: "{}", repair: "non-object" });
    expect(repairToolCallArguments("[1,2]")).toEqual({ arguments: "{}", repair: "non-object" });
  });

  it("escapes raw control characters inside strings", () => {
    const raw = '{"code":"line1\nline2\tend"}';
    expect(escapeInvalidCharsInJsonStrings(raw)).toBe('{"code":"line1\\u000aline2\\u0009end"}');
    const result = repairToolCallArguments(raw);
    expect(result.repair).toBe("control-chars");
    expect(JSON.parse(result.arguments)).toEqual({ code: "line1\nline2\tend" });
  });

  it("strips trailing commas but not commas inside strings", () => {
    const result = repairToolCallArguments('{"a":"x,}","b":[1,2,],}');
    expect(result.repair).toBe("structural");
    expect(JSON.parse(result.arguments)).toEqual({ a: "x,}", b: [1, 2] });
  });

  it("closes truncated JSON in correct nesting order", () => {
    expect(closeTruncatedJson('{"a":[1,{"b":"x')).toBe('{"a":[1,{"b":"x"}]}');
    expect(closeTruncatedJson('{"path":"/tmp/{weird["')).toBe('{"path":"/tmp/{weird["}');
    expect(closeTruncatedJson('{"a":')).toBe('{"a":null}');
    expect(closeTruncatedJson('{"a":1,"b"')).toBe('{"a":1}');
    expect(closeTruncatedJson('{"a":1}}}')).toBe('{"a":1}');
    const result = repairToolCallArguments('{"cmd":"ls","opts":{"all":true,"dirs":["src","te');
    expect(result.repair).toBe("structural");
    expect(JSON.parse(result.arguments)).toEqual({ cmd: "ls", opts: { all: true, dirs: ["src", "te"] } });
  });

  it("falls back to {} when unrepairable", () => {
    expect(repairToolCallArguments("this is not json")).toEqual({ arguments: "{}", repair: "unrepairable" });
  });

  it("repairs arguments across a message list and reports changes", () => {
    const messages: ChatMessage[] = [
      {
        role: "assistant",
        tool_calls: [
          { id: "ok", function: { name: "read", arguments: '{"p":1}' } },
          { id: "bad", function: { name: "write", arguments: '{"p":"x",' } },
        ],
      },
    ];
    const { value, repairs } = repairMessagesToolCallArguments(messages);
    expect(repairs).toEqual([{ toolCallId: "bad", toolName: "write", repair: "structural" }]);
    expect((value[0] as any).tool_calls[1].function.arguments).toBe('{"p":"x"}');
    expect((messages[0] as any).tool_calls[1].function.arguments).toBe('{"p":"x",');
  });
});

describe("image stripping", () => {
  it("keeps text, placeholders tool messages, drops image-only messages", () => {
    const messages: ChatMessage[] = [
      { role: "user", content: [{ type: "text", text: "look" }, { type: "image_url", image_url: { url: "x" } }] },
      { role: "user", content: [{ type: "image", source: {} }] },
      { role: "tool", tool_call_id: "t1", content: [{ type: "input_image" }] },
      { role: "assistant", content: "done" },
    ];
    const { value, removed } = stripImagesFromMessages(messages);
    expect(removed).toBe(3);
    expect(value).toEqual([
      { role: "user", content: [{ type: "text", text: "look" }] },
      { role: "tool", tool_call_id: "t1", content: IMAGE_REMOVED_PLACEHOLDER },
      { role: "assistant", content: "done" },
    ]);
  });
});

describe("tool-call pairing repair", () => {
  it("inserts placeholders for unanswered calls before the next turn", () => {
    const messages: ChatMessage[] = [
      { role: "assistant", tool_calls: [{ id: "a" }, { id: "b" }] },
      { role: "tool", tool_call_id: "a", content: "A" },
      { role: "user", content: "interrupted" },
    ];
    const { value, insertedResults, droppedOrphans } = repairToolCallPairing(messages);
    expect(insertedResults).toEqual(["b"]);
    expect(droppedOrphans).toEqual([]);
    expect(value.map((m) => m.role)).toEqual(["assistant", "tool", "tool", "user"]);
    expect(value[2]).toEqual({ role: "tool", tool_call_id: "b", content: MISSING_TOOL_RESULT_PLACEHOLDER });
  });

  it("drops orphan and duplicate tool results", () => {
    const messages: ChatMessage[] = [
      { role: "tool", tool_call_id: "ghost", content: "?" },
      { role: "assistant", tool_calls: [{ id: "a" }] },
      { role: "tool", tool_call_id: "a", content: "A" },
      { role: "tool", tool_call_id: "a", content: "A again" },
    ];
    const { value, droppedOrphans, insertedResults } = repairToolCallPairing(messages);
    expect(droppedOrphans).toEqual(["ghost", "a"]);
    expect(insertedResults).toEqual([]);
    expect(value).toHaveLength(2);
  });

  it("answers trailing unanswered calls at the end of history", () => {
    const { value, insertedResults } = repairToolCallPairing([{ role: "assistant", tool_calls: [{ id: "z" }] }]);
    expect(insertedResults).toEqual(["z"]);
    expect(value).toHaveLength(2);
  });

  it("leaves well-formed history unchanged", () => {
    const messages: ChatMessage[] = [
      { role: "system", content: "s" },
      { role: "user", content: "u" },
      { role: "assistant", tool_calls: [{ id: "a" }] },
      { role: "tool", tool_call_id: "a", content: "A" },
      { role: "assistant", content: "done" },
    ];
    const result = repairToolCallPairing(messages);
    expect(result.value).toEqual(messages);
    expect(result.insertedResults).toEqual([]);
    expect(result.droppedOrphans).toEqual([]);
  });
});

describe("preflightSanitizeMessages", () => {
  it("chains every repair and reports a summary", () => {
    const messages: ChatMessage[] = [
      { role: "user", content: [{ type: "text", text: `héllo${LONE_HIGH}` }, { type: "image_url" }] },
      { role: "assistant", tool_calls: [{ id: "a", function: { name: "f", arguments: '{"x":1,' } }] },
      { role: "user", content: "next" },
    ];
    const { messages: out, report } = preflightSanitizeMessages(messages, { stripImages: true, asciiOnly: true });
    expect(report).toMatchObject({
      surrogatesReplaced: 1,
      imagesRemoved: 1,
      insertedResults: ["a"],
      droppedOrphans: [],
      changed: true,
    });
    expect(report.argumentRepairs).toHaveLength(1);
    expect(report.nonAsciiStripped).toBeGreaterThan(0);
    expect((out[0] as any).content).toEqual([{ type: "text", text: "hllo" }]);
    expect((out[1] as any).tool_calls[0].function.arguments).toBe('{"x":1}');
    expect(out.map((m) => m.role)).toEqual(["user", "assistant", "tool", "user"]);
  });

  it("reports no change for clean history", () => {
    const { report } = preflightSanitizeMessages([{ role: "user", content: "hi 😀" }]);
    expect(report.changed).toBe(false);
  });
});
