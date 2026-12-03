import { describe, expect, it } from "vitest";
import {
  findAnthropicPairingViolations,
  repairAnthropicToolPairing,
  type AnthropicMessage,
} from "./anthropic-pairing.js";
import { MISSING_TOOL_RESULT_PLACEHOLDER } from "./message-sanitization.js";

const use = (id: string) => ({ type: "tool_use", id, name: "t", input: {} });
const result = (id: string, content = "ok") => ({ type: "tool_result", tool_use_id: id, content });
const ph = (id: string) => ({
  type: "tool_result",
  tool_use_id: id,
  content: MISSING_TOOL_RESULT_PLACEHOLDER,
  is_error: true,
});

describe("repairAnthropicToolPairing", () => {
  it("leaves a well-formed conversation untouched", () => {
    const messages: AnthropicMessage[] = [
      { role: "user", content: "hi" },
      { role: "assistant", content: [{ type: "text", text: "calling" }, use("a"), use("b")] },
      { role: "user", content: [result("a"), result("b"), { type: "text", text: "go on" }] },
      { role: "assistant", content: "done" },
    ];
    const repair = repairAnthropicToolPairing(messages);
    expect(repair.changed).toBe(false);
    expect(repair.value).toEqual(messages);
    expect(findAnthropicPairingViolations(messages)).toEqual([]);
  });

  it("prepends placeholders for calls the next user turn did not answer", () => {
    const messages: AnthropicMessage[] = [
      { role: "assistant", content: [use("a"), use("b")] },
      { role: "user", content: [result("b")] },
    ];
    const repair = repairAnthropicToolPairing(messages);
    expect(repair.insertedResults).toEqual(["a"]);
    expect(repair.value[1].content).toEqual([result("b"), ph("a")]);
    expect(findAnthropicPairingViolations(repair.value)).toEqual([]);
  });

  it("converts a plain-string user reply into result blocks plus text", () => {
    const messages: AnthropicMessage[] = [
      { role: "assistant", content: [use("a")] },
      { role: "user", content: "never mind, do something else" },
    ];
    const repair = repairAnthropicToolPairing(messages);
    expect(repair.value[1].content).toEqual([ph("a"), { type: "text", text: "never mind, do something else" }]);
  });

  it("synthesizes a user turn when the call is followed by another assistant turn or ends the transcript", () => {
    const messages: AnthropicMessage[] = [
      { role: "assistant", content: [use("a")] },
      { role: "assistant", content: [use("b")] },
    ];
    const repair = repairAnthropicToolPairing(messages);
    expect(repair.value.map((m) => m.role)).toEqual(["assistant", "user", "assistant", "user"]);
    expect(repair.value[1].content).toEqual([ph("a")]);
    expect(repair.value[3].content).toEqual([ph("b")]);
    expect(repair.insertedResults).toEqual(["a", "b"]);
  });

  it("drops orphan and duplicate results, and drops user turns left empty", () => {
    const messages: AnthropicMessage[] = [
      { role: "user", content: [result("ghost")] },
      { role: "assistant", content: [use("a")] },
      { role: "user", content: [result("a"), result("a", "again")] },
      { role: "assistant", content: "ok" },
      { role: "user", content: [result("a", "late")] },
    ];
    const repair = repairAnthropicToolPairing(messages);
    expect(repair.droppedOrphans).toEqual(["ghost", "a", "a"]);
    expect(repair.droppedEmptyMessages).toBe(2);
    expect(repair.value).toEqual([
      { role: "assistant", content: [use("a")] },
      { role: "user", content: [result("a")] },
      { role: "assistant", content: "ok" },
    ]);
  });

  it("moves tool_result blocks ahead of other content", () => {
    const messages: AnthropicMessage[] = [
      { role: "assistant", content: [use("a")] },
      { role: "user", content: [{ type: "text", text: "note" }, result("a")] },
    ];
    expect(findAnthropicPairingViolations(messages)).toEqual(["tool_result a after other content at message 1"]);
    const repair = repairAnthropicToolPairing(messages);
    expect(repair.reordered).toBe(1);
    expect(repair.value[1].content).toEqual([result("a"), { type: "text", text: "note" }]);
    expect(findAnthropicPairingViolations(repair.value)).toEqual([]);
  });

  it("does not mutate its input", () => {
    const messages: AnthropicMessage[] = [{ role: "assistant", content: [use("a")] }];
    const snapshot = JSON.parse(JSON.stringify(messages));
    repairAnthropicToolPairing(messages);
    expect(messages).toEqual(snapshot);
  });
});

describe("findAnthropicPairingViolations", () => {
  it("reports unanswered calls and orphans", () => {
    const messages: AnthropicMessage[] = [
      { role: "assistant", content: [use("a")] },
      { role: "user", content: [result("z")] },
    ];
    expect(findAnthropicPairingViolations(messages)).toEqual([
      "unanswered tool_use a at message 0",
      "orphan tool_result z at message 1",
    ]);
  });
});
