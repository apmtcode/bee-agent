import { describe, expect, it } from "vitest";
import {
  scrubThinkStream,
  splitThinkBlocks,
  StreamingThinkScrubber,
  stripThinkBlocks,
} from "./think-scrubber.js";

function run(deltas: string[], scrubber = new StreamingThinkScrubber()): string {
  return deltas.map((d) => scrubber.feed(d)).join("") + scrubber.flush();
}

/** Every way of splitting `text` into two deltas must give the same result. */
function allTwoWaySplits(text: string): string[] {
  const results = new Set<string>();
  for (let i = 0; i <= text.length; i++) results.add(run([text.slice(0, i), text.slice(i)]));
  return [...results];
}

describe("StreamingThinkScrubber", () => {
  it("suppresses a block streamed tag-by-tag (MiniMax regression)", () => {
    const scrubber = new StreamingThinkScrubber();
    expect(scrubber.feed("<think>")).toBe("");
    expect(scrubber.feed("Let me check their config")).toBe("");
    expect(scrubber.insideBlock).toBe(true);
    expect(scrubber.feed("</think>")).toBe("");
    expect(scrubber.feed("Here is the answer.")).toBe("Here is the answer.");
    expect(scrubber.flush()).toBe("");
    expect(scrubber.reasoning).toBe("Let me check their config");
  });

  it("handles tags split at every possible delta boundary", () => {
    const text = "<think>plan the reply</think>Hello world\n<reasoning>more</reasoning>Bye";
    expect(allTwoWaySplits(text)).toEqual(["Hello world\nBye"]);
  });

  it("handles character-by-character streaming", () => {
    const text = "Intro\n<thinking>secret</thinking>\nOutro";
    expect(run([...text])).toBe("Intro\n\nOutro");
  });

  it("matches tag variants case-insensitively", () => {
    expect(stripThinkBlocks("<THINK>a</THINK>x<REASONING_SCRATCHPAD>b</reasoning_scratchpad>y<Thought>c</Thought>z"))
      .toBe("xyz");
  });

  it("removes closed pairs even mid-line", () => {
    expect(stripThinkBlocks("before <think>hidden</think> after")).toBe("before  after");
  });

  it("does not swallow prose that mentions an open tag mid-line", () => {
    const text = "Wrap your notes in <think> tags when asked.";
    expect(stripThinkBlocks(text)).toBe(text);
    expect(allTwoWaySplits(text)).toEqual([text]);
  });

  it("honours an unterminated open tag at a line boundary and discards it at end", () => {
    const scrubber = new StreamingThinkScrubber();
    const out = run(["Answer first.\n", "  <think>never closed reasoning"], scrubber);
    expect(out).toBe("Answer first.\n  ");
    expect(scrubber.reasoning).toBe("never closed reasoning");
  });

  it("strips orphan close tags with trailing whitespace", () => {
    expect(stripThinkBlocks("leftover</think>\n\nReal answer")).toBe("leftoverReal answer");
  });

  it("emits a held-back partial that turns out to be prose at flush", () => {
    const scrubber = new StreamingThinkScrubber();
    expect(scrubber.feed("a < b and x <thi")).toBe("a < b and x ");
    expect(scrubber.flush()).toBe("<thi");
  });

  it("releases held partials once the next delta disambiguates them", () => {
    const scrubber = new StreamingThinkScrubber();
    expect(scrubber.feed("value <t")).toBe("value ");
    expect(scrubber.feed("able>")).toBe("<table>");
  });

  it("reset() clears a hung block so the next turn is clean", () => {
    const scrubber = new StreamingThinkScrubber();
    scrubber.feed("<think>interrupted");
    scrubber.reset();
    expect(scrubber.insideBlock).toBe(false);
    expect(scrubber.reasoning).toBe("");
    expect(scrubber.feed("fresh turn")).toBe("fresh turn");
  });

  it("routes reasoning to the onReasoning sidecar in order", () => {
    const chunks: string[] = [];
    const scrubber = new StreamingThinkScrubber({ onReasoning: (c) => chunks.push(c), captureReasoning: false });
    run(["<think>step ", "one</thi", "nk>ok<think>step two</think>"], scrubber);
    expect(chunks.join("")).toBe("step onestep two");
    expect(scrubber.reasoning).toBe("");
  });

  it("supports extra tag names", () => {
    expect(stripThinkBlocks("<scratch>x</scratch>done", { extraTagNames: ["Scratch"] })).toBe("done");
    expect(stripThinkBlocks("<scratch>x</scratch>done")).toBe("<scratch>x</scratch>done");
  });

  it("passes plain text through untouched", () => {
    const text = "No tags here, just <b>html</b> and a < b > c.";
    expect(allTwoWaySplits(text)).toEqual([text]);
  });
});

describe("splitThinkBlocks / scrubThinkStream", () => {
  it("splits visible text from reasoning", () => {
    expect(splitThinkBlocks("<think>why</think>because")).toEqual({ visible: "because", reasoning: "why" });
  });

  it("scrubs an async stream and returns the reasoning", async () => {
    async function* source() {
      yield "<thi";
      yield "nk>hidden</think>";
      yield "Hi ";
      yield "there";
    }
    const gen = scrubThinkStream(source());
    const visible: string[] = [];
    let result = await gen.next();
    while (!result.done) {
      visible.push(result.value);
      result = await gen.next();
    }
    expect(visible.join("")).toBe("Hi there");
    expect(visible).not.toContain("");
    expect(result.value).toBe("hidden");
  });
});
