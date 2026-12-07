import { describe, expect, it, vi } from "vitest";

import {
  COMPRESSED_SUMMARY_KEY,
  COMPRESSION_SYSTEM_NOTE,
  ContextCompressor,
  DUPLICATE_TOOL_OUTPUT,
  HISTORICAL_TASK_HEADING,
  LEGACY_SUMMARY_PREFIX,
  PRESERVED_ANCHORS_HEADING,
  STUB_TOOL_RESULT,
  SUMMARY_END_MARKER,
  SUMMARY_PREFIX,
  alignBoundaryBackward,
  buildFallbackSummary,
  buildSummaryPrompt,
  computeThresholdTokens,
  deriveAutoFocusTopic,
  collectPersistedOutputPaths,
  ensureAnchorCoverage,
  formatPersistedPointer,
  parsePersistedPointer,
  estimateMessageTokens,
  findTailCut,
  isContextSummaryContent,
  pruneOldToolResults,
  sanitizeToolPairs,
  serializeForSummary,
  stripHistoricalMedia,
  stripSummaryPrefix,
  summarizeToolResult,
  truncateToolCallArgsJson,
  withSummaryPrefix,
  type CompressorMessage,
  type SummaryRequest,
} from "./context-compressor.js";
import { buildPersistedMessage, generateToolResultPreview } from "./tool-result-storage.js";

const big = (label: string, n = 4000) => `${label} `.repeat(Math.ceil(n / (label.length + 1))).slice(0, n);

function call(id: string, name: string, args: Record<string, unknown>): CompressorMessage {
  return { role: "assistant", content: "", tool_calls: [{ id, type: "function", function: { name, arguments: JSON.stringify(args) } }] };
}

function result(id: string, content: string): CompressorMessage {
  return { role: "tool", tool_call_id: id, content };
}

/** system, then `turns` rounds of user → assistant(tool) → tool → assistant reply. */
function transcript(turns: number, toolSize = 3000): CompressorMessage[] {
  const msgs: CompressorMessage[] = [{ role: "system", content: "You are bee." }];
  for (let i = 0; i < turns; i++) {
    msgs.push({ role: "user", content: `request ${i}: please inspect src/file${i}.ts` });
    msgs.push(call(`c${i}`, "read_file", { path: `src/file${i}.ts` }));
    msgs.push(result(`c${i}`, big(`content-of-file-${i}`, toolSize)));
    msgs.push({ role: "assistant", content: `done with file ${i}` });
  }
  return msgs;
}

function compressor(overrides: Partial<ConstructorParameters<typeof ContextCompressor>[0]> = {}) {
  const requests: SummaryRequest[] = [];
  const summarize = vi.fn(async (req: SummaryRequest) => {
    requests.push(req);
    return `${HISTORICAL_TASK_HEADING}\nNone.\n\n## Relevant Files\n- src/file0.ts`;
  });
  const c = new ContextCompressor({
    contextLength: 8000,
    summarize,
    now: () => 1_000_000,
    today: () => "2026-12-06",
    ...overrides,
  });
  return { c, summarize, requests };
}

function assertPairsWellFormed(msgs: readonly CompressorMessage[]) {
  const calls = new Set<string>();
  const results = new Set<string>();
  for (const m of msgs) {
    for (const tc of m.tool_calls ?? []) calls.add(String(tc.id));
    if (m.role === "tool") results.add(String(m.tool_call_id));
  }
  expect([...calls].sort()).toEqual([...results].sort());
}

describe("summarizeToolResult", () => {
  it("describes common tools informatively", () => {
    expect(summarizeToolResult("terminal", JSON.stringify({ command: "npm test" }), '{"exit_code": 0}\nok\nok')).toBe(
      "[terminal] ran `npm test` -> exit 0, 3 lines output",
    );
    expect(summarizeToolResult("read_file", JSON.stringify({ path: "a.ts" }), "x".repeat(1200))).toBe(
      "[read_file] read a.ts from line 1 (1,200 chars)",
    );
    expect(summarizeToolResult("file.edit", JSON.stringify({ path: "b.ts" }), "ok")).toContain("in b.ts");
    expect(summarizeToolResult("custom", "not json", "abc")).toBe("[custom] (3 chars result)");
    expect(summarizeToolResult("browser_navigate", JSON.stringify({ url: "https://x.dev" }), "abc")).toBe(
      "[browser_navigate] https://x.dev (3 chars)",
    );
  });
});

describe("truncateToolCallArgsJson", () => {
  it("shrinks string leaves but stays valid JSON", () => {
    const args = JSON.stringify({ path: "/a.ts", content: "z".repeat(5000), n: 3, nested: [{ s: "y".repeat(300) }] });
    const out = truncateToolCallArgsJson(args);
    const parsed = JSON.parse(out);
    expect(parsed.path).toBe("/a.ts");
    expect(parsed.n).toBe(3);
    expect(parsed.content).toBe(`${"z".repeat(200)}...[truncated]`);
    expect(parsed.nested[0].s.endsWith("...[truncated]")).toBe(true);
  });

  it("leaves non-JSON arguments untouched", () => {
    expect(truncateToolCallArgsJson("x".repeat(900))).toBe("x".repeat(900));
  });
});

describe("pruneOldToolResults", () => {
  it("summarizes old tool output, dedupes identical outputs, keeps the tail, never mutates input", () => {
    const dup = big("same", 1000);
    const msgs: CompressorMessage[] = [
      { role: "user", content: "go" },
      call("a", "read_file", { path: "x.ts", content: "w".repeat(2000) }),
      result("a", dup),
      call("b", "terminal", { command: "ls" }),
      result("b", big("listing", 900)),
      call("c", "read_file", { path: "x.ts" }),
      result("c", dup),
      { role: "assistant", content: "ok" },
    ];
    const before = JSON.stringify(msgs);
    const { messages, pruned } = pruneOldToolResults(msgs, { protectTailCount: 2 });
    expect(JSON.stringify(msgs)).toBe(before);
    expect(messages[2]!.content).toBe(DUPLICATE_TOOL_OUTPUT);
    expect(messages[4]!.content).toMatch(/^\[terminal\] ran `ls`/);
    expect(messages[6]!.content).toBe(dup); // newest copy, protected tail
    const args = JSON.parse(String(messages[1]!.tool_calls![0]!.function!.arguments));
    expect(args.content.endsWith("...[truncated]")).toBe(true);
    expect(pruned).toBe(2);
  });

  it("token budget protects more than the count floor when generous", () => {
    const msgs = transcript(3, 1000);
    const byCount = pruneOldToolResults(msgs, { protectTailCount: 1 });
    const byBudget = pruneOldToolResults(msgs, { protectTailCount: 1, protectTailTokens: 100_000 });
    expect(byCount.boundary).toBe(msgs.length - 1);
    expect(byBudget.boundary).toBe(0);
    expect(byBudget.pruned).toBe(0);
  });

  it("strips screenshots from old multimodal tool results", () => {
    const msgs: CompressorMessage[] = [
      call("s", "browser_vision", {}),
      { role: "tool", tool_call_id: "s", content: [{ type: "image_url", image_url: { url: "data:..." } }] },
      { role: "user", content: "next" },
    ];
    const { messages } = pruneOldToolResults(msgs, { protectTailCount: 1 });
    expect(messages[1]!.content).toEqual([{ type: "text", text: "[screenshot removed to save context]" }]);
  });
});

describe("summary prefixes", () => {
  it("round-trips and strips legacy prefixes and the end marker", () => {
    const wrapped = withSummaryPrefix("body text");
    expect(wrapped.startsWith(SUMMARY_PREFIX)).toBe(true);
    expect(isContextSummaryContent(wrapped)).toBe(true);
    expect(stripSummaryPrefix(`${wrapped}\n\n${SUMMARY_END_MARKER}`)).toBe("body text");
    expect(stripSummaryPrefix(`${LEGACY_SUMMARY_PREFIX} old body`)).toBe("old body");
    expect(withSummaryPrefix(withSummaryPrefix("x"))).toBe(`${SUMMARY_PREFIX}\nx`);
    expect(isContextSummaryContent([{ type: "text", text: wrapped }])).toBe(true);
    expect(isContextSummaryContent("hello")).toBe(false);
  });
});

describe("serializeForSummary / buildSummaryPrompt", () => {
  it("redacts secrets in content and tool args and labels roles", () => {
    const key = "sk-ant-api03-" + "A".repeat(40);
    const text = serializeForSummary([
      { role: "user", content: `my key is ${key}` },
      call("a", "terminal", { command: `curl -H 'x-api-key: ${key}'` }),
      result("a", "MEDIA:/tmp/a.png done"),
    ]);
    expect(text).not.toContain(key);
    expect(text).toContain("[USER]:");
    expect(text).toContain("[Tool calls:\n  terminal(");
    expect(text).toContain("[TOOL RESULT a]: [media attachment] done");
  });

  it("switches to iterative mode and appends focus + temporal anchoring", () => {
    const fresh = buildSummaryPrompt({ turns: [{ role: "user", content: "hi" }], budgetTokens: 2000, today: "2026-12-06" });
    expect(fresh).toContain("TURNS TO SUMMARIZE:");
    expect(fresh).toContain("The current date is 2026-12-06");
    const iter = buildSummaryPrompt({
      turns: [{ role: "user", content: "hi" }],
      budgetTokens: 2000,
      previousSummary: "PREV-BODY",
      focusTopic: "auth module",
    });
    expect(iter).toContain("PREVIOUS SUMMARY:\nPREV-BODY");
    expect(iter).toContain('FOCUS TOPIC: "auth module"');
    expect(iter).not.toContain("TEMPORAL ANCHORING");
  });
});

describe("boundaries", () => {
  it("alignBoundaryBackward never splits an assistant tool group", () => {
    const msgs = [{ role: "user" }, call("a", "x", {}), result("a", "r"), result("a2", "r"), { role: "user" }] as CompressorMessage[];
    expect(alignBoundaryBackward(msgs, 3)).toBe(1);
    expect(alignBoundaryBackward(msgs, 4)).toBe(1);
    expect(alignBoundaryBackward(msgs, 1)).toBe(1);
  });

  it("findTailCut keeps the latest user message and visible assistant reply", () => {
    const msgs = transcript(6, 2000);
    // A huge trailing tool run after the last user ask.
    msgs.push({ role: "user", content: "final ask" });
    msgs.push(call("z", "read_file", { path: "huge.ts" }));
    msgs.push(result("z", big("huge", 40_000)));
    const cut = findTailCut(msgs, { headEnd: 1, tokenBudget: 500, protectLastN: 3 });
    expect(msgs[cut]!.role).not.toBe("tool");
    const lastUser = msgs.map((m) => m.role).lastIndexOf("user");
    expect(cut).toBeLessThanOrEqual(lastUser);
    const lastVisible = msgs.findLastIndex((m) => m.role === "assistant" && String(m.content ?? "").trim());
    expect(cut).toBeLessThanOrEqual(lastVisible);
  });
});

describe("sanitizeToolPairs / stripHistoricalMedia", () => {
  it("drops orphan results and stubs missing ones", () => {
    const out = sanitizeToolPairs([result("ghost", "x"), call("a", "t", {}), { role: "user", content: "u" }]);
    expect(out.removedResults).toBe(1);
    expect(out.stubbedResults).toBe(1);
    expect(out.messages[1]).toEqual({ role: "tool", content: STUB_TOOL_RESULT, tool_call_id: "a" });
  });

  it("replaces images only before the newest image-bearing user turn", () => {
    const img = { type: "image_url", image_url: { url: "data:x" } };
    const out = stripHistoricalMedia([
      { role: "user", content: [img, { type: "text", text: "old" }] },
      { role: "assistant", content: "ok" },
      { role: "user", content: [img] },
    ]);
    expect((out[0]!.content as Array<{ type: string }>)[0]!.type).toBe("text");
    expect(out[2]!.content).toEqual([img]);
  });
});

describe("anchor coverage (bee-agent extension)", () => {
  it("appends tool-touched paths the summary forgot, accepting basename mentions", () => {
    const turns = [call("a", "file.edit", { path: "src/auth/session.ts" }), call("b", "write_file", { file_path: "docs/notes.md" })];
    const covered = ensureAnchorCoverage("Edited session.ts to use JWT.", turns);
    expect(covered.missing).toEqual(["docs/notes.md"]);
    expect(covered.summary).toContain(PRESERVED_ANCHORS_HEADING);
    expect(covered.summary).toContain("- docs/notes.md");
    expect(ensureAnchorCoverage("session.ts and notes.md", turns).missing).toEqual([]);
  });
});

describe("buildFallbackSummary", () => {
  it("keeps the latest ask, tool actions, files and errors, redacted and capped", () => {
    const key = "ghp_" + "b".repeat(36);
    const s = buildFallbackSummary(
      [
        { role: "user", content: `fix the build, token ${key}` },
        call("a", "terminal", { command: "npm run build", workdir: "/repo" }),
        result("a", "Error: build failed in /repo/src/x.ts"),
      ],
      { reason: "timeout" },
    );
    expect(s.startsWith(SUMMARY_PREFIX)).toBe(true);
    expect(s).not.toContain(key);
    expect(s).toContain("User asked:");
    expect(s).toContain("[terminal] ran `npm run build`");
    expect(s).toContain("- /repo");
    expect(s).toContain("Summary failure reason: timeout.");
    expect(s.length).toBeLessThanOrEqual(8000);
  });
});

describe("computeThresholdTokens / deriveAutoFocusTopic", () => {
  it("floors at 64K but triggers at 85% for small windows", () => {
    expect(computeThresholdTokens(200_000, 0.5)).toBe(100_000);
    expect(computeThresholdTokens(100_000, 0.5)).toBe(64_000);
    expect(computeThresholdTokens(64_000, 0.5)).toBe(54_400);
  });

  it("collects the last three real user turns, skipping summaries", () => {
    const focus = deriveAutoFocusTopic([
      { role: "user", content: "one" },
      { role: "user", content: "two" },
      { role: "user", content: withSummaryPrefix("summary") },
      { role: "user", content: "three" },
      { role: "user", content: "four" },
    ]);
    expect(focus).toBe("Recent user focus:\n- two\n- three\n- four");
  });
});

describe("ContextCompressor.compress", () => {
  it("summarizes the middle, protects head + tail, keeps pairs well-formed", async () => {
    const { c, requests } = compressor();
    const msgs = transcript(10);
    const res = await c.compress(msgs);
    expect(res.status).toBe("compressed");
    expect(res.messages.length).toBeLessThan(msgs.length);
    expect(res.savingsPct).toBeGreaterThan(10);
    expect(String(res.messages[0]!.content)).toContain(COMPRESSION_SYSTEM_NOTE);
    const summaryMsg = res.messages.find((m) => m[COMPRESSED_SUMMARY_KEY]);
    expect(summaryMsg).toBeDefined();
    expect(String(summaryMsg!.content).startsWith(SUMMARY_PREFIX)).toBe(true);
    expect(String(summaryMsg!.content).endsWith(SUMMARY_END_MARKER)).toBe(true);
    expect(res.messages.at(-1)).toEqual(msgs.at(-1));
    assertPairsWellFormed(res.messages);
    expect(requests).toHaveLength(1);
    expect(requests[0]!.iterative).toBe(false);
    // Alternation: no two consecutive user/assistant text messages share a role around the summary.
    const idx = res.messages.indexOf(summaryMsg!);
    expect(res.messages[idx - 1]!.role).not.toBe(summaryMsg!.role);
    expect(msgs).toHaveLength(41); // input untouched
  });

  it("adds Preserved Anchors for files the LLM summary forgot", async () => {
    const { c } = compressor();
    const res = await c.compress(transcript(10));
    expect(res.anchorsAdded.length).toBeGreaterThan(0);
    expect(res.anchorsAdded).not.toContain("src/file0.ts");
    expect(c.currentSummary).toContain(PRESERVED_ANCHORS_HEADING);
  });

  it("re-compaction is iterative and consumes the prior summary instead of re-summarizing it", async () => {
    const { c, requests } = compressor();
    const first = await c.compress(transcript(10));
    const grown = [...first.messages];
    for (let i = 10; i < 20; i++) {
      grown.push({ role: "user", content: `request ${i}` });
      grown.push(call(`c${i}`, "read_file", { path: `src/file${i}.ts` }));
      grown.push(result(`c${i}`, big(`content-${i}`, 3000)));
      grown.push({ role: "assistant", content: `done ${i}` });
    }
    const second = await c.compress(grown);
    expect(second.status).toBe("compressed");
    expect(requests[1]!.iterative).toBe(true);
    expect(requests[1]!.prompt).toContain("PREVIOUS SUMMARY:");
    expect(requests[1]!.prompt).not.toContain("[CONTEXT COMPACTION");
    expect(second.messages.filter((m) => isContextSummaryContent(m.content))).toHaveLength(1);
  });

  it("a fresh compressor rehydrates iterative state from a persisted handoff", async () => {
    const { c: a } = compressor();
    const first = await a.compress(transcript(10));
    const { c: b, requests } = compressor();
    const grown = [...first.messages, ...transcript(10).slice(1)];
    await b.compress(grown);
    expect(requests[0]!.iterative).toBe(true);
  });

  it("inserts a deterministic fallback when the summarizer fails", async () => {
    const { c } = compressor({ summarize: async () => { throw new Error("upstream timeout"); } });
    const res = await c.compress(transcript(10));
    expect(res.status).toBe("fallback");
    expect(res.error).toContain("timeout");
    const summaryMsg = res.messages.find((m) => m[COMPRESSED_SUMMARY_KEY])!;
    expect(String(summaryMsg.content)).toContain("deterministic fallback");
    assertPairsWellFormed(res.messages);
  });

  it("aborts unchanged on auth failure regardless of policy, and on any failure with abortOnSummaryFailure", async () => {
    const authErr = Object.assign(new Error("invalid x-api-key"), { status: 401 });
    const { c } = compressor({ summarize: async () => { throw authErr; } });
    const msgs = transcript(10);
    const res = await c.compress(msgs);
    expect(res.status).toBe("aborted");
    expect(res.authFailure).toBe(true);
    expect(res.messages).toEqual(msgs);

    const { c: strict } = compressor({ abortOnSummaryFailure: true, summarize: async () => "" });
    const res2 = await strict.compress(msgs);
    expect(res2.status).toBe("aborted");
    expect(res2.messages).toEqual(msgs);
  });

  it("enters a cooldown after failure; force clears it", async () => {
    let clock = 0;
    const summarize = vi.fn(async () => {
      throw new Error("boom");
    });
    const { c } = compressor({ summarize, now: () => clock, failureCooldownMs: 1000 });
    await c.compress(transcript(10));
    await c.compress(transcript(10));
    expect(summarize).toHaveBeenCalledTimes(1);
    await c.compress(transcript(10), { force: true });
    expect(summarize).toHaveBeenCalledTimes(2);
    clock = 5000;
    await c.compress(transcript(10));
    expect(summarize).toHaveBeenCalledTimes(3);
  });

  it("redacts secrets the summarizer echoes back", async () => {
    const key = "sk-ant-api03-" + "Q".repeat(40);
    const { c } = compressor({ summarize: async () => `## Goal\nused ${key}` });
    const res = await c.compress(transcript(10));
    expect(JSON.stringify(res.messages)).not.toContain(key);
  });

  it("skips tiny transcripts and backs off after ineffective compactions", async () => {
    const { c, summarize } = compressor();
    const tiny = transcript(1);
    expect((await c.compress(tiny)).status).toBe("skipped");
    expect(summarize).not.toHaveBeenCalled();
    expect(c.hasContentToCompress(tiny)).toBe(false);
    expect(c.hasContentToCompress(transcript(10))).toBe(true);

    expect(c.shouldCompress(c.thresholdTokens - 1)).toBe(false);
    expect(c.shouldCompress(c.thresholdTokens)).toBe(true);
    // Two compactions that claim huge token counts but cannot shrink much.
    await c.compress(transcript(10), { currentTokens: 1 });
    await c.compress(transcript(10), { currentTokens: 1 });
    expect(c.shouldCompress(c.thresholdTokens)).toBe(false);
    c.reset();
    expect(c.shouldCompress(c.thresholdTokens)).toBe(true);
  });

  it("merges the summary into the first tail message when no role keeps alternation", async () => {
    const { c } = compressor({ protectFirstN: 1, protectLastN: 3 });
    // head = system + assistant; the tail cut lands on a user message → neither role fits.
    const msgs: CompressorMessage[] = [{ role: "system", content: "sys" }, { role: "assistant", content: "hello" }];
    for (let i = 0; i < 9; i++) {
      msgs.push({ role: "user", content: big(`u${i}`, 3000) });
      msgs.push({ role: "assistant", content: big(`a${i}`, 3000) });
    }
    msgs.push({ role: "user", content: "short ask" }, { role: "assistant", content: "short reply" }, { role: "user", content: "latest" });
    const res = await c.compress(msgs);
    expect(res.status).toBe("compressed");
    expect(res.summaryPlacement).toBe("merged");
    const merged = res.messages.find((m) => m[COMPRESSED_SUMMARY_KEY])!;
    expect(merged.role).toBe("user");
    expect(String(merged.content).startsWith(SUMMARY_PREFIX)).toBe(true);
    expect(String(merged.content)).toContain(`${SUMMARY_END_MARKER}\n\n`);
    for (let i = 1; i < res.messages.length; i++) {
      expect(res.messages[i]!.role).not.toBe(res.messages[i - 1]!.role);
    }
  });

  it("estimates image parts at a flat cost", () => {
    expect(estimateMessageTokens({ role: "user", content: [{ type: "image_url" }] })).toBe(1610);
  });

  it("rejects a non-positive context length", () => {
    expect(() => new ContextCompressor({ contextLength: 0, summarize: async () => "" })).toThrow(RangeError);
  });
});

describe("persisted-output aware compaction (bee-agent extension)", () => {
  const persistedBlock = (path: string, chars = 120_000) =>
    buildPersistedMessage(generateToolResultPreview(big("huge-log-line", chars), 400), chars, path);

  it("formats and parses pointers, rejecting look-alikes", () => {
    const line = formatPersistedPointer("terminal", "/state/s1/tool-results/call_a.txt", 123_456);
    expect(line).toBe("[terminal] full output persisted (123,456 chars) at: /state/s1/tool-results/call_a.txt");
    expect(parsePersistedPointer(line)).toEqual({ tool: "terminal", path: "/state/s1/tool-results/call_a.txt", originalChars: 123_456 });
    expect(parsePersistedPointer("[terminal] ran `ls` -> exit 0")).toBeNull();
    expect(formatPersistedPointer("x", "/a\nb", 1)).not.toContain("\n");
  });

  it("collapses old <persisted-output> blocks to a pointer that keeps the path, leaves the tail verbatim", () => {
    const oldBlock = persistedBlock("/state/s1/tool-results/call_old.txt");
    const tailBlock = persistedBlock("/state/s1/tool-results/call_new.txt", 90_000);
    const msgs: CompressorMessage[] = [
      { role: "user", content: "run tests" },
      call("old", "terminal", { command: "npm test" }),
      result("old", oldBlock),
      { role: "user", content: "again" },
      call("new", "terminal", { command: "npm test -- --verbose" }),
      result("new", tailBlock),
    ];
    const { messages, pruned } = pruneOldToolResults(msgs, { protectTailCount: 2 });
    expect(messages[2]!.content).toBe("[terminal] full output persisted (120,000 chars) at: /state/s1/tool-results/call_old.txt");
    expect(messages[5]!.content).toBe(tailBlock);
    expect(pruned).toBe(1);
    expect(collectPersistedOutputPaths(messages)).toEqual([
      "/state/s1/tool-results/call_old.txt",
      "/state/s1/tool-results/call_new.txt",
    ]);
  });

  it("anchors persisted paths the summary forgot (verbatim match only) without disturbing file anchors", () => {
    const turns: CompressorMessage[] = [
      call("a", "file.edit", { path: "src/auth/session.ts" }),
      result("a", "ok"),
      call("b", "terminal", { command: "npm test" }),
      result("b", formatPersistedPointer("terminal", "/state/s1/tool-results/call_b.txt", 50_000)),
    ];
    const forgot = ensureAnchorCoverage("Edited session.ts; tests produced call_b.txt output.", turns);
    expect(forgot.missing).toEqual([]);
    expect(forgot.persistedMissing).toEqual(["/state/s1/tool-results/call_b.txt"]);
    expect(forgot.summary).toContain(PRESERVED_ANCHORS_HEADING);
    expect(forgot.summary).toContain("Full tool outputs persisted to disk");
    expect(forgot.summary).toContain("- /state/s1/tool-results/call_b.txt");
    expect(forgot.summary).not.toContain("Files touched by tools");

    const named = ensureAnchorCoverage("session.ts; full log at /state/s1/tool-results/call_b.txt", turns);
    expect(named.persistedMissing).toEqual([]);
    expect(named.summary).not.toContain(PRESERVED_ANCHORS_HEADING);
  });

  it("fallback summary lists persisted outputs", () => {
    const s = buildFallbackSummary([
      { role: "user", content: "build" },
      call("a", "terminal", { command: "npm run build" }),
      result("a", persistedBlock("/state/s1/tool-results/call_a.txt")),
    ]);
    expect(s).toContain("Full tool outputs persisted to disk");
    expect(s).toContain("- /state/s1/tool-results/call_a.txt");
  });

  it("compress() reports persisted paths in anchorsAdded and keeps them in the summary", async () => {
    const { c, requests } = compressor();
    const msgs = transcript(10);
    msgs[11] = result("c2", persistedBlock("/state/s1/tool-results/c2.txt", 3000));
    msgs[15] = result("c3", persistedBlock("/state/s1/tool-results/c3.txt", 3000));
    const res = await c.compress(msgs);
    expect(res.status).toBe("compressed");
    const summaryMsg = res.messages.find((m) => isContextSummaryContent(m.content));
    const text = String(summaryMsg?.content ?? "");
    const covered = ["/state/s1/tool-results/c2.txt", "/state/s1/tool-results/c3.txt"].filter((p) => text.includes(p));
    expect(covered.length).toBeGreaterThan(0);
    for (const p of covered) expect(res.anchorsAdded).toContain(p);
    // The summarizer saw the pointer (path intact), not a lossy one-liner.
    expect(requests.some((r) => JSON.stringify(r).includes("/state/s1/tool-results/c2.txt"))).toBe(true);
  });
});
