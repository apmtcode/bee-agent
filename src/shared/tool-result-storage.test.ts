import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import {
  DEFAULT_TOOL_RESULT_BUDGET,
  FileToolResultSink,
  MemoryToolResultSink,
  PERSISTED_OUTPUT_TAG,
  budgetForContextWindow,
  buildPersistedMessage,
  createToolResultBudget,
  enforceTurnBudget,
  generateToolResultPreview,
  maybePersistToolResult,
  parsePersistedOutput,
  pruneToolResultDir,
  resolveToolThreshold,
  safeToolResultFileName,
  type ToolResultSink,
} from "./tool-result-storage.js";

const tempDirs: string[] = [];
function tempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "bee-tool-results-"));
  tempDirs.push(dir);
  return dir;
}
afterEach(() => {
  for (const dir of tempDirs.splice(0)) {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

function lines(count: number, width = 20): string {
  return Array.from({ length: count }, (_, i) => `line ${String(i).padStart(5, "0")} `.padEnd(width, "x")).join("\n");
}

describe("budget + thresholds", () => {
  it("resolves pinned > overrides > registry (capped) > default", () => {
    const budget = createToolResultBudget({ defaultResultSize: 50_000, toolOverrides: { bash: 10, read_file: 5 } });
    expect(resolveToolThreshold("read_file", budget)).toBe(Number.POSITIVE_INFINITY);
    expect(resolveToolThreshold("file.read", budget)).toBe(Number.POSITIVE_INFINITY);
    expect(resolveToolThreshold("bash", budget)).toBe(10);
    expect(resolveToolThreshold("web", budget, () => 100_000)).toBe(50_000);
    expect(resolveToolThreshold("web", budget, () => 1_000)).toBe(1_000);
    expect(resolveToolThreshold("web", budget, () => Number.POSITIVE_INFINITY)).toBe(Number.POSITIVE_INFINITY);
    expect(resolveToolThreshold("other", budget)).toBe(50_000);
  });

  it("scales to small context windows but caps at the defaults", () => {
    expect(budgetForContextWindow(1_000_000).defaultResultSize).toBe(100_000);
    expect(budgetForContextWindow(1_000_000).turnBudget).toBe(200_000);
    const small = budgetForContextWindow(65_536);
    expect(small.defaultResultSize).toBe(Math.floor(65_536 * 4 * 0.15));
    expect(small.turnBudget).toBe(Math.floor(65_536 * 4 * 0.3));
    expect(budgetForContextWindow(2_000).defaultResultSize).toBe(8_000);
    expect(budgetForContextWindow(2_000).turnBudget).toBe(16_000);
    expect(budgetForContextWindow(null).defaultResultSize).toBe(100_000);
  });

  it("rejects invalid budgets", () => {
    expect(() => createToolResultBudget({ previewSize: -1 })).toThrow(RangeError);
    expect(() => createToolResultBudget({ previewTailFraction: 1 })).toThrow(RangeError);
  });
});

describe("generateToolResultPreview", () => {
  it("returns short content untouched", () => {
    expect(generateToolResultPreview("abc", 10)).toEqual({ head: "abc", tail: "", hasMore: false, omittedChars: 0 });
  });

  it("cuts the head at the last newline and keeps a line-aligned tail", () => {
    const content = lines(200);
    const preview = generateToolResultPreview(content, 400, 0.25);
    expect(preview.head.endsWith("\n")).toBe(true);
    expect(preview.head.length).toBeLessThanOrEqual(300);
    expect(preview.tail.length).toBeLessThanOrEqual(100);
    expect(content.endsWith(preview.tail)).toBe(true);
    expect(preview.tail.startsWith("line ")).toBe(true);
    expect(preview.head.length + preview.tail.length + preview.omittedChars).toBe(content.length);
    expect(preview.hasMore).toBe(true);
  });

  it("never splits a surrogate pair", () => {
    const content = "😀".repeat(100);
    const preview = generateToolResultPreview(content, 51, 0.5);
    expect(preview.head).toMatch(/^(😀)+$/u);
    expect(preview.tail).toMatch(/^(😀)+$/u);
  });
});

describe("maybePersistToolResult", () => {
  it("keeps results under threshold inline and never persists pinned reads", async () => {
    const sink = new MemoryToolResultSink();
    const small = await maybePersistToolResult({ content: "ok", toolName: "bash", toolUseId: "t1", sink });
    expect(small.action).toBe("inline");
    const read = await maybePersistToolResult({
      content: "x".repeat(500_000),
      toolName: "read_file",
      toolUseId: "t2",
      sink,
    });
    expect(read.action).toBe("inline");
    expect(sink.files.size).toBe(0);
  });

  it("persists large output with a parsable preview block", async () => {
    const sink = new MemoryToolResultSink();
    const content = `${lines(5000)}\nERROR: build failed at step 9`;
    const outcome = await maybePersistToolResult({
      content,
      toolName: "bash",
      toolUseId: "toolu_01",
      sink,
      budget: createToolResultBudget({ defaultResultSize: 1000 }),
    });
    expect(outcome.action).toBe("persisted");
    expect(outcome.path).toBe("/memory/tool-results/toolu_01.txt");
    expect(sink.files.get(outcome.path!)).toBe(content);
    expect(outcome.content.startsWith(PERSISTED_OUTPUT_TAG)).toBe(true);
    expect(outcome.content).toContain("ERROR: build failed at step 9");
    expect(outcome.content.length).toBeLessThan(2_000);
    expect(outcome.sha256).toMatch(/^[0-9a-f]{64}$/);
    expect(parsePersistedOutput(outcome.content)).toEqual({ path: outcome.path, originalChars: content.length });

    // Re-feeding a persisted block never wraps it again.
    const again = await maybePersistToolResult({ content: outcome.content, toolName: "bash", toolUseId: "x", sink, threshold: 0 });
    expect(again.action).toBe("inline");
  });

  it("falls back to inline truncation when the sink fails or is absent", async () => {
    const failing: ToolResultSink = { write: async () => Promise.reject(new Error("disk full")) };
    const content = "y".repeat(5000);
    const outcome = await maybePersistToolResult({ content, toolName: "bash", toolUseId: "t", sink: failing, threshold: 100 });
    expect(outcome.action).toBe("truncated");
    expect(outcome.error).toBe("disk full");
    expect(outcome.content).toContain("[Truncated: tool response was 5,000 chars.");
    const none = await maybePersistToolResult({ content, toolName: "bash", toolUseId: "t", threshold: 100 });
    expect(none.action).toBe("truncated");
    expect(none.error).toBe("no sink configured");
  });

  it("formats sizes in KB/MB", () => {
    const msg = buildPersistedMessage({ head: "h", tail: "", hasMore: true, omittedChars: 1 }, 2 * 1024 * 1024, "/p");
    expect(msg).toContain("2,097,152 characters, 2.0 MB");
    expect(msg).toContain("\n...\n");
  });
});

describe("safeToolResultFileName", () => {
  it("keeps safe ids and neutralises traversal without collisions", () => {
    expect(safeToolResultFileName("toolu_01ABC")).toBe("toolu_01ABC.txt");
    const evil = safeToolResultFileName("../../etc/passwd");
    expect(evil).not.toContain("/");
    expect(evil).not.toContain("..");
    expect(safeToolResultFileName("a/b")).not.toBe(safeToolResultFileName("a_b"));
    expect(safeToolResultFileName("")).toMatch(/^result-[0-9a-f]{12}\.txt$/);
    expect(safeToolResultFileName("x".repeat(500)).length).toBeLessThanOrEqual(84);
  });
});

describe("FileToolResultSink", () => {
  it("writes 0600 files inside the dir and dedupes identical content", async () => {
    const dir = path.join(tempDir(), "results");
    const sink = new FileToolResultSink(dir);
    const p1 = await sink.write("../escape", "hello");
    expect(path.dirname(p1)).toBe(path.resolve(dir));
    expect(fs.readFileSync(p1, "utf8")).toBe("hello");
    if (process.platform !== "win32") {
      expect(fs.statSync(p1).mode & 0o777).toBe(0o600);
    }
    expect(await sink.write("other", "hello")).toBe(p1);
    // Overwriting a path with new content invalidates its old digest.
    await sink.write("../escape", "world");
    const p3 = await sink.write("third", "hello");
    expect(p3).not.toBe(p1);
    expect(fs.readFileSync(p3, "utf8")).toBe("hello");
  });
});

describe("enforceTurnBudget", () => {
  it("spills the largest results first until the turn fits, without mutating input", async () => {
    const sink = new MemoryToolResultSink();
    const input = [
      { toolCallId: "a", toolName: "bash", content: "a".repeat(3000) },
      { toolCallId: "b", toolName: "bash", content: "b".repeat(6000) },
      { toolCallId: "c", toolName: "bash", content: "c".repeat(500) },
    ];
    const report = await enforceTurnBudget(input, { sink, budget: createToolResultBudget({ turnBudget: 5000, previewSize: 200 }) });
    expect(report.spilled.map((s) => s.toolCallId)).toEqual(["b"]);
    expect(report.totalAfter).toBeLessThanOrEqual(5000);
    expect(report.overBudget).toBe(false);
    expect(input[1]!.content).toBe("b".repeat(6000));
    expect(parsePersistedOutput(report.results[1]!.content)?.originalChars).toBe(6000);
  });

  it("spares pinned reads and already-persisted results until last", async () => {
    const sink = new MemoryToolResultSink();
    const persisted = (await maybePersistToolResult({ content: "p".repeat(9000), toolName: "bash", toolUseId: "p", sink, threshold: 0 })).content;
    const input = [
      { toolCallId: "r", toolName: "read_file", content: "r".repeat(8000) },
      { toolCallId: "w", toolName: "web", content: "w".repeat(4000) },
      { toolCallId: "p", toolName: "bash", content: persisted },
    ];
    const budget = createToolResultBudget({ turnBudget: 11_000, previewSize: 200 });
    const report = await enforceTurnBudget(input, { sink, budget });
    expect(report.spilled.map((s) => s.toolCallId)).toEqual(["w"]);
    expect(report.results[0]!.content).toBe("r".repeat(8000));

    const tight = await enforceTurnBudget(input, { sink, budget: createToolResultBudget({ turnBudget: 3000, previewSize: 200 }) });
    expect(tight.spilled.map((s) => s.toolCallId)).toEqual(["w", "r"]);
    expect(tight.overBudget).toBe(false);
  });

  it("reports overBudget when nothing left can shrink", async () => {
    const report = await enforceTurnBudget([{ content: "z".repeat(100) }], {
      budget: createToolResultBudget({ turnBudget: 10, previewSize: 1000 }),
    });
    expect(report.spilled).toEqual([]);
    expect(report.overBudget).toBe(true);
    expect(DEFAULT_TOOL_RESULT_BUDGET.turnBudget).toBe(200_000);
  });
});

describe("pruneToolResultDir", () => {
  it("removes by age then oldest-first by total size", async () => {
    const dir = tempDir();
    const now = Date.now();
    const write = (name: string, bytes: number, ageMs: number) => {
      const file = path.join(dir, name);
      fs.writeFileSync(file, "x".repeat(bytes));
      const t = new Date(now - ageMs);
      fs.utimesSync(file, t, t);
      return file;
    };
    const old = write("old.txt", 10, 10_000);
    const mid = write("mid.txt", 100, 5_000);
    const fresh = write("fresh.txt", 100, 1_000);
    fs.writeFileSync(path.join(dir, "keep.json"), "{}");
    const report = await pruneToolResultDir(dir, { maxAgeMs: 8_000, maxTotalBytes: 150, now });
    expect(report.removed).toEqual([old, mid]);
    expect(report.keptFiles).toBe(1);
    expect(report.keptBytes).toBe(100);
    expect(fs.existsSync(fresh)).toBe(true);
    expect(fs.existsSync(path.join(dir, "keep.json"))).toBe(true);
    expect(await pruneToolResultDir(path.join(dir, "missing"))).toEqual({ removed: [], keptFiles: 0, keptBytes: 0 });
  });
});
