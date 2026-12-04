import { describe, expect, it } from "vitest";
import {
  displayWidth,
  isTableDivider,
  looksLikeTableRow,
  parseDividerAlignments,
  realignMarkdownTables,
  realignTableStream,
  renderTable,
  splitTableRow,
  StreamingTableRealigner,
  wrapToWidth,
} from "./markdown-tables.js";

/** Every rendered row of a horizontal table must have the same display width. */
function expectAligned(lines: string[]): void {
  const widths = new Set(lines.map(displayWidth));
  expect(widths.size).toBe(1);
}

describe("displayWidth", () => {
  it("counts ASCII as 1 and CJK / fullwidth as 2", () => {
    expect(displayWidth("abc")).toBe(3);
    expect(displayWidth("中文")).toBe(4);
    expect(displayWidth("한국어")).toBe(6);
    expect(displayWidth("ＡＢ")).toBe(4);
    expect(displayWidth("かな")).toBe(4);
  });

  it("treats emoji clusters as 2 cells, including VS16 and ZWJ sequences", () => {
    expect(displayWidth("🚀")).toBe(2);
    expect(displayWidth("⚠️")).toBe(2); // hermes clamps this to 0
    expect(displayWidth("👨‍👩‍👧")).toBe(2);
    expect(displayWidth("🇯🇵")).toBe(2);
    expect(displayWidth("✅")).toBe(2);
  });

  it("gives combining marks and zero-width chars no width", () => {
    expect(displayWidth("é")).toBe(1);
    expect(displayWidth("a​b")).toBe(2);
    expect(displayWidth("")).toBe(0);
    expect(displayWidth("\u0007")).toBe(0);
  });
});

describe("row parsing", () => {
  it("splits rows and keeps escaped pipes inside cells", () => {
    expect(splitTableRow("| a | b | c |")).toEqual(["a", "b", "c"]);
    expect(splitTableRow("a | b")).toEqual(["a", "b"]);
    expect(splitTableRow("| x \\| y | z |")).toEqual(["x \\| y", "z"]);
  });

  it("recognises dividers and alignment markers", () => {
    expect(isTableDivider("|---|---|")).toBe(true);
    expect(isTableDivider("| :--- | :---: | ---: |")).toBe(true);
    expect(isTableDivider("| -- | -- |")).toBe(false);
    expect(isTableDivider("| a | b |")).toBe(false);
    expect(isTableDivider("---")).toBe(false); // a horizontal rule, not a table
    expect(parseDividerAlignments("| :--- | :---: | ---: | --- |")).toEqual([
      "left",
      "center",
      "right",
      "none",
    ]);
  });

  it("looksLikeTableRow is permissive but rejects plain prose", () => {
    expect(looksLikeTableRow("| a")).toBe(true);
    expect(looksLikeTableRow("a | b | c")).toBe(true);
    expect(looksLikeTableRow("either a | b")).toBe(false);
    expect(looksLikeTableRow("no pipes")).toBe(false);
    expect(looksLikeTableRow("   ")).toBe(false);
  });
});

describe("realignMarkdownTables", () => {
  it("fixes drift caused by CJK and emoji cells", () => {
    const input = [
      "Results:",
      "| Name | City | Status |",
      "|------|------|--------|",
      "| 张三 | 北京 | ✅ |",
      "| Bob | NYC | ⚠️ |",
      "Done.",
    ].join("\n");
    const out = realignMarkdownTables(input).split("\n");
    expect(out[0]).toBe("Results:");
    expect(out.at(-1)).toBe("Done.");
    const table = out.slice(1, -1);
    expect(table).toHaveLength(4);
    expectAligned(table);
    expect(table[2]).toBe("| 张三 | 北京 | ✅     |");
  });

  it("pads cells to the divider's alignment and keeps the markers", () => {
    const out = realignMarkdownTables(
      ["| L | C | R |", "|:---|:---:|---:|", "| a | b | c |", "| long | 中 | 12345 |"].join("\n"),
    ).split("\n");
    expect(out[1]).toBe("|:-----|:---:|------:|");
    expect(out[2]).toBe("| a    |  b  |     c |");
    expect(out[3]).toBe("| long | 中  | 12345 |");
    expectAligned(out);
  });

  it("leaves prose and pipes inside fenced code alone", () => {
    const fenced = ["```md", "| a | b |", "|---|---|", "| 中文 | x |", "```"].join("\n");
    expect(realignMarkdownTables(fenced)).toBe(fenced);
    const prose = "use a | b in shell\nno table here";
    expect(realignMarkdownTables(prose)).toBe(prose);
    expect(realignMarkdownTables("plain")).toBe("plain");
  });

  it("realigns a table after a fence closes", () => {
    const input = ["~~~", "| x |", "~~~", "| a | b |", "|---|---|", "| 中文 | y |"].join("\n");
    const out = realignMarkdownTables(input).split("\n");
    expect(out.slice(0, 3)).toEqual(["~~~", "| x |", "~~~"]);
    expectAligned(out.slice(3));
  });

  it("pads ragged rows to the widest column count", () => {
    const out = realignMarkdownTables("| a | b | c |\n|---|---|---|\n| 1 |").split("\n");
    expect(out[2]).toBe("| 1   |     |     |");
    expectAligned(out);
  });

  it("falls back to vertical Header: value blocks when too wide", () => {
    const input = [
      "| Feature | Description |",
      "|---|---|",
      "| Streaming | Emits tokens as they arrive from the provider without waiting |",
      "| 缓存 | 提示缓存降低成本 |",
    ].join("\n");
    const out = realignMarkdownTables(input, { availableWidth: 30 }).split("\n");
    expect(out[0]).toBe("Feature: Streaming");
    expect(out[1].startsWith("Description: Emits")).toBe(true);
    expect(out.some((l) => l.startsWith("─"))).toBe(true);
    expect(out).toContain("Feature: 缓存");
    for (const line of out) expect(displayWidth(line)).toBeLessThanOrEqual(30);
  });
});

describe("renderTable / wrapToWidth", () => {
  it("labels empty headers in vertical mode", () => {
    const out = renderTable([["", "B"], ["x".repeat(40), ""]], [], { availableWidth: 20 });
    expect(out[0].startsWith("Column 1: ")).toBe(true);
    expect(out).toContain("B:");
  });

  it("wraps on words and hard-breaks overlong tokens by display width", () => {
    expect(wrapToWidth("aa bb cc", 5)).toEqual(["aa bb", "cc"]);
    expect(wrapToWidth("abcdefgh", 3)).toEqual(["abc", "def", "gh"]);
    expect(wrapToWidth("中文中文", 4)).toEqual(["中文", "中文"]);
    expect(wrapToWidth("", 4)).toEqual([""]);
  });
});

describe("StreamingTableRealigner", () => {
  const doc = [
    "Intro line",
    "| 名前 | Score |",
    "|---|---:|",
    "| 太郎 | 9 |",
    "| Ann | 10 |",
    "After table.",
    "",
  ].join("\n");

  it("gives the same result as the one-shot realigner for any chunking", () => {
    const expected = realignMarkdownTables(doc);
    for (const size of [1, 2, 3, 7, 13, doc.length]) {
      const chunks: string[] = [];
      for (let i = 0; i < doc.length; i += size) chunks.push(doc.slice(i, i + size));
      expect(realignTableStream(chunks)).toBe(expected);
    }
  });

  it("streams prose immediately and holds table rows until the table ends", () => {
    const r = new StreamingTableRealigner();
    expect(r.push("Hello wor")).toBe("Hello wor");
    expect(r.push("ld\n| a | b |\n|---|---|\n")).toBe("ld\n");
    expect(r.buffering).toBe(true);
    expect(r.push("| 中文 | x |\n")).toBe("");
    const tail = r.push("bye\n");
    expect(tail.split("\n").slice(0, 3)).toEqual(["| a    | b   |", "|------|-----|", "| 中文 | x   |"]);
    expect(tail.endsWith("bye\n")).toBe(true);
    expect(r.buffering).toBe(false);
  });

  it("releases a pipe-y prose line once the next line shows it is not a table", () => {
    const r = new StreamingTableRealigner();
    expect(r.push("| not a table\n")).toBe("");
    expect(r.push("just text\n")).toBe("| not a table\njust text\n");
  });

  it("realigns a trailing table on flush without inventing a newline", () => {
    const r = new StreamingTableRealigner();
    r.push("| a | b |\n|---|---|\n| 中 | y |");
    expect(r.flush()).toBe("| a   | b   |\n|-----|-----|\n| 中  | y   |");
  });

  it("passes fenced code through untouched while streaming", () => {
    const fenced = "```\n| a | b |\n|---|---|\n| 中文 | x |\n```\n";
    expect(realignTableStream([...fenced])).toBe(fenced);
  });

  it("flushes early at maxBufferedRows so a huge table can't stall output", () => {
    const r = new StreamingTableRealigner({ maxBufferedRows: 4 });
    let out = r.push("| a | b |\n|---|---|\n| 1 | 2 |\n");
    expect(out).toBe("");
    out = r.push("| 3 | 4 |\n");
    expect(out.split("\n").filter(Boolean)).toHaveLength(4);
    expect(r.buffering).toBe(false);
  });
});
