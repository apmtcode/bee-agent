import { describe, expect, it } from "vitest";
import {
  applyFuzzyEdits,
  findClosestLines,
  formatNoMatchHint,
  fuzzyFind,
  fuzzyFindAndReplace,
  reindentReplacement,
  similarityRatio,
} from "./fuzzy-match.js";

function ok(result: ReturnType<typeof fuzzyFindAndReplace>) {
  if (!result.ok) throw new Error(`expected ok, got ${result.errorKind}: ${result.error}`);
  return result;
}

describe("similarityRatio", () => {
  it("matches difflib.SequenceMatcher.ratio on known values", () => {
    expect(similarityRatio("", "")).toBe(1);
    expect(similarityRatio("abc", "")).toBe(0);
    expect(similarityRatio("abcd", "abcd")).toBe(1);
    // difflib: SequenceMatcher(None, "abcd", "bcde").ratio() == 0.75
    expect(similarityRatio("abcd", "bcde")).toBeCloseTo(0.75, 10);
    // difflib: SequenceMatcher(None, "tide", "diet").ratio() == 0.25
    expect(similarityRatio("tide", "diet")).toBeCloseTo(0.25, 10);
    // difflib: "private Thread currentThread;" vs "private volatile Thread currentThread;" -> 0.8656...
    expect(similarityRatio("private Thread currentThread;", "private volatile Thread currentThread;")).toBeCloseTo(
      0.8656716417910447,
      10,
    );
  });
});

describe("fuzzyFindAndReplace", () => {
  it("prefers exact matches and reports line ranges", () => {
    const content = "a\nfoo()\nb\n";
    const r = ok(fuzzyFindAndReplace(content, "foo()", "bar()"));
    expect(r.strategy).toBe("exact");
    expect(r.content).toBe("a\nbar()\nb\n");
    expect(r.matches).toEqual([{ start: 2, end: 7, startLine: 2, endLine: 2 }]);
  });

  it("rejects empty and identical strings", () => {
    expect(fuzzyFindAndReplace("x", "", "y")).toMatchObject({ ok: false, errorKind: "empty" });
    expect(fuzzyFindAndReplace("x", "x", "x")).toMatchObject({ ok: false, errorKind: "identical" });
  });

  it("refuses ambiguous matches unless replaceAll", () => {
    const content = "x = 1\nx = 1\n";
    const r = fuzzyFindAndReplace(content, "x = 1", "x = 2");
    expect(r).toMatchObject({ ok: false, errorKind: "ambiguous", candidates: 2, content });
    const all = ok(fuzzyFindAndReplace(content, "x = 1", "x = 2", { replaceAll: true }));
    expect(all.content).toBe("x = 2\nx = 2\n");
    expect(all.matches.map((m) => m.startLine)).toEqual([1, 2]);
  });

  it("matches with different indentation and re-indents the replacement onto the file", () => {
    const content = "class A {\n    run() {\n        go();\n    }\n}\n";
    const old = "run() {\n  go();\n}";
    const next = "run() {\n  go();\n  stop();\n}";
    const r = ok(fuzzyFindAndReplace(content, old, next));
    expect(r.strategy).toBe("line_trimmed");
    expect(r.content).toBe("class A {\n    run() {\n      go();\n      stop();\n    }\n}\n");
  });

  it("indentation-flexible re-indent keeps the LLM's relative nesting", () => {
    const content = "def f():\n\tif x:\n\t\treturn 1\n";
    const r = ok(fuzzyFindAndReplace(content, "if x:\n    return 1", "if x:\n    return 2"));
    expect(r.content).toBe("def f():\n\tif x:\n\t    return 2\n");
  });

  it("collapses whitespace runs without swallowing whitespace after the match", () => {
    const content = "let  a =\t\t1;   // tail\n";
    const r = ok(fuzzyFindAndReplace(content, "a = 1;", "a = 2;"));
    expect(r.strategy).toBe("whitespace_normalized");
    expect(r.content).toBe("let  a = 2;   // tail\n");
  });

  it("unescapes literal \\n in the pattern", () => {
    const content = "one\ntwo\n";
    const r = ok(fuzzyFindAndReplace(content, "one\\ntwo", "uno\ndos"));
    expect(r.strategy).toBe("escape_normalized");
    expect(r.content).toBe("uno\ndos\n");
  });

  it("normalizes smart quotes, dashes and ellipsis and maps spans back to the original", () => {
    const content = "say(\u201chello\u201d) \u2014 wait\u2026 done\n";
    const r = ok(fuzzyFindAndReplace(content, 'say("hello") -- wait...', "say('hi')"));
    expect(r.strategy).toBe("unicode_normalized");
    expect(r.content).toBe("say('hi') done\n");
  });

  it("block_anchor tolerates a drifted middle but not an unrelated one", () => {
    const content = "function f() {\n  const a = compute(1, 2);\n  return a;\n}\n";
    const r = ok(fuzzyFindAndReplace(content, "function f() {\n  const a = compute(1,2);\n  return a;\n}", "function f() {}"));
    expect(["block_anchor", "whitespace_normalized", "context_aware"]).toContain(r.strategy);
    expect(r.content).toBe("function f() {}\n");

    const unrelated = fuzzyFindAndReplace(
      content,
      "function f() {\n  totally different body with nothing shared at all\n  zzz qqq\n}",
      "x",
      { maxStrategy: "block_anchor" },
    );
    expect(unrelated).toMatchObject({ ok: false, errorKind: "not_found" });
  });

  it("maxStrategy stops before similarity-based strategies", () => {
    const content = "alpha beta gamma\ndelta epsilon\n";
    const pattern = "alpha beta gamme\ndelta epsilom";
    expect(fuzzyFind(content, pattern)?.strategy).toBe("context_aware");
    expect(fuzzyFind(content, pattern, "unicode_normalized")).toBeUndefined();
  });

  it("blocks escape drift on non-exact matches", () => {
    const content = "    msg = \"it's here\"\n";
    const r = fuzzyFindAndReplace(content, "msg = \"it\\'s here\"", "msg = \"it\\'s there\"");
    // Not an exact match; if something fuzzy matched, drift must be refused.
    if (!r.ok) expect(["escape_drift", "not_found"]).toContain(r.errorKind);
    else expect(r.content).not.toContain("\\'");
  });

  it("refuses escape drift when the matched region lacks the escapes", () => {
    const content = "  print('don't')\n";
    const r = fuzzyFindAndReplace(content, "print('don\\'t')", "print('won\\'t')", { maxStrategy: "context_aware" });
    expect(r.ok).toBe(false);
    if (!r.ok) expect(r.errorKind).toBe("escape_drift");
  });

  it("turns \\t literals into tabs only when the matched region has real tabs", () => {
    const tabbed = "x {\n\ty();\n}\n";
    const r = ok(fuzzyFindAndReplace(tabbed, "x {\n    y();\n}", "x {\n\\tz();\n}"));
    expect(r.content).toContain("\tz();");
    expect(r.content).not.toContain("\\t");

    const literal = 'sep = "\\t"\n';
    const r2 = ok(fuzzyFindAndReplace(literal, 'sep = "\\t"', 'sep = "\\t\\t"'));
    expect(r2.content).toBe('sep = "\\t\\t"\n');
  });
});

describe("applyFuzzyEdits", () => {
  it("applies edits sequentially", () => {
    const r = applyFuzzyEdits("a\nb\nc\n", [
      { oldString: "a", newString: "A" },
      { oldString: "A\nb", newString: "A\nB" },
    ]);
    expect(r).toMatchObject({ ok: true, content: "A\nB\nc\n" });
    if (r.ok) expect(r.applied.map((a) => a.strategy)).toEqual(["exact", "exact"]);
  });

  it("is atomic: a failing edit leaves the original untouched", () => {
    const original = "a\nb\n";
    const r = applyFuzzyEdits(original, [
      { oldString: "a", newString: "A" },
      { oldString: "nope-not-here", newString: "x" },
    ]);
    expect(r).toMatchObject({ ok: false, content: original, failedIndex: 1, errorKind: "not_found" });
    if (!r.ok) expect(r.error).toMatch(/^edit 2\/2:/);
  });
});

describe("no-match hints", () => {
  const content = "function load() {\n  return fetchAll();\n}\n\nfunction save() {\n  return persist();\n}\n";

  it("findClosestLines shows numbered context around the nearest anchor", () => {
    const hint = findClosestLines("function sav() {", content, 0, 1);
    expect(hint).toBe("   5| function save() {");
  });

  it("formatNoMatchHint fires only for not_found", () => {
    const missing = fuzzyFindAndReplace(content, "function svae_it_now() {\n  qq\n  rr\n  ss", "x");
    expect(missing.ok).toBe(false);
    expect(formatNoMatchHint(missing, "function svae_it_now() {", content)).toContain("Did you mean");

    const ambiguous = fuzzyFindAndReplace(content, "function", "fn");
    expect(formatNoMatchHint(ambiguous, "function", content)).toBe("");
  });
});

describe("reindentReplacement", () => {
  it("is a no-op when indents already agree", () => {
    expect(reindentReplacement("  a", "  a", "  b\n    c")).toBe("  b\n    c");
  });
  it("anchors dedented lines to the file base", () => {
    expect(reindentReplacement("    a", "  a", "  b\nc")).toBe("    b\n    c");
  });
});
