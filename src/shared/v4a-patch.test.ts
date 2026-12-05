import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import { afterEach, describe, expect, it } from "vitest";

import { FileSafetyPolicy } from "./file-safety.js";
import {
  applyV4AHunks,
  applyV4APatch,
  countOccurrences,
  createMemoryV4AFileSystem,
  createNodeV4AFileSystem,
  describeV4AResult,
  normalizePatchPath,
  parseV4APatch,
  planV4APatch,
  type V4AFileSystem,
} from "./v4a-patch.js";

const patch = (...body: string[]) => ["*** Begin Patch", ...body, "*** End Patch"].join("\n");

function parsed(text: string) {
  const r = parseV4APatch(text);
  if (!r.ok) throw new Error(r.error);
  return r.operations;
}

describe("parseV4APatch (hermes parity)", () => {
  it("parses an update with a context hint", () => {
    const [op, ...rest] = parsed(patch("*** Update File: src/main.py", "@@ def greet @@", " def greet():", '-    print("hello")', '+    print("hi")'));
    expect(rest).toHaveLength(0);
    expect(op).toMatchObject({ type: "update", path: "src/main.py" });
    expect(op!.hunks).toHaveLength(1);
    expect(op!.hunks[0]!.contextHint).toBe("def greet");
    expect(op!.hunks[0]!.lines.map((l) => l.prefix)).toEqual([" ", "-", "+"]);
  });

  it("splits multiple hunks", () => {
    const [op] = parsed(patch("*** Update File: f.py", "@@ first @@", " a", "-b", "+c", "@@ second @@", " x", "-y", "+z"));
    expect(op!.hunks.map((h) => h.contextHint)).toEqual(["first", "second"]);
  });

  it("parses add, delete, move and multiple operations", () => {
    const ops = parsed(
      patch("*** Add File: a.py", "+content_a", "*** Delete File: b.py", "*** Move File: old/p.py -> new/p.py", "*** Update File: c.py", " keep", "-remove", "+add"),
    );
    expect(ops.map((o) => o.type)).toEqual(["add", "delete", "move", "update"]);
    expect(ops[2]).toMatchObject({ path: "old/p.py", newPath: "new/p.py" });
    expect(ops[0]!.hunks[0]!.lines).toEqual([{ prefix: "+", content: "content_a" }]);
  });

  it("treats an empty patch as no operations and tolerates a missing Begin marker", () => {
    expect(parseV4APatch("")).toEqual({ ok: true, operations: [] });
    expect(parsed("*** Update File: f.py\n line1\n-old\n+new\n*** End Patch")).toHaveLength(1);
  });

  it("signals hunk-less updates and ignores destination-less moves", () => {
    const r = parseV4APatch(patch("*** Update File: foo.py"));
    expect(r.ok).toBe(false);
    if (!r.ok) expect(r.error).toMatch(/no hunks/);
    expect(parseV4APatch(patch("*** Move File: src/foo.py"))).toEqual({ ok: true, operations: [] });
  });

  it("skips '\\ No newline' markers", () => {
    const [op] = parsed(patch("*** Update File: f", "-a", "+b", "\\ No newline at end of file"));
    expect(op!.hunks[0]!.lines).toHaveLength(2);
  });
});

describe("parseV4APatch (extensions)", () => {
  it("keeps blank lines inside a hunk as blank context but trims trailing ones", () => {
    const [op] = parsed(patch("*** Update File: f", " a", "", "-b", "+c", "", ""));
    expect(op!.hunks[0]!.lines).toEqual([
      { prefix: " ", content: "a" },
      { prefix: " ", content: "" },
      { prefix: "-", content: "b" },
      { prefix: "+", content: "c" },
    ]);
  });

  it("accepts CRLF patches, *** Move to: and *** End of File", () => {
    const [op] = parsed(patch("*** Update File: a.ts", "*** Move to: b.ts", "-x", "+y", "*** End of File").replace(/\n/g, "\r\n"));
    expect(op).toMatchObject({ type: "update", path: "a.ts", newPath: "b.ts" });
    expect(op!.hunks[0]).toEqual({ lines: [{ prefix: "-", content: "x" }, { prefix: "+", content: "y" }], endOfFile: true });
  });

  it("rejects *** Move to: outside an update", () => {
    expect(parseV4APatch(patch("*** Add File: a", "+x", "*** Move to: b")).ok).toBe(false);
  });
});

describe("countOccurrences / normalizePatchPath", () => {
  it("counts overlapping occurrences like hermes", () => {
    expect(countOccurrences("aaa", "a")).toBe(3);
    expect(countOccurrences("aaa", "aa")).toBe(2);
    expect(countOccurrences("hello", "xyz")).toBe(0);
    expect(countOccurrences("", "x")).toBe(0);
  });

  it("confines paths to the patch root", () => {
    expect(normalizePatchPath("./src//a.ts")).toBe("src/a.ts");
    expect(normalizePatchPath("src\\a.ts")).toBe("src/a.ts");
    expect(normalizePatchPath("/etc/passwd")).toBeUndefined();
    expect(normalizePatchPath("C:\\x")).toBeUndefined();
    expect(normalizePatchPath("a/../../b")).toBeUndefined();
    expect(normalizePatchPath("a/../b")).toBe("b");
  });
});

describe("applyV4AHunks", () => {
  it("preserves unmodified lines containing pipes (hermes regression)", () => {
    const content = 'def run():\n    cmd = "echo a | sed s/a/b/"\n    result = 1\n    return result';
    const [op] = parsed(patch("*** Update File: s.py", "@@ result @@", "     result = 1", "-    return result", "+    return result + 1"));
    const r = applyV4AHunks(content, op!.hunks);
    expect(r.ok && r.content).toBe('def run():\n    cmd = "echo a | sed s/a/b/"\n    result = 1\n    return result + 1');
  });

  it("inserts addition-only hunks after a unique hint, or at EOF without one", () => {
    const withHint = applyV4AHunks("def main():\n    pass\n", [{ contextHint: "def main", lines: [{ prefix: "+", content: "# hi" }] }]);
    expect(withHint.ok && withHint.content).toBe("def main():\n# hi\n    pass\n");
    const noHint = applyV4AHunks("existing = True\n\n", [{ lines: [{ prefix: "+", content: "def f():" }, { prefix: "+", content: "    return True" }] }]);
    expect(noHint.ok && noHint.content).toBe("existing = True\ndef f():\n    return True\n");
  });

  it("refuses missing or ambiguous hints for addition-only hunks (fails closed)", () => {
    const missing = applyV4AHunks("a\n", [{ contextHint: "zzz", lines: [{ prefix: "+", content: "x" }] }]);
    expect(missing.ok).toBe(false);
    const ambiguous = applyV4AHunks("x\nx\n", [{ contextHint: "x", lines: [{ prefix: "+", content: "y" }] }]);
    expect(!ambiguous.ok && ambiguous.error).toMatch(/ambiguous \(2 occurrences\)/);
  });

  it("disambiguates a repeated block with the hint window", () => {
    const content = "function a() {\n  return 1;\n}\nfunction b() {\n  return 1;\n}\n";
    const r = applyV4AHunks(content, [{ contextHint: "function b", lines: [{ prefix: "-", content: "  return 1;" }, { prefix: "+", content: "  return 2;" }] }]);
    expect(r.ok && r.content).toBe("function a() {\n  return 1;\n}\nfunction b() {\n  return 2;\n}\n");
    expect(r.ok && r.reports[0]).toMatchObject({ viaHint: true, line: 5, strategy: "exact" });
    const noHint = applyV4AHunks(content, [{ lines: [{ prefix: "-", content: "  return 1;" }, { prefix: "+", content: "  return 2;" }] }]);
    expect(!noHint.ok && noHint.error).toMatch(/Found 2 matches/);
  });

  it("refuses when several hint occurrences each resolve a match", () => {
    const content = "// x\nv = 1\n// x\nv = 1\n";
    const r = applyV4AHunks(content, [{ contextHint: "// x", lines: [{ prefix: "-", content: "v = 1" }, { prefix: "+", content: "v = 2" }] }], { hintWindowChars: 8 });
    expect(!r.ok && r.error).toMatch(/2 occurrences of the context hint/);
  });

  it("anchors *** End of File hunks to the tail", () => {
    const content = "end\nmiddle\nend\n";
    const r = applyV4AHunks(content, [{ endOfFile: true, lines: [{ prefix: "-", content: "end" }, { prefix: "+", content: "END" }] }]);
    expect(r.ok && r.content).toBe("end\nmiddle\nEND\n");
    const miss = applyV4AHunks("a\nb\n", [{ endOfFile: true, lines: [{ prefix: "-", content: "a" }, { prefix: "+", content: "A" }] }]);
    expect(!miss.ok && miss.error).toMatch(/end of the file/);
  });

  it("applies later hunks to earlier hunks' output and reports a no-op hunk", () => {
    const r = applyV4AHunks("a\n", [
      { lines: [{ prefix: "-", content: "a" }, { prefix: "+", content: "b" }] },
      { lines: [{ prefix: "-", content: "b" }, { prefix: "+", content: "c" }] },
    ]);
    expect(r.ok && r.content).toBe("c\n");
    const noop = applyV4AHunks("a\n", [{ lines: [{ prefix: " ", content: "a" }] }]);
    expect(!noop.ok && noop.error).toMatch(/no change/);
  });

  it("adds a did-you-mean hint on a plain miss", () => {
    const r = applyV4AHunks("def foo():\n    return 1\n", [{ lines: [{ prefix: " ", content: "def fooo():" }, { prefix: "-", content: "    return 9" }, { prefix: "+", content: "x" }] }], {
      maxStrategy: "unicode_normalized",
    });
    expect(!r.ok && r.error).toMatch(/Did you mean/);
  });
});

describe("applyV4APatch", () => {
  it("applies a multi-file patch with a combined diff", async () => {
    const files = createMemoryV4AFileSystem({ "a.py": "def foo():\n    return 1\n", "b.py": "def bar():\n    pass\n", "old.py": "x = 1\n" });
    const r = await applyV4APatch(
      patch("*** Update File: a.py", " def foo():", "-    return 1", "+    return 2", "*** Add File: pkg/new.py", "+import os", "", "+print(1)", "*** Delete File: old.py"),
      files,
    );
    expect(r.ok).toBe(true);
    if (!r.ok) return;
    expect(files.files.get("a.py")).toBe("def foo():\n    return 2\n");
    expect(files.files.get("pkg/new.py")).toBe("import os\n\nprint(1)\n");
    expect(files.files.has("old.py")).toBe(false);
    expect(r).toMatchObject({ created: ["pkg/new.py"], modified: ["a.py"], deleted: ["old.py"], additions: 4, deletions: 2 });
    expect(r.diff).toContain("--- /dev/null\n+++ b/pkg/new.py");
    expect(r.diff).toContain("--- a/old.py\n+++ /dev/null");
    expect(r.diff).toContain("-x = 1");
    expect(describeV4AResult(r)).toBe("Patch applied: created pkg/new.py; modified a.py; deleted old.py (+4 -2)");
  });

  it("writes nothing when any hunk fails validation (hermes regression)", async () => {
    const files = createMemoryV4AFileSystem({ "a.py": "def good():\n    return 1\n", "b.py": "different\n" });
    const r = await applyV4APatch(
      patch("*** Update File: a.py", " def good():", "-    return 1", "+    return 2", "*** Update File: b.py", " THIS LINE DOES NOT EXIST", "-    old", "+    new"),
      files,
    );
    expect(r.ok).toBe(false);
    if (r.ok) return;
    expect(r.phase).toBe("validate");
    expect(r.error.toLowerCase()).toContain("validation failed");
    expect(files.files.get("a.py")).toBe("def good():\n    return 1\n");
  });

  it("sees earlier operations: add-then-update works, delete-then-update fails", async () => {
    const files = createMemoryV4AFileSystem({ "gone.txt": "a\n" });
    const ok = await applyV4APatch(patch("*** Add File: n.txt", "+one", "*** Update File: n.txt", "-one", "+two"), files);
    expect(ok.ok && ok.created).toEqual(["n.txt"]);
    expect(files.files.get("n.txt")).toBe("two\n");
    const bad = await applyV4APatch(patch("*** Delete File: gone.txt", "*** Update File: gone.txt", "-a", "+b"), files);
    expect(!bad.ok && bad.errors).toEqual(["gone.txt: file not found for update"]);
    expect(files.files.get("gone.txt")).toBe("a\n");
  });

  it("collapses to net changes (add then delete is a no-op)", async () => {
    const files = createMemoryV4AFileSystem();
    const r = await applyV4APatch(patch("*** Add File: tmp", "+x", "*** Delete File: tmp"), files);
    expect(r.ok && r.changes).toEqual([]);
  });

  it("moves files, including update + *** Move to:, and diffs against the source", async () => {
    const files = createMemoryV4AFileSystem({ "a.ts": "one\ntwo\n", "c.ts": "keep\n" });
    const r = await applyV4APatch(patch("*** Update File: a.ts", "*** Move to: lib/b.ts", "-two", "+TWO", "*** Move File: c.ts -> d.ts"), files);
    expect(r.ok).toBe(true);
    if (!r.ok) return;
    expect([...files.files.entries()].sort()).toEqual([["d.ts", "keep\n"], ["lib/b.ts", "one\nTWO\n"]]);
    expect(r.moved).toEqual([{ from: "a.ts", to: "lib/b.ts" }, { from: "c.ts", to: "d.ts" }]);
    expect(r.created).toEqual([]);
    expect(r.deleted).toEqual([]);
    expect(r.diff).toContain("# Moved: a.ts -> lib/b.ts\n--- a/a.ts\n+++ b/lib/b.ts");
    expect(r.diff).toContain("# Moved: c.ts -> d.ts");
    expect(r.diff).not.toContain("-keep");
    expect(r.additions).toBe(1);
  });

  it("refuses unsafe moves, clobbering adds and path escapes", async () => {
    const files = createMemoryV4AFileSystem({ "a": "1\n", "b": "2\n" });
    const r = await applyV4APatch(
      patch("*** Move File: a -> b", "*** Move File: missing -> z", "*** Add File: a", "+x", "*** Add File: ../evil", "+x", "*** Delete File: /etc/passwd"),
      files,
    );
    expect(r.ok).toBe(false);
    if (r.ok) return;
    expect(r.errors).toEqual([
      "b: destination already exists — move would overwrite",
      "missing: source file not found for move",
      "a: already exists — Add File would overwrite it (use Update File)",
      "../evil: path escapes the patch root (absolute or '..')",
      "/etc/passwd: path escapes the patch root (absolute or '..')",
    ]);
    const over = await applyV4APatch(patch("*** Add File: a", "+x"), files, { allowOverwrite: true });
    expect(over.ok && over.modified).toEqual(["a"]);
  });

  it("dry run plans without writing", async () => {
    const files = createMemoryV4AFileSystem({ f: "a\n" });
    const r = await applyV4APatch(patch("*** Update File: f", "-a", "+b"), files, { dryRun: true });
    expect(r.ok && r.dryRun).toBe(true);
    expect(files.files.get("f")).toBe("a\n");
    expect(describeV4AResult(r)).toMatch(/^Dry run: would have modified f/);
  });

  it("returns parse errors with phase parse", async () => {
    const r = await applyV4APatch(patch("*** Update File: f"), createMemoryV4AFileSystem());
    expect(!r.ok && r.phase).toBe("parse");
  });

  it("rolls back already-written files when a commit write fails", async () => {
    const mem = createMemoryV4AFileSystem({ a: "1\n", b: "2\n" });
    const flaky: V4AFileSystem = {
      ...mem,
      async writeFile(file, content) {
        if (file === "c" && content === "new\n") throw new Error("disk full");
        await mem.writeFile(file, content);
      },
    };
    const r = await applyV4APatch(patch("*** Update File: a", "-1", "+one", "*** Delete File: b", "*** Add File: c", "+new"), flaky);
    expect(r.ok).toBe(false);
    if (r.ok) return;
    expect(r).toMatchObject({ phase: "commit", rolledBack: true });
    expect(r.errors[0]).toBe("c: disk full");
    expect(Object.fromEntries(mem.files)).toEqual({ a: "1\n", b: "2\n" });
  });

  it("honours checkWrite before touching anything", async () => {
    const mem = createMemoryV4AFileSystem({ ok: "a\n", secret: "s\n" });
    const guarded: V4AFileSystem = { ...mem, checkWrite: (f) => (f === "secret" ? "protected" : undefined) };
    const r = await applyV4APatch(patch("*** Update File: ok", "-a", "+b", "*** Delete File: secret"), guarded);
    expect(!r.ok && r.errors).toEqual(["secret: protected"]);
    expect(mem.files.get("ok")).toBe("a\n");
  });

  it("planV4APatch reports per-hunk strategy and line", async () => {
    const plan = await planV4APatch(parsed(patch("*** Update File: f", "@@ two @@", "-  two", "+  TWO")), createMemoryV4AFileSystem({ f: "one\ntwo\n" }));
    expect(plan.ok && plan.changes[0]!.hunks).toEqual([{ contextHint: "two", strategy: "line_trimmed", line: 2, viaHint: false }]);
  });

  it("handles a 2500-line file and 3000-char lines verbatim (hermes regression)", async () => {
    const lines = Array.from({ length: 2500 }, (_, i) => `line_${i + 1}`);
    lines[2200] = "old_value";
    const long = "x".repeat(3000);
    const files = createMemoryV4AFileSystem({ big: lines.join("\n"), wide: `def f():\n    return 1\n${long}\n` });
    const r = await applyV4APatch(patch("*** Update File: big", " line_2200", "-old_value", "+new_value", "*** Update File: wide", "-    return 1", "+    return 2"), files);
    expect(r.ok).toBe(true);
    expect(files.files.get("big")!.split("\n")).toHaveLength(2500);
    expect(files.files.get("big")).toContain("new_value");
    expect(files.files.get("wide")).toContain(long);
  });
});

describe("createNodeV4AFileSystem", () => {
  const dirs: string[] = [];
  const tmp = () => {
    const d = fs.mkdtempSync(path.join(os.tmpdir(), "bee-v4a-"));
    dirs.push(d);
    return d;
  };
  afterEach(() => {
    for (const d of dirs.splice(0)) fs.rmSync(d, { recursive: true, force: true });
  });

  it("applies to disk, preserving CRLF and file mode, creating parents", async () => {
    const root = tmp();
    fs.writeFileSync(path.join(root, "win.txt"), "a\r\nb\r\n");
    fs.writeFileSync(path.join(root, "run.sh"), "echo hi\n", { mode: 0o755 });
    fs.chmodSync(path.join(root, "run.sh"), 0o755);
    const r = await applyV4APatch(
      patch("*** Update File: win.txt", "-b", "+B", "*** Update File: run.sh", "-echo hi", "+echo bye", "*** Add File: deep/dir/x.txt", "+x"),
      createNodeV4AFileSystem(root),
    );
    expect(r.ok).toBe(true);
    expect(fs.readFileSync(path.join(root, "win.txt"), "utf8")).toBe("a\r\nB\r\n");
    expect(fs.statSync(path.join(root, "run.sh")).mode & 0o777).toBe(0o755);
    expect(fs.readFileSync(path.join(root, "deep/dir/x.txt"), "utf8")).toBe("x\n");
    expect(fs.readdirSync(root).filter((f) => f.includes("bee-patch"))).toEqual([]);
  });

  it("refuses writes the file-safety policy denies, before writing anything", async () => {
    const root = tmp();
    fs.writeFileSync(path.join(root, "ok.txt"), "a\n");
    fs.writeFileSync(path.join(root, ".env"), "K=1\n");
    const safety = new FileSafetyPolicy({ cwd: root, homeDir: tmp(), env: {} });
    const r = await applyV4APatch(patch("*** Update File: ok.txt", "-a", "+b", "*** Delete File: .env"), createNodeV4AFileSystem(root, { safety }));
    expect(r.ok).toBe(false);
    expect(fs.readFileSync(path.join(root, "ok.txt"), "utf8")).toBe("a\n");
    expect(fs.existsSync(path.join(root, ".env"))).toBe(true);
  });
});
