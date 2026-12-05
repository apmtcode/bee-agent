import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import { afterEach, beforeEach, describe, expect, it } from "vitest";

import {
  decodeFileBuffer,
  describeFileEdit,
  encodeFileContent,
  FileEditor,
  FileReadTracker,
} from "./file-edit.js";
import { FileSafetyPolicy } from "./file-safety.js";
import { diffLines, splitDiffLines, unifiedDiff } from "./unified-diff.js";

let root: string;
let home: string;

function makeEditor(extra: { tracker?: FileReadTracker; maxFileBytes?: number } = {}): FileEditor {
  const policy = new FileSafetyPolicy({ homeDir: home, cwd: root, safeWriteRoot: null, env: {} });
  return new FileEditor({ policy, cwd: root, ...extra });
}

beforeEach(() => {
  const base = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "bee-file-edit-")));
  root = path.join(base, "work");
  home = path.join(base, "home");
  fs.mkdirSync(root, { recursive: true });
  fs.mkdirSync(path.join(home, ".ssh"), { recursive: true });
});

afterEach(() => {
  fs.rmSync(path.dirname(root), { recursive: true, force: true });
});

describe("unifiedDiff", () => {
  it("returns empty text for identical input", () => {
    expect(unifiedDiff("a\nb\n", "a\nb\n")).toEqual({ text: "", hunks: [], additions: 0, deletions: 0 });
  });

  it("renders a git-style hunk with context", () => {
    const before = ["1", "2", "3", "4", "5", "6", "7", "8"].join("\n") + "\n";
    const after = ["1", "2", "3", "4", "FIVE", "6", "7", "8"].join("\n") + "\n";
    const diff = unifiedDiff(before, after, { oldPath: "a/x.txt", newPath: "b/x.txt" });
    expect(diff.text).toBe(
      ["--- a/x.txt", "+++ b/x.txt", "@@ -2,7 +2,7 @@", " 2", " 3", " 4", "-5", "+FIVE", " 6", " 7", " 8", ""].join(
        "\n",
      ),
    );
    expect(diff.additions).toBe(1);
    expect(diff.deletions).toBe(1);
  });

  it("splits far-apart changes into separate hunks and handles creation", () => {
    const lines = Array.from({ length: 30 }, (_, i) => `l${i}`);
    const changed = [...lines];
    changed[2] = "X";
    changed[25] = "Y";
    const diff = unifiedDiff(lines.join("\n"), changed.join("\n"), { context: 2 });
    expect(diff.hunks).toHaveLength(2);
    const created = unifiedDiff("", "a\nb\n");
    expect(created.text).toContain("@@ -0,0 +1,2 @@");
  });

  it("produces a minimal script that reconstructs both sides (random)", () => {
    let seed = 7;
    const rand = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
    for (let trial = 0; trial < 50; trial++) {
      const a = Array.from({ length: Math.floor(rand() * 20) }, () => "abcde"[Math.floor(rand() * 5)]!);
      const b = Array.from({ length: Math.floor(rand() * 20) }, () => "abcde"[Math.floor(rand() * 5)]!);
      const ops = diffLines(a, b);
      expect(ops.filter((o) => o.kind !== "insert").map((o) => o.line)).toEqual(a);
      expect(ops.filter((o) => o.kind !== "delete").map((o) => o.line)).toEqual(b);
      // Minimality: equal count equals the LCS length.
      const lcs = Array.from({ length: a.length + 1 }, () => new Array<number>(b.length + 1).fill(0));
      for (let i = 1; i <= a.length; i++) {
        for (let j = 1; j <= b.length; j++) {
          lcs[i]![j] = a[i - 1] === b[j - 1] ? lcs[i - 1]![j - 1]! + 1 : Math.max(lcs[i - 1]![j]!, lcs[i]![j - 1]!);
        }
      }
      expect(ops.filter((o) => o.kind === "equal")).toHaveLength(lcs[a.length]![b.length]!);
    }
    expect(splitDiffLines("")).toEqual([]);
  });
});

describe("encoding round-trip", () => {
  it("preserves CRLF, UTF-8 BOM and UTF-16LE", () => {
    for (const buf of [
      Buffer.from("a\r\nb\r\n"),
      Buffer.concat([Buffer.from([0xef, 0xbb, 0xbf]), Buffer.from("héllo\n")]),
      Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.from("wide\r\ntext", "utf16le")]),
    ]) {
      const decoded = decodeFileBuffer(buf);
      expect(decoded.content.includes("\r")).toBe(false);
      expect(encodeFileContent(decoded.content, decoded).equals(buf)).toBe(true);
    }
  });
});

describe("FileEditor", () => {
  it("applies an exact edit atomically and returns a diff", async () => {
    const file = path.join(root, "a.ts");
    fs.writeFileSync(file, "const a = 1;\nconst b = 2;\n");
    fs.chmodSync(file, 0o755);
    const result = await makeEditor().edit({ path: "a.ts", edits: [{ oldString: "b = 2", newString: "b = 3" }] });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(fs.readFileSync(file, "utf8")).toBe("const a = 1;\nconst b = 3;\n");
    expect(fs.statSync(file).mode & 0o777).toBe(0o755);
    expect(result.diff).toContain("-const b = 2;\n+const b = 3;");
    expect(result.applied).toEqual([{ strategy: "exact", matchCount: 1, matches: [{ startLine: 2, endLine: 2 }] }]);
    expect(result.fuzzy).toBe(false);
    expect(fs.readdirSync(root)).toEqual(["a.ts"]); // no temp files left behind
    expect(describeFileEdit(result)).toMatch(/Updated .*a\.ts \(\+1 -1, 1 edit\); lines 2\./);
  });

  it("absorbs indentation drift and preserves CRLF line endings", async () => {
    const file = path.join(root, "w.py");
    fs.writeFileSync(file, "def f():\r\n    if x:\r\n        return 1\r\n");
    const result = await makeEditor().edit({
      path: file,
      edits: [{ oldString: "if x:\n    return 1", newString: "if x:\n    return 2" }],
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.fuzzy).toBe(true);
    expect(result.applied[0]!.strategy).not.toBe("exact");
    expect(fs.readFileSync(file, "utf8")).toBe("def f():\r\n    if x:\r\n        return 2\r\n");
    expect(describeFileEdit(result)).toContain("fuzzy match via");
  });

  it("is all-or-nothing for multi-edits and hints on not-found", async () => {
    const file = path.join(root, "m.txt");
    fs.writeFileSync(file, "alpha\nbeta\ngamma\n");
    const result = await makeEditor().edit({
      path: file,
      edits: [
        { oldString: "alpha", newString: "ALPHA" },
        { oldString: "gamma ray burst", newString: "x" },
      ],
    });
    expect(result).toMatchObject({ ok: false, errorKind: "not_found", failedIndex: 1 });
    if (result.ok) return;
    expect(result.error).toMatch(/^edit 2\/2:/);
    expect(result.error).toContain("Did you mean");
    expect(fs.readFileSync(file, "utf8")).toBe("alpha\nbeta\ngamma\n");

    const ok = await makeEditor().edit({
      path: file,
      edits: [
        { oldString: "alpha", newString: "ALPHA" },
        { oldString: "ALPHA\nbeta", newString: "ALPHA\nBETA" },
      ],
    });
    expect(ok.ok).toBe(true);
    expect(fs.readFileSync(file, "utf8")).toBe("ALPHA\nBETA\ngamma\n");
  });

  it("refuses ambiguous matches unless replaceAll", async () => {
    const file = path.join(root, "r.txt");
    fs.writeFileSync(file, "x\nx\n");
    const amb = await makeEditor().edit({ path: file, edits: [{ oldString: "x", newString: "y" }] });
    expect(amb).toMatchObject({ ok: false, errorKind: "ambiguous" });
    const all = await makeEditor().edit({ path: file, edits: [{ oldString: "x", newString: "y", replaceAll: true }] });
    expect(all).toMatchObject({ ok: true, applied: [{ matchCount: 2 }] });
    expect(fs.readFileSync(file, "utf8")).toBe("y\ny\n");
  });

  it("caps fuzziness at unicode_normalized by default", async () => {
    const file = path.join(root, "s.txt");
    fs.writeFileSync(file, "function start() {\n  init();\n  run();\n  stop();\n}\n");
    const edit = { oldString: "function start() {\n  initialize();\n  run();\n  stop();\n}", newString: "// gone" };
    expect(await makeEditor().edit({ path: file, edits: [edit] })).toMatchObject({ ok: false, errorKind: "not_found" });
    const loose = await makeEditor().edit({ path: file, edits: [edit], maxStrategy: "context_aware" });
    expect(loose.ok).toBe(true);
  });

  it("creates files from an empty oldString and refuses to clobber", async () => {
    const created = await makeEditor().edit({ path: "new/dir/n.txt", edits: [{ oldString: "", newString: "hi\n" }] });
    expect(created).toMatchObject({ ok: true, created: true, sha256Before: null });
    if (created.ok) expect(created.diff).toContain("--- /dev/null");
    expect(fs.readFileSync(path.join(root, "new/dir/n.txt"), "utf8")).toBe("hi\n");
    const clobber = await makeEditor().edit({ path: "new/dir/n.txt", edits: [{ oldString: "", newString: "x" }] });
    expect(clobber).toMatchObject({ ok: false, errorKind: "file_exists" });
  });

  it("suggests a sibling for a missing file", async () => {
    fs.writeFileSync(path.join(root, "util.ts"), "x");
    const result = await makeEditor().edit({ path: "util.js", edits: [{ oldString: "x", newString: "y" }] });
    expect(result).toMatchObject({ ok: false, errorKind: "file_not_found" });
    if (!result.ok) expect(result.error).toContain("util.ts");
  });

  it("enforces read-before-edit and detects stale content", async () => {
    const tracker = new FileReadTracker();
    const editor = makeEditor({ tracker });
    const file = path.join(root, "t.txt");
    fs.writeFileSync(file, "one\n");
    expect(await editor.edit({ path: file, edits: [{ oldString: "one", newString: "two" }] })).toMatchObject({
      ok: false,
      errorKind: "not_read",
    });
    tracker.recordRead(file, "one\n", { partial: true });
    expect(await editor.edit({ path: file, edits: [{ oldString: "one", newString: "two" }] })).toMatchObject({
      errorKind: "not_read",
    });
    await editor.read("t.txt");
    fs.writeFileSync(file, "one\nchanged by linter\n");
    expect(await editor.edit({ path: file, edits: [{ oldString: "one", newString: "two" }] })).toMatchObject({
      errorKind: "stale",
    });
    await editor.read(file);
    const ok = await editor.edit({ path: file, edits: [{ oldString: "one", newString: "two" }] });
    expect(ok.ok).toBe(true);
    // The tracker follows our own write, so a chained edit needs no re-read.
    expect((await editor.edit({ path: file, edits: [{ oldString: "two", newString: "three" }] })).ok).toBe(true);
    expect(fs.readFileSync(file, "utf8")).toBe("three\nchanged by linter\n");
  });

  it("dry-run returns the diff without writing", async () => {
    const file = path.join(root, "d.txt");
    fs.writeFileSync(file, "keep\n");
    const result = await makeEditor().edit({ path: file, edits: [{ oldString: "keep", newString: "drop" }], dryRun: true });
    expect(result).toMatchObject({ ok: true, dryRun: true });
    if (result.ok) expect(describeFileEdit(result)).toMatch(/^Would update/);
    expect(fs.readFileSync(file, "utf8")).toBe("keep\n");
  });

  it("refuses denied, notebook, binary, oversized and directory targets", async () => {
    const editor = makeEditor({ maxFileBytes: 10 });
    const deny = await editor.edit({
      path: path.join(home, ".ssh", "config"),
      edits: [{ oldString: "", newString: "Host *" }],
    });
    expect(deny).toMatchObject({ ok: false, errorKind: "denied" });
    expect(fs.existsSync(path.join(home, ".ssh", "config"))).toBe(false);

    fs.writeFileSync(path.join(root, "n.ipynb"), "{}");
    expect(await editor.edit({ path: "n.ipynb", edits: [{ oldString: "{}", newString: "[]" }] })).toMatchObject({
      errorKind: "notebook",
    });
    fs.writeFileSync(path.join(root, "b.bin"), Buffer.from([1, 0, 2]));
    expect(await editor.edit({ path: "b.bin", edits: [{ oldString: "a", newString: "b" }] })).toMatchObject({
      errorKind: "binary",
    });
    fs.writeFileSync(path.join(root, "big.txt"), "x".repeat(11));
    expect(await editor.edit({ path: "big.txt", edits: [{ oldString: "x", newString: "y" }] })).toMatchObject({
      errorKind: "too_large",
    });
    fs.mkdirSync(path.join(root, "dir"));
    expect(await editor.edit({ path: "dir", edits: [{ oldString: "x", newString: "y" }] })).toMatchObject({
      errorKind: "is_directory",
    });
    expect(await editor.edit({ path: "dir", edits: [] })).toMatchObject({ errorKind: "no_edits" });
  });
});
