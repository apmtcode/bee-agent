import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import { FileToolService, isFileToolMethod, splitLines } from "./file-tools.js";
import { OperatorControlPlaneServer } from "./server.js";

describe("FileToolService over the control plane", () => {
  let tmp: string;
  let root: string;
  let files: FileToolService;
  let server: OperatorControlPlaneServer;

  const call = async (method: string, params?: Record<string, unknown>) => {
    const response = await server.handle({ method, params } as never);
    return response as { ok: boolean; result?: any; error?: { code: string; message: string } };
  };
  const write = (rel: string, content: string | Buffer) => {
    const p = path.join(root, rel);
    fs.mkdirSync(path.dirname(p), { recursive: true });
    fs.writeFileSync(p, content);
  };
  const readDisk = (rel: string) => fs.readFileSync(path.join(root, rel), "utf8");

  beforeEach(async () => {
    tmp = await fs.promises.mkdtemp(path.join(os.tmpdir(), "file-tools-"));
    root = path.join(tmp, "ws");
    fs.mkdirSync(root);
    const runtime = new StandaloneOperatorRuntime({ rootDir: path.join(tmp, "operator") });
    files = new FileToolService({ root, stateDir: path.join(tmp, "state") });
    server = new OperatorControlPlaneServer({ runtime, files });
  });

  afterEach(async () => {
    await fs.promises.rm(tmp, { recursive: true, force: true });
  });

  it("recognizes only file.* tool methods", () => {
    expect(isFileToolMethod("file.applyPatch")).toBe(true);
    expect(isFileToolMethod("file.delete")).toBe(false);
  });

  it("refuses file RPCs when not configured", async () => {
    const bare = new OperatorControlPlaneServer({
      runtime: new StandaloneOperatorRuntime({ rootDir: path.join(tmp, "operator2") }),
    });
    await expect(bare.handle({ method: "file.read", params: { path: "x" } } as never)).resolves.toMatchObject({
      ok: false,
      error: { code: "INVALID_REQUEST", message: "file tools are not configured" },
    });
  });

  it("reads whole files and windows with offset/limit", async () => {
    write("a.txt", "one\ntwo\nthree\n");
    const full = await call("file.read", { path: "a.txt" });
    expect(full.result).toMatchObject({
      relativePath: "a.txt",
      content: "one\ntwo\nthree\n",
      startLine: 1,
      endLine: 3,
      totalLines: 3,
      partial: false,
    });
    const window = await call("file.read", { path: "a.txt", offset: 2, limit: 1 });
    expect(window.result).toMatchObject({ content: "two\n", startLine: 2, endLine: 2, partial: true });
    expect((await call("file.read", { path: "missing.txt" })).error?.code).toBe("NOT_FOUND");
    expect((await call("file.read", { path: "a.txt", offset: 0 })).error?.code).toBe("INVALID_REQUEST");
  });

  it("caps oversized reads to whole lines and marks them partial", async () => {
    const small = new FileToolService({ root, maxReadChars: 10 });
    write("big.txt", "aaaa\nbbbb\ncccc\n");
    const result = await small.handle("file.read", { path: "big.txt" });
    expect(result).toMatchObject({ content: "aaaa\nbbbb\n", endLine: 2, totalLines: 3, partial: true });
  });

  it("confines paths lexically and through symlinks", async () => {
    fs.writeFileSync(path.join(tmp, "secret.txt"), "s3cret\n");
    expect((await call("file.read", { path: "../secret.txt" })).error?.message).toMatch(/escapes the workspace/);
    fs.symlinkSync(tmp, path.join(root, "link"));
    expect((await call("file.read", { path: "link/secret.txt" })).error?.message).toMatch(/symlink/);
    const created = await call("file.edit", { path: "link/new.txt", oldString: "", newString: "x" });
    expect(created.error?.message).toMatch(/symlink/);
    expect(fs.existsSync(path.join(tmp, "new.txt"))).toBe(false);
  });

  it("gates edits on a full, fresh read, then edits and undoes", async () => {
    write("a.ts", "const a = 1;\nconst b = 2;\n");
    const unread = await call("file.edit", { path: "a.ts", oldString: "a = 1", newString: "a = 10" });
    expect(unread.result).toMatchObject({ ok: false, errorKind: "not_read" });

    await call("file.read", { path: "a.ts", limit: 1 });
    const partial = await call("file.edit", { path: "a.ts", oldString: "a = 1", newString: "a = 10" });
    expect(partial.result).toMatchObject({ ok: false, errorKind: "not_read" });

    await call("file.read", { path: "a.ts" });
    const edited = await call("file.edit", { path: "a.ts", oldString: "a = 1", newString: "a = 10" });
    expect(edited.result).toMatchObject({ ok: true, additions: 1, deletions: 1 });
    expect(edited.result.journalId).toBeTruthy();
    expect(readDisk("a.ts")).toBe("const a = 10;\nconst b = 2;\n");

    // A second edit chains without re-reading (the tracker learned the new content).
    const second = await call("file.multiEdit", {
      path: "a.ts",
      edits: [
        { oldString: "b = 2", newString: "b = 20" },
        { oldString: "const", newString: "let", replaceAll: true },
      ],
    });
    expect(second.result).toMatchObject({ ok: true });
    expect(readDisk("a.ts")).toBe("let a = 10;\nlet b = 20;\n");

    // External change → stale.
    write("a.ts", "let a = 10;\nlet b = 20;\n// user\n");
    const stale = await call("file.edit", { path: "a.ts", oldString: "a = 10", newString: "a = 11" });
    expect(stale.result).toMatchObject({ ok: false, errorKind: "stale" });

    // Undo refuses on drift and names the conflict; after restoring, it works.
    const conflicted = await call("file.undo", { path: "a.ts" });
    expect(conflicted.result).toMatchObject({ ok: false, errorKind: "conflict" });
    write("a.ts", "let a = 10;\nlet b = 20;\n");
    const undone = await call("file.undo", { path: "a.ts" });
    expect(undone.result).toMatchObject({ ok: true });
    expect(readDisk("a.ts")).toBe("const a = 10;\nconst b = 2;\n");
    const redone = await call("file.redo", { path: "a.ts" });
    expect(redone.result).toMatchObject({ ok: true });
    expect(readDisk("a.ts")).toBe("let a = 10;\nlet b = 20;\n");

    const history = await call("file.history", { path: "a.ts", includeUndone: true });
    expect(history.result.sessionId).toBe("default");
    expect(history.result.items.map((i: { source: string }) => i.source)).toContain("file.edit");
  });

  it("clamps requested strategies to the ceiling and validates names", async () => {
    const strict = new FileToolService({ root, maxStrategyCeiling: "exact" });
    write("w.txt", "  hello world\n");
    await strict.handle("file.read", { path: "w.txt" });
    const result = (await strict.handle("file.edit", {
      path: "w.txt",
      oldString: "hello   world",
      newString: "bye",
      maxStrategy: "context_aware",
    })) as { ok: boolean; errorKind?: string };
    expect(result).toMatchObject({ ok: false, errorKind: "not_found" });
    await expect(strict.handle("file.edit", { path: "w.txt", oldString: "a", newString: "b", maxStrategy: "nope" }))
      .rejects.toThrow(/unknown maxStrategy/);
  });

  it("applies a V4A patch across files behind the read gate and undoes it as one batch", async () => {
    write("x.txt", "alpha\nbeta\n");
    write("y.txt", "gamma\r\ndelta\r\n");
    const patch = [
      "*** Begin Patch",
      "*** Update File: x.txt",
      " alpha",
      "-beta",
      "+BETA",
      "*** Update File: y.txt",
      "-gamma",
      "+GAMMA",
      " delta",
      "*** Add File: z.txt",
      "+zeta",
      "*** End Patch",
    ].join("\n");

    const gated = await call("file.applyPatch", { patch });
    expect(gated.result).toMatchObject({ ok: false, phase: "read-gate" });
    expect(gated.result.unread.map((u: { path: string }) => u.path).sort()).toEqual(["x.txt", "y.txt"]);
    expect(readDisk("x.txt")).toBe("alpha\nbeta\n");

    await call("file.read", { path: "x.txt" });
    await call("file.read", { path: "y.txt" });
    const dry = await call("file.applyPatch", { patch, dryRun: true });
    expect(dry.result).toMatchObject({ ok: true, dryRun: true, journalIds: [] });
    expect(fs.existsSync(path.join(root, "z.txt"))).toBe(false);

    const applied = await call("file.applyPatch", { patch });
    expect(applied.result).toMatchObject({ ok: true, created: ["z.txt"] });
    expect(applied.result.journalIds).toHaveLength(3);
    expect(applied.result.batchId).toMatch(/^batch-/);
    expect(readDisk("x.txt")).toBe("alpha\nBETA\n");
    expect(readDisk("y.txt")).toBe("GAMMA\r\ndelta\r\n");

    // Patched files are known-fresh: a follow-up edit needs no re-read.
    const follow = await call("file.edit", { path: "x.txt", oldString: "BETA", newString: "Beta" });
    expect(follow.result).toMatchObject({ ok: true });
    await call("file.undo", { path: "x.txt" });

    const undone = await call("file.undo", { batchId: applied.result.batchId });
    expect(undone.result).toMatchObject({ ok: true });
    expect(readDisk("x.txt")).toBe("alpha\nbeta\n");
    expect(fs.readFileSync(path.join(root, "y.txt"), "utf8")).toBe("gamma\r\ndelta\r\n");
    expect(fs.existsSync(path.join(root, "z.txt"))).toBe(false);
  });

  it("reports stale patch targets and isolates sessions", async () => {
    write("s.txt", "one\n");
    await call("file.read", { path: "s.txt", sessionId: "s1" });
    write("s.txt", "two\n");
    const patch = "*** Begin Patch\n*** Update File: s.txt\n-two\n+three\n*** End Patch";
    const stale = await call("file.applyPatch", { patch, sessionId: "s1" });
    expect(stale.result.unread).toEqual([{ path: "s.txt", reason: "stale" }]);
    const other = await call("file.applyPatch", { patch, sessionId: "s2" });
    expect(other.result.unread).toEqual([{ path: "s.txt", reason: "not_read" }]);
    expect((await call("file.read", { path: "s.txt", sessionId: "../evil" })).error?.message).toMatch(/invalid sessionId/);
  });

  it("persists the journal so undo survives a restart", async () => {
    write("p.txt", "v1\n");
    await call("file.read", { path: "p.txt" });
    await call("file.edit", { path: "p.txt", oldString: "v1", newString: "v2" });
    expect(fs.existsSync(path.join(tmp, "state", "default", "edit-journal.jsonl"))).toBe(true);

    const restarted = new FileToolService({ root, stateDir: path.join(tmp, "state") });
    const result = (await restarted.handle("file.undo", { path: "p.txt" })) as { ok: boolean };
    expect(result.ok).toBe(true);
    expect(readDisk("p.txt")).toBe("v1\n");
  });

  it("validates params", async () => {
    expect((await call("file.multiEdit", { path: "a", edits: [] })).error?.message).toMatch(/non-empty array/);
    expect((await call("file.edit", { path: "a", oldString: 1, newString: "" })).error?.code).toBe("INVALID_REQUEST");
    expect((await call("file.applyPatch", {})).error?.message).toMatch(/patch must be/);
    expect((await call("file.history", { limit: -1 })).error?.message).toMatch(/positive integer/);
  });

  it("splitLines round-trips and ignores the trailing newline", () => {
    expect(splitLines("")).toEqual([]);
    expect(splitLines("a\nb")).toEqual(["a\n", "b"]);
    expect(splitLines("a\n")).toEqual(["a\n"]);
  });
});
