import { describe, expect, it } from "vitest";

import { FileStateRegistry } from "./file-state.js";

const clock = (start = 1_000) => {
  let t = start;
  return { now: () => t, advance: (ms: number) => (t += ms) };
};

describe("FileStateRegistry", () => {
  it("returns null for untracked files and for creates", () => {
    const reg = new FileStateRegistry();
    expect(reg.checkStale("a", "/x")).toBeNull();
    reg.noteWrite("b", "/x", { sha256: "h1" });
    expect(reg.checkStale("a", "/x", null)).toBeNull();
  });

  it("flags a sibling write after this agent's read — even in the same millisecond", () => {
    const c = clock();
    const reg = new FileStateRegistry({ now: c.now });
    reg.recordRead("a", "/f", { sha256: "h1" });
    reg.noteWrite("b", "/f", { sha256: "h2" }); // same timestamp as the read
    const verdict = reg.checkStale("a", "/f", "h2");
    expect(verdict).toMatchObject({ kind: "sibling_write", writer: { agentId: "b", at: 1_000 } });
    expect(verdict?.message).toMatch(/sibling agent "b"/);
    // Re-reading clears it.
    reg.recordRead("a", "/f", { sha256: "h2" });
    expect(reg.checkStale("a", "/f", "h2")).toBeNull();
  });

  it("flags a sibling write to a file this agent never read", () => {
    const reg = new FileStateRegistry();
    reg.noteWrite("b", "/f");
    expect(reg.checkStale("a", "/f")).toMatchObject({ kind: "sibling_write", message: expect.stringMatching(/never read/) });
  });

  it("ignores the agent's own writes and a sibling write that preceded the read", () => {
    const reg = new FileStateRegistry();
    reg.noteWrite("b", "/f", { sha256: "h1" });
    reg.recordRead("a", "/f", { sha256: "h1" });
    expect(reg.checkStale("a", "/f", "h1")).toBeNull();
    reg.noteWrite("a", "/f", { sha256: "h2" });
    expect(reg.checkStale("a", "/f", "h2")).toBeNull();
  });

  it("detects external changes by content hash and partial reads", () => {
    const reg = new FileStateRegistry();
    reg.recordRead("a", "/f", { sha256: "h1" });
    expect(reg.checkStale("a", "/f", "h1")).toBeNull();
    expect(reg.checkStale("a", "/f", "zz")?.kind).toBe("external_change");
    expect(reg.checkStale("a", "/f")).toBeNull(); // unknown hash → no external verdict
    reg.recordRead("a", "/f", { sha256: "h1", partial: true });
    expect(reg.checkStale("a", "/f", "h1")?.kind).toBe("partial_read");
  });

  it("reports not_read for a tracked path this agent holds no read of", () => {
    const reg = new FileStateRegistry();
    reg.noteWrite("a", "/f");
    reg.forgetRead("a", "/f");
    expect(reg.checkStale("a", "/f")?.kind).toBe("not_read");
  });

  it("lists writes since a time grouped by writer and sibling writes per agent", () => {
    const c = clock();
    const reg = new FileStateRegistry({ now: c.now });
    reg.recordRead("parent", "/a");
    reg.recordRead("parent", "/b");
    reg.noteWrite("child1", "/old");
    c.advance(100);
    reg.noteWrite("child1", "/a");
    reg.noteWrite("child2", "/b");
    reg.noteWrite("parent", "/c");
    expect(reg.writesSince("parent", 1_050)).toEqual({ child1: ["/a"], child2: ["/b"] });
    expect(reg.writesSince("parent", 0, ["/a", "/old"])).toEqual({ child1: ["/old", "/a"] });
    expect(reg.siblingWrites("parent")).toEqual([
      { path: "/a", writer: "child1", at: 1_100, afterRead: true },
      { path: "/b", writer: "child2", at: 1_100, afterRead: true },
    ]);
    expect(reg.knownReads("parent").sort()).toEqual(["/a", "/b", "/c"]);
  });

  it("caps per-agent and writer maps, dropping least-recently touched", () => {
    const reg = new FileStateRegistry({ maxPathsPerAgent: 2, maxWriters: 2 });
    reg.recordRead("a", "/1");
    reg.recordRead("a", "/2");
    reg.recordRead("a", "/1"); // refresh /1
    reg.recordRead("a", "/3");
    expect(reg.knownReads("a").sort()).toEqual(["/1", "/3"]);
    reg.noteWrite("w", "/x");
    reg.noteWrite("w", "/y");
    reg.noteWrite("w", "/z");
    expect(reg.lastWriterOf("/x")).toBeUndefined();
    expect(reg.lastWriterOf("/z")?.agentId).toBe("w");
    expect(() => new FileStateRegistry({ maxWriters: 0 })).toThrow(RangeError);
  });

  it("is inert when disabled (but locks still work)", async () => {
    const reg = new FileStateRegistry({ disabled: true });
    reg.noteWrite("b", "/f");
    expect(reg.checkStale("a", "/f")).toBeNull();
    expect(reg.writesSince("a", 0)).toEqual({});
    expect(await reg.withPathLock("/f", () => 7)).toBe(7);
  });

  it("serializes critical sections on the same path and releases on throw", async () => {
    const reg = new FileStateRegistry();
    const log: string[] = [];
    const section = (name: string, ms: number) =>
      reg.withPathLock("/f", async () => {
        log.push(`${name}:in`);
        await new Promise((r) => setTimeout(r, ms));
        log.push(`${name}:out`);
      });
    await Promise.all([section("a", 15), section("b", 1)]);
    expect(log).toEqual(["a:in", "a:out", "b:in", "b:out"]);

    await expect(reg.withPathLock("/f", () => Promise.reject(new Error("boom")))).rejects.toThrow("boom");
    expect(await reg.withPathLock("/f", () => "next")).toBe("next");
    expect(reg.isLocked("/f")).toBe(false);
  });

  it("lets different paths run in parallel and never deadlocks on overlapping multi-path sets", async () => {
    const reg = new FileStateRegistry();
    let concurrent = 0;
    let peak = 0;
    const hold = (paths: string[]) =>
      reg.withPathLocks(paths, async () => {
        peak = Math.max(peak, ++concurrent);
        await new Promise((r) => setTimeout(r, 5));
        concurrent--;
      });
    await Promise.all([hold(["/x"]), hold(["/y"])]);
    expect(peak).toBe(2);

    peak = 0;
    // Opposite acquisition orders would deadlock without sorted acquisition.
    await Promise.all([hold(["/p", "/q"]), hold(["/q", "/p"]), hold(["/q", "/q"])]);
    expect(peak).toBe(1);
  });
});
