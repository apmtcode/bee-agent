import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { FileAuditSink, type ActuationAuditRecord } from "./audit.js";
import {
  AuditAnchorCorruptError,
  AuditTrailTamperedError,
  FileAuditHeadAnchor,
  MemoryAuditHeadAnchor,
  anchorAuditHead,
  assertAuditTrailIntact,
  tailAuditDir,
  verifyAuditTrail,
} from "./audit-guard.js";

function record(seq: number, extra: Partial<ActuationAuditRecord> = {}): ActuationAuditRecord {
  return { v: 1, seq, ts: new Date(Date.UTC(2026, 11, 6, 0, 0, seq)).toISOString(), kind: "forwarded", ...extra };
}

describe("audit guard", () => {
  let root: string;
  let day: Date;
  let sink: FileAuditSink;

  beforeEach(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "audit-guard-"));
    day = new Date(Date.UTC(2026, 11, 5, 12));
    sink = new FileAuditSink(root, { now: () => day });
  });

  afterEach(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  async function writeAndAnchor(anchor: MemoryAuditHeadAnchor | FileAuditHeadAnchor, seqs: number[]) {
    for (const seq of seqs) sink.write(record(seq));
    return await anchorAuditHead(anchor, await sink.head(), sink.currentPath(), () => day);
  }

  it("passes an empty log, then an anchored log, and reports lines after the anchor", async () => {
    const anchor = new MemoryAuditHeadAnchor();
    expect(await verifyAuditTrail(sink.dir, { anchor })).toMatchObject({ ok: true, anchored: false, lines: 0, files: 0 });

    const saved = await writeAndAnchor(anchor, [1, 2, 3]);
    expect(saved).toMatchObject({ v: 1, file: "2026-12-05.jsonl", head: await sink.head() });
    expect(await verifyAuditTrail(sink.dir, { anchor })).toMatchObject({ ok: true, anchored: true, unanchoredLines: 0, lines: 3 });

    // Appended but never anchored (crash between replay and anchoring): tolerated, reported.
    sink.write(record(4));
    sink.write(record(5));
    await sink.flush();
    const after = await verifyAuditTrail(sink.dir, { anchor });
    expect(after).toMatchObject({ ok: true, anchored: true, unanchoredLines: 2, lines: 5 });
    expect(after.message).toMatch(/2 line\(s\) after the last anchor/);
  });

  it("catches tail truncation that the chain alone accepts", async () => {
    const anchor = new MemoryAuditHeadAnchor();
    await writeAndAnchor(anchor, [1, 2, 3, 4]);
    const file = sink.currentPath();
    const lines = (await fs.promises.readFile(file, "utf8")).trim().split("\n");
    await fs.promises.writeFile(file, `${lines.slice(0, 2).join("\n")}\n`);

    // Without the anchor the shortened chain is perfectly valid.
    expect(await verifyAuditTrail(sink.dir)).toMatchObject({ ok: true, anchored: false, lines: 2 });
    const res = await verifyAuditTrail(sink.dir, { anchor });
    expect(res).toMatchObject({ ok: false, reason: "anchor-unreachable", anchored: false });
    expect(res.message).toMatch(/is missing: the log was truncated or replaced/);
    await expect(assertAuditTrailIntact(sink.dir, { anchor })).rejects.toBeInstanceOf(AuditTrailTamperedError);
  });

  it("catches deletion of the whole audit directory once anchored", async () => {
    const anchor = new MemoryAuditHeadAnchor();
    await writeAndAnchor(anchor, [1]);
    await fs.promises.rm(sink.dir, { recursive: true });
    expect(await verifyAuditTrail(sink.dir, { anchor })).toMatchObject({ ok: false, reason: "anchor-unreachable", files: 0 });
  });

  it("reports mid-chain edits as chain breaks, before looking at the anchor", async () => {
    const anchor = new MemoryAuditHeadAnchor();
    await writeAndAnchor(anchor, [1, 2, 3]);
    const file = sink.currentPath();
    const text = await fs.promises.readFile(file, "utf8");
    await fs.promises.writeFile(file, text.replace('"seq":2', '"seq":9'));
    const res = await verifyAuditTrail(sink.dir, { anchor });
    expect(res).toMatchObject({ ok: false, reason: "prev-mismatch", broken: { line: 3 } });
    expect(res.message).toBe("audit chain broken in 2026-12-05.jsonl at line 3 (prev-mismatch)");
  });

  it("finds the anchor across day files and honours firstAnchor for pruned history", async () => {
    const anchor = new MemoryAuditHeadAnchor();
    await writeAndAnchor(anchor, [1, 2]);
    day = new Date(Date.UTC(2026, 11, 6, 9));
    sink.write(record(3));
    await sink.flush();
    expect(await verifyAuditTrail(sink.dir, { anchor })).toMatchObject({ ok: true, files: 2, unanchoredLines: 1 });

    await writeAndAnchor(anchor, [4]);
    await fs.promises.rm(path.join(sink.dir, "2026-12-05.jsonl"));
    expect(await verifyAuditTrail(sink.dir, { anchor })).toMatchObject({ ok: false, reason: "anchor-mismatch" });
    expect(await verifyAuditTrail(sink.dir, { anchor, firstAnchor: "any" })).toMatchObject({ ok: true, anchored: true, unanchoredLines: 0 });
  });

  it("persists the anchor atomically with 0600 and treats a corrupt anchor as a break", async () => {
    const file = path.join(root, "outside", "anchors", "head.json");
    const anchor = new FileAuditHeadAnchor(file);
    expect(await anchor.load()).toBeUndefined();
    const saved = await writeAndAnchor(anchor, [1]);
    expect(await anchor.load()).toEqual(saved);
    expect((await fs.promises.stat(file)).mode & 0o777).toBe(0o600);
    expect((await fs.promises.readdir(path.dirname(file))).filter((n) => n.endsWith(".tmp"))).toEqual([]);

    await fs.promises.writeFile(file, JSON.stringify({ v: 1, head: "nothex", updatedAt: "x" }));
    await expect(anchor.load()).rejects.toBeInstanceOf(AuditAnchorCorruptError);
    expect(await verifyAuditTrail(sink.dir, { anchor })).toMatchObject({ ok: false, reason: "anchor-corrupt" });
    await fs.promises.writeFile(file, "{garbage");
    expect((await verifyAuditTrail(sink.dir, { anchor })).message).toMatch(/not JSON/);
  });

  it("anchorAuditHead is a no-op without a head", async () => {
    const anchor = new MemoryAuditHeadAnchor();
    expect(await anchorAuditHead(anchor, undefined, undefined)).toBeUndefined();
    expect(anchor.record).toBeUndefined();
  });

  it("tails newest records across days with kind/episode filters and a limit", async () => {
    sink.write(record(1, { episodeId: "a" }));
    sink.write(record(2, { episodeId: "a", kind: "release" }));
    day = new Date(Date.UTC(2026, 11, 6, 9));
    sink.write(record(3, { episodeId: "b" }));
    sink.write(record(4, { episodeId: "b", kind: "rejected" }));
    await sink.flush();
    await fs.promises.appendFile(sink.currentPath(), "not json\n");

    const all = await tailAuditDir(sink.dir);
    expect(all.records.map((r) => r.seq)).toEqual([1, 2, 3, 4]);
    expect(all).toMatchObject({ truncated: false, unparseable: 1 });
    expect(all.records[0]).toMatchObject({ file: "2026-12-05.jsonl", line: 1 });
    expect(all.records[3]).toMatchObject({ file: "2026-12-06.jsonl", line: 2 });

    const last2 = await tailAuditDir(sink.dir, { limit: 2 });
    expect(last2.records.map((r) => r.seq)).toEqual([3, 4]);
    expect(last2.truncated).toBe(true);
    expect((await tailAuditDir(sink.dir, { episodeId: "a" })).records.map((r) => r.seq)).toEqual([1, 2]);
    expect((await tailAuditDir(sink.dir, { kind: "rejected" })).records.map((r) => r.seq)).toEqual([4]);
    expect(await tailAuditDir(path.join(root, "missing"))).toEqual({ records: [], truncated: false, unparseable: 0 });
  });
});
