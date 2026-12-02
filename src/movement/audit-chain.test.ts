import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { ActuationAuditLogger, FileAuditSink, type ActuationAuditRecord } from "./audit.js";
import { AUDIT_CHAIN_GENESIS, auditLineHash, verifyAuditChain, verifyAuditDir } from "./audit-chain.js";

const tmpDirs: string[] = [];
afterEach(() => {
  for (const dir of tmpDirs.splice(0)) fs.rmSync(dir, { recursive: true, force: true });
});

function tmpRoot(): string {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "bee-audit-chain-"));
  tmpDirs.push(root);
  return root;
}

function clock(iso: string) {
  let current = new Date(iso);
  return { now: () => current, set: (next: string) => void (current = new Date(next)) };
}

async function writeDay(root: string, iso: string, count: number, sinkClock = clock(iso)): Promise<FileAuditSink> {
  const sink = new FileAuditSink(root, { now: sinkClock.now });
  const logger = new ActuationAuditLogger(sink, { now: sinkClock.now });
  for (let i = 0; i < count; i++) logger.event("forwarded", { type: "pointer.move", t: i, x: i, y: i });
  await sink.flush();
  return sink;
}

const readLines = (file: string) => fs.readFileSync(file, "utf8").trim().split("\n");
const writeLines = (file: string, lines: string[]) => fs.writeFileSync(file, `${lines.join("\n")}\n`);

describe("FileAuditSink hash chain", () => {
  it("links each line to the sha256 of the previous line, starting from genesis", async () => {
    const root = tmpRoot();
    const sink = await writeDay(root, "2026-12-01T10:00:00Z", 3);
    const lines = readLines(path.join(root, "audit", "2026-12-01.jsonl"));
    const records = lines.map((l) => JSON.parse(l) as ActuationAuditRecord);
    expect(records[0]!.prev).toBe(AUDIT_CHAIN_GENESIS);
    expect(records[1]!.prev).toBe(auditLineHash(lines[0]!));
    expect(records[2]!.prev).toBe(auditLineHash(lines[1]!));
    expect(await sink.head()).toBe(auditLineHash(lines[2]!));
    const result = await verifyAuditChain(sink.currentPath(), { anchor: AUDIT_CHAIN_GENESIS, expectedHead: await sink.head() });
    expect(result).toMatchObject({ ok: true, verified: 3, anchor: AUDIT_CHAIN_GENESIS });
  });

  it("continues the chain across a process restart and across day rollover", async () => {
    const root = tmpRoot();
    await writeDay(root, "2026-12-01T10:00:00Z", 2);
    // New sink instance (restart) on the same day picks up the existing tail.
    await writeDay(root, "2026-12-01T11:00:00Z", 1);
    // Same sink rolling over midnight links the new file to yesterday's head.
    const c = clock("2026-12-01T23:59:59Z");
    const sink = new FileAuditSink(root, { now: c.now });
    const logger = new ActuationAuditLogger(sink, { now: c.now });
    logger.event("forwarded", { type: "pointer.down", t: 0, x: 1, y: 1, button: "left" });
    await sink.flush();
    const day1Head = await sink.head();
    c.set("2026-12-02T00:00:01Z");
    logger.event("forwarded", { type: "pointer.up", t: 1, x: 1, y: 1, button: "left" });
    await sink.flush();
    const day2First = JSON.parse(readLines(path.join(root, "audit", "2026-12-02.jsonl"))[0]!) as ActuationAuditRecord;
    expect(day2First.prev).toBe(day1Head);

    const dir = await verifyAuditDir(sink.dir, { expectedHead: await sink.head() });
    expect(dir.ok).toBe(true);
    expect(dir.files.map((f) => f.verified)).toEqual([4, 1]);
    expect(dir.head).toBe(await sink.head());
  });

  it("can be disabled for legacy un-chained output", async () => {
    const root = tmpRoot();
    const c = clock("2026-12-01T10:00:00Z");
    const sink = new FileAuditSink(root, { now: c.now, chain: false });
    new ActuationAuditLogger(sink, { now: c.now }).event("forwarded", { type: "pointer.move", t: 0, x: 0, y: 0 });
    expect(await sink.head()).toBeUndefined();
    expect(JSON.parse(readLines(sink.currentPath())[0]!)).not.toHaveProperty("prev");
    expect(await verifyAuditChain(sink.currentPath())).toMatchObject({ ok: false, line: 1, reason: "missing-prev" });
  });
});

describe("verifyAuditChain tamper detection", () => {
  it("detects an edited line at the line after it", async () => {
    const root = tmpRoot();
    const sink = await writeDay(root, "2026-12-01T10:00:00Z", 4);
    const file = sink.currentPath();
    const lines = readLines(file);
    const edited = JSON.parse(lines[1]!) as ActuationAuditRecord;
    edited.kind = "rejected";
    lines[1] = JSON.stringify(edited);
    writeLines(file, lines);
    expect(await verifyAuditChain(file)).toMatchObject({ ok: false, line: 3, verified: 2, reason: "prev-mismatch" });
  });

  it("detects a deleted middle line and reordered lines", async () => {
    const root = tmpRoot();
    const sink = await writeDay(root, "2026-12-01T10:00:00Z", 4);
    const file = sink.currentPath();
    const original = readLines(file);
    writeLines(file, [original[0]!, original[2]!, original[3]!]);
    expect(await verifyAuditChain(file)).toMatchObject({ ok: false, line: 2, reason: "prev-mismatch" });
    writeLines(file, [original[0]!, original[2]!, original[1]!, original[3]!]);
    expect((await verifyAuditChain(file)).ok).toBe(false);
  });

  it("detects a deleted first line via the anchor and tail truncation via the expected head", async () => {
    const root = tmpRoot();
    const sink = await writeDay(root, "2026-12-01T10:00:00Z", 3);
    const file = sink.currentPath();
    const head = await sink.head();
    const original = readLines(file);
    writeLines(file, original.slice(1));
    expect(await verifyAuditChain(file, { anchor: AUDIT_CHAIN_GENESIS })).toMatchObject({ ok: false, line: 1, reason: "anchor-mismatch" });
    writeLines(file, original.slice(0, 2));
    // Truncation alone is internally consistent...
    expect((await verifyAuditChain(file)).ok).toBe(true);
    // ...but not against an externally stored head.
    expect(await verifyAuditChain(file, { expectedHead: head })).toMatchObject({ ok: false, reason: "head-mismatch" });
  });

  it("reports unparseable lines", async () => {
    const root = tmpRoot();
    const sink = await writeDay(root, "2026-12-01T10:00:00Z", 2);
    fs.appendFileSync(sink.currentPath(), "{not json\n");
    expect(await verifyAuditChain(sink.currentPath())).toMatchObject({ ok: false, line: 3, verified: 2, reason: "unparseable" });
  });
});

describe("verifyAuditDir", () => {
  it("detects a deleted middle day file and tolerates pruned history with firstAnchor 'any'", async () => {
    const root = tmpRoot();
    await writeDay(root, "2026-12-01T10:00:00Z", 2);
    await writeDay(root, "2026-12-02T10:00:00Z", 2);
    await writeDay(root, "2026-12-03T10:00:00Z", 2);
    const dir = path.join(root, "audit");
    expect((await verifyAuditDir(dir)).ok).toBe(true);

    fs.rmSync(path.join(dir, "2026-12-02.jsonl"));
    const gap = await verifyAuditDir(dir);
    expect(gap.ok).toBe(false);
    expect(gap.broken).toMatchObject({ file: path.join(dir, "2026-12-03.jsonl"), line: 1, reason: "anchor-mismatch" });

    fs.rmSync(path.join(dir, "2026-12-01.jsonl"));
    expect((await verifyAuditDir(dir)).broken?.reason).toBe("anchor-mismatch");
    expect((await verifyAuditDir(dir, { firstAnchor: "any" })).ok).toBe(true);
  });

  it("returns ok with no files for a missing directory", async () => {
    expect(await verifyAuditDir(path.join(tmpRoot(), "nope"))).toEqual({ ok: true, files: [] });
  });
});
