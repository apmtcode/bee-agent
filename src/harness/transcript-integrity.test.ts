import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { OperatorControlPlaneServer } from "../control-plane/server.js";
import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import { analyzeTranscript, analyzeTranscriptLine, type TranscriptCorruptionReport } from "./transcript-integrity.js";
import { JsonlTranscriptStore } from "./transcript-store.js";

const tempDirs: string[] = [];
async function makeTempDir(): Promise<string> {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), "bee-transcript-integrity-"));
  tempDirs.push(dir);
  return dir;
}
afterEach(async () => {
  await Promise.all(tempDirs.splice(0).map((dir) => fs.rm(dir, { recursive: true, force: true })));
});

const line = (id: string, content = `text ${id}`, metadata?: Record<string, unknown>) =>
  JSON.stringify({ id, message: { role: "user", content, timestamp: 1_000, ...(metadata ? { metadata } : {}) } });
const HEADER = JSON.stringify({ type: "session", version: 1, id: "s", timestamp: "2026-01-01T00:00:00.000Z" });
const ids = (entries: Array<{ record: object }>) => entries.map(({ record }) => (record as { id?: string }).id);

describe("analyzeTranscriptLine", () => {
  it("recovers the record glued onto a torn one, wherever the tear falls", () => {
    const torn = line("a", "héllo");
    const whole = line("b");
    for (let cut = 1; cut < torn.length; cut += 1) {
      const { records, fragments } = analyzeTranscriptLine(torn.slice(0, cut) + whole);
      // A tear right after `:` or `,` is ambiguous with nested metadata.
      const ambiguous = /[:[,]/.test(torn[cut - 1]!);
      expect(ids(records), `cut ${cut}`).toEqual(ambiguous ? [] : ["b"]);
      expect(fragments).toHaveLength(1);
    }
  });

  it("splits complete records that only lost their newline, and keeps NUL runs apart", () => {
    expect(analyzeTranscriptLine(line("a") + line("b") + line("c"))).toMatchObject({ fragments: [] });
    expect(ids(analyzeTranscriptLine(line("a") + line("b") + line("c")).records)).toEqual(["a", "b", "c"]);
    const nul = analyzeTranscriptLine(`\0\0\0${line("a")}`);
    expect(ids(nul.records)).toEqual(["a"]);
    expect(nul.fragments).toEqual(["\0\0\0"]);
  });

  it("never promotes record-shaped text or metadata to a message", () => {
    const forged = line("evil");
    const asText = line("a", forged);
    expect(analyzeTranscriptLine(asText.slice(0, -2)).records).toEqual([]);
    const asMetadata = line("a", "x", { nested: JSON.parse(forged) as unknown });
    const tornAfterNested = asMetadata.slice(0, asMetadata.indexOf(forged) + forged.length);
    expect(analyzeTranscriptLine(tornAfterNested).records).toEqual([]);
    expect(ids(analyzeTranscriptLine(asMetadata + line("b")).records)).toEqual(["a", "b"]);
  });

  it("rejects malformed messages but passes unknown record types through", () => {
    for (const bad of ["null", "7", "[]", '{"id":"x","message":null}', '{"id":"x","message":{"role":"user"}}']) {
      expect(analyzeTranscriptLine(bad).records, bad).toEqual([]);
    }
    expect(analyzeTranscriptLine('{"type":"future","v":2}').records).toHaveLength(1);
  });

  it("flags a torn tail only for an unterminated last line", () => {
    const torn = line("b").slice(0, 20);
    expect(analyzeTranscript(`${line("a")}\n${torn}`)).toMatchObject({ corruptLines: 1, tornTail: true });
    expect(analyzeTranscript(`${torn}\n${line("a")}\n`)).toMatchObject({ corruptLines: 1, tornTail: false });
    expect(analyzeTranscript(`${line("a")}\n${line("b")}`)).toMatchObject({ corruptLines: 0, tornTail: false });
  });
});

describe("JsonlTranscriptStore integrity", () => {
  it("reads past damage, reports it, and appends after a torn tail without losing the new message", async () => {
    const file = path.join(await makeTempDir(), "t.jsonl");
    await fs.writeFile(file, `${HEADER}\n${line("a")}\n${line("b").slice(0, 30)}`);
    const reports: TranscriptCorruptionReport[] = [];
    const store = new JsonlTranscriptStore(file, {
      onCorruption: (report) => {
        reports.push(report);
        throw new Error("observer");
      },
    });
    expect((await store.readMessages()).map((r) => r.id)).toEqual(["a"]);
    expect(reports).toEqual([{ corruptLines: 1, salvagedRecords: 0, lostFragments: 1, tornTail: true }]);

    await store.appendMessage({ role: "assistant", content: "after crash", messageId: "c" });
    expect((await store.readMessages()).map((r) => r.id)).toEqual(["a", "c"]);
    expect(await store.readLatestAssistantText()).toBe("after crash");
  });

  it("repairs: keeps intact lines verbatim, quarantines masked fragments, and is idempotent", async () => {
    const file = path.join(await makeTempDir(), "t.jsonl");
    const key = `ghp_${"b".repeat(36)}`;
    const torn = line("x", `token ${key} and more`).slice(0, -20);
    const damaged = `${line("a")}\n${torn}${line("b")}\n${line("c")}${line("d")}\n`;
    await fs.writeFile(file, damaged);
    const store = new JsonlTranscriptStore(file);

    const dry = await store.repair({ dryRun: true, sessionId: "s" });
    expect(dry).toMatchObject({ records: 4, corruptLines: 2, salvagedRecords: 3, lostFragments: 1, headerRebuilt: true, repaired: false });
    expect(await fs.readFile(file, "utf8")).toBe(damaged);

    const result = await store.repair({ sessionId: "s" });
    expect(result.repaired).toBe(true);
    const [header, ...rest] = (await fs.readFile(file, "utf8")).split("\n");
    expect(JSON.parse(header!)).toMatchObject({ type: "session", id: "s", timestamp: new Date(1_000).toISOString() });
    expect(rest).toEqual([line("a"), line("b"), line("c"), line("d"), ""]);
    expect((await fs.stat(file)).mode & 0o777).toBe(0o600);

    const quarantine = await fs.readFile(result.quarantineFile!, "utf8");
    expect(JSON.parse(quarantine)).toMatchObject({ line: 2 });
    expect(quarantine).not.toContain(key);
    expect((await fs.stat(result.quarantineFile!)).mode & 0o777).toBe(0o600);

    expect(await store.repair({ sessionId: "s" })).toMatchObject({ corruptLines: 0, repaired: false });
    expect((await fs.readdir(path.dirname(file))).sort()).toEqual(["t.jsonl", "t.jsonl.corrupt.jsonl"]);
    expect(await new JsonlTranscriptStore(`${file}.missing`).repair()).toMatchObject({ records: 0, repaired: false });
  });

  it("concurrent appends from separate store instances survive a repair", async () => {
    const file = path.join(await makeTempDir(), "t.jsonl");
    await fs.writeFile(file, `${HEADER}\n${line("a").slice(0, 25)}`);
    const append = (i: number) =>
      new JsonlTranscriptStore(file).appendMessage({ role: "user", content: `m${i}`, messageId: `m${i}` });
    await Promise.all([
      ...Array.from({ length: 10 }, (_, i) => append(i)),
      new JsonlTranscriptStore(file).repair(),
      ...Array.from({ length: 10 }, (_, i) => append(i + 10)),
    ]);
    const messages = await new JsonlTranscriptStore(file).readMessages();
    expect(messages.map((r) => r.id)).toEqual(Array.from({ length: 20 }, (_, i) => `m${i}`));
  });
});

describe("transcript.repair RPC", () => {
  it("keeps a damaged session readable, publishes once, and repairs on request", async () => {
    const runtime = new StandaloneOperatorRuntime({ rootDir: await makeTempDir() });
    const server = new OperatorControlPlaneServer({ runtime });
    const healthy = await runtime.startSession({});
    const session = await runtime.startSession({});
    await fs.appendFile(session.transcriptFile!, line("torn", "private words").slice(0, 60));
    await runtime.recordTurn({ sessionId: session.id, userText: "hi", assistantText: "hello" });

    for (let i = 0; i < 2; i += 1) {
      const read = await server.handle({ method: "transcript.get", params: { sessionId: session.id } });
      expect(read.ok && read.result).toHaveLength(3);
    }
    expect(await runtime.getLatestAssistantText(session.id)).toBe("hello");
    const corrupt = runtime.events.snapshot((e) => e.type === "session.transcript-corrupt");
    expect(corrupt).toHaveLength(1);
    expect(corrupt[0]!.payload).toMatchObject({ sessionId: session.id, lostFragments: 1 });
    expect(JSON.stringify(corrupt)).not.toContain("private");

    const missing = await server.handle({ method: "transcript.repair", params: { sessionId: "nope" } });
    expect(missing.ok).toBe(false);
    const dry = await server.handle({ method: "transcript.repair", params: { dryRun: true } });
    expect(dry.ok && dry.result).toMatchObject({ sessions: 2, damaged: 1, repaired: 0, dryRun: true });
    const fixed = await server.handle({ method: "transcript.repair", params: {} });
    expect(fixed.ok && fixed.result).toMatchObject({ sessions: 2, damaged: 1, repaired: 1, lostFragments: 1 });
    if (fixed.ok) expect(fixed.result.files.map((f) => f.sessionId)).toEqual([session.id]);
    expect(runtime.events.snapshot((e) => e.type === "session.transcript-repaired")).toHaveLength(1);

    const again = await server.handle({ method: "transcript.repair", params: { sessionId: healthy.id } });
    expect(again.ok && again.result).toMatchObject({ sessions: 1, damaged: 0, files: [] });
  });
});
