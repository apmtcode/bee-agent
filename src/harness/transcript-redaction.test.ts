import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { JsonlTranscriptStore, redactTranscriptMessage, type TranscriptRedactionEvent } from "./transcript-store.js";
import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import { OperatorControlPlaneServer } from "../control-plane/server.js";
import { resolveOperatorCliExecutionConfig } from "../cli/config.js";

const tempDirs: string[] = [];
async function makeTempDir(): Promise<string> {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), "bee-transcript-redact-"));
  tempDirs.push(dir);
  return dir;
}
afterEach(async () => {
  await Promise.all(tempDirs.splice(0).map((dir) => fs.rm(dir, { recursive: true, force: true })));
});

// Built at runtime so the fixture itself never looks like a committed secret.
const KEY = ["sk", "ant", "api03", "A".repeat(40)].join("-");
const GH = `ghp_${"b".repeat(36)}`;

describe("transcript redaction", () => {
  it("masks secrets in content and metadata before they reach disk, with a kind-count marker", async () => {
    const file = path.join(await makeTempDir(), "t.jsonl");
    const events: TranscriptRedactionEvent[] = [];
    const store = new JsonlTranscriptStore(file, { onRedacted: (e) => events.push(e) });
    await store.ensureHeader({ sessionId: "s1" });
    const id = await store.appendMessage({
      role: "user",
      content: `use ${KEY} and ${GH} please`,
      metadata: { apiKey: "hunter2-long-secret-value", note: "fine" },
    });
    await store.appendMessage({ role: "assistant", content: "no secrets here" });

    const raw = await fs.readFile(file, "utf8");
    expect(raw).not.toContain(KEY);
    expect(raw).not.toContain(GH);
    expect(raw).not.toContain("hunter2-long-secret-value");

    const [first, second] = await store.readMessages();
    expect(first!.message.redacted?.kinds["prefixed-token"]).toBe(2);
    expect(first!.message.redacted?.metadata).toBe(true);
    expect(first!.message.metadata?.note).toBe("fine");
    expect(first!.message.content).toContain("please");
    expect(second!.message.redacted).toBeUndefined();
    expect(second!.message.content).toBe("no secrets here");

    expect(events).toHaveLength(1);
    expect(events[0]).toMatchObject({ messageId: id, role: "user", metadata: true });
    // Events carry counts only — never the value.
    expect(JSON.stringify(events)).not.toContain(KEY);
  });

  it("redact: false writes verbatim; a throwing observer never breaks the write", async () => {
    const dir = await makeTempDir();
    const verbatim = new JsonlTranscriptStore(path.join(dir, "a.jsonl"), { redact: false });
    await verbatim.appendMessage({ role: "user", content: KEY });
    expect(await fs.readFile(path.join(dir, "a.jsonl"), "utf8")).toContain(KEY);

    const throwing = new JsonlTranscriptStore(path.join(dir, "b.jsonl"), {
      onRedacted: () => {
        throw new Error("observer boom");
      },
    });
    await expect(throwing.appendMessage({ role: "user", content: KEY })).resolves.toBeTypeOf("string");
    expect(await fs.readFile(path.join(dir, "b.jsonl"), "utf8")).not.toContain(KEY);
  });

  it("redactTranscriptMessage returns inputs untouched when clean", () => {
    const metadata = { a: 1 };
    const result = redactTranscriptMessage("hello", metadata);
    expect(result).toEqual({ content: "hello", metadata });
    expect(result.marker).toBeUndefined();
  });

  it("scrub() retroactively masks old transcripts atomically, preserves bad lines and is idempotent", async () => {
    const dir = await makeTempDir();
    const file = path.join(dir, "old.jsonl");
    const legacy = new JsonlTranscriptStore(file, { redact: false });
    await legacy.ensureHeader({ sessionId: "s-old" });
    await legacy.appendMessage({ role: "user", content: `token ${KEY}`, messageId: "m1" });
    await legacy.appendMessage({ role: "assistant", content: "ok", messageId: "m2" });
    await fs.appendFile(file, `not json ${GH}\n`, "utf8");

    const result = await new JsonlTranscriptStore(file).scrub();
    expect(result).toMatchObject({ scanned: 2, redacted: 1, skippedLines: 1, rewritten: true });
    expect(result.kinds["prefixed-token"]).toBe(1);

    const raw = await fs.readFile(file, "utf8");
    expect(raw).not.toContain(KEY);
    expect(raw).not.toContain(GH);
    expect(raw).toContain("not json");
    expect((await fs.stat(file)).mode & 0o777).toBe(0o600);
    expect((await fs.readdir(dir)).filter((f) => f.endsWith(".tmp"))).toHaveLength(0);

    const records = raw
      .split("\n")
      .filter((line) => line.startsWith("{"))
      .map((line) => JSON.parse(line) as Record<string, unknown>);
    expect(records[0]).toMatchObject({ type: "session", id: "s-old" });
    expect(records.filter((r) => "message" in r).map((r) => r.id)).toEqual(["m1", "m2"]);

    const again = await new JsonlTranscriptStore(file).scrub();
    expect(again).toMatchObject({ redacted: 0, rewritten: false });
    expect(await new JsonlTranscriptStore(path.join(dir, "missing.jsonl")).scrub()).toMatchObject({ scanned: 0, rewritten: false });
  });
});

describe("runtime transcript redaction", () => {
  it("recordTurn redacts by default and publishes security.transcript-redacted (counts only)", async () => {
    const runtime = new StandaloneOperatorRuntime({ rootDir: await makeTempDir() });
    const session = await runtime.startSession({});
    await runtime.recordTurn({ sessionId: session.id, userText: `my key is ${KEY}`, assistantText: "noted" });

    const transcript = await runtime.getTranscript(session.id);
    expect(JSON.stringify(transcript)).not.toContain(KEY);
    const events = runtime.events.snapshot((e) => e.type === "security.transcript-redacted");
    expect(events).toHaveLength(1);
    expect(events[0]!.payload).toMatchObject({ sessionId: session.id, role: "user" });
    expect(JSON.stringify(events)).not.toContain(KEY);
  });

  it("security.redactTranscripts: false opts out; security.transcripts.scrub cleans up afterwards", async () => {
    const config = resolveOperatorCliExecutionConfig({ security: { redactTranscripts: false } });
    expect(config.redactTranscripts).toBe(false);
    expect(resolveOperatorCliExecutionConfig({}).redactTranscripts).toBeUndefined();

    const runtime = new StandaloneOperatorRuntime({ rootDir: await makeTempDir(), executionConfig: config });
    const session = await runtime.startSession({});
    await runtime.recordTurn({ sessionId: session.id, userText: `my key is ${KEY}`, assistantText: "noted" });
    expect(JSON.stringify(await runtime.getTranscript(session.id))).toContain(KEY);

    const server = new OperatorControlPlaneServer({ runtime });
    const missing = await server.handle({ method: "security.transcripts.scrub", params: { sessionId: "nope" } });
    expect(missing.ok).toBe(false);

    const scrubbed = await server.handle({ method: "security.transcripts.scrub", params: {} });
    expect(scrubbed.ok).toBe(true);
    if (!scrubbed.ok) return;
    expect(scrubbed.result).toMatchObject({ sessions: 1, redacted: 1, rewrittenFiles: 1 });
    expect(scrubbed.result.files[0]!.sessionId).toBe(session.id);
    expect(JSON.stringify(await runtime.getTranscript(session.id))).not.toContain(KEY);
    const retro = runtime.events.snapshot((e) => e.type === "security.transcript-redacted");
    expect(retro[0]!.payload).toMatchObject({ sessionId: session.id, retroactive: true });

    const second = await server.handle({ method: "security.transcripts.scrub", params: { sessionId: session.id } });
    expect(second.ok && second.result.rewrittenFiles).toBe(0);
  });
});
