import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import {
  FileBackgroundTaskStore,
  type BackgroundOutputRedactionEvent,
  type BackgroundTaskExecutionState,
  type BackgroundTaskRecord,
} from "./background-tasks.js";
import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import { OperatorControlPlaneServer } from "../control-plane/server.js";
import { resolveOperatorCliExecutionConfig } from "../cli/config.js";

const tempDirs: string[] = [];
async function makeTempDir(): Promise<string> {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), "bee-bg-redact-"));
  tempDirs.push(dir);
  return dir;
}
afterEach(async () => {
  await Promise.all(tempDirs.splice(0).map((dir) => fs.rm(dir, { recursive: true, force: true })));
});

// Built at runtime so the fixture itself never looks like a committed secret.
const KEY = ["sk", "ant", "api03", "A".repeat(40)].join("-");
const GH = `ghp_${"b".repeat(36)}`;

function makeStore(rootDir: string, alive: { value: boolean }) {
  return new FileBackgroundTaskStore(
    path.join(rootDir, "background-tasks.json"),
    () => ({ pid: 4242, unref() {} }),
    () => alive.value,
  );
}

async function writeRawOutput(rootDir: string, task: BackgroundTaskRecord, content: string): Promise<string> {
  const file = path.join(rootDir, task.execution.outputFile);
  await fs.mkdir(path.dirname(file), { recursive: true });
  await fs.writeFile(file, content, "utf8");
  return file;
}

function terminalState(task: BackgroundTaskRecord, status: "completed" | "failed"): BackgroundTaskExecutionState {
  const ts = new Date().toISOString();
  return {
    version: 1,
    taskId: task.id,
    kind: task.kind,
    status,
    pid: 4242,
    startedAt: ts,
    updatedAt: ts,
    completedAt: ts,
    exitCode: status === "completed" ? 0 : 2,
    outputFile: task.execution.outputFile,
    cwd: task.cwd,
    command: task.command,
  };
}

describe("background task output redaction", () => {
  it("masks secrets on read even while the task runs, without touching the live file", async () => {
    const rootDir = await makeTempDir();
    const alive = { value: true };
    const store = makeStore(rootDir, alive);
    const task = await store.start({ title: "leaky", command: "env", cwd: rootDir });
    const file = await writeRawOutput(rootDir, task, `starting\nTOKEN ${KEY}\nok\n`);

    const output = await store.getOutput(task.id);
    expect(output).not.toContain(KEY);
    expect(output!.split("\n")).toHaveLength(3);
    expect(output).toContain("ok");

    // A running task's file is never rewritten (the shell still holds its fd).
    const scrub = await store.executionService.scrubOutput((await store.get(task.id))!);
    expect(scrub).toMatchObject({ skipped: "running", rewritten: false });
    expect(await fs.readFile(file, "utf8")).toContain(KEY);
  });

  it("writeOutput masks before disk and reports kinds/counts only", async () => {
    const rootDir = await makeTempDir();
    const store = makeStore(rootDir, { value: true });
    const events: BackgroundOutputRedactionEvent[] = [];
    store.executionService.setOutputRedaction(true, (e) => events.push(e));
    const task = await store.start({ title: "t", command: "true", cwd: rootDir });
    await store.executionService.writeOutput(task, `a ${KEY}\nb ${GH}\n`);

    const file = path.join(rootDir, task.execution.outputFile);
    const raw = await fs.readFile(file, "utf8");
    expect(raw).not.toContain(KEY);
    expect(raw).not.toContain(GH);
    expect((await fs.stat(file)).mode & 0o777).toBe(0o600);
    expect(events).toHaveLength(1);
    expect(events[0]).toMatchObject({ taskId: task.id, phase: "write", redacted: 2 });
    expect(JSON.stringify(events)).not.toContain(KEY);
  });

  it("scrubs output at rest when sync observes the task finished, once", async () => {
    const rootDir = await makeTempDir();
    const alive = { value: true };
    const store = makeStore(rootDir, alive);
    const events: BackgroundOutputRedactionEvent[] = [];
    store.executionService.setOutputRedaction(true, (e) => events.push(e));
    const task = await store.start({ title: "t", command: "env", cwd: rootDir });
    const file = await writeRawOutput(rootDir, task, `starting\nGITHUB_TOKEN=${GH}\n`);

    alive.value = false;
    await store.executionService.writeState(task, terminalState(task, "completed"));
    const synced = await store.sync(task.id);
    expect(synced?.status).toBe("completed");

    const raw = await fs.readFile(file, "utf8");
    expect(raw).not.toContain(GH);
    expect(raw).toContain("starting");
    expect((await fs.stat(file)).mode & 0o777).toBe(0o600);
    expect(events.map((e) => e.phase)).toEqual(["scrub"]);

    // Idempotent: a second sync is unchanged and does not re-scrub.
    await store.sync(task.id);
    expect(events).toHaveLength(1);
    expect(await store.scrubOutputs({ taskId: task.id })).toMatchObject({ rewrittenFiles: 0, tasks: 1 });
  });

  it("redaction off leaves output raw; scrub reports disabled", async () => {
    const rootDir = await makeTempDir();
    const alive = { value: false };
    const store = makeStore(rootDir, alive);
    store.executionService.setOutputRedaction(false);
    const task = await store.start({ title: "t", command: "env", cwd: rootDir });
    const file = await writeRawOutput(rootDir, task, `k=${KEY}\n`);
    await store.executionService.writeState(task, terminalState(task, "failed"));
    await store.sync(task.id);

    expect(await store.getOutput(task.id)).toContain(KEY);
    expect(await fs.readFile(file, "utf8")).toContain(KEY);
    const scrub = await store.executionService.scrubOutput((await store.get(task.id))!);
    expect(scrub.skipped).toBe("disabled");
  });

  it("throwing observers never break output handling", async () => {
    const rootDir = await makeTempDir();
    const store = makeStore(rootDir, { value: true });
    store.executionService.setOutputRedaction(true, () => {
      throw new Error("observer boom");
    });
    const task = await store.start({ title: "t", command: "true", cwd: rootDir });
    await expect(store.executionService.writeOutput(task, `x ${KEY}`)).resolves.toBeUndefined();
  });
});

describe("runtime background output redaction", () => {
  it("security.redactBackgroundOutput parses; security.background.scrub cleans legacy output and publishes counts", async () => {
    expect(resolveOperatorCliExecutionConfig({ security: { redactBackgroundOutput: false } }).redactBackgroundOutput).toBe(false);
    expect(resolveOperatorCliExecutionConfig({}).redactBackgroundOutput).toBeUndefined();

    const rootDir = await makeTempDir();
    const alive = { value: true };
    const runtime = new StandaloneOperatorRuntime({
      rootDir,
      executionConfig: resolveOperatorCliExecutionConfig({ security: { redactBackgroundOutput: false } }),
      backgroundTaskSpawnProcess: () => ({ pid: 4242, unref() {} }),
      backgroundTaskIsProcessRunning: () => alive.value,
    });
    const task = await runtime.startBackgroundTask({ title: "legacy", command: "env", cwd: rootDir });
    const file = path.join(rootDir, task.execution.outputFile);
    await fs.mkdir(path.dirname(file), { recursive: true });
    await fs.writeFile(file, `KEY=${KEY}\n`, "utf8");
    alive.value = false;
    await runtime.backgroundTasks.executionService.writeState(task, terminalState(task, "completed"));
    await runtime.backgroundTasks.sync(task.id);
    expect(await fs.readFile(file, "utf8")).toContain(KEY); // opted out: left raw

    // Re-enable (config reload), then scrub retroactively over RPC.
    runtime.setExecutionConfig(resolveOperatorCliExecutionConfig({}));
    const server = new OperatorControlPlaneServer({ runtime });
    const missing = await server.handle({ method: "security.background.scrub", params: { taskId: "nope" } });
    expect(missing.ok).toBe(false);
    const scrubbed = await server.handle({ method: "security.background.scrub", params: {} });
    expect(scrubbed.ok).toBe(true);
    if (!scrubbed.ok) return;
    expect(scrubbed.result).toMatchObject({ tasks: 1, rewrittenFiles: 1, redacted: 1, skippedRunning: 0 });
    expect(await fs.readFile(file, "utf8")).not.toContain(KEY);
    const events = runtime.events.snapshot((e) => e.type === "security.background-output-redacted");
    expect(events).toHaveLength(1);
    expect(events[0]!.payload).toMatchObject({ taskId: task.id, phase: "scrub" });
    expect(JSON.stringify(events)).not.toContain(KEY);
  });

  it("recordTurn masks secrets in the trajectory, memory summary and skill candidate", async () => {
    const runtime = new StandaloneOperatorRuntime({ rootDir: await makeTempDir() });
    const session = await runtime.startSession({});
    const { trajectory, skillCandidate } = await runtime.recordTurn({
      sessionId: session.id,
      userText: `deploy with ${KEY}`,
      assistantText: `done, I exported GITHUB_TOKEN=${GH} for the long-running workflow`,
    });
    const serialized = JSON.stringify({ trajectory, skillCandidate });
    expect(serialized).not.toContain(KEY);
    expect(serialized).not.toContain(GH);
    expect(trajectory.observations[0]!.summary).toContain("deploy with");
    expect(skillCandidate?.summary).toContain("long-running workflow");
  });

  it("security.redactTranscripts: false keeps recordTurn data verbatim", async () => {
    const runtime = new StandaloneOperatorRuntime({
      rootDir: await makeTempDir(),
      executionConfig: resolveOperatorCliExecutionConfig({ security: { redactTranscripts: false } }),
    });
    const session = await runtime.startSession({});
    const { trajectory } = await runtime.recordTurn({ sessionId: session.id, userText: `k ${KEY}`, assistantText: "ok" });
    expect(trajectory.observations[0]!.summary).toContain(KEY);
  });
});
