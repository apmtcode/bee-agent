import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { OperatorControlPlaneServer } from "../control-plane/server.js";
import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import { defaultCapturePolicy } from "../capture/trajectory.js";
import { FileAuditSink, MemoryAuditSink } from "./audit.js";
import { FileAuditHeadAnchor } from "./audit-guard.js";
import { MovementControlService, type MovementControlServiceOptions } from "./control.js";
import { MovementRecordingManager } from "./recording-session.js";
import { RecordingActuator, type InputActuator } from "./replay.js";
import { SimulatedInputEventSource, synthesizeDrag, type RawInputEvent } from "./source.js";
import { FileMovementDatasetStore } from "./store.js";

const flush = () => new Promise((resolve) => setTimeout(resolve, 5));

function drags(count: number): RawInputEvent[] {
  const events: RawInputEvent[] = [{ type: "window.focus", t: 0, appId: "com.apple.finder", title: "Finder" } as RawInputEvent];
  let t = 100;
  for (let i = 0; i < count; i += 1) {
    events.push(
      ...synthesizeDrag({
        from: { x: 100 + (i % 3) * 30, y: 100 + i * 25 },
        to: { x: 600 - (i % 4) * 40, y: 300 + i * 15 },
        seed: 1 + i,
        startT: t,
        durationMs: 350 + (i % 5) * 40,
      }),
    );
    t += 1500;
  }
  return events;
}

describe("movement audit: chain-verified live replay + audit RPCs", () => {
  let root: string;
  let runtime: StandaloneOperatorRuntime;
  let store: FileMovementDatasetStore;
  let sink: FileAuditSink;
  let anchor: FileAuditHeadAnchor;
  let actuator: RecordingActuator;
  let built: number;

  beforeEach(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-audit-"));
    runtime = new StandaloneOperatorRuntime({ rootDir: path.join(root, "operator") });
    store = new FileMovementDatasetStore({
      rootDir: path.join(root, "movement"),
      consent: runtime.captureConsents,
      policy: () => ({ ...defaultCapturePolicy(), allowTrainingExport: true }),
    });
    sink = new FileAuditSink(path.join(root, "movement"));
    anchor = new FileAuditHeadAnchor(path.join(root, "config", "anchors", "movement-audit-head.json"));
    actuator = new RecordingActuator();
    built = 0;
  });

  afterEach(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  function makeServer(extra: Partial<MovementControlServiceOptions> = {}) {
    let n = 0;
    const movement = new MovementControlService({
      store,
      manager: new MovementRecordingManager({ store, idFactory: () => `rec-${++n}` }),
      sources: { simulated: () => new SimulatedInputEventSource(drags(8)) },
      actuators: {
        os: (): InputActuator => {
          built += 1;
          return actuator;
        },
      },
      allowLiveActuation: true,
      auditSink: sink,
      auditAnchor: anchor,
      installSignalGuard: false,
      ...extra,
    });
    return new OperatorControlPlaneServer({ runtime, movement });
  }

  async function recordAndTrain(server: OperatorControlPlaneServer) {
    await runtime.createCaptureConsent({ tier: "app", purpose: "learn" });
    await server.handle({ method: "movement.record.start", params: { label: "desk" } });
    await flush();
    await server.handle({ method: "movement.record.stop", params: { id: "rec-1" } });
    const trained = await server.handle({ method: "movement.train", params: { name: "desk", folds: 4 } });
    expect(trained.ok).toBe(true);
  }

  const live = { model: "desk", label: "desk/drag", start: { x: 120, y: 150 }, end: { x: 560, y: 340 }, actuator: "os", live: true, speed: 2 };

  it("anchors the head after each live replay and verifies the chain before the next", async () => {
    const server = makeServer();
    await recordAndTrain(server);

    const first = await server.handle({ method: "movement.replay", params: live });
    expect(first.ok ? "" : first.error.message).toBe("");
    if (!first.ok) return;
    const head1 = await sink.head();
    expect(first.result.audit).toMatchObject({
      path: sink.currentPath(),
      head: head1,
      anchor: { head: head1, file: path.basename(sink.currentPath()) },
      preflight: { lines: 0, anchored: false },
    });
    expect((await anchor.load())?.head).toBe(head1);
    expect(first.result.message).toMatch(/audit chain verified\.$/);

    const second = await server.handle({ method: "movement.replay", params: live });
    expect(second.ok).toBe(true);
    if (!second.ok) return;
    expect(second.result.audit?.preflight).toMatchObject({ anchored: true, unanchoredLines: 0 });
    expect(second.result.audit?.preflight?.lines).toBeGreaterThan(0);
    expect(second.result.audit?.head).not.toBe(head1);

    const verify = await server.handle({ method: "movement.audit.verify" });
    expect(verify).toMatchObject({ ok: true, result: { ok: true, anchored: true, unanchoredLines: 0 } });
  });

  it("refuses live actuation after tail truncation, before the OS actuator is built", async () => {
    const server = makeServer();
    await recordAndTrain(server);
    expect((await server.handle({ method: "movement.replay", params: live })).ok).toBe(true);
    expect(built).toBe(1);
    actuator.performed.length = 0;

    // Erase the last few lines: still a valid chain, but the anchored line is gone.
    const file = sink.currentPath();
    const lines = (await fs.promises.readFile(file, "utf8")).trim().split("\n");
    await fs.promises.writeFile(file, `${lines.slice(0, -3).join("\n")}\n`);

    const res = await server.handle({ method: "movement.replay", params: live });
    expect(res).toMatchObject({ ok: false, error: { code: "INVALID_REQUEST" } });
    if (res.ok) return;
    expect(res.error.message).toMatch(/^refusing live actuation: anchored audit line .* is missing/);
    expect(built).toBe(1);
    expect(actuator.performed).toHaveLength(0);

    const verify = await server.handle({ method: "movement.audit.verify" });
    expect(verify).toMatchObject({ ok: true, result: { ok: false, reason: "anchor-unreachable" } });

    // The live slot was released: dry-run and (after repair) live still work.
    expect((await server.handle({ method: "movement.replay", params: { ...live, actuator: "dry-run", live: false } })).ok).toBe(true);
  });

  it("refuses live actuation after a mid-chain edit even without an anchor", async () => {
    const server = makeServer({ auditAnchor: undefined });
    await recordAndTrain(server);
    expect((await server.handle({ method: "movement.replay", params: live })).ok).toBe(true);
    const file = sink.currentPath();
    const text = await fs.promises.readFile(file, "utf8");
    await fs.promises.writeFile(file, text.replace('"seq":1,', '"seq":101,'));
    const res = await server.handle({ method: "movement.replay", params: live });
    expect(res.ok ? "" : res.error.message).toMatch(/^refusing live actuation: audit chain broken in .* at line 2 \(prev-mismatch\)/);
  });

  it("can opt out of pre-flight verification, and memory sinks skip it", async () => {
    const optOut = makeServer({ verifyAuditBeforeLive: false });
    await recordAndTrain(optOut);
    expect((await optOut.handle({ method: "movement.replay", params: live })).ok).toBe(true);
    await fs.promises.writeFile(sink.currentPath(), "tampered\n");
    const res = await optOut.handle({ method: "movement.replay", params: live });
    expect(res.ok).toBe(true);
    if (res.ok) expect(res.result.audit?.preflight).toBeUndefined();

    const memory = makeServer({ auditSink: new MemoryAuditSink() });
    const replay = await memory.handle({ method: "movement.replay", params: live });
    expect(replay.ok).toBe(true);
    if (replay.ok) expect(replay.result.audit).toBeUndefined();
    await expect(memory.handle({ method: "movement.audit.verify" })).resolves.toMatchObject({
      ok: false,
      error: { message: "no file-backed audit sink is configured" },
    });
  });

  it("reports an anchor save failure without masking the replay result", async () => {
    const failing = { load: async () => undefined, save: async () => Promise.reject(new Error("disk full")) };
    const server = makeServer({ auditAnchor: failing });
    await recordAndTrain(server);
    const res = await server.handle({ method: "movement.replay", params: live });
    expect(res.ok).toBe(true);
    if (!res.ok) return;
    expect(res.result.audit).toMatchObject({ anchorError: "disk full" });
    expect(res.result.audit?.anchor).toBeUndefined();
    expect(res.result.message).toMatch(/audit anchor NOT saved \(disk full\)\.$/);
  });

  it("allows only one live replay at a time, including during pre-flight", async () => {
    const server = makeServer();
    await recordAndTrain(server);
    const [a, b] = await Promise.all([
      server.handle({ method: "movement.replay", params: live }),
      server.handle({ method: "movement.replay", params: live }),
    ]);
    const messages = [a, b].map((r) => (r.ok ? "ok" : r.error.message)).sort();
    expect(messages).toEqual(["a live movement replay is already running", "ok"]);
    expect(built).toBe(1);
  });

  it("movement.audit.tail returns the newest records with filters and validation", async () => {
    const server = makeServer();
    await recordAndTrain(server);
    const replay = await server.handle({ method: "movement.replay", params: live });
    expect(replay.ok).toBe(true);
    if (!replay.ok) return;

    const tail = await server.handle({ method: "movement.audit.tail", params: { limit: 3 } });
    expect(tail.ok).toBe(true);
    if (!tail.ok) return;
    expect(tail.result.records).toHaveLength(3);
    expect(tail.result.truncated).toBe(true);
    expect(tail.result.records.at(-1)).toMatchObject({ kind: "forwarded", file: path.basename(sink.currentPath()) });

    const forwarded = await server.handle({ method: "movement.audit.tail", params: { kind: "forwarded", limit: 1000 } });
    expect(forwarded.ok && forwarded.result.records.length).toBe(replay.result.replay.performed);
    const byEpisode = await server.handle({ method: "movement.audit.tail", params: { episode: "nope" } });
    expect(byEpisode.ok && byEpisode.result.records).toEqual([]);

    await expect(server.handle({ method: "movement.audit.tail", params: { kind: "boom" } })).resolves.toMatchObject({
      ok: false,
      error: { message: /^kind must be one of: forwarded/ },
    });
    await expect(server.handle({ method: "movement.audit.tail", params: { limit: 1.5 } })).resolves.toMatchObject({
      ok: false,
      error: { message: "limit must be a positive integer" },
    });
  });
});
