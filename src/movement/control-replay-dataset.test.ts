import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { OperatorControlPlaneServer } from "../control-plane/server.js";
import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import { defaultCapturePolicy } from "../capture/trajectory.js";
import { MemoryAuditSink } from "./audit.js";
import { MovementControlService, type MovementControlServiceOptions, type MovementReplaySummary } from "./control.js";
import type { MovementEvent } from "./events.js";
import { MovementRecordingManager } from "./recording-session.js";
import { RecordingActuator } from "./replay.js";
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

describe("movement.replay from a stored demonstration", () => {
  let root: string;
  let runtime: StandaloneOperatorRuntime;
  let store: FileMovementDatasetStore;

  beforeEach(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-replay-ds-"));
    runtime = new StandaloneOperatorRuntime({ rootDir: path.join(root, "operator") });
    store = new FileMovementDatasetStore({
      rootDir: path.join(root, "movement"),
      consent: runtime.captureConsents,
      policy: () => ({ ...defaultCapturePolicy(), allowTrainingExport: true }),
    });
  });

  afterEach(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  function makeServer(extra: Partial<MovementControlServiceOptions> = {}, count = 8) {
    let n = 0;
    const movement = new MovementControlService({
      store,
      manager: new MovementRecordingManager({ store, idFactory: () => `rec-${++n}` }),
      sources: { simulated: () => new SimulatedInputEventSource(drags(count)) },
      ...extra,
    });
    return new OperatorControlPlaneServer({ runtime, movement });
  }

  async function record(server: OperatorControlPlaneServer) {
    const grant = await runtime.createCaptureConsent({ tier: "app", purpose: "learn" });
    await server.handle({ method: "movement.record.start", params: { label: "desk" } });
    await flush();
    await server.handle({ method: "movement.record.stop", params: { id: "rec-1" } });
    return grant;
  }

  const replay = (server: OperatorControlPlaneServer, params: Record<string, unknown>) =>
    server.handle({ method: "movement.replay", params: { dataset: "desk/drag", ...params } });

  it("dry-runs a recorded demonstration verbatim, gated by a leave-one-out profile", async () => {
    const server = makeServer();
    await record(server);
    const episodes = await store.readEpisodes("desk/drag");
    expect(episodes.length).toBeGreaterThanOrEqual(4);

    const res = await replay(server, { episode: 2 });
    expect(res.ok ? "" : res.error.message).toBe("");
    if (!res.ok) return;
    const summary = res.result as MovementReplaySummary;
    expect(summary).toMatchObject({
      model: "desk/drag",
      kind: "demonstration",
      label: "desk/drag",
      dryRun: true,
      source: { kind: "dataset", dataset: "desk/drag", episodeId: episodes[2]!.id, index: 2, gate: "leave-one-out" },
      plausibility: { plausible: true },
    });
    expect(summary.plausibility.skipped).toBeUndefined();
    // Verbatim: the performed pointer path is exactly the recording's.
    const recorded = episodes[2]!.events.filter((e) => e.type.startsWith("pointer."));
    const performed = (summary.performed as MovementEvent[]).filter((e) => e.type.startsWith("pointer."));
    expect(performed.length).toBe(recorded.length);
    expect(performed.map((e) => ("x" in e ? [e.x, e.y] : []))).toEqual(recorded.map((e) => ("x" in e ? [e.x, e.y] : [])));
    expect(summary.message).toMatch(/^demonstration desk\/drag#2 dry-run \[strict\]: \d+ events/);
  });

  it("addresses episodes by negative index (from the end) and by id", async () => {
    const server = makeServer();
    await record(server);
    const episodes = await store.readEpisodes("desk/drag");
    const last = await replay(server, { episode: -1 });
    expect(last.ok && (last.result as MovementReplaySummary).source).toMatchObject({ index: episodes.length - 1 });
    const byId = await replay(server, { episode: episodes[1]!.id });
    expect(byId.ok && (byId.result as MovementReplaySummary).source).toMatchObject({ index: 1, episodeId: episodes[1]!.id });
  });

  it("uses a trained model's profile when model is given", async () => {
    const server = makeServer();
    await record(server);
    await server.handle({ method: "movement.train", params: { name: "desk", folds: 4 } });
    const res = await replay(server, { episode: 0, model: "desk" });
    expect(res.ok && (res.result as MovementReplaySummary).source).toMatchObject({ gate: "model-profile" });
    const missing = await replay(server, { episode: 0, model: "ghost" });
    expect(missing).toMatchObject({ ok: false, error: { message: "no plausibility profile for model ghost; run movement.train first" } });
  });

  it("allows skipPlausibility only for stored demonstrations, and requires it when too few others exist", async () => {
    const server = makeServer({}, 3);
    await record(server);
    const episodes = await store.readEpisodes("desk/drag");
    expect(episodes.length).toBe(3); // leave-one-out leaves 2 < 3 required demonstrations
    const gated = await replay(server, { episode: 0 });
    expect(gated).toMatchObject({ ok: false, error: { code: "INVALID_REQUEST" } });
    if (!gated.ok) expect(gated.error.message).toMatch(/too few other demonstrations of desk\/drag/);

    const skipped = await replay(server, { episode: 0, skipPlausibility: true });
    expect(skipped.ok ? "" : skipped.error.message).toBe("");
    if (!skipped.ok) return;
    const summary = skipped.result as MovementReplaySummary;
    expect(summary.source).toMatchObject({ gate: "skipped" });
    expect(summary.plausibility).toEqual({ plausible: true, skipped: true });
    expect(summary.message).toContain("plausibility gate skipped (verbatim recording)");

    const generated = await server.handle({
      method: "movement.replay",
      params: { model: "desk", label: "desk/drag", skipPlausibility: true },
    });
    expect(generated).toMatchObject({ ok: false, error: { code: "INVALID_REQUEST" } });
    if (!generated.ok) expect(generated.error.message).toMatch(/^skipPlausibility is only allowed when replaying a stored human demonstration/);
  });

  it("validates the dataset reference", async () => {
    const server = makeServer();
    await record(server);
    const bad = async (params: Record<string, unknown>, code: string, message: string | RegExp) => {
      const res = await server.handle({ method: "movement.replay", params });
      expect(res).toMatchObject({ ok: false, error: { code } });
      if (!res.ok) expect(res.error.message).toMatch(message);
    };
    await bad({ dataset: "desk/drag" }, "INVALID_REQUEST", "dataset replay requires episode (index or id)");
    await bad({ dataset: "desk/drag", episode: 1.5 }, "INVALID_REQUEST", /episode must be an integer index/);
    await bad({ dataset: "desk/drag", episode: 0, label: "desk/drag" }, "INVALID_REQUEST", /label does not apply to dataset replay/);
    await bad({ dataset: "desk/drag", episode: 0, end: { x: 1, y: 1 } }, "INVALID_REQUEST", /end does not apply/);
    await bad({ dataset: "desk/drag", episode: 99 }, "NOT_FOUND", /episode index 99 out of range for desk\/drag/);
    await bad({ dataset: "desk/drag", episode: "nope" }, "NOT_FOUND", "no episode nope in desk/drag");
    await bad({ dataset: "nothing", episode: 0 }, "NOT_FOUND", "no movement dataset: nothing");
    await bad({ model: "desk", label: "desk/drag", episode: 0 }, "INVALID_REQUEST", "episode requires dataset (the demonstration's label)");
  });

  it("refuses to replay a demonstration whose consent grant is no longer active", async () => {
    const os = new RecordingActuator();
    const server = makeServer({ actuators: { os: () => os }, allowLiveActuation: true, auditSink: new MemoryAuditSink(), installSignalGuard: false });
    const grant = await record(server);
    // Revoke at the consent store only (no purge yet) — replay must still refuse.
    await runtime.captureConsents.revoke(grant.id);
    const res = await replay(server, { episode: 0, actuator: "os", live: true });
    // The server maps CONSENT_REQUIRED to INVALID_REQUEST on the wire.
    expect(res).toMatchObject({ ok: false, error: { code: "INVALID_REQUEST" } });
    if (!res.ok) expect(res.error.message).toMatch(/consent grant that authorized episode .* is no longer active/);
    expect(os.performed).toHaveLength(0);
  });

  it("replays a demonstration live through the audited stack", async () => {
    const os = new RecordingActuator();
    const sink = new MemoryAuditSink();
    const server = makeServer({ actuators: { os: () => os }, allowLiveActuation: true, auditSink: sink, installSignalGuard: false });
    await record(server);
    const res = await replay(server, { episode: 1, actuator: "os", live: true, speed: 2 });
    expect(res.ok ? "" : res.error.message).toBe("");
    if (!res.ok) return;
    const summary = res.result as MovementReplaySummary;
    expect(summary).toMatchObject({ dryRun: false, source: { kind: "dataset", index: 1 } });
    expect(os.performed.length).toBe(summary.replay.performed);
    expect(sink.records.filter((r) => r.kind === "forwarded").length).toBe(summary.replay.performed);
    expect(summary.message).toMatch(/^demonstration desk\/drag#1 LIVE via os/);
  });
});
