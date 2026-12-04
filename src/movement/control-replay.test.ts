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

describe("movement.replay", () => {
  let root: string;
  let runtime: StandaloneOperatorRuntime;
  let store: FileMovementDatasetStore;

  beforeEach(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-replay-"));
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

  function makeServer(extra: Partial<MovementControlServiceOptions> = {}) {
    let n = 0;
    const movement = new MovementControlService({
      store,
      manager: new MovementRecordingManager({ store, idFactory: () => `rec-${++n}` }),
      sources: { simulated: () => new SimulatedInputEventSource(drags(8)) },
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
    return trained;
  }

  const target = { label: "desk/drag", start: { x: 120, y: 150 }, end: { x: 560, y: 340 } };

  it("train saves a plausibility profile that replay uses", async () => {
    const server = makeServer();
    const trained = await recordAndTrain(server);
    if (!trained.ok) return;
    expect(trained.result).toMatchObject({ plausibilityLabels: ["desk/drag"] });
    expect(fs.existsSync(trained.result.plausibilityPath)).toBe(true);
    expect(await store.loadPlausibilityProfile("desk")).toMatchObject({ kind: "movement-plausibility" });
  });

  it("dry-runs a generated gesture through the full safety stack on a virtual clock", async () => {
    const server = makeServer();
    await recordAndTrain(server);
    const startedAt = Date.now();
    const res = await server.handle({ method: "movement.replay", params: { model: "desk", ...target } });
    expect(Date.now() - startedAt).toBeLessThan(2000); // virtual clock: no real sleeping
    expect(res.ok).toBe(true);
    if (!res.ok) return;
    const summary = res.result;
    expect(summary).toMatchObject({ model: "desk", label: "desk/drag", actuator: "dry-run", dryRun: true, profile: "strict" });
    expect(summary.replay.performed).toBeGreaterThan(2);
    expect(summary.replay.sleptMs).toBeGreaterThan(100);
    expect(summary.governor.rejected).toBe(0);
    expect(summary.plausibility.plausible).toBe(true);
    const performed = summary.performed as MovementEvent[];
    expect(performed.length).toBe(summary.replay.performed);
    expect(performed[0]).toMatchObject({ type: "window.focus" });
    expect(performed.find((e) => e.type === "pointer.down")).toMatchObject({ x: 120, y: 150 });
    expect(performed.at(-1)).toMatchObject({ type: "pointer.up" });
    expect(summary.release.reason).toBe("dispose");
    expect(summary.message).toMatch(/^desk\/desk\/drag dry-run \[strict\]: \d+ events over \d+ms/);
  });

  it("refuses to replay before training (no plausibility profile) and for unknown labels/models", async () => {
    const server = makeServer();
    await expect(server.handle({ method: "movement.replay", params: { model: "ghost", label: "x" } })).resolves.toMatchObject({
      ok: false,
      error: { code: "NOT_FOUND" },
    });
    await recordAndTrain(server);
    await fs.promises.rm(store.plausibilityProfilePath("desk"));
    await expect(server.handle({ method: "movement.replay", params: { model: "desk", ...target } })).resolves.toMatchObject({
      ok: false,
      error: { code: "INVALID_REQUEST", message: "no plausibility profile for model desk; run movement.train first" },
    });
  });

  it("vetoes implausible output before anything reaches the actuator", async () => {
    const os = new RecordingActuator();
    const server = makeServer({ actuators: { os: () => os }, allowLiveActuation: true, auditSink: new MemoryAuditSink(), installSignalGuard: false });
    await recordAndTrain(server);
    // A drag 20x longer than any demonstration: kinematically unlike the human.
    const res = await server.handle({
      method: "movement.replay",
      params: { model: "desk", label: "desk/drag", start: { x: 0, y: 0 }, end: { x: 1900, y: 1070 }, maxScore: 1, actuator: "os", live: true },
    });
    expect(res).toMatchObject({ ok: false, error: { code: "INVALID_REQUEST" } });
    if (res.ok) return;
    expect(res.error.message).toMatch(/^replay refused: implausible movement episode/);
    expect(os.performed).toHaveLength(0);
  });

  it("gates live actuation behind server opt-in, an audit sink, and live: true", async () => {
    const os = new RecordingActuator();
    const disabled = makeServer({ actuators: { os: () => os } });
    await recordAndTrain(disabled);
    const call = (server: OperatorControlPlaneServer, params: Record<string, unknown>) =>
      server.handle({ method: "movement.replay", params: { model: "desk", ...target, ...params } });

    await expect(call(disabled, { actuator: "robot" })).resolves.toMatchObject({
      ok: false,
      error: { message: "unknown actuator: robot (available: dry-run, os)" },
    });
    await expect(call(disabled, { actuator: "os", live: true })).resolves.toMatchObject({
      ok: false,
      error: { message: "live actuation is disabled on this server (allowLiveActuation)" },
    });
    const noAudit = makeServer({ actuators: { os: () => os }, allowLiveActuation: true });
    await expect(call(noAudit, { actuator: "os", live: true })).resolves.toMatchObject({
      ok: false,
      error: { message: "live actuation requires an audit sink" },
    });
    const sink = new MemoryAuditSink();
    const enabled = makeServer({ actuators: { os: () => os }, allowLiveActuation: true, auditSink: sink, installSignalGuard: false });
    await expect(call(enabled, { actuator: "os" })).resolves.toMatchObject({
      ok: false,
      error: { message: "actuator os touches real input; pass live: true to confirm" },
    });
    await expect(call(enabled, { live: true })).resolves.toMatchObject({
      ok: false,
      error: { message: 'live: true requires a real actuator, not "dry-run"' },
    });
    expect(os.performed).toHaveLength(0);

    // 20x speed pushes the pointer past the strict velocity envelope: the governor stops it.
    const fast = await call(enabled, { actuator: "os", live: true, speed: 20 });
    expect(fast.ok ? "" : fast.error.message).toMatch(/^replay stopped by governor: .*velocity/);
    const releasedAfterFast = os.performed.filter((e) => e.type === "pointer.up").length;
    expect(releasedAfterFast).toBeGreaterThanOrEqual(1); // held button released by SafeActuator
    os.performed.length = 0;
    expect(sink.records.some((r) => r.kind === "release")).toBe(true);
    sink.records.length = 0;

    const res = await call(enabled, { actuator: "os", live: true, speed: 2 });
    expect(res.ok ? "" : res.error.message).toBe("");
    if (!res.ok) return;
    const summary = res.result as MovementReplaySummary;
    expect(summary).toMatchObject({ actuator: "os", dryRun: false });
    expect(summary.performed).toBeUndefined();
    expect(os.performed.length).toBe(summary.replay.performed);
    expect(sink.records.filter((r) => r.kind === "forwarded").length).toBe(summary.replay.performed);
    expect(summary.message).toContain("LIVE via os");
  });

  it("validates replay params and reserves the dry-run actuator name", async () => {
    const server = makeServer();
    const bad = async (params: Record<string, unknown>, message: string | RegExp) => {
      const res = await server.handle({ method: "movement.replay", params: { model: "desk", label: "desk/drag", ...params } });
      expect(res.ok).toBe(false);
      if (!res.ok) expect(res.error.message).toMatch(message);
    };
    await bad({ profile: "yolo" }, 'profile must be "strict" or "assisted"');
    await bad({ speed: 0 }, "speed must be > 0");
    await bad({ window: { x: 0, y: 0, width: 0, height: 5 } }, /window must be/);
    await bad({ ignoreFeatures: ["vibes"] }, /ignoreFeatures must be drawn from/);
    expect(
      () => new MovementControlService({ store, sources: {}, actuators: { "dry-run": () => new RecordingActuator() } }),
    ).toThrow(/reserved/);
  });

  it("confines replay to a window region (strict rejects, assisted clamps)", async () => {
    const server = makeServer();
    await recordAndTrain(server);
    const window = { x: 100, y: 100, width: 200, height: 200 };
    const strict = await server.handle({ method: "movement.replay", params: { model: "desk", ...target, window } });
    expect(strict).toMatchObject({ ok: false, error: { code: "INVALID_REQUEST" } });
    if (!strict.ok) expect(strict.error.message).toMatch(/^replay stopped by governor: .*region/);

    const assisted = await server.handle({ method: "movement.replay", params: { model: "desk", ...target, window, profile: "assisted" } });
    expect(assisted.ok).toBe(true);
    if (!assisted.ok) return;
    const summary = assisted.result as MovementReplaySummary;
    expect(summary.governor.clamped).toBeGreaterThan(0);
    for (const e of summary.performed ?? []) {
      if ("x" in e) {
        expect(e.x).toBeGreaterThanOrEqual(100);
        expect(e.x).toBeLessThan(300);
      }
    }
  });
});
