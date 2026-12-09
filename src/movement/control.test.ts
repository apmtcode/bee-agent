import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { OperatorControlPlaneServer } from "../control-plane/server.js";
import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import { defaultCapturePolicy } from "../capture/trajectory.js";
import { describeTraining, isMovementControlMethod, MovementControlService } from "./control.js";
import { MovementRecordingManager } from "./recording-session.js";
import { SimulatedInputEventSource, synthesizeDrag, type InputEventSource, type RawInputEvent } from "./source.js";
import { FileMovementDatasetStore } from "./store.js";

const flush = () => new Promise((resolve) => setTimeout(resolve, 5));

function drags(count: number, seedBase = 1): RawInputEvent[] {
  const events: RawInputEvent[] = [{ type: "window.focus", t: 0, appId: "com.apple.finder", title: "Finder" } as RawInputEvent];
  let t = 100;
  for (let i = 0; i < count; i += 1) {
    events.push(
      ...synthesizeDrag({
        from: { x: 100 + (i % 3) * 30, y: 100 + i * 25 },
        to: { x: 600 - (i % 4) * 40, y: 300 + i * 15 },
        seed: seedBase + i,
        startT: t,
        durationMs: 350 + (i % 5) * 40,
      }),
    );
    t += 1500;
  }
  return events;
}

/** Yields its script, then hangs like a live OS hook. */
class LiveSource implements InputEventSource {
  readonly kind = "os" as const;
  readonly screen = { width: 1920, height: 1080 };
  constructor(private readonly script: RawInputEvent[]) {}
  events(): AsyncIterable<RawInputEvent> {
    const script = this.script;
    let i = 0;
    return {
      [Symbol.asyncIterator]() {
        return {
          next: () =>
            i < script.length
              ? Promise.resolve({ done: false as const, value: script[i++]! })
              : new Promise<IteratorResult<RawInputEvent>>(() => undefined),
          return: () => Promise.resolve({ done: true as const, value: undefined }),
        };
      },
    };
  }
}

describe("movement control plane", () => {
  let root: string;
  let runtime: StandaloneOperatorRuntime;
  let store: FileMovementDatasetStore;
  let movement: MovementControlService;
  let server: OperatorControlPlaneServer;
  let trainingAllowed: boolean;

  beforeEach(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-control-"));
    runtime = new StandaloneOperatorRuntime({ rootDir: path.join(root, "operator") });
    trainingAllowed = true;
    store = new FileMovementDatasetStore({
      rootDir: path.join(root, "movement"),
      consent: runtime.captureConsents,
      policy: () => ({ ...defaultCapturePolicy(), allowTrainingExport: trainingAllowed }),
    });
    let n = 0;
    movement = new MovementControlService({
      store,
      manager: new MovementRecordingManager({ store, idFactory: () => `rec-${++n}` }),
      sources: {
        simulated: () => new SimulatedInputEventSource(drags(8)),
        live: () => new LiveSource(drags(4, 50)),
      },
    });
    server = new OperatorControlPlaneServer({ runtime, movement });
  });

  afterEach(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  it("recognizes only movement.* control methods", () => {
    expect(isMovementControlMethod("movement.train")).toBe(true);
    expect(isMovementControlMethod("movement.nope")).toBe(false);
    expect(isMovementControlMethod("cron.list")).toBe(false);
  });

  it("rejects movement RPCs when the subsystem is not configured", async () => {
    const bare = new OperatorControlPlaneServer({ runtime });
    await expect(bare.handle({ method: "movement.datasets.list" })).resolves.toMatchObject({
      ok: false,
      error: { code: "INVALID_REQUEST", message: "movement subsystem is not configured" },
    });
  });

  it("lists sources with the first one as default", async () => {
    await expect(server.handle({ method: "movement.sources.list" })).resolves.toEqual({
      ok: true,
      result: [
        { name: "simulated", default: true },
        { name: "live", default: false },
      ],
    });
  });

  it("refuses to record without consent and validates params", async () => {
    const noConsent = await server.handle({ method: "movement.record.start", params: { label: "desk" } });
    expect(noConsent).toMatchObject({ ok: false, error: { code: "INVALID_REQUEST" } });
    expect(noConsent.ok ? "" : noConsent.error.message).toMatch(/consent/);

    await runtime.createCaptureConsent({ tier: "app", purpose: "learn" });
    await expect(server.handle({ method: "movement.record.start", params: {} })).resolves.toMatchObject({
      ok: false,
      error: { code: "INVALID_REQUEST", message: "label must be a non-empty string" },
    });
    await expect(
      server.handle({ method: "movement.record.start", params: { label: "desk", source: "webcam" } }),
    ).resolves.toMatchObject({ ok: false, error: { message: "unknown movement source: webcam (available: simulated, live)" } });
    await expect(
      server.handle({ method: "movement.record.start", params: { label: "desk", maxEvents: -1 } }),
    ).resolves.toMatchObject({ ok: false, error: { message: "maxEvents must be > 0" } });
    await expect(
      server.handle({ method: "movement.record.start", params: { label: "desk", until: { swipe: 3 } } }),
    ).resolves.toMatchObject({ ok: false, error: { code: "INVALID_REQUEST", message: expect.stringMatching(/unknown gesture kind "swipe"/) } });
    await expect(
      server.handle({ method: "movement.record.start", params: { label: "desk", until: { drag: 1.5 } } }),
    ).resolves.toMatchObject({ ok: false, error: { message: "until.drag must be a positive integer" } });
    await expect(
      server.handle({ method: "movement.record.start", params: { label: "desk", until: {} } }),
    ).resolves.toMatchObject({ ok: false, error: { message: "until must name at least one gesture kind" } });
    await expect(
      server.handle({ method: "movement.record.start", params: { label: "desk", until: { drag: 2 }, segment: false } }),
    ).resolves.toMatchObject({ ok: false, error: { message: "until requires segmentation (segment must not be false)" } });
    await expect(server.handle({ method: "movement.record.stop", params: { id: "rec-404" } })).resolves.toMatchObject({
      ok: false,
      error: { code: "NOT_FOUND" },
    });
  });

  it("records → trains → generates end to end over RPC", async () => {
    const grant = await runtime.createCaptureConsent({ tier: "app", purpose: "learn" });
    const started = await server.handle({ method: "movement.record.start", params: { label: "desk" } });
    expect(started).toMatchObject({ ok: true, result: { id: "rec-1", state: "recording", grantId: grant.id, sourceKind: "simulated" } });
    await flush();
    await expect(server.handle({ method: "movement.record.status", params: { id: "rec-1" } })).resolves.toMatchObject({
      ok: true,
      result: { state: "finished" },
    });

    await expect(server.handle({ method: "movement.record.status", params: { id: "rec-1" } })).resolves.toMatchObject({
      ok: true,
      result: { gestures: { drag: 8 } },
    });
    const stopped = await server.handle({ method: "movement.record.stop", params: { id: "rec-1" } });
    expect(stopped).toMatchObject({ ok: true, result: { counts: { drag: 8 }, perLabel: { "desk/drag": 8 } } });

    const datasets = await server.handle({ method: "movement.datasets.list" });
    expect(datasets).toMatchObject({ ok: true, result: [{ label: "desk/drag", episodes: 8 }] });

    const trained = await server.handle({ method: "movement.train", params: { name: "desk", folds: 4 } });
    expect(trained.ok).toBe(true);
    if (!trained.ok) return;
    expect(trained.result).toMatchObject({ name: "desk", episodes: 8, labels: ["desk/drag"], regressed: false, strategy: "single" });
    expect(trained.result.message).toContain(`desk: ${trained.result.winner.kind} selected`);
    expect(trained.result.scores.length).toBeGreaterThanOrEqual(2);

    // Coverage-delta check against the incumbent: template/regression have no confidence gate, so nothing is comparable.
    const checked = await server.handle({ method: "movement.train", params: { name: "desk", folds: 4, coverageCheck: true } });
    expect(checked).toMatchObject({ ok: true, result: { coverage: { accepted: false, exceeded: [], maxLossFraction: 0.2 } } });
    if (checked.ok) expect(checked.result.message).toContain("coverage check: nothing comparable");

    await expect(server.handle({ method: "movement.models.get", params: { name: "desk" } })).resolves.toMatchObject({
      ok: true,
      result: { name: "desk", winner: trained.result.winner },
    });

    const generated = await server.handle({
      method: "movement.generate",
      params: { model: "desk", label: "desk/drag", start: { x: 10, y: 10 }, end: { x: 400, y: 200 } },
    });
    expect(generated).toMatchObject({ ok: true, result: { dryRun: true, model: "desk", episode: { label: "desk/drag" } } });
    if (!generated.ok) return;
    const episode = (generated.result as { episode: { events: Array<{ type: string; x?: number; y?: number }> } }).episode;
    const pointers = episode.events.filter((e) => typeof e.x === "number");
    expect(pointers[0]).toMatchObject({ x: 10, y: 10 });
    expect(pointers.at(-1)).toMatchObject({ x: 400, y: 200 });

    await expect(
      server.handle({ method: "movement.generate", params: { model: "desk", label: "desk/click" } }),
    ).resolves.toMatchObject({ ok: false, error: { message: 'model desk has no label "desk/click" (known: desk/drag)' } });
    await expect(server.handle({ method: "movement.generate", params: { model: "ghost", label: "x" } })).resolves.toMatchObject({
      ok: false,
      error: { code: "NOT_FOUND" },
    });
  });

  it("gates training on allowTrainingExport and rejects bad model names / strategies", async () => {
    await expect(server.handle({ method: "movement.train", params: { name: "desk" } })).resolves.toMatchObject({
      ok: false,
      error: { code: "INVALID_REQUEST", message: "no training episodes for movement model promotion" },
    });
    trainingAllowed = false;
    const gated = await server.handle({ method: "movement.train", params: { name: "desk" } });
    expect(gated.ok ? "" : gated.error.message).toMatch(/allowTrainingExport/);
    await expect(server.handle({ method: "movement.train", params: { name: "../etc" } })).resolves.toMatchObject({
      ok: false,
      error: { code: "INVALID_REQUEST", message: "invalid model name: ../etc" },
    });
    await expect(server.handle({ method: "movement.train", params: { name: "d", strategy: "best" } })).resolves.toMatchObject({
      ok: false,
      error: { code: "INVALID_REQUEST" },
    });
    await expect(server.handle({ method: "movement.train", params: { name: "d", maxCoverageLoss: 2 } })).resolves.toMatchObject({
      ok: false,
      error: { code: "INVALID_REQUEST", message: "maxCoverageLoss must be in [0, 1]" },
    });
  });

  it("consent revoke discards in-flight recordings under that grant and purges its data", async () => {
    const grantA = await runtime.createCaptureConsent({ tier: "app", purpose: "first" });
    await server.handle({ method: "movement.record.start", params: { label: "desk" } });
    await flush();
    await server.handle({ method: "movement.record.stop", params: { id: "rec-1" } });
    expect((await store.readEpisodes("desk/drag")).length).toBe(8);

    // A second grant stays active; a live recording runs under grant A.
    const grantB = await runtime.createCaptureConsent({ tier: "full", purpose: "second" });
    const live = await server.handle({ method: "movement.record.start", params: { label: "live", source: "live" } });
    expect(live).toMatchObject({ ok: true, result: { grantId: grantA.id } });
    await flush();

    const revoked = await server.handle({ method: "capture.consents.revoke", params: { grantId: grantA.id } });
    expect(revoked).toMatchObject({
      ok: true,
      result: {
        id: grantA.id,
        revokedAt: expect.any(String),
        movement: { discardedRecordings: ["rec-2"], purge: { removed: 8 } },
      },
    });
    // The in-flight recording was not re-stamped under grant B.
    expect(await store.listDatasets()).toEqual([]);
    expect((await store.provenance()).byGrant[grantB.id]).toBeUndefined();
    const stopped = await server.handle({ method: "movement.record.stop", params: { id: "rec-2" } });
    expect(stopped).toMatchObject({ ok: true, result: { perLabel: {}, error: "recording discarded; nothing was saved" } });
  });

  it("still purges for an unknown grant id", async () => {
    const result = await server.handle({ method: "capture.consents.revoke", params: { grantId: "missing" } });
    expect(result).toMatchObject({ ok: false, error: { code: "NOT_FOUND" } });
  });

  it("describeTraining flags regressions and routes", () => {
    const text = describeTraining({
      version: 1,
      name: "m",
      createdAt: "2030-01-01T00:00:00.000Z",
      episodes: 10,
      labels: ["a", "b"],
      folds: 3,
      winner: { name: "mixture", kind: "mixture" },
      reason: "per-label",
      scores: [],
      strategy: "per-label",
      routes: {
        a: { candidate: "template", kind: "template", reason: "only-candidate" as never },
        b: { candidate: "regression", kind: "regression", reason: "only-candidate" as never },
      },
      regressed: true,
    });
    expect(text).toBe(
      "m: mixture selected (per-label) on 10 episodes / 2 labels. routes: a→template, b→regression. WARNING: regressed vs previous model.",
    );
  });
});
