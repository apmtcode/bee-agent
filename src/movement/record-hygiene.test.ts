import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { defaultCapturePolicy } from "../capture/trajectory.js";
import { OperatorControlPlaneServer } from "../control-plane/server.js";
import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import { assessNewDemonstrations, compareDemonstrations } from "./compare.js";
import { MovementControlService, type MovementRecordingStopSummary } from "./control.js";
import { MOVEMENT_DATASET_VERSION, type MovementEpisode, type MovementEvent } from "./events.js";
import { MovementRecordingManager } from "./recording-session.js";
import { SimulatedInputEventSource, synthesizeDrag, type RawInputEvent } from "./source.js";
import { FileMovementDatasetStore } from "./store.js";

const flush = () => new Promise((resolve) => setTimeout(resolve, 5));
const screen = { width: 1920, height: 1080 };

function dragEvents(count: number, seedBase = 1, startT = 100): RawInputEvent[] {
  const events: RawInputEvent[] = [];
  let t = startT;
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

/** The same drags performed ~3× faster: a different movement, not glitches. */
function fastDragEvents(count: number): RawInputEvent[] {
  const events: RawInputEvent[] = [];
  for (let i = 0; i < count; i += 1) {
    events.push(
      ...synthesizeDrag({
        from: { x: 100 + (i % 3) * 30, y: 100 + i * 25 },
        to: { x: 600 - (i % 4) * 40, y: 300 + i * 15 },
        seed: 70 + i,
        startT: 100 + i * 1500,
        durationMs: 110 + (i % 3) * 5,
        steps: 8,
      }),
    );
  }
  return events;
}

/** An accidental flick: constant velocity, sampled far too fast. */
function flickEvents(startT: number): RawInputEvent[] {
  const events: RawInputEvent[] = [{ type: "pointer.down", t: startT, x: 200, y: 300, button: "left" }];
  for (let i = 1; i <= 40; i += 1) events.push({ type: "pointer.move", t: startT + i * 2, x: 200 + i * 12.5, y: 300 + i * 3.75 });
  events.push({ type: "pointer.up", t: startT + 82, x: 700, y: 450, button: "left" });
  return events;
}

function flicks(count: number, startT = 100): RawInputEvent[] {
  return Array.from({ length: count }, (_, i) => flickEvents(startT + i * 1500)).flat();
}

function episodes(events: RawInputEvent[], prefix: string, label = "desk/drag"): MovementEpisode[] {
  // Split a scripted stream at pointer.up boundaries into one episode per gesture.
  const out: MovementEpisode[] = [];
  let current: MovementEvent[] = [];
  for (const event of events) {
    current.push(event);
    if (event.type === "pointer.up") {
      const t0 = current[0]!.t;
      out.push({
        version: MOVEMENT_DATASET_VERSION,
        id: `${prefix}-${out.length}`,
        label,
        createdAt: "2026-12-06T00:00:00.000Z",
        source: "simulated",
        screen,
        events: current.map((e) => ({ ...e, t: e.t - t0 })),
      });
      current = [];
    }
  }
  return out;
}

describe("assessNewDemonstrations", () => {
  it("scores new demonstrations against the prior ones only, so a glitchy session cannot normalize itself", () => {
    const prior = episodes(dragEvents(6), "prior");
    const fresh = episodes(flicks(8), "flick");

    const report = assessNewDemonstrations(prior, fresh);
    expect(report).toMatchObject({ assessed: 8, baseline: 6, profiled: 8, outliers: 8, maxScore: 4 });
    expect(report.ranked.every((c) => c.gate === "baseline")).toBe(true);
    expect(report.ranked[0]!.outlier).toBe(true);

    // Plain leave-one-out over the merged dataset lets the flicks vouch for each other.
    const merged = compareDemonstrations([...prior, ...fresh]);
    const mergedFlagged = merged.ranked.filter((c) => c.outlier && c.episodeId.startsWith("flick")).length;
    expect(mergedFlagged).toBeLessThan(8);
  });

  it("falls back to leave-one-out when the baseline cannot profile a label, else stays unprofiled", () => {
    const fresh = [...episodes(dragEvents(5), "new"), ...episodes(flicks(1), "flick")];
    const first = assessNewDemonstrations([], fresh);
    expect(first.ranked.every((c) => c.gate === "leave-one-out")).toBe(true);
    expect(first.ranked[0]).toMatchObject({ episodeId: "flick-0", outlier: true });

    const strict = assessNewDemonstrations([], fresh, { fallbackLeaveOneOut: false });
    expect(strict).toMatchObject({ profiled: 0, outliers: 0 });
    expect(strict.ranked.every((c) => c.gate === "unprofiled")).toBe(true);

    const tiny = assessNewDemonstrations([], episodes(dragEvents(2), "few"));
    expect(tiny).toMatchObject({ assessed: 2, profiled: 0, outliers: 0 });
  });
});

describe("movement.record.stop hygiene", () => {
  let root: string;
  let runtime: StandaloneOperatorRuntime;
  let store: FileMovementDatasetStore;
  let server: OperatorControlPlaneServer;

  beforeEach(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-hygiene-"));
    runtime = new StandaloneOperatorRuntime({ rootDir: path.join(root, "operator") });
    store = new FileMovementDatasetStore({
      rootDir: path.join(root, "movement"),
      consent: runtime.captureConsents,
      policy: () => ({ ...defaultCapturePolicy(), allowTrainingExport: true }),
    });
    let n = 0;
    const movement = new MovementControlService({
      store,
      manager: new MovementRecordingManager({ store, idFactory: () => `rec-${++n}` }),
      sources: {
        clean: () => new SimulatedInputEventSource(dragEvents(8)),
        mixed: () => new SimulatedInputEventSource([...dragEvents(4, 50), ...flickEvents(100 + 4 * 1500)]),
        flicky: () => new SimulatedInputEventSource(flicks(4)),
        fast: () => new SimulatedInputEventSource(fastDragEvents(6)),
      },
    });
    server = new OperatorControlPlaneServer({ runtime, movement });
    await runtime.createCaptureConsent({ tier: "app", purpose: "learn" });
  });

  afterEach(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  async function record(source: string, stopParams: Record<string, unknown>): Promise<MovementRecordingStopSummary> {
    const started = await server.handle({ method: "movement.record.start", params: { label: "desk", source } });
    expect(started.ok).toBe(true);
    if (!started.ok) throw new Error("start failed");
    await flush();
    const stopped = await server.handle({ method: "movement.record.stop", params: { id: started.result.id, ...stopParams } });
    expect(stopped.ok).toBe(true);
    if (!stopped.ok) throw new Error(stopped.error.message);
    return stopped.result;
  }

  it("omits hygiene unless asked and validates its params", async () => {
    const plain = await record("clean", {});
    expect(plain.hygiene).toBeUndefined();
    expect(plain.perLabel).toEqual({ "desk/drag": 8 });

    await server.handle({ method: "movement.record.start", params: { label: "desk", source: "clean" } });
    await flush();
    await expect(server.handle({ method: "movement.record.stop", params: { id: "rec-2", hygiene: "purge" } })).resolves.toMatchObject({
      ok: false,
      error: { code: "INVALID_REQUEST", message: 'hygiene must be "report" or "quarantine"' },
    });
    await expect(
      server.handle({ method: "movement.record.stop", params: { id: "rec-2", hygiene: "report", maxQuarantineFraction: 2 } }),
    ).resolves.toMatchObject({ ok: false, error: { code: "INVALID_REQUEST" } });
    // Rejected params did not stop the session; a valid call still persists it.
    const valid = await server.handle({ method: "movement.record.stop", params: { id: "rec-2", hygiene: "report" } });
    expect(valid).toMatchObject({ ok: true, result: { perLabel: { "desk/drag": 8 } } });
    if (!valid.ok) return;
    expect(valid.result.hygiene?.datasets[0]).toMatchObject({ dataset: "desk/drag", assessed: 8, baseline: 8 });
  });

  it("reports only the session's new demonstrations against the prior ones", async () => {
    await record("clean", {});
    const stopped = await record("mixed", { hygiene: "report" });
    expect(stopped.hygiene).toMatchObject({ mode: "report", maxScore: 4, outliers: 1, quarantined: 0 });
    const [dataset] = stopped.hygiene!.datasets;
    expect(dataset).toMatchObject({ dataset: "desk/drag", assessed: 5, baseline: 8, profiled: 5, outliers: 1 });
    expect(dataset!.flagged).toHaveLength(1);
    expect(dataset!.flagged[0]!.gate).toBe("baseline");
    expect(dataset!.quarantined).toBeUndefined();
    expect(stopped.hygiene!.message).toMatch(/^Hygiene: desk\/drag: 1\/5 new flagged vs 8 prior \(worst #4: /);
    expect(await store.readEpisodes("desk/drag")).toHaveLength(13);
  });

  it("quarantines flagged new demonstrations and leaves prior data alone", async () => {
    await record("clean", {});
    const before = (await store.readEpisodes("desk/drag")).map((e) => e.id);
    const stopped = await record("mixed", { hygiene: "quarantine" });
    const flaggedId = stopped.hygiene!.datasets[0]!.flagged[0]!.episodeId;
    expect(stopped.hygiene).toMatchObject({ mode: "quarantine", outliers: 1, quarantined: 1 });
    expect(stopped.hygiene!.datasets[0]!.quarantined).toEqual([flaggedId]);
    expect(stopped.hygiene!.message).toContain("; quarantined 1");

    const live = (await store.readEpisodes("desk/drag")).map((e) => e.id);
    expect(live).toHaveLength(12);
    expect(live).not.toContain(flaggedId);
    expect(before.every((id) => live.includes(id))).toBe(true);
    const held = await store.readQuarantined("desk/drag");
    expect(held.map((e) => e.id)).toEqual([flaggedId]);
    expect(held[0]!.quarantine?.reasons.length).toBeGreaterThan(0);
  });

  it("refuses to quarantine a session where most new demonstrations are flagged", async () => {
    await record("clean", {});
    const stopped = await record("flicky", { hygiene: "quarantine" });
    const [dataset] = stopped.hygiene!.datasets;
    expect(dataset).toMatchObject({ assessed: 4, outliers: 4, quarantined: [] });
    expect(dataset!.skipped).toMatch(/^4\/4 new demonstration\(s\) flagged exceeds maxQuarantineFraction 0.3/);
    expect(stopped.hygiene!.message).toContain("quarantine skipped");
    expect(await store.readQuarantined("desk/drag")).toEqual([]);
  });

  it("diagnoses a consistently shifted session as drift and suggests a label instead of quarantining", async () => {
    await record("clean", {});
    const stopped = await record("fast", { hygiene: "quarantine" });
    const [dataset] = stopped.hygiene!.datasets;
    expect(dataset).toMatchObject({ assessed: 6, outliers: 6, quarantined: [] });
    expect(dataset!.drift).toMatchObject({ verdict: "drift", label: "desk/drag", suggestedLabel: "desk/drag-fast", vetoed: 0 });
    expect(dataset!.skipped).toContain('consider recording it as "desk/drag-fast"');
    expect(stopped.hygiene!.message).toContain('drift → record as "desk/drag-fast"');
    expect(await store.readQuarantined("desk/drag")).toEqual([]);
  });

  it("omits the drift diagnosis when the session mostly passes", async () => {
    await record("clean", {});
    const stopped = await record("mixed", { hygiene: "report" });
    expect(stopped.hygiene!.datasets[0]!.drift).toBeUndefined();
  });

  it("reports nothing to assess when the session appended nothing", async () => {
    const started = await server.handle({ method: "movement.record.start", params: { label: "desk", source: "clean" } });
    if (!started.ok) throw new Error("start failed");
    await flush();
    // Revoked behind the movement service's back: append re-checks consent and persists nothing.
    await runtime.revokeCaptureConsent((await runtime.captureConsents.listActive(new Date()))[0]!.id);
    const stopped = await server.handle({ method: "movement.record.stop", params: { id: started.result.id, hygiene: "report" } });
    expect(stopped.ok).toBe(true);
    if (!stopped.ok) return;
    expect(stopped.result.error).toBeDefined();
    expect(stopped.result.hygiene).toMatchObject({ datasets: [], outliers: 0, message: "Hygiene: nothing was appended, nothing to assess." });
  });
});
