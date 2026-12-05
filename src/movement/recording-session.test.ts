import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { FileCaptureConsentStore } from "../capture/consent-store.js";
import { defaultCapturePolicy } from "../capture/trajectory.js";
import { abortableInputSource, MovementRecordingManager } from "./recording-session.js";
import { SimulatedInputEventSource, synthesizeDrag, type InputEventSource, type RawInputEvent } from "./source.js";
import { FileMovementDatasetStore, MovementConsentError } from "./store.js";
import { trainAndPromoteMovementModel } from "./promotion.js";

// After wall-clock grant timestamps, so revocations are visible at NOW.
const NOW = new Date("2030-01-01T00:00:00.000Z");

function deskWork(): RawInputEvent[] {
  const events: RawInputEvent[] = [{ type: "window.focus", t: 0, appId: "com.apple.finder", title: "Finder" } as RawInputEvent];
  let t = 100;
  for (let i = 0; i < 3; i += 1) {
    events.push(...synthesizeDrag({ from: { x: 100, y: 100 + i * 40 }, to: { x: 500, y: 300 + i * 20 }, seed: i + 1, startT: t, durationMs: 400 }));
    t += 1500;
    events.push({ type: "pointer.down", t, x: 600, y: 200, button: "left" });
    events.push({ type: "pointer.up", t: t + 80, x: 600, y: 200, button: "left" });
    t += 1500;
  }
  return events;
}

/** A source that yields a script, then hangs forever (like a live OS hook). */
class LiveSource implements InputEventSource {
  readonly kind = "os" as const;
  readonly screen = { width: 1920, height: 1080 };
  returned = false;
  constructor(private readonly script: RawInputEvent[]) {}
  events(): AsyncIterable<RawInputEvent> {
    const script = this.script;
    const self = this;
    let i = 0;
    return {
      [Symbol.asyncIterator]() {
        return {
          next: () =>
            i < script.length
              ? Promise.resolve({ done: false as const, value: script[i++]! })
              : new Promise<IteratorResult<RawInputEvent>>(() => undefined),
          return: () => {
            self.returned = true;
            return Promise.resolve({ done: true as const, value: undefined });
          },
        };
      },
    };
  }
}

const flush = () => new Promise((resolve) => setTimeout(resolve, 5));

describe("MovementRecordingManager", () => {
  let root: string;
  let consent: FileCaptureConsentStore;
  let store: FileMovementDatasetStore;
  let manager: MovementRecordingManager;

  beforeEach(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-rec-"));
    consent = new FileCaptureConsentStore(path.join(root, "consent.json"));
    store = new FileMovementDatasetStore({
      rootDir: path.join(root, "movement"),
      consent,
      policy: () => ({ ...defaultCapturePolicy(), allowTrainingExport: true }),
      now: () => NOW,
    });
    let n = 0;
    manager = new MovementRecordingManager({ store, now: () => NOW, idFactory: () => `rec-${++n}` });
  });

  afterEach(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  it("refuses to start without consent and never touches the source", async () => {
    const source = new LiveSource(deskWork());
    await expect(manager.start({ label: "desk", source })).rejects.toBeInstanceOf(MovementConsentError);
    expect(manager.list()).toEqual([]);
    expect(source.returned).toBe(false);
  });

  it("segments a desk-work session into per-gesture datasets", async () => {
    const grant = await consent.create({ tier: "app", purpose: "learn gestures" });
    const started = await manager.start({ label: "desk", source: new SimulatedInputEventSource(deskWork()) });
    expect(started).toMatchObject({ id: "rec-1", state: "recording", grantId: grant.id });
    await flush();
    expect(manager.status("rec-1")?.state).toBe("finished");

    const summary = await manager.stop("rec-1");
    expect(summary.state).toBe("finished");
    expect(summary.counts).toEqual({ drag: 3, click: 3 });
    expect(summary.perLabel).toEqual({ "desk/drag": 3, "desk/click": 3 });
    expect(summary.error).toBeUndefined();

    const labels = (await store.listDatasets()).map((d) => d.label).sort();
    expect(labels).toEqual(["desk/click", "desk/drag"]);
    const drags = await store.readEpisodes("desk/drag");
    expect(drags.every((e) => e.consentGrantId === grant.id)).toBe(true);
    // Segments keep their app context.
    expect(drags[0]!.events[0]).toMatchObject({ type: "window.focus", appId: "com.apple.finder" });
    // The raw recording is not persisted unless asked (data minimization).
    expect(labels).not.toContain("desk");

    // Idempotent stop.
    expect(await manager.stop("rec-1")).toBe(summary);

    // The per-gesture datasets feed straight into model promotion.
    const promoted = await trainAndPromoteMovementModel(store, { name: "desk", labels: ["desk/drag"], folds: 3 });
    expect(promoted.model.labels()).toEqual(["desk/drag"]);
  });

  it("stops a live (never-ending) source promptly and closes its iterator", async () => {
    await consent.create({ tier: "full", purpose: "live" });
    const source = new LiveSource(deskWork());
    await manager.start({ label: "live", source, segment: { kinds: ["drag"] }, keepRaw: true });
    await flush();
    const status = manager.status("rec-1")!;
    expect(status.state).toBe("recording");
    expect(status.eventsSeen).toBe(deskWork().length);

    const summary = await manager.stop("rec-1");
    expect(summary.state).toBe("stopped");
    expect(summary.counts).toEqual({ drag: 3 });
    expect(summary.perLabel).toEqual({ live: 1, "live/drag": 3 });
    expect(summary.droppedEvents).toBeGreaterThan(0); // clicks filtered by kinds
    await flush();
    expect(source.returned).toBe(true);
  });

  it("rejects a second concurrent recording for the same label", async () => {
    await consent.create({ tier: "app", purpose: "x" });
    await manager.start({ label: "desk", source: new LiveSource([]) });
    await expect(manager.start({ label: " desk ", source: new LiveSource([]) })).rejects.toThrow(/already active/);
    await expect(manager.start({ label: "  ", source: new LiveSource([]) })).rejects.toThrow(/non-empty/);
    const [summary] = await manager.stopAll();
    expect(summary).toMatchObject({ state: "stopped", segments: 0, rawEvents: 0 });
    expect(await store.listDatasets()).toEqual([]);
  });

  it("persists nothing when consent is revoked mid-session", async () => {
    const grant = await consent.create({ tier: "app", purpose: "x" });
    await manager.start({ label: "desk", source: new LiveSource(deskWork()) });
    await flush();
    await consent.revoke(grant.id);
    const summary = await manager.stop("rec-1");
    expect(summary.segments).toBe(6);
    expect(summary.error).toMatch(/consent/);
    expect(summary.perLabel).toEqual({});
    expect(await store.listDatasets()).toEqual([]);
  });

  it("discards fragments below minSegmentEvents and supports custom labels and raw mode", async () => {
    await consent.create({ tier: "app", purpose: "x" });
    await manager.start({
      label: "desk",
      source: new SimulatedInputEventSource(deskWork()),
      minSegmentEvents: 3,
      segment: { label: (kind) => `gesture:${kind}` },
    });
    await flush();
    const summary = await manager.stop("rec-1");
    expect(summary.counts).toEqual({ drag: 3 });
    expect(summary.fragmentsDiscarded).toBe(3);
    expect(summary.perLabel).toEqual({ "gesture:drag": 3 });

    await manager.start({ label: "raw", source: new SimulatedInputEventSource(deskWork()), segment: false });
    await flush();
    const raw = await manager.stop("rec-2");
    expect(raw.perLabel).toEqual({ raw: 1 });
    expect(raw.rawEvents).toBe(deskWork().length);
  });

  it("abortableInputSource yields nothing once aborted", async () => {
    const controller = new AbortController();
    controller.abort();
    const wrapped = abortableInputSource(new SimulatedInputEventSource(deskWork()), controller.signal);
    const seen: RawInputEvent[] = [];
    for await (const event of wrapped.events()) seen.push(event);
    expect(seen).toEqual([]);
  });

  it("reports live gesture counts while recording", async () => {
    await consent.create({ tier: "app", purpose: "live counts" });
    await manager.start({ label: "live", source: new LiveSource(deskWork()) });
    await flush();
    const status = manager.status("rec-1")!;
    expect(status.state).toBe("recording");
    // Last click is still the in-progress tail until the stream ends.
    expect(status.gestures).toEqual({ drag: 3, click: 2 });
    expect(status.pendingGesture).toBe("click");
    const summary = await manager.stop("rec-1");
    expect(summary.counts).toEqual({ drag: 3, click: 3 });
    // After stop the live view agrees with the persisted summary.
    expect(manager.status("rec-1")!.gestures).toEqual(summary.counts);
    expect(manager.status("rec-1")!.pendingGesture).toBeUndefined();
  });

  it("auto-stops once the until quota is met and persists on stop", async () => {
    await consent.create({ tier: "app", purpose: "quota" });
    // A never-ending live source: only the quota can end it.
    const source = new LiveSource([...deskWork(), ...deskWork().map((e) => ({ ...e, t: e.t + 20_000 }))]);
    await manager.start({ label: "q", source, until: { drag: 2 } });
    await flush();
    const status = manager.status("rec-1")!;
    expect(status.state).toBe("finished");
    expect(status.stopReason).toBe("quota");
    expect(status.quota).toMatchObject({ target: { drag: 2 }, remaining: {}, met: true });
    expect(source.returned).toBe(true);
    // Stopped at the pause after the 2nd drag, long before the 6 drags in the script.
    expect(status.eventsSeen).toBeLessThan(deskWork().length);

    const summary = await manager.stop("rec-1");
    expect(summary.stopReason).toBe("quota");
    expect(summary.counts.drag).toBe(2);
    expect(summary.perLabel["q/drag"]).toBe(2);
  });

  it("reports remaining quota while still short", async () => {
    await consent.create({ tier: "app", purpose: "quota" });
    await manager.start({ label: "s", source: new LiveSource(deskWork()), until: { drag: 10, click: 1 } });
    await flush();
    const status = manager.status("rec-1")!;
    expect(status.state).toBe("recording");
    expect(status.quota).toMatchObject({ remaining: { drag: 7 }, met: false });
    await manager.stop("rec-1");
  });

  it("omits gesture counts for unsegmented recordings", async () => {
    await consent.create({ tier: "app", purpose: "raw" });
    await manager.start({ label: "raw", source: new LiveSource(deskWork()), segment: false, until: { drag: 1 } });
    await flush();
    const status = manager.status("rec-1")!;
    expect(status.state).toBe("recording");
    expect(status.gestures).toBeUndefined();
    expect(status.quota).toBeUndefined();
    await manager.stop("rec-1");
  });
});
