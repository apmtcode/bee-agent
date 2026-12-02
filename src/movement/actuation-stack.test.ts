import { describe, expect, it } from "vitest";
import { ACTUATION_PROFILES, createActuationStack, guardedReplay } from "./actuation-stack.js";
import { MOVEMENT_DATASET_VERSION, type MovementEpisode, type MovementEvent } from "./events.js";
import { GovernorViolationError } from "./governor.js";
import { ImplausibleEpisodeError, fitPlausibilityProfile } from "./plausibility.js";
import { RecordingActuator } from "./replay.js";
import type { SignalTarget } from "./safe-actuator.js";
import { synthesizeDrag } from "./source.js";

const screen = { width: 1920, height: 1080 };

function episode(id: string, events: MovementEvent[]): MovementEpisode {
  return { version: MOVEMENT_DATASET_VERSION, id, label: "drag-file", createdAt: "2026-12-01T00:00:00.000Z", source: "simulated", screen, events };
}

function humanDrags(count: number): MovementEpisode[] {
  return Array.from({ length: count }, (_, i) =>
    episode(
      `demo-${i}`,
      synthesizeDrag({
        from: { x: 200 + i * 7, y: 300 - i * 5 },
        to: { x: 700 + i * 11, y: 450 + i * 3 },
        durationMs: 480 + i * 15,
        curvature: 0.1 + (i % 3) * 0.03,
        jitter: 1.5,
        seed: i + 1,
        steps: 20 + (i % 3),
      }),
    ),
  );
}

function fakeClock() {
  let now = 0;
  return { now: () => now, sleep: async (ms: number) => void (now += ms) };
}

function fakeSignals() {
  const listeners = new Map<string, Set<() => void>>();
  const target: SignalTarget = {
    on(signal, fn) {
      (listeners.get(signal) ?? listeners.set(signal, new Set()).get(signal)!).add(fn);
    },
    off(signal, fn) {
      listeners.get(signal)?.delete(fn);
    },
  };
  return { target, count: () => [...listeners.values()].reduce((n, s) => n + s.size, 0), emit: (s: string) => listeners.get(s)?.forEach((fn) => fn()) };
}

const noTimers = { setTimer: () => 0, clearTimer: () => {} };

describe("createActuationStack", () => {
  it("assembles Governor(SafeActuator(os)) with strict defaults and a detachable signal guard", async () => {
    const os = new RecordingActuator();
    const signals = fakeSignals();
    // Fake clock: with wall-clock time the post-dispose move could trip the
    // velocity governor (distance / ~1ms) before reaching the disposed check.
    const clock = fakeClock();
    const stack = createActuationStack(os, { signalTarget: signals.target, ...noTimers, now: clock.now, sleep: clock.sleep });
    expect(stack.profile).toBe("strict");
    expect(stack.settings).toEqual(ACTUATION_PROFILES.strict);
    expect(signals.count()).toBe(2);

    await stack.actuator.perform({ type: "pointer.down", t: 0, x: 10, y: 10, button: "left" });
    signals.emit("SIGINT");
    await Promise.resolve();
    await stack.safe.releaseAll();
    expect(os.performed.at(-1)).toMatchObject({ type: "pointer.up", button: "left" });

    const first = stack.dispose();
    expect(stack.dispose()).toBe(first);
    await first;
    expect(signals.count()).toBe(0);
    await clock.sleep(1000);
    await expect(stack.actuator.perform({ type: "pointer.move", t: 1, x: 1, y: 1 })).rejects.toThrow(/disposed/);
  });

  it("only lets overrides tighten a profile unless allowLoosen is set", () => {
    const os = new RecordingActuator();
    const tight = createActuationStack(os, { signalTarget: false, overrides: { maxEventsPerSecond: 60 } });
    expect(tight.settings.maxEventsPerSecond).toBe(60);
    expect(() => createActuationStack(os, { signalTarget: false, overrides: { maxPointerSpeedPxPerMs: 50 } })).toThrow(/loosens/);
    expect(() => createActuationStack(os, { signalTarget: false, overrides: { mode: "clamp" } })).toThrow(/loosens/);
    expect(() => createActuationStack(os, { signalTarget: false, overrides: { idleTimeoutMs: 0 } })).toThrow(/> 0/);
    const loose = createActuationStack(os, { signalTarget: false, allowLoosen: true, overrides: { maxPointerSpeedPxPerMs: 50, mode: "clamp" } });
    expect(loose.settings).toMatchObject({ maxPointerSpeedPxPerMs: 50, mode: "clamp" });
    expect(createActuationStack(os, { signalTarget: false, profile: "assisted" }).settings.mode).toBe("clamp");
  });
});

describe("guardedReplay", () => {
  const demos = humanDrags(8);
  const profile = fitPlausibilityProfile(demos.slice(0, 6));

  it("replays a plausible episode end-to-end through the governed stack", async () => {
    const os = new RecordingActuator();
    const clock = fakeClock();
    const stack = createActuationStack(os, { signalTarget: false, ...clock, ...noTimers });
    const target = demos[7]!;
    const result = await guardedReplay(target, stack, { plausibility: { profile }, sleep: clock.sleep });
    expect(result.assessment?.plausible).toBe(true);
    expect(result.replay.performed).toBe(target.events.length);
    expect(result.governor).toMatchObject({ forwarded: target.events.length, rejected: 0 });
    expect(os.performed.map((e) => e.type)).toEqual(target.events.map((e) => e.type));
    expect(stack.safe.held()).toEqual({ buttons: [], keys: [] });
  });

  it("refuses implausible episodes before any input reaches the OS", async () => {
    const os = new RecordingActuator();
    const stack = createActuationStack(os, { signalTarget: false, ...noTimers });
    const teleport = episode("teleport", [
      { type: "pointer.down", t: 0, x: 200, y: 300, button: "left" },
      { type: "pointer.move", t: 0, x: 900, y: 700 },
      { type: "pointer.up", t: 400, x: 900, y: 700, button: "left" },
    ]);
    await expect(guardedReplay(teleport, stack, { plausibility: { profile } })).rejects.toBeInstanceOf(ImplausibleEpisodeError);
    expect(os.performed).toEqual([]);
  });

  it("requires a plausibility profile unless explicitly skipped", async () => {
    const os = new RecordingActuator();
    const clock = fakeClock();
    const stack = createActuationStack(os, { signalTarget: false, ...clock, ...noTimers });
    await expect(guardedReplay(demos[0]!, stack)).rejects.toThrow(/plausibility profile/);
    expect(os.performed).toEqual([]);
    const result = await guardedReplay(demos[0]!, stack, { skipPlausibility: true, sleep: clock.sleep });
    expect(result.assessment).toBeUndefined();
    expect(result.replay.performed).toBe(demos[0]!.events.length);
  });

  it("releases a held button when the governor rejects mid-drag", async () => {
    const os = new RecordingActuator();
    const clock = fakeClock();
    const violations: string[] = [];
    const stack = createActuationStack(os, {
      signalTarget: false,
      window: { x: 0, y: 0, width: 450, height: 1080 },
      onViolation: (v) => violations.push(v.kind),
      ...clock,
      ...noTimers,
    });
    await expect(guardedReplay(demos[7]!, stack, { plausibility: { profile }, sleep: clock.sleep })).rejects.toBeInstanceOf(
      GovernorViolationError,
    );
    expect(violations).toContain("region");
    expect(os.performed[0]).toMatchObject({ type: "pointer.down" });
    expect(os.performed.at(-1)).toMatchObject({ type: "pointer.up", button: "left" });
    expect(stack.safe.held()).toEqual({ buttons: [], keys: [] });
  });
});
