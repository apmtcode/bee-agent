import { describe, expect, it } from "vitest";
import { detectSessionDrift, suggestDriftLabel } from "./drift.js";
import { MOVEMENT_DATASET_VERSION, type MovementEpisode, type MovementEvent } from "./events.js";
import { synthesizeDrag, type RawInputEvent } from "./source.js";

const screen = { width: 1920, height: 1080 };

function toEpisode(events: RawInputEvent[], id: string, label = "desk/drag"): MovementEpisode {
  const t0 = events[0]!.t;
  return {
    version: MOVEMENT_DATASET_VERSION,
    id,
    label,
    createdAt: "2026-12-07T00:00:00.000Z",
    source: "simulated",
    screen,
    events: events.map((e) => ({ ...e, t: e.t - t0 })) as MovementEvent[],
  };
}

function drags(count: number, prefix: string, duration: (i: number) => number, label = "desk/drag", curvature = 0.15) {
  return Array.from({ length: count }, (_, i) =>
    toEpisode(
      synthesizeDrag({
        from: { x: 100 + (i % 3) * 30, y: 100 + i * 25 },
        to: { x: 600 - (i % 4) * 40, y: 300 + i * 15 },
        seed: 1 + i,
        durationMs: duration(i),
        curvature,
      }),
      `${prefix}-${i}`,
      label,
    ),
  );
}

/** Constant-velocity flick sampled far too fast. */
function flick(id: string): MovementEpisode {
  const events: RawInputEvent[] = [{ type: "pointer.down", t: 0, x: 200, y: 300, button: "left" }];
  for (let i = 1; i <= 40; i += 1) events.push({ type: "pointer.move", t: i * 2, x: 200 + i * 12.5, y: 300 + i * 3.75 });
  events.push({ type: "pointer.up", t: 82, x: 700, y: 450, button: "left" });
  return toEpisode(events, id);
}

/** A drag with a mid-path teleport (zero-time jump). */
function teleport(id: string): MovementEpisode {
  const events = synthesizeDrag({ from: { x: 100, y: 100 }, to: { x: 600, y: 300 }, seed: 9, durationMs: 400 });
  const mid = Math.floor(events.length / 2);
  events.splice(mid, 0, { type: "pointer.move", t: events[mid - 1]!.t, x: 1500, y: 900 });
  return toEpisode(events, id);
}

const prior = drags(8, "prior", (i) => 350 + (i % 5) * 40);

describe("detectSessionDrift", () => {
  it("calls a uniformly faster session drift and suggests a new label", () => {
    const fast = drags(8, "fast", (i) => 110 + (i % 3) * 5);
    const [drift] = detectSessionDrift(prior, fast);
    expect(drift!.verdict).toBe("drift");
    expect(drift!.suggestedLabel).toBe("desk/drag-fast");
    // Sample rate co-moves with speed here (fixed step count) but never names the label.
    expect(drift!.shifted.map((f) => f.feature)).toEqual(expect.arrayContaining(["peakSpeed", "sampleRateHz"]));
    expect(drift!.message).toContain('"desk/drag-fast"');
  });

  it("detects a consistently more curved session as a path-efficiency drop", () => {
    const curved = drags(6, "bow", (i) => 350 + (i % 5) * 40, "desk/drag", 0.6);
    const [drift] = detectSessionDrift(prior, curved);
    expect(drift!.verdict).toBe("drift");
    const efficiency = drift!.shifted.find((f) => f.feature === "pathEfficiency");
    expect(efficiency).toMatchObject({ consistent: true, agreement: 1 });
    expect(efficiency!.shift).toBeLessThan(-4);
    // The label is named after the largest consistent shift.
    const top = drift!.shifted.find((f) => f.consistent && f.feature !== "sampleRateHz")!;
    expect(drift!.suggestedLabel).toBe(suggestDriftLabel("desk/drag", top));
  });

  it("calls a scattered session with vetoes glitches, not drift", () => {
    const mixed = [
      flick("g-0"),
      teleport("g-1"),
      ...drags(2, "slow", () => 4000),
      teleport("g-4"),
      flick("g-5"),
    ];
    const [result] = detectSessionDrift(prior, mixed);
    expect(result!.verdict).toBe("glitches");
    expect(result!.suggestedLabel).toBeUndefined();
  });

  it("is stable when the session matches the baseline", () => {
    const same = drags(6, "same", (i) => 360 + (i % 4) * 35);
    const [result] = detectSessionDrift(prior, same);
    expect(result).toMatchObject({ verdict: "stable", flagged: 0 });
  });

  it("is insufficient without a baseline profile or with too few new demonstrations", () => {
    const fast = drags(8, "fast", () => 110);
    expect(detectSessionDrift(prior.slice(0, 2), fast)[0]!.verdict).toBe("insufficient");
    expect(detectSessionDrift(prior, fast.slice(0, 3))[0]!.verdict).toBe("insufficient");
  });

  it("assesses each label separately", () => {
    const otherPrior = drags(5, "op", (i) => 350 + i * 30, "desk/other");
    const fast = drags(6, "fast", () => 115);
    const same = drags(5, "os", (i) => 360 + i * 30, "desk/other");
    const results = detectSessionDrift([...prior, ...otherPrior], [...fast, ...same]);
    expect(results.map((r) => [r.label, r.verdict])).toEqual([
      ["desk/drag", "drift"],
      ["desk/other", "stable"],
    ]);
  });

  it("names the direction of the dominant feature", () => {
    const base = { baselineMedian: 1, newMedian: 0.5, agreement: 1, cohesion: 0.1, consistent: true };
    expect(suggestDriftLabel("a/b", { ...base, feature: "pathEfficiency", shift: -7 })).toBe("a/b-curved");
    expect(suggestDriftLabel("a/b", { ...base, feature: "peakSpeed", shift: -7 })).toBe("a/b-slow");
  });
});
