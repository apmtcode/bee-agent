import { describe, expect, it } from "vitest";
import { MOVEMENT_DATASET_VERSION, type MovementEpisode, type MovementEvent } from "./events.js";
import {
  IncrementalGestureCounter,
  describeGestureCounts,
  quotaMet,
  quotaRemaining,
  type GestureCounts,
} from "./gesture-counter.js";
import { segmentEpisode, type MovementSegmentKind, type SegmentEpisodeOptions } from "./segment.js";
import { seededRandom, synthesizeDrag } from "./source.js";

function batchCounts(events: MovementEvent[], options: SegmentEpisodeOptions = {}, minEvents = 2): GestureCounts {
  const episode: MovementEpisode = {
    version: MOVEMENT_DATASET_VERSION,
    id: "e",
    label: "x",
    createdAt: new Date(0).toISOString(),
    source: "simulated",
    screen: { width: 1920, height: 1080 },
    events,
  };
  const counts: GestureCounts = {};
  for (const s of segmentEpisode(episode, { ...options, label: (k) => k }).segments) {
    if (s.events.filter((e) => e.type !== "window.focus").length < minEvents) continue;
    const k = s.label as MovementSegmentKind;
    counts[k] = (counts[k] ?? 0) + 1;
  }
  return counts;
}

/** Random but well-formed-ish desk activity: drags, clicks, moves, scrolls, typing, chords, focus changes, stuck presses. */
function randomActivity(seed: number, gestures: number): MovementEvent[] {
  const rnd = seededRandom(seed);
  const out: MovementEvent[] = [];
  let t = 0;
  const gap = () => (rnd() < 0.5 ? 50 + rnd() * 300 : 450 + rnd() * 1500);
  for (let g = 0; g < gestures; g += 1) {
    t += gap();
    const r = rnd();
    const x = 100 + rnd() * 800;
    const y = 100 + rnd() * 600;
    if (r < 0.2) {
      out.push(...synthesizeDrag({ from: { x, y }, to: { x: x + 200, y: y + 50 }, seed: g + seed, startT: t, durationMs: 300, steps: 6 }));
      t += 300;
    } else if (r < 0.35) {
      out.push({ type: "pointer.down", t, x, y, button: "left" }, { type: "pointer.up", t: t + 60, x, y, button: "left" });
      t += 60;
    } else if (r < 0.5) {
      for (let k = 0; k < 5; k += 1) out.push({ type: "pointer.move", t: t + k * 16, x: x + k * 20, y });
      t += 64;
    } else if (r < 0.6) {
      for (let k = 0; k < 3; k += 1) out.push({ type: "scroll", t: t + k * 30, x, y, dx: 0, dy: 40 } as MovementEvent);
      t += 60;
    } else if (r < 0.75) {
      for (const key of ["h", "i"]) {
        out.push({ type: "key.down", t, key }, { type: "key.up", t: t + 40, key });
        t += 90;
      }
    } else if (r < 0.85) {
      out.push({ type: "key.down", t, key: "Shift" });
      out.push({ type: "pointer.down", t: t + 30, x, y, button: "left" }, { type: "pointer.up", t: t + 90, x, y, button: "left" });
      out.push({ type: "key.up", t: t + 120, key: "Shift" });
      t += 120;
    } else if (r < 0.95) {
      out.push({ type: "window.focus", t, appId: `app.${g % 3}`, title: "w" } as MovementEvent);
    } else {
      // A press interrupted by a focus change: the segmenter drops it.
      out.push({ type: "pointer.down", t, x, y, button: "left" });
      out.push({ type: "window.focus", t: t + 100, appId: "app.z", title: "z" } as MovementEvent);
      out.push({ type: "pointer.up", t: t + 200, x, y, button: "left" });
      t += 200;
    }
  }
  return out;
}

describe("IncrementalGestureCounter", () => {
  it("matches batch segmentation on random activity (final counts)", () => {
    for (let seed = 1; seed <= 40; seed += 1) {
      const events = randomActivity(seed, 60);
      const counter = new IncrementalGestureCounter();
      for (const e of events) counter.push(e);
      expect(counter.final(), `seed ${seed}`).toEqual(batchCounts(events));
    }
  });

  it("honours segment options (kinds, dragThreshold) and minSegmentEvents like the batch path", () => {
    const events = randomActivity(7, 80);
    const options: SegmentEpisodeOptions = { kinds: ["drag", "click", "typing"], dragThresholdPx: 30 };
    const counter = new IncrementalGestureCounter({ ...options, minSegmentEvents: 3 });
    for (const e of events) counter.push(e);
    expect(counter.final()).toEqual(batchCounts(events, options, 3));
  });

  it("keeps its buffer bounded by sealing at idle gaps", () => {
    const counter = new IncrementalGestureCounter();
    let t = 0;
    let maxBuffered = 0;
    for (let i = 0; i < 200; i += 1) {
      counter.push({ type: "pointer.down", t, x: 10, y: 10, button: "left" });
      counter.push({ type: "pointer.up", t: t + 50, x: 10, y: 10, button: "left" });
      t += 1000;
      maxBuffered = Math.max(maxBuffered, counter.snapshot().buffered);
    }
    expect(maxBuffered).toBeLessThanOrEqual(3);
    expect(counter.final()).toEqual({ click: 200 });
  });

  it("reports the tail gesture as pending, not counted, and reports seals", () => {
    const counter = new IncrementalGestureCounter();
    const drag = synthesizeDrag({ from: { x: 0, y: 0 }, to: { x: 300, y: 0 }, startT: 0, durationMs: 300, steps: 5 });
    const sealedFlags = drag.map((e) => counter.push(e));
    expect(sealedFlags.some(Boolean)).toBe(false);
    expect(counter.snapshot()).toMatchObject({ counts: {}, total: 0, pending: "drag" });
    // A click after a pause seals the drag.
    expect(counter.push({ type: "pointer.down", t: 2000, x: 5, y: 5, button: "left" })).toBe(true);
    counter.push({ type: "pointer.up", t: 2050, x: 5, y: 5, button: "left" });
    expect(counter.snapshot()).toMatchObject({ counts: { drag: 1 }, total: 1, pending: "click" });
    expect(counter.final()).toEqual({ drag: 1, click: 1 });
  });

  it("does not seal while a key is held across a long pause (chord stays one gesture)", () => {
    const counter = new IncrementalGestureCounter();
    counter.push({ type: "key.down", t: 0, key: "Shift" });
    expect(counter.push({ type: "pointer.down", t: 2000, x: 1, y: 1, button: "left" })).toBe(false);
    counter.push({ type: "pointer.up", t: 2050, x: 1, y: 1, button: "left" });
    counter.push({ type: "key.up", t: 2100, key: "Shift" });
    expect(counter.final()).toEqual({ chord: 1 });
  });
});

describe("quota helpers", () => {
  it("quotaMet / quotaRemaining", () => {
    expect(quotaMet({ drag: 3 }, { drag: 3 })).toBe(true);
    expect(quotaMet({ drag: 3 }, { drag: 3, click: 1 })).toBe(false);
    expect(quotaMet({ drag: 3 }, {})).toBe(false);
    expect(quotaRemaining({ drag: 1, click: 9 }, { drag: 3, click: 2 })).toEqual({ drag: 2 });
  });

  it("describeGestureCounts", () => {
    expect(describeGestureCounts({ click: 30, drag: 12, typing: 1 })).toBe("30 clicks, 12 drags, 1 typing burst");
    expect(describeGestureCounts({})).toBe("no gestures yet");
  });
});
