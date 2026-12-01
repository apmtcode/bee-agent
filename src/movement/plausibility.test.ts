import { describe, expect, it } from "vitest";
import { MOVEMENT_DATASET_VERSION, type MovementEpisode, type MovementEvent } from "./events.js";
import { TemplateMovementModel } from "./model.js";
import {
  ImplausibleEpisodeError,
  assertPlausible,
  assessPlausibility,
  episodeKinematics,
  fitPlausibilityProfile,
  parsePlausibilityProfile,
} from "./plausibility.js";
import { synthesizeDrag } from "./source.js";

const screen = { width: 1920, height: 1080 };

function episode(id: string, events: MovementEvent[], label = "drag-file"): MovementEpisode {
  return { version: MOVEMENT_DATASET_VERSION, id, label, createdAt: "2026-11-30T00:00:00.000Z", source: "simulated", screen, events };
}

function humanDrags(count = 8): MovementEpisode[] {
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

/** Constant-velocity straight line: what a buggy "lerp" generator produces. */
function roboticDrag(): MovementEpisode {
  const events: MovementEvent[] = [{ type: "pointer.down", t: 0, x: 200, y: 300, button: "left" }];
  for (let i = 1; i <= 20; i += 1) events.push({ type: "pointer.move", t: i * 25, x: 200 + i * 25, y: 300 + i * 7.5 });
  events.push({ type: "pointer.up", t: 500, x: 700, y: 450, button: "left" });
  return episode("robot", events);
}

describe("movement plausibility", () => {
  it("extracts human-like kinematics from a minimum-jerk drag", () => {
    const k = episodeKinematics(humanDrags(1)[0]!);
    expect(k.timeReversed).toBe(false);
    expect(k.offScreenEvents).toBe(0);
    expect(k.maxZeroTimeJumpPx).toBeLessThan(1);
    expect(k.features.peakToMeanSpeed).toBeGreaterThan(1.5);
    expect(k.features.timeToPeak).toBeGreaterThan(0.3);
    expect(k.features.timeToPeak).toBeLessThan(0.7);
    expect(k.features.pathEfficiency).toBeGreaterThan(0.8);
  });

  it("accepts held-out human demonstrations and the model's retargeted output", () => {
    const demos = humanDrags(8);
    const profile = fitPlausibilityProfile(demos.slice(0, 6));
    expect(profile.labels.map((l) => l.label)).toEqual(["drag-file"]);
    for (const heldOut of demos.slice(6)) {
      expect(assessPlausibility(profile, heldOut).reasons).toEqual([]);
    }
    const model = new TemplateMovementModel();
    model.train(demos);
    const generated = model.generate({ label: "drag-file", start: { x: 300, y: 600 }, end: { x: 800, y: 500 } });
    const assessment = assessPlausibility(profile, generated);
    expect(assessment.reasons).toEqual([]);
    expect(assessment.plausible).toBe(true);
    expect(assessment.worst?.score).toBeLessThan(6);
  });

  it("rejects robotic constant-velocity paths on the speed-profile shape", () => {
    const profile = fitPlausibilityProfile(humanDrags());
    const assessment = assessPlausibility(profile, roboticDrag());
    expect(assessment.plausible).toBe(false);
    expect(assessment.reasons.some((r) => r.startsWith("peakToMeanSpeed"))).toBe(true);
    expect(() => assertPlausible(profile, roboticDrag())).toThrow(ImplausibleEpisodeError);
  });

  it("hard-vetoes teleports, off-screen input, and reversed time regardless of profile", () => {
    const profile = fitPlausibilityProfile(humanDrags());
    const base = humanDrags(1)[0]!.events;
    const teleport = [...base];
    teleport.splice(5, 0, { type: "pointer.move", t: base[4]!.t, x: 1500, y: 900 });
    const offScreen = base.map((e) => (e.type === "pointer.move" ? { ...e, x: e.x + 1500 } : e));
    const reversed = [...base];
    [reversed[3], reversed[4]] = [reversed[4]!, reversed[3]!];

    const t = assessPlausibility(profile, episode("tp", teleport), { allowUnknownLabel: true });
    expect(t.reasons.some((r) => r.includes("teleports"))).toBe(true);
    const o = assessPlausibility(profile, episode("off", offScreen));
    expect(o.reasons.some((r) => r.includes("off screen"))).toBe(true);
    const r = assessPlausibility(profile, episode("rev", reversed));
    expect(r.reasons).toContain("timestamps go backwards");
  });

  it("refuses unknown labels unless allowed, and honours ignore / per-feature limits", () => {
    const profile = fitPlausibilityProfile(humanDrags());
    const stranger = { ...humanDrags(1)[0]!, label: "resize-window" };
    expect(assessPlausibility(profile, stranger).reasons[0]).toMatch(/no plausibility profile/);
    expect(assessPlausibility(profile, stranger, { allowUnknownLabel: true }).plausible).toBe(true);

    const robot = roboticDrag();
    const failing = assessPlausibility(profile, robot).reasons.map((r) => r.split("=")[0]!);
    const relaxed = assessPlausibility(profile, robot, {
      ignore: ["peakToMeanSpeed"],
      featureMaxScore: Object.fromEntries(failing.map((f) => [f, 1e9])),
    });
    expect(relaxed.plausible).toBe(true);
    expect(relaxed.scores.peakToMeanSpeed).toBeUndefined();
  });

  it("skips labels with too few demonstrations and round-trips through JSON", () => {
    const demos = [...humanDrags(4), episode("solo", humanDrags(1)[0]!.events, "rare")];
    const profile = fitPlausibilityProfile(demos, { minDemonstrations: 3 });
    expect(profile.labels.map((l) => l.label)).toEqual(["drag-file"]);
    const parsed = parsePlausibilityProfile(JSON.parse(JSON.stringify(profile)));
    expect(parsed).toEqual(profile);
    expect(() => parsePlausibilityProfile({ kind: "template" })).toThrow(/not a movement plausibility profile/);
    expect(() =>
      parsePlausibilityProfile({ ...profile, labels: [{ label: "x", demonstrations: 1, features: { bogus: { median: 1, mad: 0 } } }] }),
    ).toThrow(/unknown plausibility feature/);
  });
});
