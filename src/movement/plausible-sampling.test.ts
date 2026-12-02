import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { FileCaptureConsentStore } from "../capture/consent-store.js";
import { defaultCapturePolicy } from "../capture/trajectory.js";
import { MOVEMENT_DATASET_VERSION, pointerAnchors, type MovementEpisode, type MovementEvent } from "./events.js";
import { TemplateMovementModel, type MovementGenerateRequest, type MovementModel } from "./model.js";
import { assessPlausibility, episodeKinematics, fitPlausibilityProfile } from "./plausibility.js";
import {
  NoPlausibleCandidateError,
  generatePlausible,
  measurePlausibilityRejection,
  perturbEpisode,
  samplePerturbation,
} from "./plausible-sampling.js";
import { synthesizeDrag } from "./source.js";
import { FileMovementDatasetStore } from "./store.js";

const screen = { width: 1920, height: 1080 };

function episode(id: string, events: MovementEvent[], label = "drag-file"): MovementEpisode {
  return { version: MOVEMENT_DATASET_VERSION, id, label, createdAt: "2026-12-02T00:00:00.000Z", source: "simulated", screen, events };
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

/** A buggy model that emits constant-velocity straight lines ("lerp"). */
class LerpModel implements MovementModel {
  readonly kind = "lerp";
  train() {
    return { labels: [], skipped: [] };
  }
  labels() {
    return ["drag-file"];
  }
  generate(request: MovementGenerateRequest): MovementEpisode {
    const start = request.start ?? { x: 200, y: 300 };
    const end = request.end ?? { x: 700, y: 450 };
    const events: MovementEvent[] = [{ type: "pointer.down", t: 0, x: start.x, y: start.y, button: "left" }];
    for (let i = 1; i <= 20; i += 1) {
      events.push({ type: "pointer.move", t: i * 25, x: start.x + ((end.x - start.x) * i) / 20, y: start.y + ((end.y - start.y) * i) / 20 });
    }
    events.push({ type: "pointer.up", t: 500, x: end.x, y: end.y, button: "left" });
    return episode("lerp", events, request.label);
  }
}

describe("plausibility-guided rejection sampling", () => {
  it("samples deterministic, monotone-safe perturbations", () => {
    expect(samplePerturbation(7)).toEqual(samplePerturbation(7));
    expect(samplePerturbation(7)).not.toEqual(samplePerturbation(8));
    for (let seed = 1; seed < 200; seed += 1) {
      const p = samplePerturbation(seed, { skew: 0.9, peak: 0.9 });
      expect(Math.abs(p.skew) + Math.abs(p.peak)).toBeLessThan(1);
      expect(p.durationScale).toBeGreaterThan(0);
    }
  });

  it("perturbs without moving endpoints, reordering time, or leaving the screen", () => {
    const base = humanDrags(1)[0]!;
    const out = perturbEpisode(base, { skew: 0.3, peak: 0.5, bow: 0.08, durationScale: 1.1 });
    expect(pointerAnchors(out)).toEqual(pointerAnchors(base));
    const times = out.events.map((e) => e.t);
    expect([...times].sort((a, b) => a - b)).toEqual(times);
    const k = episodeKinematics(out);
    expect(k.timeReversed).toBe(false);
    expect(k.offScreenEvents).toBe(0);
    // Bow near the screen edge is clamped, never off screen.
    const edge = episode("edge", [
      { type: "pointer.down", t: 0, x: 0, y: 0, button: "left" },
      { type: "pointer.move", t: 100, x: 500, y: 0 },
      { type: "pointer.up", t: 200, x: 1000, y: 0, button: "left" },
    ]);
    expect(episodeKinematics(perturbEpisode(edge, { skew: 0, peak: 0, bow: -0.2, durationScale: 1 })).offScreenEvents).toBe(0);
    expect(() => perturbEpisode(base, { skew: 0.6, peak: 0.5, bow: 0, durationScale: 1 })).toThrow(/monotone/);
  });

  it("returns the raw output on the first attempt when it is already plausible", () => {
    const demos = humanDrags(8);
    const model = new TemplateMovementModel();
    model.train(demos);
    const profile = fitPlausibilityProfile(demos);
    const result = generatePlausible(model, profile, { label: "drag-file", start: { x: 300, y: 600 }, end: { x: 800, y: 500 } });
    expect(result.attempts).toBe(1);
    expect(result.perturbation).toBeUndefined();
    expect(result.assessment.plausible).toBe(true);
  });

  it("recovers a plausible movement from a robotic model by perturbing its output", () => {
    const profile = fitPlausibilityProfile(humanDrags());
    const model = new LerpModel();
    const request = { label: "drag-file", start: { x: 200, y: 300 }, end: { x: 700, y: 450 } };
    expect(assessPlausibility(profile, model.generate(request)).plausible).toBe(false);

    const result = generatePlausible(model, profile, request, { maxAttempts: 64, perturbation: { peak: 0.9, skew: 0.2 } });
    expect(result.attempts).toBeGreaterThan(1);
    expect(result.perturbation).toBeDefined();
    expect(assessPlausibility(profile, result.episode).plausible).toBe(true);
    expect(pointerAnchors(result.episode)).toEqual(pointerAnchors(model.generate(request)));
    expect(result.candidates[0]!.plausible).toBe(false);
    expect(result.candidates.at(-1)!.plausible).toBe(true);
  });

  it("gives up with every assessment when the budget runs out, and stops early on hard vetoes", () => {
    const profile = fitPlausibilityProfile(humanDrags());
    const model = new LerpModel();
    const request = { label: "drag-file", start: { x: 200, y: 300 }, end: { x: 700, y: 450 } };
    let error: unknown;
    try {
      generatePlausible(model, profile, request, { maxAttempts: 3, perturbation: { peak: 0, skew: 0, bow: 0, duration: 0 } });
    } catch (e) {
      error = e;
    }
    expect(error).toBeInstanceOf(NoPlausibleCandidateError);
    expect((error as NoPlausibleCandidateError).candidates).toHaveLength(3);
    expect((error as NoPlausibleCandidateError).message).toMatch(/after 3 attempt/);

    // Unknown label: perturbation cannot help, so only one candidate is tried.
    const unknown = (() => {
      try {
        generatePlausible(model, profile, { ...request, label: "resize-window" }, { maxAttempts: 10 });
      } catch (e) {
        return e as NoPlausibleCandidateError;
      }
      return undefined;
    })();
    expect(unknown?.candidates).toHaveLength(1);
  });

  it("measures raw rejection rate as a model-quality metric", () => {
    const demos = humanDrags(8);
    const profile = fitPlausibilityProfile(demos);
    const template = new TemplateMovementModel();
    template.train(demos);
    const requests = [0, 1, 2, 3].map((i) => ({ label: "drag-file", start: { x: 250 + i * 40, y: 320 }, end: { x: 760 + i * 20, y: 470 } }));
    const good = measurePlausibilityRejection(template, profile, requests);
    const bad = measurePlausibilityRejection(new LerpModel(), profile, requests, { maxAttempts: 2, perturbation: { peak: 0, skew: 0, bow: 0, duration: 0 } });
    expect(good).toMatchObject({ requests: 4, rawRejected: 0, rawRejectionRate: 0, unrecovered: 0, meanAttempts: 1 });
    expect(bad).toMatchObject({ requests: 4, rawRejected: 4, rawRejectionRate: 1, unrecovered: 4, meanAttempts: 2 });
  });

  it("persists plausibility profiles beside models in the movement store", async () => {
    const root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-plaus-"));
    try {
      const store = new FileMovementDatasetStore({
        rootDir: root,
        consent: new FileCaptureConsentStore(path.join(root, "consent.json")),
        policy: () => defaultCapturePolicy(),
      });
      expect(await store.loadPlausibilityProfile("desk")).toBeUndefined();
      const profile = fitPlausibilityProfile(humanDrags());
      const file = await store.savePlausibilityProfile("desk", profile);
      expect(file).toBe(path.join(root, "models", "desk.plausibility.json"));
      expect(await store.loadPlausibilityProfile("desk")).toEqual(profile);
      await fs.promises.writeFile(file, JSON.stringify({ kind: "template" }));
      await expect(store.loadPlausibilityProfile("desk")).rejects.toThrow(/not a movement plausibility profile/);
      expect(() => store.plausibilityProfilePath("../escape")).toThrow(/invalid model name/);
    } finally {
      await fs.promises.rm(root, { recursive: true, force: true });
    }
  });
});
