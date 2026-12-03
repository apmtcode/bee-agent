import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { FileCaptureConsentStore } from "../capture/consent-store.js";
import { defaultCapturePolicy, type CapturePolicy } from "../capture/trajectory.js";
import type { MovementEpisode } from "./events.js";
import { TemplateMovementModel } from "./model.js";
import {
  DEFAULT_MOVEMENT_CANDIDATES,
  assignMovementFolds,
  crossValidateMovementModels,
  selectMovementModel,
  trainAndPromoteMovementModel,
  type MovementCandidateScore,
  type MovementPromotionRecord,
} from "./promotion.js";
import { RegressionMovementModel } from "./regression-model.js";
import { SimulatedInputEventSource, recordEpisode, synthesizeDrag } from "./source.js";
import { FileMovementDatasetStore, deserializeMovementModel } from "./store.js";

const NOW = new Date("2026-12-03T00:00:00.000Z");

/** Direction-dependent bow + Fitts duration: regression should beat the template. */
async function styledDrag(id: string, angleDeg: number, distance: number, seed: number, label = "drag") {
  const from = { x: 900, y: 500 };
  const theta = (angleDeg * Math.PI) / 180;
  const to = { x: Math.round(from.x + distance * Math.cos(theta)), y: Math.round(from.y + distance * Math.sin(theta)) };
  const durationMs = Math.round(150 + 110 * Math.log2(1 + distance / 20));
  const source = new SimulatedInputEventSource(
    synthesizeDrag({ from, to, durationMs, curvature: 0.25 * Math.cos(theta), jitter: 0.5, seed, steps: 24 }),
  );
  return await recordEpisode(source, { id, label, now: () => NOW });
}

async function styledSet(count: number, label = "drag"): Promise<MovementEpisode[]> {
  const out: MovementEpisode[] = [];
  for (let i = 0; i < count; i += 1) {
    out.push(await styledDrag(`${label}-${String(i).padStart(2, "0")}`, (i * 47) % 360, 150 + ((i * 83) % 350), i + 1, label));
  }
  return out;
}

function score(name: string, kind: string, err: number, evaluated = 10): MovementCandidateScore {
  return { name, kind, evaluated, meanNormalizedError: err, meanErrorPx: err * 100, foldErrors: [err], foldStdDev: 0 };
}

describe("assignMovementFolds", () => {
  it("deals each label round-robin by sorted id, independent of input order", async () => {
    const episodes = [...(await styledSet(5, "a")), ...(await styledSet(3, "b"))];
    const forward = assignMovementFolds(episodes, 3);
    const reversed = assignMovementFolds(episodes.slice().reverse(), 3);
    expect([...forward.entries()].sort()).toEqual([...reversed.entries()].sort());
    expect(episodes.filter((e) => e.label === "a").map((e) => forward.get(e.id))).toEqual([0, 1, 2, 0, 1]);
    expect(episodes.filter((e) => e.label === "b").map((e) => forward.get(e.id))).toEqual([0, 1, 2]);
  });
});

describe("crossValidateMovementModels", () => {
  it("ranks the regression model first on a direction-dependent style", async () => {
    const episodes = await styledSet(15);
    const cv = crossValidateMovementModels(DEFAULT_MOVEMENT_CANDIDATES, episodes, { folds: 5 });
    expect(cv.folds).toBe(5);
    expect(cv.scores.map((s) => s.kind)).toEqual(["regression", "template"]);
    for (const s of cv.scores) {
      expect(s.evaluated).toBe(15);
      expect(s.foldErrors).toHaveLength(5);
      expect(Number.isFinite(s.foldStdDev)).toBe(true);
    }
    expect(cv.scores[0]!.meanNormalizedError).toBeLessThan(cv.scores[1]!.meanNormalizedError * 0.5);
  });

  it("caps folds at the largest label count and reports no folds without enough data", async () => {
    const three = await styledSet(3);
    expect(crossValidateMovementModels(DEFAULT_MOVEMENT_CANDIDATES, three, { folds: 10 }).folds).toBe(3);

    const one = await styledSet(1);
    const cv = crossValidateMovementModels(DEFAULT_MOVEMENT_CANDIDATES, one);
    expect(cv.folds).toBe(0);
    expect(cv.scores.every((s) => s.evaluated === 0)).toBe(true);
    expect(cv.scores.map((s) => s.kind).sort()).toEqual(["regression", "template"]);
  });
});

describe("selectMovementModel", () => {
  const candidates = DEFAULT_MOVEMENT_CANDIDATES;

  it("picks the best score when there is no incumbent", () => {
    const decision = selectMovementModel([score("regression", "regression", 0.02), score("template", "template", 0.03)], candidates);
    expect(decision).toEqual({ winner: { name: "regression", kind: "regression" }, reason: "best-score" });
  });

  it("keeps the incumbent unless the challenger clears the margin", () => {
    const close = selectMovementModel(
      [score("regression", "regression", 0.097), score("template", "template", 0.1)],
      candidates,
      { incumbentKind: "template", minRelativeImprovement: 0.05 },
    );
    expect(close.winner.kind).toBe("template");
    expect(close.reason).toBe("incumbent-within-margin");
    expect(close.challenger?.kind).toBe("regression");
    expect(close.challenger?.relativeImprovement).toBeCloseTo(0.03);

    const clear = selectMovementModel(
      [score("regression", "regression", 0.05), score("template", "template", 0.1)],
      candidates,
      { incumbentKind: "template" },
    );
    expect(clear).toEqual({ winner: { name: "regression", kind: "regression" }, reason: "best-score" });
  });

  it("falls back to the incumbent, else the first candidate, without scores", () => {
    const empty = [score("template", "template", 0, 0), score("regression", "regression", 0, 0)];
    expect(selectMovementModel(empty, candidates)).toEqual({
      winner: { name: "template", kind: "template" },
      reason: "insufficient-data",
    });
    expect(selectMovementModel(empty, candidates, { incumbentKind: "regression" }).winner.kind).toBe("regression");
  });
});

describe("deserializeMovementModel", () => {
  it("dispatches on kind and rejects unknown artifacts", async () => {
    const episodes = await styledSet(4);
    const template = new TemplateMovementModel();
    template.train(episodes);
    const regression = new RegressionMovementModel();
    regression.train(episodes);
    expect(deserializeMovementModel(JSON.parse(JSON.stringify(template.toJSON()))).kind).toBe("template");
    expect(deserializeMovementModel(JSON.parse(JSON.stringify(regression.toJSON()))).kind).toBe("regression");
    expect(() => deserializeMovementModel({ kind: "mystery" })).toThrow(/unknown movement model kind/);
    expect(() => deserializeMovementModel(null)).toThrow(/unknown movement model kind/);
  });
});

describe("trainAndPromoteMovementModel", () => {
  let root: string;
  let consent: FileCaptureConsentStore;
  let policy: CapturePolicy;
  let store: FileMovementDatasetStore;

  beforeEach(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-promotion-"));
    consent = new FileCaptureConsentStore(path.join(root, "consent.json"));
    policy = { ...defaultCapturePolicy(), allowTrainingExport: true };
    store = new FileMovementDatasetStore({ rootDir: path.join(root, "movement"), consent, policy: () => policy, now: () => NOW });
    await consent.create({ tier: "app", purpose: "learn drags" });
  });

  afterEach(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  it("is gated by allowTrainingExport", async () => {
    await store.append(await styledSet(4));
    policy = { ...policy, allowTrainingExport: false };
    await expect(trainAndPromoteMovementModel(store, { name: "drags" })).rejects.toThrow(/allowTrainingExport/);
    expect(fs.existsSync(store.modelPath("drags"))).toBe(false);
  });

  it("persists the winner, its fold scores, and a loadable artifact", async () => {
    await store.append(await styledSet(15));
    const result = await trainAndPromoteMovementModel(store, { name: "drags", now: () => NOW });
    expect(result.record.winner.kind).toBe("regression");
    expect(result.record.reason).toBe("best-score");
    expect(result.record.episodes).toBe(15);
    expect(result.record.labels).toEqual(["drag"]);
    expect(result.record.regressed).toBe(false);
    expect(result.record.previous).toBeUndefined();

    const loaded = await store.loadAnyModel("drags");
    expect(loaded?.kind).toBe("regression");
    expect(loaded?.labels()).toEqual(["drag"]);
    const reread = await store.loadPromotionRecord<MovementPromotionRecord>("drags");
    expect(reread).toEqual(result.record);
    expect(result.recordPath).toBe(store.promotionRecordPath("drags"));
  });

  it("links to the previous record and flags a cross-validated regression", async () => {
    await store.append(await styledSet(15));
    const first = await trainAndPromoteMovementModel(store, { name: "drags", now: () => NOW });

    // A clearly worse previous score would not regress; fake a much better one to force the flag.
    const better = {
      ...first.record,
      scores: first.record.scores.map((s) => ({ ...s, meanNormalizedError: s.meanNormalizedError / 10 })),
    };
    await store.savePromotionRecord("drags", better);
    const second = await trainAndPromoteMovementModel(store, { name: "drags", now: () => NOW });
    expect(second.record.previous?.kind).toBe("regression");
    expect(second.record.previous?.createdAt).toBe(NOW.toISOString());
    expect(second.record.regressed).toBe(true);
  });

  it("keeps a template incumbent when the regression win is inside the margin", async () => {
    await store.append(await styledSet(15));
    const first = await trainAndPromoteMovementModel(store, { name: "drags" });
    await store.savePromotionRecord("drags", { ...first.record, winner: { name: "template", kind: "template" } });
    const second = await trainAndPromoteMovementModel(store, { name: "drags", minRelativeImprovement: 0.999 });
    expect(second.record.winner.kind).toBe("template");
    expect(second.record.reason).toBe("incumbent-within-margin");
    expect((await store.loadAnyModel("drags"))?.kind).toBe("template");
  });

  it("falls back to the template with a single demonstration", async () => {
    await store.append(await styledSet(1));
    const result = await trainAndPromoteMovementModel(store, { name: "one" });
    expect(result.record.folds).toBe(0);
    expect(result.record.reason).toBe("insufficient-data");
    expect(result.record.winner.kind).toBe("template");
    expect((await store.loadModel("one"))?.labels()).toEqual(["drag"]);
  });
});
