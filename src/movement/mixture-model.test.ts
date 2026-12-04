import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { FileCaptureConsentStore } from "../capture/consent-store.js";
import { defaultCapturePolicy, type CapturePolicy } from "../capture/trajectory.js";
import type { MovementEpisode } from "./events.js";
import { MixtureMovementModel } from "./mixture-model.js";
import { evaluateMovementModel, TemplateMovementModel } from "./model.js";
import {
  DEFAULT_MOVEMENT_CANDIDATES,
  crossValidateMovementModels,
  selectPerLabelMovementModels,
  trainAndPromoteMovementModel,
  type MovementCandidateScore,
  type MovementPromotionRecord,
} from "./promotion.js";
import { RegressionMovementModel } from "./regression-model.js";
import { SimulatedInputEventSource, recordEpisode, synthesizeDrag } from "./source.js";
import { FileMovementDatasetStore, deserializeMovementModel } from "./store.js";

const NOW = new Date("2026-12-03T00:00:00.000Z");

/** Direction-dependent bow + Fitts duration: the regression model wins this style. */
async function styledSet(count: number, label: string): Promise<MovementEpisode[]> {
  const out: MovementEpisode[] = [];
  for (let i = 0; i < count; i += 1) {
    const from = { x: 900, y: 500 };
    const theta = (((i * 47) % 360) * Math.PI) / 180;
    const distance = 150 + ((i * 83) % 350);
    const to = { x: Math.round(from.x + distance * Math.cos(theta)), y: Math.round(from.y + distance * Math.sin(theta)) };
    const durationMs = Math.round(150 + 110 * Math.log2(1 + distance / 20));
    const source = new SimulatedInputEventSource(
      synthesizeDrag({ from, to, durationMs, curvature: 0.25 * Math.cos(theta), jitter: 0.5, seed: i + 1, steps: 24 }),
    );
    out.push(await recordEpisode(source, { id: `${label}-${String(i).padStart(2, "0")}`, label, now: () => NOW }));
  }
  return out;
}

function labelScore(name: string, kind: string, perLabel: Record<string, number>): MovementCandidateScore {
  return {
    name,
    kind,
    evaluated: 10,
    meanNormalizedError: 0.1,
    meanErrorPx: 10,
    foldErrors: [],
    foldStdDev: 0,
    perLabel: Object.fromEntries(
      Object.entries(perLabel).map(([label, err]) => [label, { evaluated: 5, meanNormalizedError: err, meanErrorPx: err * 100 }]),
    ),
  };
}

describe("MixtureMovementModel", () => {
  it("routes each label to its own sub-model and round-trips through JSON", async () => {
    const episodes = [...(await styledSet(6, "drag")), ...(await styledSet(3, "nudge"))];
    const mixture = new MixtureMovementModel({ drag: "regression" }, DEFAULT_MOVEMENT_CANDIDATES);
    const report = mixture.train(episodes);
    expect(mixture.labels()).toEqual(["drag", "nudge"]);
    expect(mixture.routeTable()).toEqual({ drag: "regression", nudge: "template" });
    expect(report.labels.map((l) => l.label).sort()).toEqual(["drag", "nudge"]);

    const request = { label: "drag", start: { x: 100, y: 100 }, end: { x: 400, y: 260 } };
    const regression = new RegressionMovementModel();
    regression.train(episodes.filter((e) => e.label === "drag"));
    expect(mixture.generate(request).events).toEqual(regression.generate(request).events);

    const restored = deserializeMovementModel(JSON.parse(JSON.stringify(mixture.toJSON())));
    expect(restored.kind).toBe("mixture");
    expect((restored as MixtureMovementModel).routeTable()).toEqual(mixture.routeTable());
    expect(restored.generate(request).events).toEqual(mixture.generate(request).events);
    expect(() => restored.generate({ label: "missing" })).toThrow(/no learned movement/);
  });

  it("rejects unknown candidates, nested mixtures, and routes whose sub-model lacks the label", async () => {
    const episodes = await styledSet(3, "drag");
    expect(() => new MixtureMovementModel({ drag: "mlp" }, DEFAULT_MOVEMENT_CANDIDATES).train(episodes)).toThrow(/unknown candidate/);
    expect(() => new MixtureMovementModel().train(episodes)).toThrow(/no candidates/);

    const template = new TemplateMovementModel();
    template.train(episodes);
    const nested = { kind: "mixture", version: 1, routes: { drag: { candidate: "x", model: { kind: "mixture", version: 1, routes: {} } } } };
    expect(() => deserializeMovementModel(nested)).toThrow(/nested mixture/);
    const mislabeled = { kind: "mixture", version: 1, routes: { tap: { candidate: "template", model: template.toJSON() } } };
    expect(() => deserializeMovementModel(mislabeled)).toThrow(/lacks the label/);
  });
});

describe("selectPerLabelMovementModels", () => {
  it("picks a winner per label, honours per-label incumbents, and pools the mixture score", () => {
    const scores = [
      labelScore("template", "template", { a: 0.1, b: 0.5, c: 0.2 }),
      labelScore("regression", "regression", { a: 0.4, b: 0.05, c: 0.195 }),
    ];
    const selection = selectPerLabelMovementModels(scores, DEFAULT_MOVEMENT_CANDIDATES, ["a", "b", "c", "d"], {
      incumbentKindByLabel: { c: "template" },
    });
    expect(selection.assignment).toEqual({ a: "template", b: "regression", c: "template", d: "template" });
    expect(selection.decisions.c?.reason).toBe("incumbent-within-margin");
    expect(selection.decisions.d?.reason).toBe("insufficient-data");
    expect(selection.mixtureScore.evaluated).toBe(15);
    expect(selection.mixtureScore.meanNormalizedError).toBeCloseTo((0.1 + 0.05 + 0.2) / 3, 10);
    expect(Object.keys(selection.mixtureScore.perLabel ?? {})).toEqual(["a", "b", "c"]);
  });

  it("is fed by per-label scores from cross-validation", async () => {
    const episodes = [...(await styledSet(10, "drag")), ...(await styledSet(4, "flick"))];
    const cv = crossValidateMovementModels(DEFAULT_MOVEMENT_CANDIDATES, episodes, { folds: 4 });
    for (const score of cv.scores) {
      expect(Object.keys(score.perLabel ?? {})).toEqual(["drag", "flick"]);
      const pooled = Object.values(score.perLabel!).reduce((n, l) => n + l.evaluated, 0);
      expect(pooled).toBe(score.evaluated);
    }
  });
});

describe("trainAndPromoteMovementModel per-label strategy", () => {
  let root: string;
  let policy: CapturePolicy;
  let store: FileMovementDatasetStore;

  beforeEach(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-mixture-"));
    const consent = new FileCaptureConsentStore(path.join(root, "consent.json"));
    policy = { ...defaultCapturePolicy(), allowTrainingExport: true };
    store = new FileMovementDatasetStore({ rootDir: path.join(root, "movement"), consent, policy: () => policy, now: () => NOW });
    await consent.create({ tier: "app", purpose: "learn drags" });
  });

  afterEach(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  it("persists a mixture when labels disagree: regression for the rich label, template for the sparse one", async () => {
    await store.append([...(await styledSet(15, "drag")), ...(await styledSet(1, "tap"))]);
    const result = await trainAndPromoteMovementModel(store, { name: "desk", strategy: "per-label", now: () => NOW });
    expect(result.record.strategy).toBe("per-label");
    expect(result.record.winner).toEqual({ name: "mixture", kind: "mixture" });
    expect(result.record.reason).toBe("per-label");
    expect(result.record.routes?.drag).toMatchObject({ candidate: "regression", reason: "best-score" });
    expect(result.record.routes?.tap).toMatchObject({ candidate: "template", reason: "insufficient-data" });
    expect(result.record.scores.find((s) => s.name === "mixture")?.evaluated).toBe(15);

    const loaded = (await store.loadAnyModel("desk")) as MixtureMovementModel;
    expect(loaded.kind).toBe("mixture");
    expect(loaded.routeTable()).toEqual({ drag: "regression", tap: "template" });
    expect(await store.loadPromotionRecord<MovementPromotionRecord>("desk")).toEqual(result.record);

    // The mixture is at least as good as the best single kind on the rich label.
    const heldOut = await styledSet(20, "drag");
    const fresh = heldOut.slice(15).map((e) => ({ ...e, id: `fresh-${e.id}` }));
    const regression = new RegressionMovementModel();
    regression.train(await store.loadTrainingEpisodes(["drag"]));
    expect(evaluateMovementModel(loaded, fresh).meanErrorPx).toBeCloseTo(evaluateMovementModel(regression, fresh).meanErrorPx, 6);
  });

  it("saves the plain model when every label picks the same candidate, and carries routes as incumbents", async () => {
    await store.append([...(await styledSet(12, "drag")), ...(await styledSet(12, "swipe"))]);
    const first = await trainAndPromoteMovementModel(store, { name: "desk", strategy: "per-label" });
    expect(first.record.winner.kind).toBe("regression");
    expect(first.record.routes?.swipe?.candidate).toBe("regression");
    expect((await store.loadAnyModel("desk"))?.kind).toBe("regression");

    // Pretend last time "swipe" was served by the template: a near-impossible margin keeps it there.
    await store.savePromotionRecord("desk", {
      ...first.record,
      routes: { ...first.record.routes, swipe: { candidate: "template", kind: "template", reason: "best-score" } },
    });
    const second = await trainAndPromoteMovementModel(store, { name: "desk", strategy: "per-label", minRelativeImprovement: 0.999 });
    expect(second.record.routes?.swipe).toMatchObject({ candidate: "template", reason: "incumbent-within-margin" });
    expect(second.record.routes?.drag?.candidate).toBe("regression");
    expect(second.record.winner.kind).toBe("mixture");
  });
});
