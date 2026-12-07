import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { defaultCapturePolicy } from "../capture/trajectory.js";
import { OperatorControlPlaneServer } from "../control-plane/server.js";
import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import { MovementControlService, type MovementTrainSummary } from "./control.js";
import { pointerAnchors, validateMovementEpisode, type MovementEpisode } from "./events.js";
import { MlpMovementModel, fitResidualNet, type SerializedMlpModel } from "./mlp-model.js";
import { crossValidateMovementModels, resolveMovementCandidates, MOVEMENT_CANDIDATE_REGISTRY } from "./promotion.js";
import { MovementRecordingManager } from "./recording-session.js";
import { RegressionMovementModel, benchmarkMovementModels } from "./regression-model.js";
import { SimulatedInputEventSource, recordEpisode, synthesizeDrag, type RawInputEvent } from "./source.js";
import { FileMovementDatasetStore, deserializeMovementModel } from "./store.js";

const fixedNow = () => new Date("2026-12-06T00:00:00.000Z");

/**
 * A "user" whose bow depends non-linearly on distance: medium reaches
 * (~300 px) arc strongly, short and long ones are nearly straight. Ridge is
 * linear in ln|d| and cannot express the bump; a residual MLP can.
 */
function bump(distance: number): number {
  return 0.3 * Math.exp(-((Math.log(distance / 300) ** 2) / 0.12));
}

async function bumpDrag(id: string, angleDeg: number, distance: number, seed: number): Promise<MovementEpisode> {
  const theta = (angleDeg * Math.PI) / 180;
  const from = { x: 960, y: 540 };
  const to = { x: Math.round(from.x + distance * Math.cos(theta)), y: Math.round(from.y + distance * Math.sin(theta)) };
  const source = new SimulatedInputEventSource(
    synthesizeDrag({ from, to, durationMs: 500, curvature: bump(distance), jitter: 0.3, seed, steps: 24 }),
  );
  return await recordEpisode(source, { id, label: "drag", now: fixedNow });
}

async function bumpSet(angles: number[], distances: number[], seedBase: number): Promise<MovementEpisode[]> {
  const out: MovementEpisode[] = [];
  let i = 0;
  for (const angle of angles) {
    for (const distance of distances) {
      out.push(await bumpDrag(`b-${seedBase}-${i}`, angle, distance, seedBase + i));
      i += 1;
    }
  }
  return out;
}

describe("fitResidualNet", () => {
  it("fits a non-linear 1-D function deterministically", () => {
    const xs = Array.from({ length: 25 }, (_, i) => [-2 + (4 * i) / 24]);
    const ys = xs.map(([x]) => [Math.sin(2 * x!), Math.exp(-x! * x!)]);
    const options = { hidden: 10, epochs: 1500, learningRate: 0.02, weightDecay: 0, seed: 3 };
    const a = fitResidualNet(xs, ys, options);
    const b = fitResidualNet(xs, ys, options);
    expect(a).toEqual(b);
    let sq = 0;
    xs.forEach((x, r) => {
      const h = a.w1.map((row, j) => Math.tanh(row[0]! * x[0]! + a.b1[j]!));
      a.w2.forEach((row, k) => {
        const o = row.reduce((s, w, j) => s + w * h[j]!, a.b2[k]!);
        sq += (o - ys[r]![k]!) ** 2;
      });
    });
    expect(Math.sqrt(sq / (xs.length * 2))).toBeLessThan(0.05);
  });
});

describe("MlpMovementModel", () => {
  const angles = [0, 60, 120, 180, 240, 300];

  it("beats ridge regression on a distance-dependent bow ridge cannot express", async () => {
    const train = await bumpSet(angles, [90, 160, 300, 550, 900], 1);
    const heldOut = await bumpSet([30, 150, 270], [120, 230, 400, 700], 500);
    const ranking = benchmarkMovementModels(
      [
        { name: "regression", model: new RegressionMovementModel() },
        { name: "mlp", model: new MlpMovementModel() },
      ],
      train,
      heldOut,
    );
    const byName = Object.fromEntries(ranking.map((r) => [r.name, r.result.meanNormalizedError]));
    expect(ranking[0]!.name).toBe("mlp");
    expect(byName.mlp!).toBeLessThan(byName.regression! * 0.7);
  });

  it("reports residual nets, hits the endpoints exactly and emits a valid episode", async () => {
    const model = new MlpMovementModel({ epochs: 200 });
    const report = model.train(await bumpSet(angles, [100, 300, 800], 1));
    expect(report.nets).toHaveLength(1);
    expect(report.nets[0]!.trainingRmse).toBeLessThan(report.nets[0]!.baselineRmse);
    expect(model.residualLabels()).toEqual(["drag"]);
    const generated = model.generate({ label: "drag", start: { x: 300, y: 300 }, end: { x: 650, y: 420 } });
    expect(validateMovementEpisode(generated)).toEqual([]);
    expect(pointerAnchors(generated)).toEqual({ start: { x: 300, y: 300 }, end: { x: 650, y: 420 } });
    expect(generated.id.startsWith("gen-mlp-drag-")).toBe(true);
    expect(() => model.generate({ label: "nope" })).toThrow(/no learned movement/);
  });

  it("falls back to the ridge baseline when a label has too few demonstrations", async () => {
    const episodes = await bumpSet([0, 90, 180], [200], 7);
    const mlp = new MlpMovementModel();
    const report = mlp.train(episodes);
    expect(report.nets).toEqual([]);
    expect(report.baselineOnly).toEqual([{ label: "drag", reason: "too-few-demonstrations" }]);
    const ridge = new RegressionMovementModel();
    ridge.train(episodes);
    const request = { label: "drag", start: { x: 100, y: 100 }, end: { x: 400, y: 250 } };
    expect(mlp.generate(request).events).toEqual(ridge.generate(request).events);
  });

  it("round-trips through the artifact loader and rejects corrupt heads", async () => {
    const model = new MlpMovementModel({ epochs: 150 });
    model.train(await bumpSet(angles, [100, 300, 800], 2));
    const json = JSON.parse(JSON.stringify(model.toJSON())) as SerializedMlpModel;
    const restored = deserializeMovementModel(json);
    expect(restored.kind).toBe("mlp");
    const request = { label: "drag", start: { x: 500, y: 500 }, end: { x: 820, y: 300 } };
    expect(restored.generate(request).events).toEqual(model.generate(request).events);

    const corrupt = structuredClone(json);
    corrupt.nets[0]!.w2.pop();
    expect(() => MlpMovementModel.fromJSON(corrupt)).toThrow(/corrupt mlp head: drag/);
    const orphan = structuredClone(json);
    orphan.nets[0]!.label = "ghost";
    expect(() => MlpMovementModel.fromJSON(orphan)).toThrow(/corrupt mlp head: ghost/);
  });

  it("is selectable by name and competes in cross-validation", async () => {
    expect(resolveMovementCandidates(["regression", "mlp", "mlp"]).map((c) => c.name)).toEqual(["regression", "mlp"]);
    expect(() => resolveMovementCandidates(["gru"])).toThrow(/unknown movement model candidate: gru/);
    expect(() => resolveMovementCandidates([])).toThrow(/no movement model candidates/);
    const cv = crossValidateMovementModels(
      [MOVEMENT_CANDIDATE_REGISTRY.regression!, MOVEMENT_CANDIDATE_REGISTRY.mlp!],
      await bumpSet(angles, [90, 160, 300, 550, 900], 11),
      { folds: 3 },
    );
    expect(cv.scores[0]!.name).toBe("mlp");
    expect(cv.scores[0]!.kind).toBe("mlp");
  }, 30_000); // CV over several candidates: ~1.4 s alone, >5 s under full-suite load
});

function drags(count: number): RawInputEvent[] {
  const events: RawInputEvent[] = [];
  let t = 100;
  for (let i = 0; i < count; i += 1) {
    events.push(
      ...synthesizeDrag({
        from: { x: 100 + (i % 3) * 30, y: 100 + i * 25 },
        to: { x: 600 - (i % 4) * 40, y: 300 + i * 15 },
        seed: i + 1,
        startT: t,
        durationMs: 350 + (i % 5) * 40,
      }),
    );
    t += 1500;
  }
  return events;
}

describe("movement.train { candidates }", () => {
  let root: string;

  beforeEach(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-mlp-"));
  });

  afterEach(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  it("trains the requested candidate set and rejects unknown names", async () => {
    const runtime = new StandaloneOperatorRuntime({ rootDir: path.join(root, "operator") });
    const store = new FileMovementDatasetStore({
      rootDir: path.join(root, "movement"),
      consent: runtime.captureConsents,
      policy: () => ({ ...defaultCapturePolicy(), allowTrainingExport: true }),
    });
    let n = 0;
    const movement = new MovementControlService({
      store,
      manager: new MovementRecordingManager({ store, idFactory: () => `rec-${++n}` }),
      sources: { simulated: () => new SimulatedInputEventSource(drags(8)) },
    });
    const server = new OperatorControlPlaneServer({ runtime, movement });
    await runtime.createCaptureConsent({ tier: "app", purpose: "learn" });
    await server.handle({ method: "movement.record.start", params: { label: "desk" } });
    await new Promise((resolve) => setTimeout(resolve, 5));
    await server.handle({ method: "movement.record.stop", params: { id: "rec-1" } });

    const res = await server.handle({
      method: "movement.train",
      params: { name: "desk", folds: 3, candidates: ["regression", "mlp"] },
    });
    expect(res.ok ? "" : res.error.message).toBe("");
    if (!res.ok) return;
    const summary = res.result as MovementTrainSummary;
    expect(summary.scores.map((s) => s.name).sort()).toEqual(["mlp", "regression"]);
    const loaded = await store.loadAnyModel("desk");
    expect(loaded?.kind).toBe(summary.winner.kind);

    expect(
      await server.handle({ method: "movement.train", params: { name: "desk", candidates: ["gru"] } }),
    ).toMatchObject({ ok: false, error: { code: "INVALID_REQUEST", message: expect.stringContaining("unknown movement model candidate: gru") } });
  });
});
