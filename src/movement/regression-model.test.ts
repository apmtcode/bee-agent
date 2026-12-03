import { describe, expect, it } from "vitest";
import { pointerAnchors, validateMovementEpisode, type MovementEpisode } from "./events.js";
import { TemplateMovementModel } from "./model.js";
import {
  RegressionMovementModel,
  benchmarkMovementModels,
  fitRidge,
  solveLinearSystem,
} from "./regression-model.js";
import { SimulatedInputEventSource, recordEpisode, synthesizeDrag } from "./source.js";

const fixedNow = () => new Date("2026-12-03T00:00:00.000Z");

/**
 * A "user" whose drags bow depending on direction (curvature ∝ cos θ) and
 * whose duration follows Fitts' law in distance — the kind of
 * request-dependent style a single medoid template cannot reproduce.
 */
async function styledDrag(id: string, from: { x: number; y: number }, angleDeg: number, distance: number, seed: number) {
  const theta = (angleDeg * Math.PI) / 180;
  const to = { x: Math.round(from.x + distance * Math.cos(theta)), y: Math.round(from.y + distance * Math.sin(theta)) };
  const durationMs = Math.round(150 + 110 * Math.log2(1 + distance / 20));
  const source = new SimulatedInputEventSource(
    synthesizeDrag({ from, to, durationMs, curvature: 0.25 * Math.cos(theta), jitter: 0.5, seed, steps: 24 }),
  );
  return await recordEpisode(source, { id, label: "drag", now: fixedNow });
}

async function styledSet(angles: number[], distances: number[], seedBase: number): Promise<MovementEpisode[]> {
  const out: MovementEpisode[] = [];
  let i = 0;
  for (const angle of angles) {
    for (const distance of distances) {
      out.push(await styledDrag(`d-${seedBase}-${i}`, { x: 900, y: 500 }, angle, distance, seedBase + i));
      i += 1;
    }
  }
  return out;
}

describe("linear algebra helpers", () => {
  it("solves a pivot-requiring system with multiple right-hand sides", () => {
    const x = solveLinearSystem(
      [
        [0, 2],
        [3, 1],
      ],
      [
        [4, 2],
        [5, 1],
      ],
    );
    expect(x[0]![0]).toBeCloseTo(1);
    expect(x[1]![0]).toBeCloseTo(2);
    expect(x[0]![1]).toBeCloseTo(0);
    expect(x[1]![1]).toBeCloseTo(1);
    expect(() => solveLinearSystem([[0]], [[1]])).toThrow(/singular/);
  });

  it("ridge recovers an exact linear map with λ=0 and leaves the bias unpenalised", () => {
    const xs = [0, 1, 2, 3, 4].map((v) => [1, v]);
    const ys = xs.map(([, v]) => [3 + 2 * v!]);
    const w = fitRidge(xs, ys, 0);
    expect(w[0]![0]).toBeCloseTo(3);
    expect(w[1]![0]).toBeCloseTo(2);
    // Huge λ shrinks the slope to ~0 but the bias becomes the mean (7), not 0.
    const shrunk = fitRidge(xs, ys, 1e9);
    expect(shrunk[1]![0]).toBeCloseTo(0, 3);
    expect(shrunk[0]![0]).toBeCloseTo(7, 3);
  });
});

describe("RegressionMovementModel", () => {
  it("hits the requested endpoints exactly and emits a valid, time-ordered episode", async () => {
    const model = new RegressionMovementModel();
    model.train(await styledSet([0, 90, 180, 270], [150, 400], 1));
    const generated = model.generate({ label: "drag", start: { x: 300, y: 300 }, end: { x: 700, y: 450 } });
    expect(validateMovementEpisode(generated)).toEqual([]);
    expect(pointerAnchors(generated)).toEqual({ start: { x: 300, y: 300 }, end: { x: 700, y: 450 } });
    expect(generated.events[0]).toMatchObject({ type: "pointer.down", button: "left" });
    expect(generated.events.at(-1)).toMatchObject({ type: "pointer.up", button: "left" });
  });

  it("learns direction-dependent bow and distance-dependent duration that the template misses", async () => {
    const train = await styledSet([0, 45, 90, 135, 180, 225, 270, 315], [120, 300, 600], 10);
    const heldOut = await styledSet([20, 160, 200, 340], [200, 450], 500);
    const ranking = benchmarkMovementModels(
      [
        { name: "template", model: new TemplateMovementModel() },
        { name: "regression", model: new RegressionMovementModel() },
      ],
      train,
      heldOut,
    );
    expect(ranking.map((r) => r.name)).toEqual(["regression", "template"]);
    const [regression, template] = ranking;
    expect(regression!.result.episodes).toBe(heldOut.length);
    // Substantially better, not marginally: at least 3× lower normalized error.
    expect(regression!.result.meanNormalizedError * 3).toBeLessThan(template!.result.meanNormalizedError);

    // Duration generalizes with distance (Fitts): a long reach takes longer than a short one.
    const reg = new RegressionMovementModel();
    reg.train(train);
    const short = reg.generate({ label: "drag", start: { x: 900, y: 500 }, end: { x: 1000, y: 500 } });
    const long = reg.generate({ label: "drag", start: { x: 900, y: 500 }, end: { x: 1600, y: 500 } });
    const expectedShort = 150 + 110 * Math.log2(1 + 100 / 20);
    expect(Math.abs(short.events.at(-1)!.t - expectedShort) / expectedShort).toBeLessThan(0.15);
    expect(long.events.at(-1)!.t).toBeGreaterThan(short.events.at(-1)!.t * 1.5);
  });

  it("collapses to the demonstration with a single example and handles in-place labels", async () => {
    const single = await styledDrag("one", { x: 100, y: 100 }, 0, 300, 3);
    const click: MovementEpisode = {
      version: 1,
      id: "click-1",
      label: "click",
      createdAt: fixedNow().toISOString(),
      source: "simulated",
      screen: { width: 1920, height: 1080 },
      events: [
        { type: "pointer.down", t: 0, x: 50, y: 60, button: "left" },
        { type: "pointer.up", t: 90, x: 51, y: 60, button: "left" },
      ],
    };
    const model = new RegressionMovementModel({ lambda: 0 });
    const report = model.train([single, click]);
    expect(report.labels.map((l) => l.label).sort()).toEqual(["click", "drag"]);
    expect(report.fits.find((f) => f.label === "click")!.features).toBe(1);

    const replay = model.generate({ label: "drag" });
    expect(pointerAnchors(replay)).toEqual(pointerAnchors(single));
    expect(replay.events.at(-1)!.t).toBeCloseTo(single.events.at(-1)!.t, -1);

    const moved = model.generate({ label: "click", start: { x: 400, y: 410 } });
    expect(moved.events.map((e) => e.type)).toEqual(["pointer.down", "pointer.up"]);
    expect(moved.events[1]).toMatchObject({ x: 401, y: 410, t: 90 });
    expect(() => model.generate({ label: "drag", start: { x: 5, y: 5 }, end: { x: 6, y: 5 } })).toThrow(/directed/);
    expect(() => model.generate({ label: "nope" })).toThrow(/no learned movement/);
  });

  it("round-trips through JSON and rejects corrupt artifacts", async () => {
    const model = new RegressionMovementModel({ points: 16 });
    model.train(await styledSet([0, 120, 240], [200], 40));
    const json = JSON.parse(JSON.stringify(model.toJSON()));
    const restored = RegressionMovementModel.fromJSON(json);
    const request = { label: "drag", start: { x: 200, y: 200 }, end: { x: 500, y: 260 } };
    expect(restored.generate(request).events).toEqual(model.generate(request).events);

    json.heads[0].weights[0].pop();
    expect(() => RegressionMovementModel.fromJSON(json)).toThrow(/corrupt/);
    expect(() => RegressionMovementModel.fromJSON({ ...json, kind: "template" })).toThrow(/unsupported/);
  });
});
