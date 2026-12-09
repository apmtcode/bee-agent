import { beforeAll, describe, expect, it } from "vitest";
import { assessMovementConfidence, movementUncertainty } from "./confidence.js";
import { mapMovementCoverage } from "./coverage-map.js";
import type { MovementEpisode } from "./events.js";
import { MOVEMENT_CANDIDATE_REGISTRY, resolveMovementCandidates } from "./promotion.js";
import { RegressionMovementModel, type SerializedRegressionModel } from "./regression-model.js";
import { SimulatedInputEventSource, recordEpisode, synthesizeDrag } from "./source.js";
import { deserializeMovementModel } from "./store.js";

const fixedNow = () => new Date("2026-12-08T00:00:00.000Z");

/** Drags covering only directions 0°–120° (screen y down) and 90–900 px. */
async function narrowSet(label = "drag"): Promise<MovementEpisode[]> {
  const out: MovementEpisode[] = [];
  let i = 0;
  for (const angle of [0, 30, 60, 90, 120]) {
    for (const distance of [90, 160, 300, 550, 900]) {
      const theta = (angle * Math.PI) / 180;
      const from = { x: 500, y: 200 };
      const to = { x: Math.round(from.x + distance * Math.cos(theta)), y: Math.round(from.y + distance * Math.sin(theta)) };
      i += 1;
      const source = new SimulatedInputEventSource(
        synthesizeDrag({ from, to, durationMs: 400 + distance / 3, curvature: 0.1 + angle / 900, jitter: 0.3, seed: i, steps: 24 }),
      );
      out.push(await recordEpisode(source, { id: `${label}-${i}`, label, now: fixedNow }));
    }
  }
  return out;
}

const center = { x: 960, y: 540 };
function toward(angleDeg: number, distance: number, label = "drag") {
  const theta = (angleDeg * Math.PI) / 180;
  return {
    label,
    start: center,
    end: { x: Math.round(center.x + distance * Math.cos(theta)), y: Math.round(center.y + distance * Math.sin(theta)) },
  };
}

let episodes: MovementEpisode[];
let plain: RegressionMovementModel;
let boot: RegressionMovementModel;

beforeAll(async () => {
  episodes = await narrowSet();
  plain = new RegressionMovementModel();
  plain.train(episodes);
  boot = new RegressionMovementModel({ bootstrap: 8 });
  boot.train(episodes);
});

describe("RegressionMovementModel bootstrap uncertainty", () => {
  it("is off by default: no estimate, no artifact change, gate unsupported", () => {
    expect(plain.uncertainty(toward(60, 300))).toBeUndefined();
    expect(plain.gatedLabels()).toEqual([]);
    expect(plain.toJSON().bootstrap).toBeUndefined();
    expect(plain.toJSON().heads[0]!.uncertainty).toBeUndefined();
    expect(assessMovementConfidence(plain, toward(240, 300))).toMatchObject({ confident: true, supported: false });
  });

  it("never changes what is generated, only what is reported", () => {
    for (const request of [toward(60, 300), toward(240, 300), toward(10, 1500)]) {
      expect(boot.generate(request).events).toEqual(plain.generate(request).events);
    }
  });

  it("reports calibrated, low disagreement inside the demonstrated region", () => {
    const report = new RegressionMovementModel({ bootstrap: 4 }).train(episodes);
    expect(report.fits[0]).toMatchObject({ heads: 4 });
    const cal = report.fits[0]!.spreadCalibration!;
    expect(cal.p50).toBeGreaterThan(0);
    expect(cal.p50).toBeLessThanOrEqual(cal.p95);
    expect(cal.p95).toBeLessThanOrEqual(cal.max);

    const inside = boot.uncertainty(toward(60, 300))!;
    expect(inside).toMatchObject({ source: "ridge-bootstrap", members: 8, extrapolation: 0 });
    expect(inside.spreadRatio!).toBeLessThan(1.25);
    expect(inside.novelty!).toBeLessThan(3);
    expect(inside.spreadPx / inside.spread).toBeCloseTo(300, 0);
    expect(assessMovementConfidence(boot, toward(60, 300))).toMatchObject({ confident: true, supported: true, reasons: [] });
  });

  it("refuses directions and distances the demonstrations never covered", () => {
    const inside = boot.uncertainty(toward(60, 300))!;
    const opposite = boot.uncertainty(toward(240, 300))!;
    expect(opposite.spread).toBeGreaterThan(inside.spread * 2);
    expect(opposite.extrapolation).toBeGreaterThan(1);
    expect(opposite.feature).toBe("sin");
    const verdict = assessMovementConfidence(boot, toward(240, 300));
    expect(verdict.confident).toBe(false);
    expect(verdict.reasons.some((r) => /outside the demonstrated sin range/.test(r))).toBe(true);

    // 9× the longest demonstration: ln-distance range exceeded by > 1σ.
    const far = boot.uncertainty(toward(60, 8000))!;
    expect(far.feature).toBe("logDistance");
    expect(far.extrapolation).toBeGreaterThan(1);
    expect(assessMovementConfidence(boot, toward(60, 8000)).confident).toBe(false);
  });

  it("skips in-place labels and labels with too few demonstrations", async () => {
    const few = (await narrowSet("short")).slice(0, 3);
    const clicks = episodes.slice(0, 5).map((e, i) => ({
      ...e,
      id: `click-${i}`,
      label: "click",
      events: e.events.map((ev) => ("x" in ev ? { ...ev, x: 700, y: 300 } : ev)),
    })) as MovementEpisode[];
    const model = new RegressionMovementModel({ bootstrap: 6 });
    const report = model.train([...episodes, ...few, ...clicks]);
    expect(model.gatedLabels()).toEqual(["drag"]);
    expect(report.fits.find((f) => f.label === "short")!.heads).toBeUndefined();
    expect(model.uncertainty(toward(30, 200, "short"))).toBeUndefined();
    expect(model.uncertainty({ label: "click", start: center })).toBeUndefined();
    expect(() => model.uncertainty(toward(0, 100, "nope"))).toThrow(/no learned movement/);
  });

  it("round-trips through JSON and the store deserializer, and rejects corrupt heads", () => {
    const json = JSON.parse(JSON.stringify(boot.toJSON())) as SerializedRegressionModel;
    expect(json.bootstrap).toEqual({ heads: 8, minDemonstrations: 4, seed: 1 });
    const restored = deserializeMovementModel(json) as RegressionMovementModel;
    expect(restored.uncertainty(toward(240, 300))).toEqual(boot.uncertainty(toward(240, 300)));

    const bad = JSON.parse(JSON.stringify(json)) as SerializedRegressionModel;
    bad.heads[0]!.uncertainty!.members[0]!.pop();
    expect(() => RegressionMovementModel.fromJSON(bad)).toThrow(/corrupt regression head uncertainty/);
    const nan = JSON.parse(JSON.stringify(json)) as SerializedRegressionModel;
    nan.heads[0]!.uncertainty!.inputStd[0] = 0;
    expect(() => RegressionMovementModel.fromJSON(nan)).toThrow(/corrupt/);
  });

  it("is deterministic for the same data and seed", () => {
    const again = new RegressionMovementModel({ bootstrap: 8 });
    again.train(episodes);
    expect(again.toJSON()).toEqual(boot.toJSON());
    const other = new RegressionMovementModel({ bootstrap: 8, seed: 9 });
    other.train(episodes);
    expect(other.toJSON().heads[0]!.uncertainty!.members).not.toEqual(boot.toJSON().heads[0]!.uncertainty!.members);
  });

  it("is a registered candidate whose coverage map is supported", () => {
    const [candidate] = resolveMovementCandidates(["regression-bootstrap"]);
    expect(candidate).toBe(MOVEMENT_CANDIDATE_REGISTRY["regression-bootstrap"]);
    const model = candidate!.create();
    expect(model.kind).toBe("regression");
    model.train(episodes);
    expect(movementUncertainty(model, toward(60, 300))?.source).toBe("ridge-bootstrap");

    const map = mapMovementCoverage(model, "drag");
    expect(map.supported).toBe(true);
    expect(map.coveredFraction).toBeGreaterThan(0);
    expect(map.coveredFraction).toBeLessThan(1);
    expect(mapMovementCoverage(plain, "drag").supported).toBe(false);
  });
});
