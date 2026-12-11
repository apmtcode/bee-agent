import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { defaultCapturePolicy } from "../capture/trajectory.js";
import { OperatorControlPlaneServer } from "../control-plane/server.js";
import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import type { MovementConfidence } from "./confidence.js";
import { MovementControlService } from "./control.js";
import type { CoverageGap, MovementCoverageMap } from "./coverage-map.js";
import type { MovementEpisode } from "./events.js";
import {
  appendGateOutcome,
  classifyLiveOutcome,
  emptyGateDriftLedger,
  liveRefusalVectors,
  parseGateDriftLedger,
} from "./gate-drift.js";
import { resolveGateThresholds } from "./gate-strength.js";
import { describePlan, planDemonstrations, type DemonstrationPlan } from "./plan.js";
import { MovementRecordingManager } from "./recording-session.js";
import { SimulatedInputEventSource, recordEpisode, synthesizeDrag } from "./source.js";
import { FileMovementDatasetStore } from "./store.js";

const fixedNow = () => new Date("2026-12-11T00:00:00.000Z");

function confidence(novelty: number): MovementConfidence {
  return { supported: true, uncertainty: { extrapolation: 0.1, novelty } } as unknown as MovementConfidence;
}

function gap(centerDeg: number, demonstrations = 3): CoverageGap {
  return {
    centerDeg,
    spreadDeg: 15,
    directionsDeg: [centerDeg],
    distanceRangePx: [283, 1131],
    cells: demonstrations * 2,
    worstSeverity: 2,
    demonstrations,
    vector: { dx: Math.round(500 * Math.cos((centerDeg * Math.PI) / 180)), dy: Math.round(500 * Math.sin((centerDeg * Math.PI) / 180)) },
    description: `${demonstrations} "drag" drags toward ~${centerDeg}° (±15°), 283–1131 px`,
  };
}

function fakeMap(gaps: CoverageGap[]): MovementCoverageMap {
  return {
    label: "drag",
    supported: true,
    directionsDeg: [],
    distancesPx: [],
    cells: [],
    coveredFraction: 0.5,
    gaps,
    thresholds: { maxSpreadRatio: 1, maxExtrapolation: 1, maxNovelty: 1 },
    rendering: [],
  };
}

/** A drag vector at `deg` (screen coords: 90° = down) of length `px`. */
const vec = (deg: number, px: number) => ({
  dx: px * Math.cos((deg * Math.PI) / 180),
  dy: px * Math.sin((deg * Math.PI) / 180),
});

describe("drift-region capture: ledger", () => {
  it("stores the request vector on refused outcomes only and parses it defensively", () => {
    const thresholds = resolveGateThresholds();
    const request = { start: { x: 100, y: 100 }, end: { x: 400, y: 500 } };
    const refused = classifyLiveOutcome(confidence(1e6), thresholds, "t", request)!;
    expect(refused).toMatchObject({ refused: true, request: { dx: 300, dy: 400 } });
    const accepted = classifyLiveOutcome(confidence(0), thresholds, "t", request)!;
    expect(accepted.refused).toBe(false);
    expect(accepted.request).toBeUndefined();
    // No end point → nothing to locate.
    expect(classifyLiveOutcome(confidence(1e6), thresholds, "t", { start: request.start })!.request).toBeUndefined();

    const parsed = parseGateDriftLedger(
      {
        version: 1,
        model: "m",
        promotionCreatedAt: "c",
        labels: {
          drag: {
            outcomes: [
              { at: "t", refused: true, reasons: ["novelty"], request: { dx: 1, dy: 2 } },
              { at: "t", refused: true, reasons: ["novelty"], request: { dx: "x", dy: 2 } },
              { at: "t", refused: false, reasons: [], request: { dx: 1, dy: 2 } },
            ],
          },
        },
      },
      "m",
    )!;
    expect(parsed.labels.drag!.outcomes).toEqual([
      { at: "t", refused: true, reasons: ["novelty"], request: { dx: 1, dy: 2 } },
      { at: "t", refused: true, reasons: ["novelty"] },
      { at: "t", refused: false, reasons: [] },
    ]);
  });

  it("liveRefusalVectors collects refused vectors per label and filters labels", () => {
    const ledger = emptyGateDriftLedger("m", "c");
    appendGateOutcome(ledger, "drag", { at: "t", refused: true, reasons: ["novelty"], request: { dx: 5, dy: 0 } });
    appendGateOutcome(ledger, "drag", { at: "t", refused: true, reasons: ["novelty"] });
    appendGateOutcome(ledger, "drag", { at: "t", refused: false, reasons: [] });
    appendGateOutcome(ledger, "click", { at: "t", refused: false, reasons: [] });
    appendGateOutcome(ledger, "flick", { at: "t", refused: true, reasons: ["spread"], request: { dx: 0, dy: 9 } });
    expect(liveRefusalVectors(ledger)).toEqual([
      { label: "drag", vectors: [{ dx: 5, dy: 0 }] },
      { label: "flick", vectors: [{ dx: 0, dy: 9 }] },
    ]);
    expect(liveRefusalVectors(ledger, ["drag"])).toEqual([{ label: "drag", vectors: [{ dx: 5, dy: 0 }] }]);
  });
});

describe("drift-region capture: planner", () => {
  const map = fakeMap([gap(0), gap(90), gap(180), gap(270)]);

  it("plans gaps where users were refused first and reports placement", () => {
    const base = planDemonstrations([{ label: "drag", episodes: 20 }], undefined, { coverage: [map], maxCoverageGaps: 2 });
    expect(base.labels[0]!.coverageGaps!.map((g) => g.centerDeg)).toEqual([0, 90]);
    expect(base.labels[0]!.liveRefusals).toBeUndefined();

    const plan = planDemonstrations([{ label: "drag", episodes: 20 }], undefined, {
      coverage: [map],
      maxCoverageGaps: 2,
      liveRefusals: [
        {
          label: "drag",
          // 3× up (270°); 1× left (180°) and 1× right (0°) tie, so map rank puts 0° second;
          // 1× toward 45° (in no gap); 1× zero-length (ignored).
          vectors: [vec(270, 500), vec(270, 600), vec(-90, 400), vec(180, 700), vec(0, 300), vec(45, 500), { dx: 0, dy: 0 }],
        },
      ],
    });
    const label = plan.labels[0]!;
    expect(label.coverageGaps!.map((g) => [g.centerDeg, g.liveRefusals])).toEqual([
      [270, 3],
      [0, 1],
    ]);
    expect(label.coverageGaps![0]!.prompt).toMatch(/— 3 live requests refused here$/);
    expect(label.coverageGaps![1]!.prompt).toMatch(/— 1 live request refused here$/);
    expect(label.liveRefusals).toEqual({ total: 6, inPlannedGaps: 4, inUnplannedGaps: 1, outsideGaps: 1 });
    expect(plan.message).toMatch(/Live refusals outside every mapped gap \(drag 1\/6\)/);
    expect(plan.recordCalls.filter((c) => c.reason === "coverage-gap").map((c) => c.prompt)).toEqual([
      label.coverageGaps![0]!.prompt,
      label.coverageGaps![1]!.prompt,
    ]);
  });

  it("keeps map rank when refusals hit no gap, and ignores other labels' refusals", () => {
    const plan = planDemonstrations([{ label: "drag", episodes: 20 }], undefined, {
      coverage: [map],
      maxCoverageGaps: 2,
      liveRefusals: [
        { label: "drag", vectors: [vec(45, 500)] },
        { label: "click", vectors: [vec(270, 500)] },
      ],
    });
    const label = plan.labels[0]!;
    expect(label.coverageGaps!.map((g) => [g.centerDeg, g.liveRefusals])).toEqual([
      [0, 0],
      [90, 0],
    ]);
    expect(label.coverageGaps![0]!.prompt).toBe(gap(0).description);
    expect(label.liveRefusals).toEqual({ total: 1, inPlannedGaps: 0, inUnplannedGaps: 0, outsideGaps: 1 });
    expect(describePlan(plan)).toContain("outside every mapped gap");
  });
});

/** 5×5 grid of rightward/downward drags from (500, 200), 90–900 px. */
async function grid(label = "drag"): Promise<MovementEpisode[]> {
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
      out.push(await recordEpisode(source, { id: `${label}-${String(i).padStart(3, "0")}`, label, now: fixedNow }));
    }
  }
  return out;
}

describe("movement.plan { coverage: true } with live refusals", () => {
  let root: string;
  let server: OperatorControlPlaneServer;

  beforeEach(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-drift-region-"));
    const runtime = new StandaloneOperatorRuntime({ rootDir: path.join(root, "operator") });
    const store = new FileMovementDatasetStore({
      rootDir: path.join(root, "movement"),
      consent: runtime.captureConsents,
      policy: () => ({ ...defaultCapturePolicy(), allowTrainingExport: true }),
    });
    await runtime.createCaptureConsent({ tier: "app", purpose: "learn" });
    await store.append(await grid());
    const movement = new MovementControlService({ store, manager: new MovementRecordingManager({ store }), sources: {}, now: fixedNow });
    server = new OperatorControlPlaneServer({ runtime, movement });
    const trained = await server.handle({ method: "movement.train", params: { name: "drags", candidates: ["regression-bootstrap"] } });
    expect(trained.ok ? "" : trained.error.message).toBe("");
  });

  afterEach(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  const plan = async (params: Record<string, unknown>) => {
    const res = await server.handle({ method: "movement.plan", params: { model: "drags", coverage: true, history: false, ...params } });
    expect(res.ok ? "" : res.error.message).toBe("");
    return res.ok ? (res.result as DemonstrationPlan) : undefined;
  };

  it("steers the planned gap toward where live requests were refused", async () => {
    const before = await plan({ maxCoverageGaps: 1 });
    const firstBefore = before!.labels[0]!.coverageGaps?.[0];
    expect(firstBefore).toBeDefined();
    expect(before!.labels[0]!.liveRefusals).toBeUndefined();

    // Pick a direction the sweep also calls a gap but that is NOT the top-ranked gap.
    const all = await plan({ maxCoverageGaps: 10 });
    const gaps = all!.labels[0]!.coverageGaps!;
    const target = gaps.find((g) => Math.abs(((g.centerDeg - firstBefore!.centerDeg + 540) % 360) - 180) > 60);
    expect(target).toBeDefined();
    const distance = Math.sqrt(target!.distanceRangePx[0] * target!.distanceRangePx[1]);
    const theta = (target!.centerDeg * Math.PI) / 180;
    for (let i = 0; i < 4; i += 1) {
      const res = await server.handle({
        method: "movement.generate",
        params: {
          model: "drags",
          label: "drag",
          start: { x: 500, y: 200 },
          end: { x: Math.round(500 + distance * Math.cos(theta)), y: Math.round(200 + distance * Math.sin(theta)) },
        },
      });
      expect(res.ok ? "" : res.error.message).toBe("");
    }

    const after = await plan({ maxCoverageGaps: 1 });
    const label = after!.labels[0]!;
    expect(label.coverageGaps![0]!.centerDeg).toBe(target!.centerDeg);
    expect(label.coverageGaps![0]!.liveRefusals).toBe(4);
    expect(label.liveRefusals).toMatchObject({ total: 4, inPlannedGaps: 4 });

    // Opt-out restores the sweep's own ranking.
    const optOut = await plan({ maxCoverageGaps: 1, liveRefusals: false });
    expect(optOut!.labels[0]!.coverageGaps![0]!.centerDeg).toBe(firstBefore!.centerDeg);
    expect(optOut!.labels[0]!.liveRefusals).toBeUndefined();
  });
});
