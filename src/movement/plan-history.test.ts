import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { defaultCapturePolicy } from "../capture/trajectory.js";
import { OperatorControlPlaneServer } from "../control-plane/server.js";
import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import { MovementControlService } from "./control.js";
import type { MovementEpisode } from "./events.js";
import { MlpMovementModel } from "./mlp-model.js";
import type { DemonstrationPlan } from "./plan.js";
import {
  appendPlanHistory,
  emptyPlanHistory,
  entryToPreviousPlan,
  parsePlanHistory,
  previousFromHistory,
  summarizePlanHistory,
  toPlanHistoryEntry,
  type PlanHistoryEntry,
  type PlanHistorySummary,
} from "./plan-history.js";
import type { MovementPromotionRecord } from "./promotion.js";
import { MovementRecordingManager } from "./recording-session.js";
import { SimulatedInputEventSource, recordEpisode, synthesizeDrag } from "./source.js";
import { FileMovementDatasetStore } from "./store.js";

const fixedNow = () => new Date("2026-12-08T00:00:00.000Z");

function entry(modelCreatedAt: string, coveredFraction: number, episodes = 10, gaps = 1): PlanHistoryEntry {
  return {
    plannedAt: modelCreatedAt,
    modelCreatedAt,
    winnerKind: "mlp",
    labels: [
      {
        label: "drag",
        episodes,
        coveredFraction,
        coverageGaps: Array.from({ length: gaps }, (_, i) => ({
          centerDeg: 90 + i * 90,
          spreadDeg: 45,
          distanceRangePx: [100, 400] as [number, number],
          demonstrations: 3,
          cells: 4,
        })),
      },
    ],
  };
}

describe("plan history (pure)", () => {
  it("keeps the first plan per model version and trims to keep", () => {
    let h = emptyPlanHistory("m");
    let r = appendPlanHistory(h, entry("v1", 0.5, 10));
    expect(r.saved).toBe(true);
    h = r.history;
    // A second plan against v1 (after more recording) must not move the baseline.
    r = appendPlanHistory(h, entry("v1", 0.5, 16));
    expect(r.saved).toBe(false);
    expect(r.history.entries[0]!.labels[0]!.episodes).toBe(10);
    h = appendPlanHistory(h, entry("v2", 0.6)).history;
    h = appendPlanHistory(h, entry("v3", 0.7), 2).history;
    expect(h.entries.map((e) => e.modelCreatedAt)).toEqual(["v2", "v3"]);
    expect(() => appendPlanHistory(h, entry("v4", 0.8), 0)).toThrow(RangeError);
  });

  it("defaults previous to the newest entry from a different model version", () => {
    let h = emptyPlanHistory("m");
    expect(previousFromHistory(h, "v1")).toBeUndefined();
    h = appendPlanHistory(h, entry("v1", 0.5)).history;
    expect(previousFromHistory(h, "v1")).toBeUndefined();
    h = appendPlanHistory(h, entry("v2", 0.6)).history;
    expect(previousFromHistory(h, "v3")!.modelCreatedAt).toBe("v2");
    expect(previousFromHistory(h, "v2")!.modelCreatedAt).toBe("v1");
    const prev = entryToPreviousPlan(h.entries[0]!);
    expect(prev).toEqual([{ label: "drag", episodes: 10, coverageGaps: h.entries[0]!.labels[0]!.coverageGaps }]);
  });

  it("slims a plan into an entry", () => {
    const plan = {
      folds: 3,
      minPerFold: 2,
      coverageTarget: 6,
      labels: [
        {
          label: "drag",
          episodes: 9,
          target: 12,
          needed: 3,
          reasons: ["coverage-gap"],
          retrainSuggested: false,
          coveredFraction: 0.4,
          coverageGaps: [
            { centerDeg: 0, spreadDeg: 30, distanceRangePx: [50, 200], vector: { dx: 100, dy: 0 }, demonstrations: 3, worstSeverity: 2, cells: 5, prompt: "p" },
          ],
        },
      ],
      recordCalls: [],
      totalNeeded: 3,
      ready: false,
      retrainSuggested: false,
      message: "",
    } as DemonstrationPlan;
    const e = toPlanHistoryEntry(plan, { createdAt: "v1", winnerKind: "mlp" }, "t");
    expect(e).toEqual({
      plannedAt: "t",
      modelCreatedAt: "v1",
      winnerKind: "mlp",
      labels: [
        {
          label: "drag",
          episodes: 9,
          coveredFraction: 0.4,
          coverageGaps: [{ centerDeg: 0, spreadDeg: 30, distanceRangePx: [50, 200], demonstrations: 3, cells: 5, prompt: "p" }],
        },
      ],
    });
    // Round-trips through JSON + parse.
    const h = appendPlanHistory(emptyPlanHistory("m"), e).history;
    expect(parsePlanHistory(JSON.parse(JSON.stringify(h)), "m")).toEqual(h);
  });

  it("parses defensively: wrong model/version → empty, malformed entries dropped", () => {
    const good = appendPlanHistory(emptyPlanHistory("m"), entry("v1", 0.5)).history;
    expect(parsePlanHistory(undefined, "m").entries).toEqual([]);
    expect(parsePlanHistory(good, "other").entries).toEqual([]);
    expect(parsePlanHistory({ ...good, version: 99 }, "m").entries).toEqual([]);
    const mixed = {
      ...good,
      entries: [
        ...good.entries,
        { plannedAt: "x" },
        { plannedAt: "x", modelCreatedAt: "v2", labels: [{ label: "drag", episodes: -1 }] },
        { plannedAt: "x", modelCreatedAt: "v3", labels: [{ label: "drag", episodes: 1, coverageGaps: [{ centerDeg: 1 }] }] },
        null,
      ],
    };
    expect(parsePlanHistory(mixed, "m").entries.map((e) => e.modelCreatedAt)).toEqual(["v1"]);
  });

  it("summarizes covered-fraction trends per label", () => {
    let h = emptyPlanHistory("m");
    expect(summarizePlanHistory(h).message).toContain("No plan history");
    h = appendPlanHistory(h, entry("v1", 0.4, 10, 3)).history;
    expect(summarizePlanHistory(h).trends[0]!.direction).toBe("insufficient");
    h = appendPlanHistory(h, entry("v2", 0.55, 19, 1)).history;
    const s = summarizePlanHistory(h);
    expect(s.entries).toBe(2);
    expect(s.trends[0]).toMatchObject({ label: "drag", direction: "improving" });
    expect(s.trends[0]!.coveredDelta).toBeCloseTo(0.15);
    expect(s.trends[0]!.points.map((p) => p.gaps)).toEqual([3, 1]);
    expect(s.message).toContain("40% → 55%");
    h = appendPlanHistory(h, entry("v3", 0.3)).history;
    expect(summarizePlanHistory(h).trends[0]!.direction).toBe("regressing");
    expect(summarizePlanHistory(appendPlanHistory(emptyPlanHistory("m"), entry("a", 0.5)).history).trends[0]!.direction).toBe(
      "insufficient",
    );
  });
});

async function dragsAlong(prefix: string, angles: number[], distances: number[], seed: number): Promise<MovementEpisode[]> {
  const out: MovementEpisode[] = [];
  let i = 0;
  for (const angle of angles) {
    for (const distance of distances) {
      const theta = (angle * Math.PI) / 180;
      const from = { x: 2000, y: 2000 };
      const to = { x: Math.round(from.x + distance * Math.cos(theta)), y: Math.round(from.y + distance * Math.sin(theta)) };
      i += 1;
      const source = new SimulatedInputEventSource(
        synthesizeDrag({ from, to, durationMs: 400, curvature: 0.1, jitter: 0.3, seed: seed + i, steps: 18 }),
      );
      out.push(await recordEpisode(source, { id: `${prefix}-${i}`, label: "drag", now: fixedNow }));
    }
  }
  return out;
}

describe("movement.plan persisted history", () => {
  let root: string | undefined;

  afterEach(async () => {
    if (root) await fs.promises.rm(root, { recursive: true, force: true });
    root = undefined;
  });

  async function setup() {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-plan-history-"));
    const runtime = new StandaloneOperatorRuntime({ rootDir: path.join(root, "operator") });
    const store = new FileMovementDatasetStore({
      rootDir: path.join(root, "movement"),
      consent: runtime.captureConsents,
      policy: () => ({ ...defaultCapturePolicy(), allowTrainingExport: true }),
    });
    await runtime.createCaptureConsent({ tier: "app", purpose: "learn" });
    const rightward = await dragsAlong("right", [0, 8, -8], [200, 300, 400, 500], 300);
    await store.append(rightward);
    const model = new MlpMovementModel({ ensemble: 3, epochs: 120 });
    model.train(rightward);
    await store.saveModel("right", model);
    const promote = async (createdAt: string, episodes: number) => {
      const record: MovementPromotionRecord = {
        version: 1 as MovementPromotionRecord["version"],
        name: "right",
        createdAt,
        episodes,
        labels: ["drag"],
        folds: 3,
        winner: { name: "mlp", kind: "mlp" },
        reason: "no-incumbent" as MovementPromotionRecord["reason"],
        scores: [],
        regressed: false,
      };
      await store.savePromotionRecord("right", record);
    };
    await promote("2026-12-08T01:00:00.000Z", rightward.length);
    let clock = Date.parse("2026-12-08T02:00:00.000Z");
    const movement = new MovementControlService({
      store,
      manager: new MovementRecordingManager({ store }),
      sources: {},
      now: () => new Date((clock += 60_000)),
    });
    const server = new OperatorControlPlaneServer({ runtime, movement });
    const call = async <T>(method: string, params: Record<string, unknown>): Promise<T> => {
      const res = await server.handle({ method, params });
      if (!res.ok) throw new Error(res.error.message);
      return res.result as T;
    };
    const plan = async (extra: Record<string, unknown> = {}) =>
      await call<DemonstrationPlan>("movement.plan", { model: "right", coverage: true, maxSpreadRatio: 1e6, maxCoverageGaps: 2, ...extra });
    return { server, store, rightward, promote, plan, call };
  }

  it("saves one plan per model version and verifies gap closure without client bookkeeping", async () => {
    const { store, promote, plan, call, rightward } = await setup();
    const first = await plan();
    expect(first.history).toEqual({ previousFrom: "none", saved: true, entries: 1 });
    expect(fs.existsSync(store.planHistoryPath("right"))).toBe(true);
    expect(first.labels[0]!.gapClosure).toBeUndefined();

    // Demonstrations land; planning again against the same model version must
    // neither move the stored baseline nor compare the model with itself.
    const more = await dragsAlong("more", [0, 4, -4, 2], [250, 350, 450], 900);
    await store.append(more);
    const again = await plan();
    expect(again.history).toEqual({ previousFrom: "none", saved: false, entries: 1 });
    expect(again.labels[0]!.gapClosure).toBeUndefined();
    expect((await store.loadPlanHistory("right")).entries[0]!.labels[0]!.episodes).toBe(rightward.length);

    // A retrain (new promotion record) that still can't express the gaps:
    // previous comes from history, `recorded` counts from the first plan's
    // baseline, so the stuck gaps escalate.
    await promote("2026-12-08T03:00:00.000Z", rightward.length + more.length);
    const second = await plan();
    expect(second.history).toEqual({
      previousFrom: "history",
      previousModelCreatedAt: "2026-12-08T01:00:00.000Z",
      saved: true,
      entries: 2,
    });
    const closure = second.labels[0]!.gapClosure!;
    expect(closure.verdicts.length).toBe(first.labels[0]!.coverageGaps!.length);
    expect(closure.verdicts.every((v) => v.recorded === more.length)).toBe(true);
    expect(closure.escalate).toBe(true);
    expect(second.labels[0]!.advice).toBe("try-another-kind");

    const summary = await call<PlanHistorySummary>("movement.plan.history", { model: "right" });
    expect(summary.entries).toBe(2);
    expect(summary.trends[0]!.label).toBe("drag");
    expect(summary.trends[0]!.points.map((p) => p.episodes)).toEqual([rightward.length, rightward.length + more.length]);
    expect(summary.trends[0]!.direction).toBe("flat");
  });

  it("explicit previous wins, history: false skips reads and writes, params are validated", async () => {
    const { store, server, plan, call } = await setup();
    const off = await plan({ history: false });
    expect(off.history).toBeUndefined();
    expect(fs.existsSync(store.planHistoryPath("right"))).toBe(false);

    const first = await plan();
    const explicit = await plan({ previous: first });
    expect(explicit.history!.previousFrom).toBe("params");

    // No coverage → no history bookkeeping at all.
    const counts = await call<DemonstrationPlan>("movement.plan", { model: "right" });
    expect(counts.history).toBeUndefined();

    expect(await server.handle({ method: "movement.plan", params: { model: "right", coverage: true, historyKeep: 1.5 } })).toMatchObject({
      ok: false,
      error: { code: "INVALID_REQUEST", message: expect.stringContaining("historyKeep") },
    });
    expect(await server.handle({ method: "movement.plan.history", params: {} })).toMatchObject({
      ok: false,
      error: { code: "INVALID_REQUEST" },
    });
    const empty = await call<PlanHistorySummary>("movement.plan.history", { model: "nothing-here" });
    expect(empty).toMatchObject({ model: "nothing-here", entries: 0, trends: [] });
  });
});
