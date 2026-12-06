import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { FileCaptureConsentStore } from "../capture/consent-store.js";
import { defaultCapturePolicy, type CapturePolicy } from "../capture/trajectory.js";
import { OperatorControlPlaneServer } from "../control-plane/server.js";
import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import {
  MovementControlService,
  type MovementCompareSummary,
  type MovementQuarantineListResult,
  type MovementQuarantineRestoreSummary,
  type MovementTrainSummary,
} from "./control.js";
import { MOVEMENT_DATASET_VERSION, type MovementEpisode, type MovementEvent } from "./events.js";
import { synthesizeDrag } from "./source.js";
import { FileMovementDatasetStore } from "./store.js";

const NOW = new Date("2026-12-05T12:00:00.000Z");
const screen = { width: 1920, height: 1080 };

function episode(id: string, events: MovementEvent[], label = "drag-file", createdAt = NOW.toISOString()): MovementEpisode {
  return { version: MOVEMENT_DATASET_VERSION, id, label, createdAt, source: "simulated", screen, events };
}

function humanDrags(count = 8, label = "drag-file"): MovementEpisode[] {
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
      label,
    ),
  );
}

/** An accidental flick: constant velocity, sampled far too fast. */
function glitch(id = "glitch"): MovementEpisode {
  const events: MovementEvent[] = [{ type: "pointer.down", t: 0, x: 200, y: 300, button: "left" }];
  for (let i = 1; i <= 40; i += 1) events.push({ type: "pointer.move", t: i * 2, x: 200 + i * 12.5, y: 300 + i * 3.75 });
  events.push({ type: "pointer.up", t: 82, x: 700, y: 450, button: "left" });
  return episode(id, events);
}

describe("FileMovementDatasetStore quarantine", () => {
  let root: string;
  let consent: FileCaptureConsentStore;
  let policy: CapturePolicy;
  let store: FileMovementDatasetStore;

  beforeEach(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-quarantine-"));
    consent = new FileCaptureConsentStore(path.join(root, "consent.json"));
    policy = { ...defaultCapturePolicy(), retainRawDays: 7, allowTrainingExport: true };
    store = new FileMovementDatasetStore({ rootDir: path.join(root, "movement"), consent, policy: () => policy, now: () => NOW });
  });

  afterEach(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  it("moves episodes out of training, keeps provenance and a mark, and restores them stripped", async () => {
    const grant = await consent.create({ tier: "app", purpose: "learn" });
    await store.append([...humanDrags(3), glitch()]);

    const result = await store.quarantine("drag-file", [
      { id: "glitch", reasons: ["too fast"], worst: { feature: "peakSpeed", score: 9 } },
      { id: "nope", reasons: ["x"] },
    ]);
    expect(result).toEqual({ label: "drag-file", quarantined: ["glitch"], missing: ["nope"] });
    expect((await store.readEpisodes("drag-file")).map((e) => e.id)).toEqual(["demo-0", "demo-1", "demo-2"]);
    expect((await store.loadTrainingEpisodes()).map((e) => e.id)).not.toContain("glitch");
    const held = await store.readQuarantined("drag-file");
    expect(held).toHaveLength(1);
    expect(held[0]).toMatchObject({
      id: "glitch",
      consentGrantId: grant.id,
      quarantine: { at: NOW.toISOString(), reasons: ["too fast"], worst: { feature: "peakSpeed", score: 9 } },
    });
    expect(await store.listQuarantine()).toEqual([{ label: "drag-file", episodes: 1, newestAt: NOW.toISOString() }]);
    expect(await store.quarantineCounts()).toEqual({ "drag-file": 1 });
    expect(await store.quarantineCounts(["other"])).toEqual({});
    // Quarantine never shows up as a live dataset.
    expect((await store.listDatasets()).map((d) => [d.label, d.episodes])).toEqual([["drag-file", 3]]);
    expect((await store.provenance()).byGrant[grant.id]).toBe(4);

    // Re-quarantining is a no-op reported as missing.
    expect((await store.quarantine("drag-file", [{ id: "glitch", reasons: [] }])).missing).toEqual(["glitch"]);

    const restored = await store.restoreQuarantined("drag-file");
    expect(restored).toEqual({ label: "drag-file", restored: ["glitch"], missing: [], rejected: [] });
    const back = (await store.readEpisodes("drag-file")).find((e) => e.id === "glitch")!;
    expect(back.quarantine).toBeUndefined();
    expect(back.consentGrantId).toBe(grant.id);
    expect(fs.existsSync(store.quarantinePath("drag-file"))).toBe(false);
    expect(await store.listQuarantine()).toEqual([]);
  });

  it("deletes the live dataset file when everything is quarantined, and recreates it on restore", async () => {
    await consent.create({ tier: "app", purpose: "learn" });
    await store.append([glitch("g1")]);
    await store.quarantine("drag-file", [{ id: "g1", reasons: ["bad"] }]);
    expect(fs.existsSync(store.datasetPath("drag-file"))).toBe(false);
    expect(await store.listDatasets()).toEqual([]);
    await store.restoreQuarantined("drag-file", ["g1", "ghost"]).then((r) => expect(r.missing).toEqual(["ghost"]));
    expect((await store.readEpisodes("drag-file")).map((e) => e.id)).toEqual(["g1"]);
  });

  it("purges quarantined episodes on revocation and applies retention to them", async () => {
    const grant = await consent.create({ tier: "app", purpose: "learn" });
    const old = episode("old", glitch().events, "drag-file", "2026-11-01T00:00:00.000Z");
    await store.append([...humanDrags(2), glitch(), old]);
    await store.quarantine("drag-file", [
      { id: "glitch", reasons: ["fast"] },
      { id: "old", reasons: ["fast"] },
    ]);

    expect(await store.prune()).toEqual({ removed: 1, datasets: 1 });
    expect((await store.readQuarantined("drag-file")).map((e) => e.id)).toEqual(["glitch"]);

    const purge = await store.purgeByGrant(grant.id);
    expect(purge.removed).toBe(3);
    expect(await store.readQuarantined("drag-file")).toEqual([]);
    expect(await store.provenance()).toEqual({ byGrant: {}, unstamped: 0 });
  });

  it("refuses to restore episodes whose grant is no longer active", async () => {
    const grant = await consent.create({ tier: "app", purpose: "first" });
    await store.append([glitch()]);
    await store.quarantine("drag-file", [{ id: "glitch", reasons: ["fast"] }]);
    await consent.revoke(grant.id);
    await consent.create({ tier: "app", purpose: "second" });
    // The consent store stamps revokedAt with the wall clock; judge activity after it.
    const later = new FileMovementDatasetStore({
      rootDir: path.join(root, "movement"),
      consent,
      policy: () => policy,
      now: () => new Date(Date.now() + 1000),
    });
    const result = await later.restoreQuarantined("drag-file");
    expect(result.restored).toEqual([]);
    expect(result.rejected).toEqual([{ id: "glitch", errors: [`consent grant ${grant.id} is no longer active`] }]);
    expect(await later.readQuarantined("drag-file")).toHaveLength(1);
  });

  it("rejects appending an episode that still carries a quarantine mark", async () => {
    await consent.create({ tier: "app", purpose: "learn" });
    const marked: MovementEpisode = { ...glitch(), quarantine: { at: NOW.toISOString(), reasons: ["x"] } };
    const result = await store.append([marked]);
    expect(result.appended).toEqual([]);
    expect(result.rejected[0]!.errors).toEqual(["quarantined episodes cannot be appended; use restoreQuarantined"]);
    const malformed = { ...glitch(), quarantine: { at: 1 } } as unknown as MovementEpisode;
    expect((await store.append([malformed])).rejected[0]!.errors[0]).toMatch(/quarantine must be/);
  });

  it("heals a duplicate left by an interrupted quarantine instead of double-holding it", async () => {
    await consent.create({ tier: "app", purpose: "learn" });
    await store.append([...humanDrags(2), glitch()]);
    await store.quarantine("drag-file", [{ id: "glitch", reasons: ["fast"] }]);
    // Simulate a crash after the quarantine write but before the dataset shrank.
    const raw = await fs.promises.readFile(store.datasetPath("drag-file"), "utf8");
    await fs.promises.writeFile(store.datasetPath("drag-file"), raw + JSON.stringify(glitch()) + "\n");
    const again = await store.quarantine("drag-file", [{ id: "glitch", reasons: ["fast"] }]);
    expect(again.quarantined).toEqual(["glitch"]);
    expect(await store.readQuarantined("drag-file")).toHaveLength(1);
    expect((await store.readEpisodes("drag-file")).map((e) => e.id)).toEqual(["demo-0", "demo-1"]);
  });
});

describe("movement quarantine RPCs", () => {
  let root: string;
  let runtime: StandaloneOperatorRuntime;
  let store: FileMovementDatasetStore;
  let server: OperatorControlPlaneServer;

  beforeEach(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-quarantine-rpc-"));
    runtime = new StandaloneOperatorRuntime({ rootDir: path.join(root, "operator") });
    store = new FileMovementDatasetStore({
      rootDir: path.join(root, "movement"),
      consent: runtime.captureConsents,
      policy: () => ({ ...defaultCapturePolicy(), allowTrainingExport: true }),
    });
    server = new OperatorControlPlaneServer({ runtime, movement: new MovementControlService({ store, sources: {} }) });
    await runtime.createCaptureConsent({ tier: "app", purpose: "learn" });
  });

  afterEach(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  async function call<T>(method: string, params: Record<string, unknown>): Promise<T> {
    const res = await server.handle({ method, params });
    if (!res.ok) throw new Error(`${res.error.code}: ${res.error.message}`);
    return res.result as T;
  }

  it("compare { quarantine: true } sets the outlier aside; training excludes it and says so; restore undoes it", async () => {
    const demos = humanDrags(8);
    demos.splice(3, 0, glitch());
    await store.append(demos);

    const plain = await call<MovementCompareSummary>("movement.compare", { dataset: "drag-file" });
    expect(plain.quarantine).toBeUndefined();
    expect(await store.readQuarantined("drag-file")).toEqual([]);

    const compared = await call<MovementCompareSummary>("movement.compare", { dataset: "drag-file", quarantine: true });
    expect(compared.outliers).toBe(1);
    expect(compared.quarantine).toEqual({ quarantined: ["glitch"] });
    expect(compared.message).toMatch(/Quarantined 1\.$/);

    const rerun = await call<MovementCompareSummary>("movement.compare", { dataset: "drag-file", quarantine: true });
    expect(rerun.episodes).toBe(8);
    expect(rerun.quarantine).toEqual({ quarantined: [] });

    const list = await call<MovementQuarantineListResult>("movement.quarantine.list", {});
    expect(list.total).toBe(1);
    expect(list.datasets[0]!.label).toBe("drag-file");
    expect(list.datasets[0]!.episodes[0]).toMatchObject({ id: "glitch", mark: { reasons: expect.any(Array) } });
    expect(list.datasets[0]!.episodes[0]!.mark!.reasons.length).toBeGreaterThan(0);
    expect((await call<MovementQuarantineListResult>("movement.quarantine.list", { dataset: "other" })).total).toBe(0);

    const trained = await call<MovementTrainSummary>("movement.train", { name: "desk", folds: 4 });
    expect(trained.episodes).toBe(8);
    expect(trained.quarantined).toEqual({ "drag-file": 1 });
    expect(trained.message).toContain("1 quarantined demonstration(s) excluded");
    const record = await store.loadPromotionRecord<{ winner: { kind: string }; quarantined?: Record<string, number> }>("desk");
    expect(record!.quarantined).toEqual({ "drag-file": 1 });

    const restored = await call<MovementQuarantineRestoreSummary>("movement.quarantine.restore", { dataset: "drag-file" });
    expect(restored.restored).toEqual(["glitch"]);
    expect(restored.message).toBe("drag-file: restored 1 demonstration(s) to training.");
    expect((await store.readEpisodes("drag-file")).length).toBe(9);
    const retrained = await call<MovementTrainSummary>("movement.train", { name: "desk", folds: 4 });
    expect(retrained.quarantined).toBeUndefined();
  });

  it("refuses to quarantine more than maxQuarantineFraction of a dataset", async () => {
    await store.append([...humanDrags(8), glitch("g1")]);
    const res = await call<MovementCompareSummary>("movement.compare", {
      dataset: "drag-file",
      quarantine: true,
      maxQuarantineFraction: 0.1,
    });
    expect(res.outliers).toBe(1);
    expect(res.quarantine!.quarantined).toEqual([]);
    expect(res.quarantine!.skipped).toMatch(/exceeds maxQuarantineFraction 0.1/);
    expect(res.message).toContain("Quarantine skipped");
    expect(await store.readQuarantined("drag-file")).toEqual([]);
  });

  it("validates params", async () => {
    await store.append(humanDrags(4));
    const bad = async (method: string, params: Record<string, unknown>) =>
      (await server.handle({ method, params })) as { ok: boolean; error?: { code: string } };
    expect(await bad("movement.compare", { dataset: "drag-file", quarantine: "yes" })).toMatchObject({
      ok: false,
      error: { code: "INVALID_REQUEST" },
    });
    expect(await bad("movement.compare", { dataset: "drag-file", maxQuarantineFraction: 2 })).toMatchObject({
      ok: false,
      error: { code: "INVALID_REQUEST" },
    });
    expect(await bad("movement.quarantine.restore", {})).toMatchObject({ ok: false, error: { code: "INVALID_REQUEST" } });
    expect(await bad("movement.quarantine.restore", { dataset: "drag-file", episodes: [] })).toMatchObject({
      ok: false,
      error: { code: "INVALID_REQUEST" },
    });
    expect(await bad("movement.quarantine.restore", { dataset: "drag-file" })).toMatchObject({
      ok: false,
      error: { code: "NOT_FOUND" },
    });
  });
});
