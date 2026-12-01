import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { FileCaptureConsentStore } from "../capture/consent-store.js";
import { defaultCapturePolicy, type CaptureConsentGrant } from "../capture/trajectory.js";
import { decodeMovementDataset, validateMovementEpisode, type MovementEpisode } from "./events.js";
import { segmentEpisode } from "./segment.js";
import { SimulatedInputEventSource, recordEpisode, synthesizeDrag } from "./source.js";
import { FileMovementDatasetStore, revokeConsentAndPurgeMovement } from "./store.js";

const NOW = new Date("2026-10-27T12:00:00.000Z");

async function drag(id: string, label: string, seed = 1): Promise<MovementEpisode> {
  const source = new SimulatedInputEventSource(
    synthesizeDrag({ from: { x: 100, y: 100 }, to: { x: 400 + seed * 10, y: 220 }, seed, durationMs: 400 }),
  );
  return await recordEpisode(source, { id, label, now: () => NOW });
}

function grant(id: string, tier: CaptureConsentGrant["tier"] = "app"): CaptureConsentGrant {
  return { id, tier, purpose: id, grantedAt: NOW.toISOString() };
}

/** Mutable in-memory consent source so tests control which grants are live. */
function fakeConsent(initial: CaptureConsentGrant[]) {
  const grants = [...initial];
  return {
    grants,
    async listActive() {
      return [...grants];
    },
  };
}

describe("movement consent provenance", () => {
  let root: string;

  beforeEach(async () => {
    root = await fs.promises.mkdtemp(path.join(os.tmpdir(), "movement-prov-"));
  });
  afterEach(async () => {
    await fs.promises.rm(root, { recursive: true, force: true });
  });

  function makeStore(consent: { listActive(): Promise<CaptureConsentGrant[]> }) {
    return new FileMovementDatasetStore({
      rootDir: path.join(root, "movement"),
      consent,
      policy: () => ({ ...defaultCapturePolicy(), allowTrainingExport: true, retainRawDays: 30 }),
      now: () => NOW,
    });
  }

  it("validates consentGrantId when present and accepts legacy episodes without it", async () => {
    const episode = await drag("e1", "drag");
    expect(validateMovementEpisode(episode)).toEqual([]);
    expect(validateMovementEpisode({ ...episode, consentGrantId: "g1" })).toEqual([]);
    expect(validateMovementEpisode({ ...episode, consentGrantId: "" })).toContain(
      "consentGrantId must be a non-empty string when present",
    );
    expect(validateMovementEpisode({ ...episode, consentGrantId: 7 }).length).toBe(1);
  });

  it("stamps every appended episode with the authorizing grant and persists it", async () => {
    const consent = fakeConsent([grant("g1")]);
    const store = makeStore(consent);
    const result = await store.append([await drag("e1", "drag"), await drag("c1", "click", 2)]);
    expect(result.appended.map((a) => a.grantId)).toEqual(["g1", "g1"]);
    const raw = await fs.promises.readFile(store.datasetPath("drag"), "utf8");
    expect(decodeMovementDataset(raw).episodes[0]!.consentGrantId).toBe("g1");
    expect(await store.provenance()).toEqual({ byGrant: { g1: 2 }, unstamped: 0 });
  });

  it("purgeByGrant erases exactly the data a grant authorized", async () => {
    const consent = fakeConsent([grant("g1")]);
    const store = makeStore(consent);
    await store.append([await drag("a1", "drag", 1), await drag("a2", "click", 2)]);
    consent.grants.splice(0, 1, grant("g2"));
    await store.append([await drag("b1", "drag", 3)]);

    const purge = await store.purgeByGrant("g1");
    expect(purge).toEqual({ removed: 2, datasets: 1, deletedFiles: 1 });
    expect((await store.readEpisodes("drag")).map((e) => e.id)).toEqual(["b1"]);
    expect(fs.existsSync(store.datasetPath("click"))).toBe(false);
    expect(await store.provenance()).toEqual({ byGrant: { g2: 1 }, unstamped: 0 });
    await expect(store.purgeByGrant("")).rejects.toThrow(/grant id/);
  });

  it("purgeInactiveGrants drops revoked-grant data but keeps unstamped legacy data unless asked", async () => {
    const consent = fakeConsent([grant("g1"), grant("g2")]);
    const store = makeStore(consent);
    await store.append([await drag("a1", "drag", 1)]);
    await store.append([{ ...(await drag("b1", "drag", 2)), consentGrantId: "g2" }]);
    // A legacy episode written before provenance existed.
    const legacy = await drag("old", "drag", 3);
    await fs.promises.appendFile(store.datasetPath("drag"), `${JSON.stringify(legacy)}\n`);

    consent.grants.splice(1, 1); // g2 revoked
    expect(await store.purgeInactiveGrants()).toMatchObject({ removed: 1 });
    expect((await store.readEpisodes("drag")).map((e) => e.id)).toEqual(["a1", "old"]);
    expect(await store.purgeInactiveGrants({ includeUnstamped: true })).toMatchObject({ removed: 1 });
    expect((await store.readEpisodes("drag")).map((e) => e.id)).toEqual(["a1"]);
  });

  it("refuses to re-persist derived episodes whose original grant is no longer active", async () => {
    const consent = fakeConsent([grant("g1")]);
    const store = makeStore(consent);
    await store.append([await drag("rec", "session", 1)]);
    const [stored] = await store.readEpisodes("session");
    const { segments } = segmentEpisode(stored!);
    expect(segments.length).toBeGreaterThan(0);
    expect(segments.every((segment) => segment.consentGrantId === "g1")).toBe(true);

    // g1 revoked, user grants g2: segments derived from g1 data must not land under g2.
    consent.grants.splice(0, 1, grant("g2"));
    const result = await store.append(segments);
    expect(result.appended).toEqual([]);
    expect(result.rejected[0]!.errors.join()).toMatch(/g1 is no longer active/);

    // While g1 is still active, derived segments keep their original provenance.
    consent.grants.push(grant("g1"));
    const ok = await store.append(segments);
    expect(ok.appended.every((a) => a.grantId === "g1")).toBe(true);
  });

  it("revokeConsentAndPurgeMovement revokes the grant then erases its data", async () => {
    const consent = new FileCaptureConsentStore(path.join(root, "consent.json"));
    const store = new FileMovementDatasetStore({
      rootDir: path.join(root, "movement"),
      consent,
      policy: () => defaultCapturePolicy(),
    });
    const g = await consent.create({ tier: "full", purpose: "learn drags" });
    await store.append([await drag("e1", "drag")]);
    const { revoked, purge } = await revokeConsentAndPurgeMovement(consent, store, g.id);
    expect(revoked?.revokedAt).toBeTruthy();
    expect(purge.removed).toBe(1);
    expect(await store.listDatasets()).toEqual([]);
    expect(await consent.listActive()).toEqual([]);
  });
});
