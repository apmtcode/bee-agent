import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { isConsentGrantActive, type CaptureConsentGrant, type CapturePolicy, type CaptureTier } from "../capture/trajectory.js";
import { readJsonFile, writeJsonAtomic } from "../shared/fs.js";
import { parsePlanHistory, type PlanHistory } from "./plan-history.js";
import {
  decodeMovementDataset,
  encodeMovementDataset,
  validateMovementEpisode,
  type MovementEpisode,
  type MovementQuarantineMark,
} from "./events.js";
import { TemplateMovementModel, type MovementModel, type SerializedTemplateModel } from "./model.js";
import { RegressionMovementModel, type SerializedRegressionModel } from "./regression-model.js";
import { MixtureMovementModel, type SerializedMixtureModel } from "./mixture-model.js";
import { MlpMovementModel, type SerializedMlpModel } from "./mlp-model.js";
import { parsePlausibilityProfile, type PlausibilityProfile } from "./plausibility.js";

/** A movement model that can be persisted as a JSON artifact with a `kind` discriminator. */
export type SerializableMovementModel = MovementModel & { toJSON(): { kind: string } };

/** Structural minimum of a promotion record; `promotion.ts` defines the full shape. */
export type MovementPromotionRecordShape = { winner: { kind: string } };

/** Rebuild a model from its artifact, dispatching on `kind`. Throws on unknown kinds. */
export function deserializeMovementModel(data: unknown): SerializableMovementModel {
  const kind = typeof data === "object" && data !== null ? (data as { kind?: unknown }).kind : undefined;
  switch (kind) {
    case "template":
      return TemplateMovementModel.fromJSON(data as SerializedTemplateModel);
    case "regression":
      return RegressionMovementModel.fromJSON(data as SerializedRegressionModel);
    case "mlp":
      return MlpMovementModel.fromJSON(data as SerializedMlpModel);
    case "mixture":
      return MixtureMovementModel.fromJSON(data as SerializedMixtureModel, deserializeMovementModel);
    default:
      throw new Error(`unknown movement model kind: ${String(kind)}`);
  }
}

/** Minimal consent lookup; `FileCaptureConsentStore` satisfies it. */
export type MovementConsentSource = {
  listActive(now?: Date): Promise<CaptureConsentGrant[]>;
};

export type FileMovementDatasetStoreOptions = {
  /** Root directory, e.g. `~/.openclaw/movement`. Datasets and models live beneath it. */
  rootDir: string;
  /** Recording requires an active grant at one of `recordingTiers`. */
  consent: MovementConsentSource;
  /** Capture policy; `allowTrainingExport` gates training reads, `retainRawDays` drives `prune`. */
  policy: () => CapturePolicy | Promise<CapturePolicy>;
  /** Tiers that permit raw input recording. Defaults to `app` and `full`. */
  recordingTiers?: CaptureTier[];
  now?: () => Date;
};

export type MovementDatasetSummary = {
  label: string;
  episodes: number;
  rejected: number;
  bytes: number;
  newestAt?: string;
};

export type AppendEpisodesResult = {
  grantId: string;
  appended: Array<{ id: string; label: string; grantId: string }>;
  rejected: Array<{ id: string; errors: string[] }>;
};

export type MovementPurgeResult = {
  /** Episodes erased. */
  removed: number;
  /** Dataset files that still exist afterwards. */
  datasets: number;
  /** Dataset files deleted because no episodes remained. */
  deletedFiles: number;
};

/** Episode counts per authorizing grant; `unstamped` covers legacy episodes without provenance. */
export type MovementProvenanceSummary = {
  byGrant: Record<string, number>;
  unstamped: number;
};

export type PurgeInactiveOptions = {
  /** Also erase legacy episodes that carry no `consentGrantId`. Defaults to false. */
  includeUnstamped?: boolean;
};

export type QuarantineRequest = {
  id: string;
  reasons: string[];
  worst?: { feature: string; score: number };
};

export type QuarantineResult = {
  label: string;
  /** Episode ids moved into quarantine by this call. */
  quarantined: string[];
  /** Requested ids not present in the live dataset (already quarantined, purged or unknown). */
  missing: string[];
};

export type RestoreQuarantineResult = {
  label: string;
  restored: string[];
  missing: string[];
  /** Episodes left in quarantine, e.g. because their consent grant is no longer active. */
  rejected: Array<{ id: string; errors: string[] }>;
};

export type QuarantineSummary = {
  label: string;
  episodes: number;
  newestAt?: string;
};

export class MovementConsentError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "MovementConsentError";
  }
}

const DEFAULT_RECORDING_TIERS: CaptureTier[] = ["app", "full"];

/**
 * File name for a label: readable slug plus a short hash so distinct labels
 * that slugify identically ("Drag File" vs "drag-file") never share a file.
 */
export function movementLabelFileStem(label: string): string {
  const slug = label
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 48);
  const hash = createHash("sha256").update(label).digest("hex").slice(0, 8);
  return `${slug || "label"}-${hash}`;
}

/**
 * Persists movement episodes as one JSONL dataset per label
 * (`<root>/datasets/<stem>.jsonl`) and model artifacts as JSON
 * (`<root>/models/<name>.json`). Every write is consent-gated, every training
 * read is gated by the policy's `allowTrainingExport`, and `prune` enforces
 * `retainRawDays`.
 */
export class FileMovementDatasetStore {
  private readonly rootDir: string;
  private readonly recordingTiers: CaptureTier[];
  private readonly now: () => Date;
  private writeQueue: Promise<unknown> = Promise.resolve();

  constructor(private readonly options: FileMovementDatasetStoreOptions) {
    this.rootDir = options.rootDir;
    this.recordingTiers = options.recordingTiers ?? DEFAULT_RECORDING_TIERS;
    this.now = options.now ?? (() => new Date());
  }

  datasetPath(label: string): string {
    return path.join(this.rootDir, "datasets", `${movementLabelFileStem(label)}.jsonl`);
  }

  /** `<root>/quarantine/<stem>.jsonl`: demonstrations set aside from training (same JSONL format). */
  quarantinePath(label: string): string {
    return path.join(this.rootDir, "quarantine", `${movementLabelFileStem(label)}.jsonl`);
  }

  modelPath(name: string): string {
    if (!/^[A-Za-z0-9._-]+$/.test(name) || name.startsWith(".")) {
      throw new Error(`invalid model name: ${name}`);
    }
    return path.join(this.rootDir, "models", `${name}.json`);
  }

  /** The active grant that authorizes recording, or a `MovementConsentError`. */
  async requireRecordingConsent(): Promise<CaptureConsentGrant> {
    const now = this.now();
    const grants = await this.options.consent.listActive(now);
    const grant = grants.find(
      (candidate) => isConsentGrantActive(candidate, now) && this.recordingTiers.includes(candidate.tier),
    );
    if (!grant) {
      throw new MovementConsentError(
        `movement recording requires an active consent grant at tier ${this.recordingTiers.join(" or ")}`,
      );
    }
    return grant;
  }

  /** Whether a consent grant is still active (used to refuse replaying data from a revoked grant). */
  async isGrantActive(grantId: string): Promise<boolean> {
    const now = this.now();
    const grants = await this.options.consent.listActive(now);
    return grants.some((grant) => grant.id === grantId && isConsentGrantActive(grant, now));
  }

  /** Validate and append episodes to their label's dataset. Invalid episodes are rejected individually. */
  async append(episodes: MovementEpisode[]): Promise<AppendEpisodesResult> {
    const grant = await this.requireRecordingConsent();
    const activeIds = new Set((await this.options.consent.listActive(this.now())).map((g) => g.id));
    return await this.serialize(async () => {
      const result: AppendEpisodesResult = { grantId: grant.id, appended: [], rejected: [] };
      const byFile = new Map<string, MovementEpisode[]>();
      for (const episode of episodes) {
        const errors = validateMovementEpisode(episode);
        // Episodes derived from earlier data (e.g. segments of a stored
        // recording) keep their original provenance, which must still be live:
        // data authorized by a revoked/expired grant is never re-persisted.
        if (errors.length === 0 && episode.consentGrantId && !activeIds.has(episode.consentGrantId)) {
          errors.push(`consent grant ${episode.consentGrantId} is no longer active`);
        }
        if (errors.length === 0 && episode.quarantine !== undefined) {
          errors.push("quarantined episodes cannot be appended; use restoreQuarantined");
        }
        if (errors.length > 0) {
          result.rejected.push({ id: String((episode as { id?: unknown })?.id ?? "?"), errors });
          continue;
        }
        const stamped: MovementEpisode = { ...episode, consentGrantId: episode.consentGrantId ?? grant.id };
        const file = this.datasetPath(episode.label);
        byFile.set(file, [...(byFile.get(file) ?? []), stamped]);
        result.appended.push({ id: episode.id, label: episode.label, grantId: stamped.consentGrantId! });
      }
      for (const [file, batch] of byFile) {
        await fs.promises.mkdir(path.dirname(file), { recursive: true });
        const exists = await fileExists(file);
        const encoded = encodeMovementDataset(batch);
        // A new file gets the header line; existing files only get episode lines.
        const payload = exists ? encoded.slice(encoded.indexOf("\n") + 1) : encoded;
        await fs.promises.appendFile(file, payload, { encoding: "utf8", mode: 0o600 });
      }
      return result;
    });
  }

  async listDatasets(): Promise<MovementDatasetSummary[]> {
    const files = await this.datasetFiles();
    const summaries: MovementDatasetSummary[] = [];
    for (const file of files) {
      const raw = await fs.promises.readFile(file, "utf8");
      const decoded = safeDecode(raw);
      const label = decoded.episodes[0]?.label;
      if (!label) continue;
      const newestAt = decoded.episodes
        .map((episode) => episode.createdAt)
        .sort()
        .at(-1);
      summaries.push({
        label,
        episodes: decoded.episodes.length,
        rejected: decoded.rejected.length,
        bytes: Buffer.byteLength(raw),
        ...(newestAt ? { newestAt } : {}),
      });
    }
    return summaries.sort((a, b) => a.label.localeCompare(b.label));
  }

  /** Read one label's episodes for inspection (not gated: the user's own data, read locally). */
  async readEpisodes(label: string): Promise<MovementEpisode[]> {
    const raw = await readTextOrEmpty(this.datasetPath(label));
    return raw ? safeDecode(raw).episodes.filter((episode) => episode.label === label) : [];
  }

  /**
   * Episodes handed to a trainer. Gated by `allowTrainingExport` so captured
   * input never feeds a model unless the user opted in to training use.
   */
  async loadTrainingEpisodes(labels?: string[]): Promise<MovementEpisode[]> {
    const policy = await this.options.policy();
    if (!policy.allowTrainingExport) {
      throw new MovementConsentError("capture policy does not allow training export (allowTrainingExport=false)");
    }
    const wanted = labels ?? (await this.listDatasets()).map((summary) => summary.label);
    const episodes: MovementEpisode[] = [];
    for (const label of wanted) {
      episodes.push(...(await this.readEpisodes(label)));
    }
    return episodes;
  }

  /** Remove episodes older than `retainRawDays`; returns how many were dropped. */
  async prune(): Promise<{ removed: number; datasets: number }> {
    const policy = await this.options.policy();
    const cutoff = this.now().getTime() - policy.retainRawDays * 24 * 60 * 60 * 1000;
    const { removed, datasets } = await this.rewriteDatasets(
      (episode) => new Date(episode.createdAt).getTime() >= cutoff,
    );
    return { removed, datasets };
  }

  /**
   * Erase every episode authorized by `grantId`. Call this when the grant is
   * revoked (see `revokeConsentAndPurgeMovement`) so withdrawing consent also
   * withdraws the data. Legacy episodes without provenance are untouched.
   */
  async purgeByGrant(grantId: string): Promise<MovementPurgeResult> {
    if (!grantId) throw new Error("purgeByGrant requires a grant id");
    return await this.rewriteDatasets((episode) => episode.consentGrantId !== grantId);
  }

  /**
   * Erase episodes whose authorizing grant is no longer active (revoked or
   * expired). Unstamped legacy episodes are kept unless `includeUnstamped`.
   */
  async purgeInactiveGrants(options: PurgeInactiveOptions = {}): Promise<MovementPurgeResult> {
    const active = new Set((await this.options.consent.listActive(this.now())).map((grant) => grant.id));
    return await this.rewriteDatasets((episode) =>
      episode.consentGrantId ? active.has(episode.consentGrantId) : !options.includeUnstamped,
    );
  }

  /** How many stored episodes each grant authorized. */
  async provenance(): Promise<MovementProvenanceSummary> {
    const summary: MovementProvenanceSummary = { byGrant: {}, unstamped: 0 };
    for (const file of [...(await this.datasetFiles()), ...(await this.jsonlFiles("quarantine"))]) {
      for (const episode of safeDecode(await fs.promises.readFile(file, "utf8")).episodes) {
        if (episode.consentGrantId) {
          summary.byGrant[episode.consentGrantId] = (summary.byGrant[episode.consentGrantId] ?? 0) + 1;
        } else {
          summary.unstamped += 1;
        }
      }
    }
    return summary;
  }

  /**
   * Rewrite each dataset keeping only episodes for which `keep` is true.
   * Unparseable files are never touched; rewrites are atomic (temp + rename).
   * Lines that fail validation are dropped on rewrite only if the file changes.
   */
  private async rewriteDatasets(keep: (episode: MovementEpisode) => boolean): Promise<MovementPurgeResult> {
    return await this.serialize(async () => {
      let removed = 0;
      let datasets = 0;
      let deletedFiles = 0;
      const quarantineFiles = new Set(await this.jsonlFiles("quarantine"));
      for (const file of [...(await this.datasetFiles()), ...quarantineFiles]) {
        const live = !quarantineFiles.has(file);
        let decoded: ReturnType<typeof decodeMovementDataset>;
        try {
          decoded = decodeMovementDataset(await fs.promises.readFile(file, "utf8"));
        } catch {
          // Never delete a file we cannot parse; leave it for a human to inspect.
          continue;
        }
        const kept = decoded.episodes.filter(keep);
        const dropped = decoded.episodes.length - kept.length;
        if (dropped === 0) {
          if (live) datasets += 1;
          continue;
        }
        removed += dropped;
        if (kept.length === 0) {
          await fs.promises.rm(file, { force: true });
          if (live) deletedFiles += 1;
          continue;
        }
        await writeDatasetFile(file, kept);
        if (live) datasets += 1;
      }
      return { removed, datasets, deletedFiles };
    });
  }

  async saveModel(name: string, model: SerializableMovementModel): Promise<string> {
    const file = this.modelPath(name);
    await writeJsonAtomic(file, model.toJSON());
    return file;
  }

  /** Template-only loader (kept for existing callers); throws if the artifact is another kind. */
  async loadModel(name: string): Promise<TemplateMovementModel | undefined> {
    const data = await readJsonFile<SerializedTemplateModel | undefined>(this.modelPath(name), undefined);
    return data ? TemplateMovementModel.fromJSON(data) : undefined;
  }

  /** Loads any registered model kind; the artifact's `kind` field picks the loader. */
  async loadAnyModel(name: string): Promise<MovementModel | undefined> {
    const data = await readJsonFile<unknown>(this.modelPath(name), undefined);
    return data === undefined ? undefined : deserializeMovementModel(data);
  }

  /** `<root>/models/<name>.promotion.json`: fold scores and decision of the last promotion. */
  promotionRecordPath(name: string): string {
    return this.modelPath(name).replace(/\.json$/, ".promotion.json");
  }

  async savePromotionRecord(name: string, record: MovementPromotionRecordShape): Promise<string> {
    const file = this.promotionRecordPath(name);
    await writeJsonAtomic(file, record);
    return file;
  }

  async loadPromotionRecord<T extends MovementPromotionRecordShape>(name: string): Promise<T | undefined> {
    const data = await readJsonFile<T | undefined>(this.promotionRecordPath(name), undefined);
    if (data === undefined) return undefined;
    if (typeof data !== "object" || data === null || typeof (data as MovementPromotionRecordShape).winner?.kind !== "string") {
      throw new Error(`corrupt promotion record: ${name}`);
    }
    return data;
  }

  /** `<root>/models/<name>.plans.json`: demonstration-plan history (`plan-history.ts`). */
  planHistoryPath(name: string): string {
    return this.modelPath(name).replace(/\.json$/, ".plans.json");
  }

  /** Loads the plan history; malformed entries are dropped, a missing file is an empty history. */
  async loadPlanHistory(name: string): Promise<PlanHistory> {
    return parsePlanHistory(await readJsonFile<unknown>(this.planHistoryPath(name), undefined), name);
  }

  async savePlanHistory(name: string, history: PlanHistory): Promise<string> {
    const file = this.planHistoryPath(name);
    await writeJsonAtomic(file, history);
    return file;
  }

  /** `<root>/models/<name>.gate-drift.json`: live confidence-gate outcomes (`gate-drift.ts`). */
  gateDriftLedgerPath(name: string): string {
    return this.modelPath(name).replace(/\.json$/, ".gate-drift.json");
  }

  async loadGateDriftLedgerData(name: string): Promise<unknown> {
    return await readJsonFile<unknown>(this.gateDriftLedgerPath(name), undefined);
  }

  async saveGateDriftLedgerData(name: string, ledger: unknown): Promise<string> {
    const file = this.gateDriftLedgerPath(name);
    await writeJsonAtomic(file, ledger);
    return file;
  }

  /** `<root>/models/<name>.plausibility.json`, stored beside the model artifact of the same name. */
  plausibilityProfilePath(name: string): string {
    return this.modelPath(name).replace(/\.json$/, ".plausibility.json");
  }

  async savePlausibilityProfile(name: string, profile: PlausibilityProfile): Promise<string> {
    const file = this.plausibilityProfilePath(name);
    await writeJsonAtomic(file, parsePlausibilityProfile(profile));
    return file;
  }

  /** Loads and validates the profile; `undefined` when none was saved. Throws on a corrupt file. */
  async loadPlausibilityProfile(name: string): Promise<PlausibilityProfile | undefined> {
    const data = await readJsonFile<unknown>(this.plausibilityProfilePath(name), undefined);
    return data === undefined ? undefined : parsePlausibilityProfile(data);
  }

  /**
   * Move episodes out of a label's live dataset into its quarantine file, so
   * training and stored-demonstration replay stop seeing them. Provenance is
   * kept, so revoking the grant still purges them, and `prune` still applies
   * retention. The quarantine file is written before the dataset shrinks: a
   * crash in between leaves a duplicate (healed on the next call), never a loss.
   */
  async quarantine(label: string, requests: QuarantineRequest[]): Promise<QuarantineResult> {
    return await this.serialize(async () => {
      const result: QuarantineResult = { label, quarantined: [], missing: [] };
      const datasetFile = this.datasetPath(label);
      const quarantineFile = this.quarantinePath(label);
      const live = await readDatasetStrict(datasetFile);
      const held = await readDatasetStrict(quarantineFile);
      const heldIds = new Set(held.map((episode) => episode.id));
      const byId = new Map(requests.map((request) => [request.id, request]));
      const at = this.now().toISOString();
      const moved: MovementEpisode[] = [];
      const kept: MovementEpisode[] = [];
      for (const episode of live) {
        const request = episode.label === label ? byId.get(episode.id) : undefined;
        if (!request) {
          kept.push(episode);
          continue;
        }
        result.quarantined.push(episode.id);
        if (heldIds.has(episode.id)) continue; // healed duplicate from an interrupted earlier call
        const mark: MovementQuarantineMark = {
          at,
          reasons: [...request.reasons],
          ...(request.worst ? { worst: { ...request.worst } } : {}),
        };
        moved.push({ ...episode, quarantine: mark });
      }
      const found = new Set(result.quarantined);
      result.missing = requests.map((request) => request.id).filter((id) => !found.has(id));
      if (result.quarantined.length === 0) return result;
      if (moved.length > 0) await writeDatasetFile(quarantineFile, [...held, ...moved]);
      await writeDatasetFile(datasetFile, kept);
      return result;
    });
  }

  /** Episodes currently quarantined for a label (each carries its `quarantine` mark). */
  async readQuarantined(label: string): Promise<MovementEpisode[]> {
    const raw = await readTextOrEmpty(this.quarantinePath(label));
    return raw ? safeDecode(raw).episodes.filter((episode) => episode.label === label) : [];
  }

  async listQuarantine(): Promise<QuarantineSummary[]> {
    const summaries: QuarantineSummary[] = [];
    for (const file of await this.jsonlFiles("quarantine")) {
      const episodes = safeDecode(await fs.promises.readFile(file, "utf8")).episodes;
      const label = episodes[0]?.label;
      if (!label) continue;
      const newestAt = episodes
        .map((episode) => episode.quarantine?.at ?? episode.createdAt)
        .sort()
        .at(-1);
      summaries.push({ label, episodes: episodes.length, ...(newestAt ? { newestAt } : {}) });
    }
    return summaries.sort((a, b) => a.label.localeCompare(b.label));
  }

  /** Quarantined-episode counts per label (labels with none are omitted). */
  async quarantineCounts(labels?: string[]): Promise<Record<string, number>> {
    const counts: Record<string, number> = {};
    for (const summary of await this.listQuarantine()) {
      if (labels && !labels.includes(summary.label)) continue;
      counts[summary.label] = summary.episodes;
    }
    return counts;
  }

  /**
   * Move quarantined episodes (all, or the given ids) back into the live
   * dataset with their mark stripped. Episodes whose consent grant is no
   * longer active stay quarantined (and are reported) — they are due for
   * purging, not reuse. The dataset is written before the quarantine shrinks.
   */
  async restoreQuarantined(label: string, ids?: string[]): Promise<RestoreQuarantineResult> {
    const activeIds = new Set((await this.options.consent.listActive(this.now())).map((g) => g.id));
    return await this.serialize(async () => {
      const result: RestoreQuarantineResult = { label, restored: [], missing: [], rejected: [] };
      const datasetFile = this.datasetPath(label);
      const quarantineFile = this.quarantinePath(label);
      const held = await readDatasetStrict(quarantineFile);
      const live = await readDatasetStrict(datasetFile);
      const liveIds = new Set(live.map((episode) => episode.id));
      const wanted = ids ? new Set(ids) : undefined;
      const back: MovementEpisode[] = [];
      const stay: MovementEpisode[] = [];
      for (const episode of held) {
        if (episode.label !== label || (wanted && !wanted.has(episode.id))) {
          stay.push(episode);
          continue;
        }
        if (episode.consentGrantId && !activeIds.has(episode.consentGrantId)) {
          result.rejected.push({ id: episode.id, errors: [`consent grant ${episode.consentGrantId} is no longer active`] });
          stay.push(episode);
          continue;
        }
        result.restored.push(episode.id);
        if (liveIds.has(episode.id)) continue; // healed duplicate from an interrupted earlier call
        const { quarantine: _mark, ...clean } = episode;
        back.push(clean);
      }
      if (wanted) {
        const seen = new Set([...result.restored, ...result.rejected.map((r) => r.id)]);
        result.missing = [...wanted].filter((id) => !seen.has(id));
      }
      if (result.restored.length === 0) return result;
      if (back.length > 0) await writeDatasetFile(datasetFile, [...live, ...back]);
      await writeDatasetFile(quarantineFile, stay);
      return result;
    });
  }

  private async datasetFiles(): Promise<string[]> {
    return await this.jsonlFiles("datasets");
  }

  private async jsonlFiles(subdir: string): Promise<string[]> {
    const dir = path.join(this.rootDir, subdir);
    try {
      const entries = await fs.promises.readdir(dir);
      return entries
        .filter((entry) => entry.endsWith(".jsonl"))
        .sort()
        .map((entry) => path.join(dir, entry));
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return [];
      throw error;
    }
  }

  private serialize<T>(task: () => Promise<T>): Promise<T> {
    const next = this.writeQueue.then(task, task);
    this.writeQueue = next.catch(() => undefined);
    return next;
  }
}

/** Minimal revocation surface; `FileCaptureConsentStore` satisfies it. */
export type RevocableConsentStore = {
  revoke(grantId: string): Promise<CaptureConsentGrant | undefined>;
};

/**
 * Revoke a consent grant and erase the movement data it authorized, in that
 * order: revoking first means no new recording can land under the grant while
 * the purge runs. Returns `undefined` for `revoked` when the grant was unknown;
 * the purge still runs so stale data can't survive a lost grant record.
 */
export async function revokeConsentAndPurgeMovement(
  consent: RevocableConsentStore,
  store: FileMovementDatasetStore,
  grantId: string,
): Promise<{ revoked: CaptureConsentGrant | undefined; purge: MovementPurgeResult }> {
  const revoked = await consent.revoke(grantId);
  const purge = await store.purgeByGrant(grantId);
  return { revoked, purge };
}

function safeDecode(raw: string): ReturnType<typeof decodeMovementDataset> {
  try {
    return decodeMovementDataset(raw);
  } catch {
    return { episodes: [], rejected: [{ line: 1, errors: ["unreadable dataset"] }] };
  }
}

/** Episodes of a dataset file; [] when missing. Throws on an unparseable file (never rewrite what we can't read). */
async function readDatasetStrict(file: string): Promise<MovementEpisode[]> {
  const raw = await readTextOrEmpty(file);
  if (!raw) return [];
  return decodeMovementDataset(raw).episodes;
}

/** Atomically replace a dataset file (temp + rename); removes it when no episodes remain. */
async function writeDatasetFile(file: string, episodes: MovementEpisode[]): Promise<void> {
  if (episodes.length === 0) {
    await fs.promises.rm(file, { force: true });
    return;
  }
  await fs.promises.mkdir(path.dirname(file), { recursive: true });
  const temp = `${file}.${process.pid}.tmp`;
  await fs.promises.writeFile(temp, encodeMovementDataset(episodes), { encoding: "utf8", mode: 0o600 });
  await fs.promises.rename(temp, file);
}

async function fileExists(file: string): Promise<boolean> {
  try {
    await fs.promises.access(file);
    return true;
  } catch {
    return false;
  }
}

async function readTextOrEmpty(file: string): Promise<string> {
  try {
    return await fs.promises.readFile(file, "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return "";
    throw error;
  }
}
