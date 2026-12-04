import type { MovementEpisode } from "./events.js";
import type { MovementGenerateRequest, MovementModel } from "./model.js";
import { trainAndPromoteMovementModel, type MovementPromotionRecord, type MovementPromotionRoute } from "./promotion.js";
import {
  MovementRecordingManager,
  type MovementRecordingStatus,
  type MovementRecordingSummary,
} from "./recording-session.js";
import type { InputEventSource } from "./source.js";
import { MovementConsentError, type FileMovementDatasetStore, type MovementPurgeResult } from "./store.js";

/**
 * Control-plane facade for the movement-learning subsystem. The operator
 * server delegates every `movement.*` RPC here, so the server stays a thin
 * router and the subsystem stays testable without HTTP or a runtime.
 *
 * Input sources are resolved by name through `sources`; production registers
 * an OS adapter, tests register simulated sources. Nothing in this module
 * actuates input: `movement.generate` returns a dry-run episode only.
 */

export type MovementSourceFactory = () => InputEventSource;

export type MovementControlServiceOptions = {
  store: FileMovementDatasetStore;
  /** Named input sources. The first entry is the default for `movement.record.start`. */
  sources: Record<string, MovementSourceFactory>;
  manager?: MovementRecordingManager;
  now?: () => Date;
};

export class MovementControlError extends Error {
  constructor(
    readonly code: "INVALID_REQUEST" | "NOT_FOUND" | "CONSENT_REQUIRED",
    message: string,
  ) {
    super(message);
    this.name = "MovementControlError";
  }
}

export type MovementTrainSummary = {
  name: string;
  winner: MovementPromotionRecord["winner"];
  reason: MovementPromotionRecord["reason"];
  strategy: NonNullable<MovementPromotionRecord["strategy"]>;
  episodes: number;
  labels: string[];
  folds: number;
  regressed: boolean;
  routes?: Record<string, MovementPromotionRoute>;
  scores: Array<{ name: string; kind: string; evaluated: number; meanNormalizedError: number; meanErrorPx: number }>;
  modelPath: string;
  recordPath: string;
  /** One-line, human-readable outcome for CLIs and chat channels. */
  message: string;
};

export type MovementConsentRevokedResult = {
  /** Sessions under the revoked grant, stopped and discarded without persisting. */
  discardedRecordings: string[];
  purge: MovementPurgeResult;
};

export const MOVEMENT_CONTROL_METHODS = [
  "movement.sources.list",
  "movement.datasets.list",
  "movement.record.start",
  "movement.record.status",
  "movement.record.stop",
  "movement.train",
  "movement.models.get",
  "movement.generate",
] as const;

export type MovementControlMethod = (typeof MOVEMENT_CONTROL_METHODS)[number];

export function isMovementControlMethod(method: string): method is MovementControlMethod {
  return (MOVEMENT_CONTROL_METHODS as readonly string[]).includes(method);
}

type Params = Record<string, unknown> | undefined;

export class MovementControlService {
  readonly manager: MovementRecordingManager;
  private readonly store: FileMovementDatasetStore;
  private readonly sources: Record<string, MovementSourceFactory>;

  constructor(options: MovementControlServiceOptions) {
    this.store = options.store;
    this.sources = options.sources;
    this.manager = options.manager ?? new MovementRecordingManager({ store: options.store, now: options.now });
  }

  async handle(method: string, params?: Params): Promise<unknown> {
    try {
      return await this.dispatch(method, params);
    } catch (error) {
      if (error instanceof MovementConsentError) throw new MovementControlError("CONSENT_REQUIRED", error.message);
      throw error;
    }
  }

  private async dispatch(method: string, params: Params): Promise<unknown> {
    switch (method) {
      case "movement.sources.list":
        return Object.keys(this.sources).map((name, index) => ({ name, default: index === 0 }));
      case "movement.datasets.list":
        return await this.store.listDatasets();
      case "movement.record.start":
        return await this.startRecording(params);
      case "movement.record.status": {
        const id = optionalString(params, "id");
        if (id === undefined) return this.manager.list();
        const status = this.manager.status(id);
        if (!status) throw new MovementControlError("NOT_FOUND", `unknown movement recording: ${id}`);
        return status;
      }
      case "movement.record.stop":
        return await this.stopRecording(requiredString(params, "id"));
      case "movement.train":
        return await this.train(params);
      case "movement.models.get": {
        const name = requiredString(params, "name");
        const record = await this.store.loadPromotionRecord<MovementPromotionRecord>(validModelName(this.store, name));
        if (!record) throw new MovementControlError("NOT_FOUND", `no promoted movement model: ${name}`);
        return record;
      }
      case "movement.generate":
        return await this.generate(params);
      default:
        throw new MovementControlError("INVALID_REQUEST", `unknown method: ${method}`);
    }
  }

  private async startRecording(params: Params): Promise<MovementRecordingStatus> {
    const label = requiredString(params, "label");
    const names = Object.keys(this.sources);
    const sourceName = optionalString(params, "source") ?? names[0];
    const factory = sourceName ? this.sources[sourceName] : undefined;
    if (!factory) {
      throw new MovementControlError(
        "INVALID_REQUEST",
        names.length === 0
          ? "no movement input sources are configured"
          : `unknown movement source: ${sourceName} (available: ${names.join(", ")})`,
      );
    }
    try {
      return await this.manager.start({
        label,
        source: factory(),
        maxDurationMs: optionalPositive(params, "maxDurationMs"),
        maxEvents: optionalPositive(params, "maxEvents"),
        redactKeys: optionalBoolean(params, "redactKeys"),
        keepRaw: optionalBoolean(params, "keepRaw"),
        minSegmentEvents: optionalPositive(params, "minSegmentEvents"),
        ...(optionalBoolean(params, "segment") === false ? { segment: false as const } : {}),
      });
    } catch (error) {
      if (error instanceof MovementConsentError) throw error;
      throw new MovementControlError("INVALID_REQUEST", error instanceof Error ? error.message : String(error));
    }
  }

  private async stopRecording(id: string): Promise<MovementRecordingSummary> {
    if (!this.manager.status(id)) throw new MovementControlError("NOT_FOUND", `unknown movement recording: ${id}`);
    return await this.manager.stop(id);
  }

  private async train(params: Params): Promise<MovementTrainSummary> {
    const name = validModelName(this.store, requiredString(params, "name"));
    const strategyRaw = optionalString(params, "strategy");
    if (strategyRaw !== undefined && strategyRaw !== "single" && strategyRaw !== "per-label") {
      throw new MovementControlError("INVALID_REQUEST", `strategy must be "single" or "per-label"`);
    }
    const labels = optionalStringArray(params, "labels");
    let result: Awaited<ReturnType<typeof trainAndPromoteMovementModel>>;
    try {
      result = await trainAndPromoteMovementModel(this.store, {
        name,
        ...(labels ? { labels } : {}),
        ...(strategyRaw ? { strategy: strategyRaw } : {}),
        folds: optionalPositive(params, "folds"),
        minRelativeImprovement: optionalNumber(params, "minRelativeImprovement"),
      });
    } catch (error) {
      if (error instanceof MovementConsentError) throw error;
      if (error instanceof Error && /no training episodes/.test(error.message)) {
        throw new MovementControlError("INVALID_REQUEST", error.message);
      }
      throw error;
    }
    const { record } = result;
    return {
      name,
      winner: record.winner,
      reason: record.reason,
      strategy: record.strategy ?? "single",
      episodes: record.episodes,
      labels: record.labels,
      folds: record.folds,
      regressed: record.regressed,
      ...(record.routes ? { routes: record.routes } : {}),
      scores: record.scores.map(({ name: n, kind, evaluated, meanNormalizedError, meanErrorPx }) => ({
        name: n,
        kind,
        evaluated,
        meanNormalizedError,
        meanErrorPx,
      })),
      modelPath: result.modelPath,
      recordPath: result.recordPath,
      message: describeTraining(record),
    };
  }

  private async generate(params: Params): Promise<{ model: string; kind: string; dryRun: true; episode: MovementEpisode }> {
    const name = validModelName(this.store, requiredString(params, "model"));
    const label = requiredString(params, "label");
    const model: MovementModel | undefined = await this.store.loadAnyModel(name);
    if (!model) throw new MovementControlError("NOT_FOUND", `no movement model: ${name}`);
    if (!model.labels().includes(label)) {
      throw new MovementControlError(
        "INVALID_REQUEST",
        `model ${name} has no label "${label}" (known: ${model.labels().join(", ") || "none"})`,
      );
    }
    const request: MovementGenerateRequest = { label };
    const start = optionalPoint(params, "start");
    const end = optionalPoint(params, "end");
    if (start) request.start = start;
    if (end) request.end = end;
    return { model: name, kind: model.kind, dryRun: true, episode: model.generate(request) };
  }

  /**
   * Call after a consent grant is revoked. In-flight recordings authorized by
   * that grant are discarded (never re-stamped under another live grant), then
   * every stored episode it authorized is erased.
   */
  async onConsentRevoked(grantId: string): Promise<MovementConsentRevokedResult> {
    const affected = this.manager.list().filter((s) => s.grantId === grantId && s.state === "recording");
    await Promise.all(affected.map((s) => this.manager.discard(s.id)));
    const purge = await this.store.purgeByGrant(grantId);
    return { discardedRecordings: affected.map((s) => s.id), purge };
  }
}

export function describeTraining(record: MovementPromotionRecord): string {
  const winner = record.scores.find((s) => s.name === record.winner.name);
  const err = winner && winner.evaluated > 0 ? ` (CV error ${winner.meanErrorPx.toFixed(1)}px)` : "";
  const routes = record.routes
    ? ` routes: ${Object.entries(record.routes)
        .map(([label, r]) => `${label}→${r.kind}`)
        .join(", ")}.`
    : "";
  const warn = record.regressed ? " WARNING: regressed vs previous model." : "";
  return `${record.name}: ${record.winner.kind} selected (${record.reason}) on ${record.episodes} episodes / ${record.labels.length} labels${err}.${routes}${warn}`;
}

function validModelName(store: FileMovementDatasetStore, name: string): string {
  try {
    store.modelPath(name);
  } catch (error) {
    throw new MovementControlError("INVALID_REQUEST", error instanceof Error ? error.message : String(error));
  }
  return name;
}

function requiredString(params: Params, key: string): string {
  const value = params?.[key];
  if (typeof value !== "string" || value.trim() === "") {
    throw new MovementControlError("INVALID_REQUEST", `${key} must be a non-empty string`);
  }
  return value.trim();
}

function optionalString(params: Params, key: string): string | undefined {
  const value = params?.[key];
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "string") throw new MovementControlError("INVALID_REQUEST", `${key} must be a string`);
  return value;
}

function optionalBoolean(params: Params, key: string): boolean | undefined {
  const value = params?.[key];
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "boolean") throw new MovementControlError("INVALID_REQUEST", `${key} must be a boolean`);
  return value;
}

function optionalNumber(params: Params, key: string): number | undefined {
  const value = params?.[key];
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new MovementControlError("INVALID_REQUEST", `${key} must be a finite number`);
  }
  return value;
}

function optionalPositive(params: Params, key: string): number | undefined {
  const value = optionalNumber(params, key);
  if (value !== undefined && value <= 0) throw new MovementControlError("INVALID_REQUEST", `${key} must be > 0`);
  return value;
}

function optionalStringArray(params: Params, key: string): string[] | undefined {
  const value = params?.[key];
  if (value === undefined || value === null) return undefined;
  if (!Array.isArray(value) || value.some((v) => typeof v !== "string")) {
    throw new MovementControlError("INVALID_REQUEST", `${key} must be an array of strings`);
  }
  return value as string[];
}

function optionalPoint(params: Params, key: string): { x: number; y: number } | undefined {
  const value = params?.[key];
  if (value === undefined || value === null) return undefined;
  const point = value as { x?: unknown; y?: unknown };
  if (typeof point !== "object" || !Number.isFinite(point.x) || !Number.isFinite(point.y)) {
    throw new MovementControlError("INVALID_REQUEST", `${key} must be {x, y} with finite numbers`);
  }
  return { x: point.x as number, y: point.y as number };
}
