import { MOVEMENT_DATASET_VERSION, type MovementEpisode } from "./events.js";
import type { MovementGenerateRequest, MovementModel, MovementTrainingReport } from "./model.js";

/**
 * Per-label mixture of movement models.
 *
 * Different gestures favour different model kinds: a label with two demos is
 * best served by the template model, while a label with forty demos in many
 * directions is better served by the regression model. A mixture routes each
 * label to its own sub-model and persists all of them as one artifact
 * (`kind: "mixture"`). The promotion gate picks the route per label from
 * cross-validation scores.
 */

/** Structural copy of `SerializableMovementModel` (kept local to avoid a store ↔ mixture import cycle). */
export type MixtureSubModel = MovementModel & { toJSON(): { kind: string } };

export type MixtureRoute = {
  /** Candidate name that won this label (e.g. "template", "regression"). */
  candidate: string;
  model: MixtureSubModel;
};

export type SerializedMixtureModel = {
  kind: "mixture";
  version: typeof MOVEMENT_DATASET_VERSION;
  /** label → { candidate, model artifact }. */
  routes: Record<string, { candidate: string; model: { kind: string } }>;
};

export type MixtureCandidateFactory = { name: string; create: () => MixtureSubModel };

export class MixtureMovementModel implements MovementModel {
  readonly kind = "mixture";
  private readonly routes = new Map<string, MixtureRoute>();

  /**
   * @param assignment label → candidate name; labels missing from it use `fallback`.
   * @param candidates factories by name.
   * @param fallback candidate name for unassigned labels (default: the first candidate).
   */
  constructor(
    private readonly assignment: Record<string, string> = {},
    private readonly candidates: readonly MixtureCandidateFactory[] = [],
    private readonly fallback?: string,
  ) {}

  /** Trains one sub-model per label on that label's episodes only. */
  train(episodes: MovementEpisode[]): MovementTrainingReport {
    if (this.candidates.length === 0) throw new Error("mixture model has no candidates to train");
    const byLabel = new Map<string, MovementEpisode[]>();
    for (const episode of episodes) {
      const group = byLabel.get(episode.label) ?? [];
      group.push(episode);
      byLabel.set(episode.label, group);
    }
    this.routes.clear();
    const report: MovementTrainingReport = { labels: [], skipped: [] };
    for (const [label, group] of [...byLabel.entries()].sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))) {
      const name = this.assignment[label] ?? this.fallback ?? this.candidates[0]!.name;
      const factory = this.candidates.find((c) => c.name === name);
      if (!factory) throw new Error(`mixture route for ${label} names unknown candidate: ${name}`);
      const model = factory.create();
      const sub = model.train(group);
      report.labels.push(...sub.labels);
      report.skipped.push(...sub.skipped);
      if (model.labels().includes(label)) this.routes.set(label, { candidate: name, model });
    }
    return report;
  }

  labels(): string[] {
    return [...this.routes.keys()].sort();
  }

  /** Candidate name serving `label`, if trained. */
  routeOf(label: string): string | undefined {
    return this.routes.get(label)?.candidate;
  }

  /** Sub-model serving `label`, if trained (lets callers reach model-specific APIs such as `uncertainty`). */
  modelFor(label: string): MixtureSubModel | undefined {
    return this.routes.get(label)?.model;
  }

  /** label → candidate name for every trained label. */
  routeTable(): Record<string, string> {
    return Object.fromEntries(this.labels().map((label) => [label, this.routes.get(label)!.candidate]));
  }

  generate(request: MovementGenerateRequest): MovementEpisode {
    const route = this.routes.get(request.label);
    if (!route) throw new Error(`no learned movement for label: ${request.label}`);
    return route.model.generate(request);
  }

  toJSON(): SerializedMixtureModel {
    const routes: SerializedMixtureModel["routes"] = {};
    for (const label of this.labels()) {
      const route = this.routes.get(label)!;
      routes[label] = { candidate: route.candidate, model: route.model.toJSON() };
    }
    return { kind: "mixture", version: MOVEMENT_DATASET_VERSION, routes };
  }

  /**
   * Rebuild from an artifact. `deserialize` loads each sub-model (pass the
   * store's `deserializeMovementModel`). Nested mixtures are rejected.
   */
  static fromJSON(data: SerializedMixtureModel, deserialize: (data: unknown) => MixtureSubModel): MixtureMovementModel {
    if (data?.kind !== "mixture" || data.version !== MOVEMENT_DATASET_VERSION) {
      throw new Error("unsupported mixture movement model artifact");
    }
    if (typeof data.routes !== "object" || data.routes === null) throw new Error("mixture artifact has no routes");
    const model = new MixtureMovementModel();
    for (const [label, entry] of Object.entries(data.routes)) {
      if (!entry || typeof entry.candidate !== "string" || typeof entry.model !== "object" || entry.model === null) {
        throw new Error(`corrupt mixture route: ${label}`);
      }
      if (entry.model.kind === "mixture") throw new Error(`nested mixture route: ${label}`);
      const sub = deserialize(entry.model);
      if (!sub.labels().includes(label)) throw new Error(`mixture route ${label} sub-model lacks the label`);
      model.routes.set(label, { candidate: entry.candidate, model: sub });
    }
    return model;
  }
}
