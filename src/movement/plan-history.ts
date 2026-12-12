import { gapRegionsOverlap, parsePriorCoverageGap, type PriorCoverageGap } from "./gap-closure.js";
import type { DemonstrationPlan, PreviousLabelPlan } from "./plan.js";

/**
 * Persisted demonstration-plan history (`<root>/models/<name>.plans.json`).
 *
 * Gap-closure verification (`movement.plan { coverage: true, previous }`)
 * compares the gaps planned under one model version with the coverage map of
 * the next. Without persistence the client had to keep the previous plan
 * around and send it back. This module stores a slim copy of every coverage
 * plan per model, so `previous` defaults to the right entry.
 *
 * One entry per **model version** (the promotion record's `createdAt`): the
 * coverage map only changes when the model is retrained, so later plans
 * against the same version are not written. The kept entry is the first plan
 * made against that version. Its `episodes` is the baseline the operator was
 * asked to record on top of, so `recorded` is still counted correctly when
 * `movement.plan` is called several times before a retrain.
 *
 * Exception: live refusals accrue *between* plans, so gaps seeded from them
 * (`source: "live"`) that the kept entry doesn't have yet are merged into it,
 * stamped with the episode count at that moment (`episodesAtPlan`) so earlier
 * recordings aren't credited to them.
 *
 * The default `previous` is the newest entry from a *different* (earlier)
 * version. Comparing a model to itself would escalate gaps that only stay
 * open because nobody retrained yet.
 *
 * The history also feeds `movement.plan.history`: covered fraction and gap
 * count per label across retrains (the learning progress of coverage).
 * Pure: plain JSON in, plain JSON out; the store does the I/O.
 */

export const PLAN_HISTORY_VERSION = 1;
export const DEFAULT_PLAN_HISTORY_KEEP = 20;

export type PlanHistoryLabel = {
  label: string;
  episodes: number;
  coveredFraction?: number;
  coverageGaps?: PriorCoverageGap[];
};

export type PlanHistoryEntry = {
  /** When the plan was made (ISO). */
  plannedAt: string;
  /** The promotion record's `createdAt`: identifies the model version. */
  modelCreatedAt: string;
  /** Winner kind of the record the plan was made against. */
  winnerKind?: string;
  labels: PlanHistoryLabel[];
};

export type PlanHistory = {
  version: typeof PLAN_HISTORY_VERSION;
  model: string;
  entries: PlanHistoryEntry[];
};

export type PlanHistoryAppendResult = {
  history: PlanHistory;
  /** False when an entry for the same model version already existed. */
  saved: boolean;
  /** Live-refusal gaps added to the existing entry for this model version. */
  mergedLiveGaps: number;
};

export function emptyPlanHistory(model: string): PlanHistory {
  return { version: PLAN_HISTORY_VERSION, model, entries: [] };
}

/** Slim, JSON-safe copy of a coverage plan: only what verification and trends need. */
export function toPlanHistoryEntry(
  plan: DemonstrationPlan,
  model: { createdAt: string; winnerKind?: string },
  plannedAt: string,
): PlanHistoryEntry {
  return {
    plannedAt,
    modelCreatedAt: model.createdAt,
    ...(model.winnerKind !== undefined ? { winnerKind: model.winnerKind } : {}),
    labels: plan.labels.map((l) => ({
      label: l.label,
      episodes: l.episodes,
      ...(l.coveredFraction !== undefined ? { coveredFraction: l.coveredFraction } : {}),
      ...(l.coverageGaps
        ? {
            coverageGaps: l.coverageGaps.map((g) => ({
              centerDeg: g.centerDeg,
              spreadDeg: g.spreadDeg,
              distanceRangePx: [g.distanceRangePx[0], g.distanceRangePx[1]] as [number, number],
              demonstrations: g.demonstrations,
              cells: g.cells,
              prompt: g.prompt,
              ...(g.source ? { source: g.source } : {}),
              ...(g.probes ? { probes: g.probes.map((p) => ({ dx: p.dx, dy: p.dy })) } : {}),
            })),
          }
        : {}),
    })),
  };
}

/**
 * Append `entry` unless the newest entry is for the same model version (first
 * plan per version wins, gaining only new live-refusal gaps). Keeps the newest `keep` entries.
 */
export function appendPlanHistory(
  history: PlanHistory,
  entry: PlanHistoryEntry,
  keep = DEFAULT_PLAN_HISTORY_KEEP,
): PlanHistoryAppendResult {
  if (!Number.isInteger(keep) || keep < 1) throw new RangeError("keep must be a positive integer");
  const existing = history.entries.findIndex((e) => e.modelCreatedAt === entry.modelCreatedAt);
  if (existing >= 0) {
    const { entry: merged, added } = mergeLiveGaps(history.entries[existing]!, entry);
    if (added === 0) return { history, saved: false, mergedLiveGaps: 0 };
    const entries = history.entries.map((e, i) => (i === existing ? merged : e));
    return { history: { ...history, entries }, saved: false, mergedLiveGaps: added };
  }
  const entries = [...history.entries, entry].slice(-keep);
  return { history: { ...history, entries }, saved: true, mergedLiveGaps: 0 };
}

/** Copy `next`'s live gaps that overlap none of `kept`'s live gaps into `kept`. */
function mergeLiveGaps(kept: PlanHistoryEntry, next: PlanHistoryEntry): { entry: PlanHistoryEntry; added: number } {
  let added = 0;
  const labels = kept.labels.map((l) => ({ ...l }));
  for (const from of next.labels) {
    for (const gap of from.coverageGaps ?? []) {
      if (gap.source !== "live") continue;
      let into = labels.find((l) => l.label === from.label);
      if (!into) {
        into = { ...from, coverageGaps: [] };
        labels.push(into);
      }
      const gaps = into.coverageGaps ?? [];
      if (gaps.some((g) => g.source === "live" && gapRegionsOverlap(g, gap))) continue;
      into.coverageGaps = [...gaps, { ...gap, episodesAtPlan: from.episodes }];
      added += 1;
    }
  }
  return { entry: { ...kept, labels }, added };
}

/** Newest entry made against a model version other than `modelCreatedAt`. */
export function previousFromHistory(history: PlanHistory, modelCreatedAt: string): PlanHistoryEntry | undefined {
  for (let i = history.entries.length - 1; i >= 0; i--) {
    const entry = history.entries[i]!;
    if (entry.modelCreatedAt !== modelCreatedAt) return entry;
  }
  return undefined;
}

/** The `previous` shape `planDemonstrations` takes. */
export function entryToPreviousPlan(entry: PlanHistoryEntry): PreviousLabelPlan[] {
  return entry.labels.map((l) => ({
    label: l.label,
    episodes: l.episodes,
    ...(l.coverageGaps ? { coverageGaps: l.coverageGaps } : {}),
  }));
}

function isFiniteNumber(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

/**
 * Validate an on-disk history. Malformed entries are dropped instead of
 * failing the plan. A file for another model or version is treated as empty.
 */
export function parsePlanHistory(data: unknown, model: string): PlanHistory {
  const empty = emptyPlanHistory(model);
  if (typeof data !== "object" || data === null) return empty;
  const raw = data as { version?: unknown; model?: unknown; entries?: unknown };
  if (raw.version !== PLAN_HISTORY_VERSION || raw.model !== model || !Array.isArray(raw.entries)) return empty;
  const entries: PlanHistoryEntry[] = [];
  for (const e of raw.entries) {
    const entry = parseEntry(e);
    if (entry) entries.push(entry);
  }
  return { ...empty, entries };
}

function parseEntry(value: unknown): PlanHistoryEntry | undefined {
  if (typeof value !== "object" || value === null) return undefined;
  const e = value as Record<string, unknown>;
  if (typeof e.plannedAt !== "string" || typeof e.modelCreatedAt !== "string" || !Array.isArray(e.labels)) return undefined;
  const labels: PlanHistoryLabel[] = [];
  for (const l of e.labels) {
    if (typeof l !== "object" || l === null) return undefined;
    const r = l as Record<string, unknown>;
    if (typeof r.label !== "string" || !(Number.isInteger(r.episodes) && (r.episodes as number) >= 0)) return undefined;
    let coverageGaps: PriorCoverageGap[] | undefined;
    if (r.coverageGaps !== undefined) {
      if (!Array.isArray(r.coverageGaps)) return undefined;
      coverageGaps = [];
      for (const g of r.coverageGaps) {
        const parsed = parsePriorCoverageGap(g);
        if (!parsed) return undefined;
        coverageGaps.push(parsed);
      }
    }
    labels.push({
      label: r.label,
      episodes: r.episodes as number,
      ...(isFiniteNumber(r.coveredFraction) ? { coveredFraction: r.coveredFraction } : {}),
      ...(coverageGaps ? { coverageGaps } : {}),
    });
  }
  return {
    plannedAt: e.plannedAt,
    modelCreatedAt: e.modelCreatedAt,
    ...(typeof e.winnerKind === "string" ? { winnerKind: e.winnerKind } : {}),
    labels,
  };
}

export type PlanHistoryPoint = {
  plannedAt: string;
  modelCreatedAt: string;
  winnerKind?: string;
  episodes: number;
  coveredFraction?: number;
  gaps: number;
};

export type PlanHistoryTrend = {
  label: string;
  points: PlanHistoryPoint[];
  /** Last minus first covered fraction (needs ≥ 2 points with a fraction). */
  coveredDelta?: number;
  /** "improving" / "regressing" past ±1 percentage point, else "flat"; "insufficient" with < 2 points. */
  direction: "improving" | "regressing" | "flat" | "insufficient";
};

export type PlanHistorySummary = {
  model: string;
  entries: number;
  trends: PlanHistoryTrend[];
  message: string;
};

const TREND_EPSILON = 0.01;

/** Per-label covered-fraction trend across the stored model versions (oldest first). */
export function summarizePlanHistory(history: PlanHistory): PlanHistorySummary {
  const byLabel = new Map<string, PlanHistoryPoint[]>();
  for (const entry of history.entries) {
    for (const l of entry.labels) {
      const points = byLabel.get(l.label) ?? [];
      points.push({
        plannedAt: entry.plannedAt,
        modelCreatedAt: entry.modelCreatedAt,
        ...(entry.winnerKind !== undefined ? { winnerKind: entry.winnerKind } : {}),
        episodes: l.episodes,
        ...(l.coveredFraction !== undefined ? { coveredFraction: l.coveredFraction } : {}),
        gaps: l.coverageGaps?.length ?? 0,
      });
      byLabel.set(l.label, points);
    }
  }
  const trends: PlanHistoryTrend[] = [...byLabel.entries()]
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([label, points]) => {
      const fractions = points.filter((p) => p.coveredFraction !== undefined).map((p) => p.coveredFraction!);
      if (fractions.length < 2) return { label, points, direction: "insufficient" as const };
      const coveredDelta = fractions[fractions.length - 1]! - fractions[0]!;
      const direction = coveredDelta > TREND_EPSILON ? "improving" : coveredDelta < -TREND_EPSILON ? "regressing" : "flat";
      return { label, points, coveredDelta, direction };
    });
  const pct = (x: number) => `${Math.round(x * 100)}%`;
  const parts = trends.map((t) => {
    const fractions = t.points.filter((p) => p.coveredFraction !== undefined).map((p) => pct(p.coveredFraction!));
    return `${t.label}: ${fractions.length > 0 ? fractions.join(" → ") : "no coverage data"} (${t.direction})`;
  });
  const message =
    history.entries.length === 0
      ? `No plan history for ${history.model}: run movement.plan { model, coverage: true } after each retrain.`
      : `Coverage across ${history.entries.length} model version(s) of ${history.model}. ${parts.join("; ")}`;
  return { model: history.model, entries: history.entries.length, trends, message };
}
