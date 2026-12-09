import type { MovementCoverageMap } from "./coverage-map.js";

/**
 * Coverage-delta promotion check.
 *
 * Cross-validated error measures how well a candidate reproduces held-out
 * demonstrations; it cannot see that the candidate's confidence gate now
 * *refuses* drags the incumbent served. `diffMovementCoverage` compares two
 * coverage maps (same polar grid) cell by cell: a cell covered by the
 * incumbent and uncovered by the candidate is *lost*, the reverse is *gained*.
 * `evaluateCoverageDelta` turns the per-label deltas into a promotion verdict:
 * block when any label loses more than `maxLossFraction` of its previously
 * covered cells, unless the operator explicitly accepts the loss.
 *
 * Unknown cells (the model can't estimate uncertainty there) are neither lost
 * nor gained; they are counted as `unverifiable` so a candidate kind with no
 * confidence gate at all can't pass silently as "no loss".
 */
export type CoverageDeltaSector = {
  directionDeg: number;
  /** Cells covered by the incumbent in this direction. */
  previouslyCovered: number;
  lost: number;
  gained: number;
  /** Distance-bin centres (px) lost in this direction. */
  lostDistancesPx: number[];
};

export type MovementCoverageDelta = {
  label: string;
  /** False when the grids differ or either map has no supported cells. */
  comparable: boolean;
  reason?: string;
  incumbentCovered: number;
  candidateCovered: number;
  lost: number;
  gained: number;
  /** Incumbent-covered cells the candidate can't assess (unknown). */
  unverifiable: number;
  /** lost ÷ incumbentCovered (0 when the incumbent covered nothing). */
  lostFraction: number;
  /** Directions with any loss or gain, worst loss first. */
  sectors: CoverageDeltaSector[];
};

export const DEFAULT_MAX_COVERAGE_LOSS = 0.2;

function sameGrid(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

function round(value: number, digits = 3): number {
  const f = 10 ** digits;
  return Math.round(value * f) / f;
}

function countCovered(map: MovementCoverageMap): number {
  let n = 0;
  for (const row of map.cells) for (const c of row) if (c.verdict === "covered") n += 1;
  return n;
}

export function diffMovementCoverage(incumbent: MovementCoverageMap, candidate: MovementCoverageMap): MovementCoverageDelta {
  const label = candidate.label;
  const incumbentCovered = countCovered(incumbent);
  const candidateCovered = countCovered(candidate);
  const base = { label, incumbentCovered, candidateCovered, lost: 0, gained: 0, unverifiable: 0, lostFraction: 0, sectors: [] };
  if (incumbent.label !== candidate.label) {
    return { ...base, comparable: false, reason: `labels differ (${incumbent.label} vs ${candidate.label})` };
  }
  if (!sameGrid(incumbent.directionsDeg, candidate.directionsDeg) || !sameGrid(incumbent.distancesPx, candidate.distancesPx)) {
    return { ...base, comparable: false, reason: "coverage grids differ" };
  }
  if (!incumbent.supported) {
    return { ...base, comparable: false, reason: "incumbent cannot estimate uncertainty" };
  }
  let lost = 0;
  let gained = 0;
  let unverifiable = 0;
  const sectors: CoverageDeltaSector[] = [];
  incumbent.directionsDeg.forEach((directionDeg, d) => {
    const sector: CoverageDeltaSector = { directionDeg, previouslyCovered: 0, lost: 0, gained: 0, lostDistancesPx: [] };
    incumbent.distancesPx.forEach((distancePx, k) => {
      const before = incumbent.cells[d]?.[k]?.verdict ?? "unknown";
      const after = candidate.cells[d]?.[k]?.verdict ?? "unknown";
      if (before === "covered") {
        sector.previouslyCovered += 1;
        if (after === "uncovered") {
          sector.lost += 1;
          sector.lostDistancesPx.push(distancePx);
        } else if (after === "unknown") {
          unverifiable += 1;
        }
      } else if (before === "uncovered" && after === "covered") {
        sector.gained += 1;
      }
    });
    lost += sector.lost;
    gained += sector.gained;
    if (sector.lost > 0 || sector.gained > 0) sectors.push(sector);
  });
  sectors.sort((a, b) => b.lost - a.lost || a.directionDeg - b.directionDeg);
  const delta: MovementCoverageDelta = {
    label,
    comparable: true,
    incumbentCovered,
    candidateCovered,
    lost,
    gained,
    unverifiable,
    lostFraction: incumbentCovered === 0 ? 0 : round(lost / incumbentCovered),
    sectors,
  };
  if (!candidate.supported) delta.reason = "candidate cannot estimate uncertainty (confidence gate disabled)";
  return delta;
}

export type CoverageDeltaVerdict = {
  maxLossFraction: number;
  /** Labels whose loss exceeds the threshold. */
  exceeded: string[];
  /** True when a label exceeded the threshold and the loss was not accepted. */
  blocked: boolean;
  /** True when a label exceeded the threshold but `acceptCoverageLoss` let it through. */
  accepted: boolean;
  message: string;
};

export function evaluateCoverageDelta(
  deltas: readonly MovementCoverageDelta[],
  options: { maxLossFraction?: number; acceptCoverageLoss?: boolean } = {},
): CoverageDeltaVerdict {
  const maxLossFraction = options.maxLossFraction ?? DEFAULT_MAX_COVERAGE_LOSS;
  if (!Number.isFinite(maxLossFraction) || maxLossFraction < 0 || maxLossFraction > 1) {
    throw new RangeError("maxLossFraction must be in [0, 1]");
  }
  const exceeded = deltas.filter((d) => d.comparable && d.lostFraction > maxLossFraction).map((d) => d.label);
  const accepted = exceeded.length > 0 && options.acceptCoverageLoss === true;
  const blocked = exceeded.length > 0 && !accepted;
  return { maxLossFraction, exceeded, blocked, accepted, message: describeCoverageDelta(deltas, exceeded, maxLossFraction, accepted) };
}

export function describeCoverageDelta(
  deltas: readonly MovementCoverageDelta[],
  exceeded: readonly string[],
  maxLossFraction: number,
  accepted: boolean,
): string {
  const compared = deltas.filter((d) => d.comparable);
  if (compared.length === 0) return "coverage check: nothing comparable (no incumbent coverage to protect)";
  const parts = compared.map((d) => {
    const worst = d.sectors[0];
    const where = worst && worst.lost > 0 ? ` worst ~${worst.directionDeg}° (${worst.lostDistancesPx.join("/")} px)` : "";
    const gate = !d.reason ? "" : " [candidate has no confidence gate]";
    return `${d.label} −${d.lost}/+${d.gained} of ${d.incumbentCovered} (${Math.round(d.lostFraction * 100)}% lost)${where}${gate}`;
  });
  const verdict =
    exceeded.length === 0
      ? "ok"
      : accepted
        ? `loss above ${Math.round(maxLossFraction * 100)}% ACCEPTED for ${exceeded.join(", ")}`
        : `BLOCKED: ${exceeded.join(", ")} lose more than ${Math.round(maxLossFraction * 100)}% of covered cells (pass acceptCoverageLoss to promote anyway)`;
  return `coverage check ${verdict}: ${parts.join("; ")}`;
}

export class MovementCoverageLossError extends Error {
  constructor(
    readonly deltas: MovementCoverageDelta[],
    readonly verdict: CoverageDeltaVerdict,
  ) {
    super(verdict.message);
    this.name = "MovementCoverageLossError";
  }
}
