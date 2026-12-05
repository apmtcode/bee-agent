import { MOVEMENT_DATASET_VERSION, type MovementEpisode, type MovementEvent } from "./events.js";
import { segmentEpisode, type MovementSegmentKind, type SegmentEpisodeOptions } from "./segment.js";

/**
 * Live gesture counting for an in-progress recording. Feeds the same
 * `segmentEpisode` that runs at stop time, so live counts agree with the
 * final summary, but stays linear over a long session: events are buffered
 * only since the last *safe cut* — an idle gap longer than `idleGapMs` with no
 * pointer button pressed and no key held. At such a cut every segmenter run
 * has terminated, so segment(prefix ++ suffix) = segment(prefix) ++
 * segment(suffix); the prefix is segmented once, its counts committed, and the
 * buffer is dropped.
 */

export type GestureCounts = Partial<Record<MovementSegmentKind, number>>;
export type GestureQuota = Partial<Record<MovementSegmentKind, number>>;

export type GestureCounterOptions = SegmentEpisodeOptions & {
  /** Segments with fewer non-focus events than this are fragments and not counted. Default 2. */
  minSegmentEvents?: number;
};

export type GestureSnapshot = {
  /** Gestures known to be complete (sealed by a safe cut or followed by a later gesture). */
  counts: GestureCounts;
  /** Total of `counts`. */
  total: number;
  /** Kind of the gesture still in progress at the tail of the stream, if any. */
  pending?: MovementSegmentKind;
  /** Events buffered since the last safe cut. */
  buffered: number;
};

const SCRATCH: Omit<MovementEpisode, "events"> = {
  version: MOVEMENT_DATASET_VERSION,
  id: "live",
  label: "live",
  createdAt: new Date(0).toISOString(),
  source: "simulated",
  screen: { width: 0, height: 0 },
};

export class IncrementalGestureCounter {
  private readonly committed: GestureCounts = {};
  private buffer: MovementEvent[] = [];
  private readonly pressed = new Set<string>();
  private readonly held = new Set<string>();
  private readonly idleGap: number;
  private readonly minEvents: number;
  private lastFocus: MovementEvent | undefined;
  private lastT: number | undefined;

  constructor(private readonly options: GestureCounterOptions = {}) {
    this.idleGap = options.idleGapMs ?? 400;
    this.minEvents = Math.max(1, options.minSegmentEvents ?? 2);
  }

  /**
   * Add one event (in arrival order). Returns true when a safe cut sealed new
   * gestures — the moment a quota check is exact.
   */
  push(event: MovementEvent): boolean {
    let sealed = false;
    if (
      this.buffer.length > 0 &&
      this.lastT !== undefined &&
      event.t - this.lastT > this.idleGap &&
      this.pressed.size === 0 &&
      this.held.size === 0
    ) {
      this.commit(this.segmentCounts(this.buffer).counts);
      // Keep focus context: the segmenter treats window.focus as stateful.
      this.buffer = this.lastFocus ? [this.lastFocus] : [];
      sealed = true;
    }
    this.buffer.push(event);
    this.lastT = Math.max(this.lastT ?? event.t, event.t);
    switch (event.type) {
      case "pointer.down":
        this.pressed.add(String(event.button));
        break;
      case "pointer.up":
        this.pressed.delete(String(event.button));
        break;
      case "key.down":
        this.held.add(event.key);
        break;
      case "key.up":
        this.held.delete(event.key);
        break;
      case "window.focus":
        // A focus change aborts any open press run in the segmenter.
        this.pressed.clear();
        this.lastFocus = event;
        break;
      default:
        break;
    }
    return sealed;
  }

  /** Counts so far. The gesture at the tail is reported as `pending`, not counted. */
  snapshot(): GestureSnapshot {
    const counts: GestureCounts = { ...this.committed };
    const tail = this.segmentCounts(this.buffer);
    const kinds = tail.kinds;
    const pending = kinds.length > 0 ? kinds[kinds.length - 1] : undefined;
    for (let i = 0; i < kinds.length - 1; i += 1) counts[kinds[i]!] = (counts[kinds[i]!] ?? 0) + 1;
    const total = Object.values(counts).reduce((sum, n) => sum + (n ?? 0), 0);
    return { counts, total, ...(pending ? { pending } : {}), buffered: this.buffer.length };
  }

  /** Counts if the stream ended now (the tail gesture included) — what stop() would persist. */
  final(): GestureCounts {
    const counts: GestureCounts = { ...this.committed };
    for (const kind of this.segmentCounts(this.buffer).kinds) counts[kind] = (counts[kind] ?? 0) + 1;
    return counts;
  }

  private commit(counts: GestureCounts): void {
    for (const [kind, n] of Object.entries(counts) as Array<[MovementSegmentKind, number]>) {
      this.committed[kind] = (this.committed[kind] ?? 0) + n;
    }
  }

  private segmentCounts(events: MovementEvent[]): { counts: GestureCounts; kinds: MovementSegmentKind[] } {
    const counts: GestureCounts = {};
    const kinds: MovementSegmentKind[] = [];
    if (events.length === 0) return { counts, kinds };
    const result = segmentEpisode({ ...SCRATCH, events }, {
      ...this.options,
      label: (kind) => kind,
    });
    for (const segment of result.segments) {
      if (segment.events.filter((e) => e.type !== "window.focus").length < this.minEvents) continue;
      const kind = segment.label as MovementSegmentKind;
      kinds.push(kind);
      counts[kind] = (counts[kind] ?? 0) + 1;
    }
    return { counts, kinds };
  }
}

/** True when every kind in `quota` has reached its target in `counts`. Empty quotas are never met. */
export function quotaMet(counts: GestureCounts, quota: GestureQuota): boolean {
  const entries = Object.entries(quota).filter(([, n]) => typeof n === "number" && n > 0);
  if (entries.length === 0) return false;
  return entries.every(([kind, n]) => (counts[kind as MovementSegmentKind] ?? 0) >= (n as number));
}

/** Remaining gestures per kind before `quota` is met (only kinds still short). */
export function quotaRemaining(counts: GestureCounts, quota: GestureQuota): GestureCounts {
  const remaining: GestureCounts = {};
  for (const [kind, n] of Object.entries(quota) as Array<[MovementSegmentKind, number | undefined]>) {
    if (typeof n !== "number" || n <= 0) continue;
    const short = n - (counts[kind] ?? 0);
    if (short > 0) remaining[kind] = short;
  }
  return remaining;
}

const GESTURE_NOUNS: Record<MovementSegmentKind, [string, string]> = {
  drag: ["drag", "drags"],
  click: ["click", "clicks"],
  "move-to": ["move-to", "move-tos"],
  move: ["move", "moves"],
  scroll: ["scroll", "scrolls"],
  typing: ["typing burst", "typing bursts"],
  chord: ["chord", "chords"],
};

/** "12 drags, 30 clicks" */
export function describeGestureCounts(counts: GestureCounts): string {
  const parts = (Object.entries(counts) as Array<[MovementSegmentKind, number]>)
    .filter(([, n]) => n > 0)
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .map(([kind, n]) => `${n} ${n === 1 ? GESTURE_NOUNS[kind][0] : GESTURE_NOUNS[kind][1]}`);
  return parts.length ? parts.join(", ") : "no gestures yet";
}
