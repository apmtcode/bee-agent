import type { MovementEpisode } from "./events.js";
import {
  IncrementalGestureCounter,
  quotaMet,
  quotaRemaining,
  type GestureCounts,
  type GestureQuota,
} from "./gesture-counter.js";
import { segmentEpisode, type MovementSegmentKind, type SegmentEpisodeOptions } from "./segment.js";
import { recordEpisode, type InputEventSource, type RawInputEvent, type RecordEpisodeOptions } from "./source.js";
import type { AppendEpisodesResult, FileMovementDatasetStore } from "./store.js";

/**
 * Segment-aware recording sessions: "record N minutes of desk work" becomes
 * one dataset per gesture kind (`<label>/drag`, `<label>/click`, ...) instead
 * of one opaque episode. Start checks consent up front; stop drains the
 * source, segments the recording, and appends each segment through the store
 * (which re-checks consent, so a grant revoked mid-session persists nothing).
 */

export type MovementRecordingStore = Pick<FileMovementDatasetStore, "requireRecordingConsent" | "append">;

export type StartMovementRecordingOptions = {
  label: string;
  source: InputEventSource;
  maxDurationMs?: number;
  maxEvents?: number;
  redactKeys?: boolean;
  isSensitiveApp?: RecordEpisodeOptions["isSensitiveApp"];
  /** Segmentation options, or `false` to persist the raw recording as one episode under `label`. */
  segment?: SegmentEpisodeOptions | false;
  /** Also persist the unsegmented recording under `label`. Default false (data minimization). */
  keepRaw?: boolean;
  /** Segments with fewer events than this are discarded as fragments. Default 2. */
  minSegmentEvents?: number;
  /**
   * Auto-stop once every listed gesture kind reaches its count, e.g.
   * `{ drag: 20 }`. Checked when a pause seals completed gestures. The session
   * ends in state "finished" with `stopReason: "quota"`; call `stop` to persist.
   * Requires segmentation (ignored with `segment: false`).
   */
  until?: GestureQuota;
};

export type MovementRecordingState = "recording" | "finished" | "stopped" | "failed";

export type MovementRecordingStatus = {
  id: string;
  label: string;
  state: MovementRecordingState;
  startedAt: string;
  grantId: string;
  sourceKind: InputEventSource["kind"];
  /** Raw events observed so far (before privacy filtering). */
  eventsSeen: number;
  /** Live per-kind count of completed gestures (absent with `segment: false`). */
  gestures?: GestureCounts;
  /** Kind of the gesture currently in progress, if any. */
  pendingGesture?: string;
  /** The `until` quota and how many gestures of each kind are still missing. */
  quota?: { target: GestureQuota; remaining: GestureCounts; met: boolean };
  /** Why the session ended on its own: the quota was reached. */
  stopReason?: "quota";
  error?: string;
};

export type MovementRecordingSummary = {
  id: string;
  label: string;
  state: Exclude<MovementRecordingState, "recording">;
  durationMs: number;
  rawEvents: number;
  segments: number;
  /** Segment count per gesture kind. */
  counts: Partial<Record<MovementSegmentKind, number>>;
  /** Set when the session ended on its own because the `until` quota was met. */
  stopReason?: "quota";
  /** Appended episode count per dataset label. */
  perLabel: Record<string, number>;
  droppedEvents: number;
  fragmentsDiscarded: number;
  append?: AppendEpisodesResult;
  /** Set when persisting failed (e.g. consent revoked mid-session); nothing was saved. */
  error?: string;
};

export type MovementRecordingManagerOptions = {
  store: MovementRecordingStore;
  now?: () => Date;
  idFactory?: () => string;
};

type Session = {
  status: MovementRecordingStatus;
  counter?: IncrementalGestureCounter;
  options: StartMovementRecordingOptions;
  abort: AbortController;
  done: Promise<MovementEpisode>;
  summary?: Promise<MovementRecordingSummary>;
};

/** Wrap a source so its event stream ends promptly when `signal` aborts. */
export function abortableInputSource(
  source: InputEventSource,
  signal: AbortSignal,
  onEvent?: (event: RawInputEvent) => void,
): InputEventSource {
  return {
    kind: source.kind,
    screen: source.screen,
    async *events() {
      if (signal.aborted) return;
      const iterator = source.events()[Symbol.asyncIterator]();
      let abortListener: (() => void) | undefined;
      const aborted = new Promise<"aborted">((resolve) => {
        abortListener = () => resolve("aborted");
        signal.addEventListener("abort", abortListener, { once: true });
      });
      try {
        while (true) {
          const next = await Promise.race([iterator.next(), aborted]);
          if (next === "aborted" || next.done) break;
          onEvent?.(next.value);
          yield next.value;
          if (signal.aborted) break;
        }
      } finally {
        if (abortListener) signal.removeEventListener("abort", abortListener);
        // Fire-and-forget: a hung OS hook must not block stop().
        void Promise.resolve(iterator.return?.()).catch(() => undefined);
      }
    },
  };
}

const QUOTA_CHECK_EVERY = 64;

function quotaHasTargets(quota: GestureQuota): boolean {
  return Object.values(quota).some((n) => typeof n === "number" && n > 0);
}

export class MovementRecordingManager {
  private readonly sessions = new Map<string, Session>();
  private readonly now: () => Date;
  private readonly idFactory: () => string;
  private counter = 0;

  constructor(private readonly options: MovementRecordingManagerOptions) {
    this.now = options.now ?? (() => new Date());
    this.idFactory = options.idFactory ?? (() => `rec-${this.now().getTime().toString(36)}-${++this.counter}`);
  }

  /** Begin recording. Throws `MovementConsentError` before touching the source if no grant permits it. */
  async start(options: StartMovementRecordingOptions): Promise<MovementRecordingStatus> {
    const label = options.label.trim();
    if (!label) throw new Error("movement recording requires a non-empty label");
    if (this.active().some((s) => s.label === label)) {
      throw new Error(`a movement recording for label "${label}" is already active`);
    }
    const grant = await this.options.store.requireRecordingConsent();
    const id = this.idFactory();
    const abort = new AbortController();
    const status: MovementRecordingStatus = {
      id,
      label,
      state: "recording",
      startedAt: this.now().toISOString(),
      grantId: grant.id,
      sourceKind: options.source.kind,
      eventsSeen: 0,
    };
    const source = abortableInputSource(options.source, abort.signal, () => {
      status.eventsSeen += 1;
    });
    const counter =
      options.segment === false
        ? undefined
        : new IncrementalGestureCounter({ ...(options.segment ?? {}), minSegmentEvents: options.minSegmentEvents });
    const until = counter && options.until && quotaHasTargets(options.until) ? options.until : undefined;
    let sinceCheck = 0;
    const onEvent = counter
      ? (event: Parameters<IncrementalGestureCounter["push"]>[0]) => {
          const sealed = counter.push(event);
          sinceCheck += 1;
          // Exact at safe cuts; also re-check periodically for pause-free streams.
          if (until && status.state === "recording" && (sealed || sinceCheck >= QUOTA_CHECK_EVERY)) {
            sinceCheck = 0;
            if (quotaMet(counter.snapshot().counts, until)) {
              status.stopReason = "quota";
              abort.abort();
            }
          }
        }
      : undefined;
    const done = recordEpisode(source, {
      id,
      label,
      maxDurationMs: options.maxDurationMs,
      maxEvents: options.maxEvents,
      redactKeys: options.redactKeys,
      isSensitiveApp: options.isSensitiveApp,
      now: this.now,
      onEvent,
    });
    const session: Session = { status, counter, options: { ...options, label }, abort, done };
    done.then(
      () => {
        if (status.state === "recording") status.state = "finished";
      },
      (error: unknown) => {
        status.state = "failed";
        status.error = error instanceof Error ? error.message : String(error);
      },
    );
    this.sessions.set(id, session);
    return this.view(session);
  }

  status(id: string): MovementRecordingStatus | undefined {
    const session = this.sessions.get(id);
    return session ? this.view(session) : undefined;
  }

  list(): MovementRecordingStatus[] {
    return [...this.sessions.values()].map((s) => this.view(s));
  }

  private view(session: Session): MovementRecordingStatus {
    const status: MovementRecordingStatus = { ...session.status };
    if (!session.counter) return status;
    const snap = session.counter.snapshot();
    // Once the stream has ended the tail gesture is complete too.
    const counts = status.state === "recording" ? snap.counts : session.counter.final();
    status.gestures = counts;
    if (status.state === "recording" && snap.pending) status.pendingGesture = snap.pending;
    const target = session.options.until;
    if (target && quotaHasTargets(target)) {
      status.quota = { target: { ...target }, remaining: quotaRemaining(counts, target), met: quotaMet(counts, target) };
    }
    return status;
  }

  private active(): MovementRecordingStatus[] {
    return [...this.sessions.values()].filter((s) => s.status.state === "recording").map((s) => s.status);
  }

  /**
   * Stop (or collect a naturally finished) session, segment it, and persist.
   * Idempotent: a second call returns the same summary.
   */
  async stop(id: string): Promise<MovementRecordingSummary> {
    const session = this.sessions.get(id);
    if (!session) throw new Error(`unknown movement recording: ${id}`);
    session.summary ??= this.finalize(session);
    return await session.summary;
  }

  /**
   * Stop a session and throw its recording away without persisting anything.
   * Used when the grant that authorized it is revoked: `append` would otherwise
   * re-stamp the data under whichever other grant is still active. Idempotent;
   * if the session was already stopped its earlier summary is returned.
   */
  async discard(id: string): Promise<MovementRecordingSummary> {
    const session = this.sessions.get(id);
    if (!session) throw new Error(`unknown movement recording: ${id}`);
    session.summary ??= this.finalize(session, { persist: false });
    return await session.summary;
  }

  /** Stop every active session (e.g. on shutdown or consent revocation). */
  async stopAll(): Promise<MovementRecordingSummary[]> {
    return await Promise.all(this.active().map((s) => this.stop(s.id)));
  }

  private async finalize(session: Session, opts: { persist?: boolean } = {}): Promise<MovementRecordingSummary> {
    const { status, options } = session;
    if (status.state === "recording") status.state = "stopped";
    session.abort.abort();

    let episode: MovementEpisode;
    try {
      episode = await session.done;
    } catch (error) {
      return this.emptySummary(status, error instanceof Error ? error.message : String(error));
    }
    const terminal: MovementRecordingSummary["state"] = status.state === "finished" ? "finished" : "stopped";
    const durationMs = episode.events.length ? episode.events[episode.events.length - 1]!.t : 0;
    const minEvents = Math.max(1, options.minSegmentEvents ?? 2);

    let segments: MovementEpisode[] = [];
    let counts: MovementRecordingSummary["counts"] = {};
    let droppedEvents = 0;
    let fragmentsDiscarded = 0;
    if (options.segment === false) {
      if (episode.events.length > 0) segments = [episode];
    } else {
      // Segment with kind-tagged labels so per-kind counts survive fragment
      // filtering, then apply the caller's (or default) labeler.
      const segmentOptions = options.segment ?? {};
      const labelFor = segmentOptions.label ?? ((kind: MovementSegmentKind, ep: MovementEpisode) => `${ep.label}/${kind}`);
      const result = segmentEpisode(episode, { ...segmentOptions, label: (kind) => kind });
      droppedEvents = result.droppedEvents;
      for (const segment of result.segments) {
        const kind = segment.label as MovementSegmentKind;
        if (segment.events.filter((e) => e.type !== "window.focus").length < minEvents) {
          fragmentsDiscarded += 1;
          continue;
        }
        counts[kind] = (counts[kind] ?? 0) + 1;
        segments.push({ ...segment, label: labelFor(kind, episode) });
      }
      if (options.keepRaw && episode.events.length > 0) segments = [episode, ...segments];
    }

    const summary: MovementRecordingSummary = {
      id: status.id,
      label: status.label,
      state: terminal,
      durationMs,
      rawEvents: episode.events.length,
      segments: segments.length,
      counts,
      perLabel: {},
      droppedEvents,
      fragmentsDiscarded,
      ...(status.stopReason ? { stopReason: status.stopReason } : {}),
    };
    if (segments.length === 0) return summary;
    if (opts.persist === false) {
      summary.error = "recording discarded; nothing was saved";
      return summary;
    }
    try {
      const append = await this.options.store.append(segments);
      summary.append = append;
      for (const item of append.appended) summary.perLabel[item.label] = (summary.perLabel[item.label] ?? 0) + 1;
    } catch (error) {
      summary.error = error instanceof Error ? error.message : String(error);
    }
    return summary;
  }

  private emptySummary(status: MovementRecordingStatus, error: string): MovementRecordingSummary {
    return {
      id: status.id,
      label: status.label,
      state: "failed",
      durationMs: 0,
      rawEvents: 0,
      segments: 0,
      counts: {},
      perLabel: {},
      droppedEvents: 0,
      fragmentsDiscarded: 0,
      error,
    };
  }
}
