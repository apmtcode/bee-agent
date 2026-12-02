import { ActuationAuditLogger, AuditingActuator, type AuditSink } from "./audit.js";
import type { MovementEpisode } from "./events.js";
import {
  GovernedActuator,
  type GovernedActuatorOptions,
  type GovernorStats,
  type GovernorViolation,
  type ScreenRegion,
} from "./governor.js";
import {
  assertPlausible,
  type AssessPlausibilityOptions,
  type PlausibilityAssessment,
  type PlausibilityProfile,
} from "./plausibility.js";
import { replayEpisode, type InputActuator, type ReplayOptions, type ReplayResult } from "./replay.js";
import {
  SafeActuator,
  type SafeActuatorReleaseReport,
  type SignalTarget,
} from "./safe-actuator.js";

export type ActuationProfileName = "strict" | "assisted";

export type ActuationProfileSettings = {
  maxEventsPerSecond: number;
  maxPointerSpeedPxPerMs: number;
  idleTimeoutMs: number;
  mode: "reject" | "clamp";
};

/**
 * Audited defaults. "strict" refuses anything outside the envelope (for
 * unattended/generated replay); "assisted" clamps instead (for a supervised
 * user who prefers degraded motion over a hard stop).
 */
export const ACTUATION_PROFILES: Readonly<Record<ActuationProfileName, Readonly<ActuationProfileSettings>>> = Object.freeze({
  strict: Object.freeze({ maxEventsPerSecond: 120, maxPointerSpeedPxPerMs: 8, idleTimeoutMs: 2000, mode: "reject" as const }),
  assisted: Object.freeze({ maxEventsPerSecond: 240, maxPointerSpeedPxPerMs: 15, idleTimeoutMs: 5000, mode: "clamp" as const }),
});

export type CreateActuationStackOptions = {
  /** Default "strict". */
  profile?: ActuationProfileName;
  /** Partial overrides of the profile's limits. Overrides may only tighten unless `allowLoosen` is set. */
  overrides?: Partial<ActuationProfileSettings>;
  /** Permit overrides that exceed the profile's limits (e.g. a faster idle timeout is always fine). */
  allowLoosen?: boolean;
  /** Confine pointer input to this window/region. */
  window?: ScreenRegion;
  /** Retarget the allowed region on `window.focus` events with bounds. Default true when `window` is set. */
  followFocus?: boolean;
  signal?: AbortSignal;
  /** Where to install the SIGINT/SIGTERM release guard. `false` disables it. Default `process`. */
  signalTarget?: SignalTarget | false;
  now?: () => number;
  sleep?: (ms: number) => Promise<void>;
  setTimer?: (fn: () => void, ms: number) => unknown;
  clearTimer?: (handle: unknown) => void;
  onViolation?: (violation: GovernorViolation) => void;
  onRelease?: (report: SafeActuatorReleaseReport) => void;
  /**
   * Append one audit record per forwarded/rejected/clamped/delayed event,
   * watchdog release, and actuator error. Key values and window titles are
   * redacted unless `includeSensitive`. Fails closed by default: once the sink
   * reports a write failure, new (non-release) input is refused.
   */
  audit?: { sink: AuditSink; includeSensitive?: boolean; failClosed?: boolean; now?: () => Date };
};

export type ActuationStack = {
  /** Outermost actuator: send everything through this. */
  readonly actuator: InputActuator;
  readonly governor: GovernedActuator;
  readonly safe: SafeActuator;
  readonly profile: ActuationProfileName;
  readonly settings: Readonly<ActuationProfileSettings>;
  /** Present when `audit` was configured. */
  readonly audit?: ActuationAuditLogger;
  /** Releases all held input, detaches the signal guard, and refuses further input. Idempotent. */
  dispose(): Promise<SafeActuatorReleaseReport>;
};

/**
 * Single audited entry point for real actuation:
 * `GovernedActuator(SafeActuator(os))` with a signal guard and profile
 * defaults. Nothing that touches a real OS actuator should hand-assemble
 * these decorators.
 */
export function createActuationStack(os: InputActuator, options: CreateActuationStackOptions = {}): ActuationStack {
  const profile = options.profile ?? "strict";
  const base = ACTUATION_PROFILES[profile];
  if (!base) throw new Error(`unknown actuation profile "${profile}"`);
  const settings = resolveSettings(base, options.overrides ?? {}, options.allowLoosen ?? false);

  const audit = options.audit
    ? new ActuationAuditLogger(options.audit.sink, {
        profile,
        ...(options.audit.includeSensitive !== undefined ? { includeSensitive: options.audit.includeSensitive } : {}),
        ...(options.audit.failClosed !== undefined ? { failClosed: options.audit.failClosed } : {}),
        ...(options.audit.now ? { now: options.audit.now } : {}),
      })
    : undefined;
  const userOnRelease = options.onRelease;
  const userOnViolation = options.onViolation;
  const onRelease = audit
    ? (report: SafeActuatorReleaseReport) => {
        audit.release(report);
        userOnRelease?.(report);
      }
    : userOnRelease;
  const onViolation = audit
    ? (violation: GovernorViolation) => {
        audit.violation(violation);
        userOnViolation?.(violation);
      }
    : userOnViolation;

  const safe = new SafeActuator(audit ? new AuditingActuator(os, audit) : os, {
    idleTimeoutMs: settings.idleTimeoutMs,
    ...(options.signal ? { signal: options.signal } : {}),
    ...(options.setTimer ? { setTimer: options.setTimer } : {}),
    ...(options.clearTimer ? { clearTimer: options.clearTimer } : {}),
    ...(onRelease ? { onRelease } : {}),
  });
  const governorOptions: GovernedActuatorOptions = {
    maxEventsPerSecond: settings.maxEventsPerSecond,
    maxPointerSpeedPxPerMs: settings.maxPointerSpeedPxPerMs,
    mode: settings.mode,
    followFocus: options.followFocus ?? options.window !== undefined,
    ...(options.window ? { regions: [options.window] } : {}),
    ...(options.now ? { now: options.now } : {}),
    ...(options.sleep ? { sleep: options.sleep } : {}),
    ...(onViolation ? { onViolation } : {}),
  };
  const governor = new GovernedActuator(safe, governorOptions);

  const signalTarget = options.signalTarget === undefined ? process : options.signalTarget;
  const detach = signalTarget ? safe.installSignalGuard(signalTarget) : undefined;
  let disposing: Promise<SafeActuatorReleaseReport> | undefined;

  return {
    actuator: governor,
    governor,
    safe,
    profile,
    settings,
    ...(audit ? { audit } : {}),
    dispose() {
      if (!disposing) {
        detach?.();
        disposing = safe.dispose().then(async (report) => {
          await audit?.sink.flush();
          return report;
        });
      }
      return disposing;
    },
  };
}

function resolveSettings(
  base: Readonly<ActuationProfileSettings>,
  overrides: Partial<ActuationProfileSettings>,
  allowLoosen: boolean,
): ActuationProfileSettings {
  const merged: ActuationProfileSettings = { ...base, ...stripUndefined(overrides) };
  for (const key of ["maxEventsPerSecond", "maxPointerSpeedPxPerMs", "idleTimeoutMs"] as const) {
    if (!(merged[key] > 0)) throw new Error(`${key} must be > 0`);
    if (!allowLoosen && merged[key] > base[key]) {
      throw new Error(`${key}=${merged[key]} loosens the profile limit ${base[key]}; pass allowLoosen to permit`);
    }
  }
  if (!allowLoosen && base.mode === "reject" && merged.mode === "clamp") {
    throw new Error(`mode "clamp" loosens a "reject" profile; pass allowLoosen to permit`);
  }
  return merged;
}

function stripUndefined<T extends object>(value: T): Partial<T> {
  return Object.fromEntries(Object.entries(value).filter(([, v]) => v !== undefined)) as Partial<T>;
}

export type GuardedReplayOptions = Omit<ReplayOptions, "sleep"> & {
  sleep?: (ms: number) => Promise<void>;
  /** Plausibility gate. Required unless `skipPlausibility` is explicitly true. */
  plausibility?: { profile: PlausibilityProfile; options?: AssessPlausibilityOptions };
  /** Explicit opt-out of the plausibility gate (e.g. replaying a verbatim human recording). */
  skipPlausibility?: boolean;
};

export type GuardedReplayResult = {
  replay: ReplayResult;
  assessment?: PlausibilityAssessment;
  governor: GovernorStats;
};

/**
 * Replay an episode through an actuation stack with every safety layer engaged:
 * offline plausibility gate first (nothing reaches the actuator if it fails),
 * then governed replay inside `SafeActuator.guard`, so a governor rejection or
 * actuator error mid-gesture still releases every held button and key.
 */
export async function guardedReplay(
  episode: MovementEpisode,
  stack: ActuationStack,
  options: GuardedReplayOptions = {},
): Promise<GuardedReplayResult> {
  const { plausibility, skipPlausibility, ...replayOptions } = options;
  let assessment: PlausibilityAssessment | undefined;
  if (plausibility) {
    assessment = assertPlausible(plausibility.profile, episode, plausibility.options);
  } else if (!skipPlausibility) {
    throw new Error("guardedReplay requires a plausibility profile (or explicit skipPlausibility: true)");
  }
  const previousEpisode = stack.audit?.currentEpisode();
  stack.audit?.setEpisode(episode.id);
  let replay: ReplayResult;
  try {
    replay = await stack.safe.guard(() => replayEpisode(episode, stack.actuator, replayOptions));
  } finally {
    stack.audit?.setEpisode(previousEpisode);
    await stack.audit?.sink.flush();
  }
  return { replay, ...(assessment ? { assessment } : {}), governor: stack.governor.stats() };
}
