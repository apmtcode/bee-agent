/**
 * Multi-credential pool with rotation, cooldowns and soft leases.
 *
 * Port of hermes-agent `agent/credential_pool.py` (the provider-agnostic
 * core; the OAuth refresh / auth-store sync paths are not ported). One pool
 * holds several API keys for one provider. When a request fails with a
 * quota-type status the caller marks the key exhausted and the pool rotates
 * to the next one:
 *
 * - 401 → 5 min cooldown, 429 / 402 / other → 1 h, unless the provider gave a
 *   reset time (`reset_at`, epoch s/ms or ISO, or a "retry after 30s" /
 *   "quotaResetDelay: 1500ms" / "resets in 4hr 5min" hint in the message).
 * - 401 with a terminal OAuth reason (`token_revoked`, `invalid_grant`, ...)
 *   marks the key DEAD: it never re-enters rotation on a timer. Manually added
 *   dead keys are pruned after 24 h.
 * - Strategies: fill_first (priority order), round_robin, least_used, random.
 * - Soft leases spread concurrent requests across keys.
 *
 * Additions beyond hermes:
 * - `nextRecoveryAt()` says when the earliest exhausted key comes back, so a
 *   caller with every key cooling down can wait instead of failing.
 * - `runWithCredential()` leases a key, runs the request, and on a rotatable
 *   failure marks that exact key (by id, so a concurrent rotation cannot
 *   blame the wrong key) and retries on the next.
 * - `describe()` gives a redacted view (fingerprint only) safe for RPC/logs.
 * - `seedFromEnv()` also reads numbered siblings (`ANTHROPIC_API_KEY_2`, ...)
 *   so several keys can be configured from the environment.
 *
 * Time is injectable (`now`, ms) and so is randomness, so tests are exact.
 */

import { createHash } from "node:crypto";
import { readJsonFile, writeJsonAtomic } from "./fs.js";

export type CredentialStatus = "ok" | "exhausted" | "dead";
export type PoolStrategy = "fill_first" | "round_robin" | "random" | "least_used";
export type CredentialAuthType = "api_key" | "oauth";

export const POOL_STRATEGIES: readonly PoolStrategy[] = Object.freeze([
  "fill_first",
  "round_robin",
  "random",
  "least_used",
]);

export const EXHAUSTED_TTL_401_MS = 5 * 60 * 1000;
export const EXHAUSTED_TTL_429_MS = 60 * 60 * 1000;
export const EXHAUSTED_TTL_DEFAULT_MS = 60 * 60 * 1000;
export const DEAD_MANUAL_PRUNE_TTL_MS = 24 * 60 * 60 * 1000;
export const DEFAULT_MAX_CONCURRENT_PER_CREDENTIAL = 1;
/** Status codes that mean "this key is spent, try another" by default. */
export const DEFAULT_ROTATABLE_STATUS_CODES: readonly number[] = Object.freeze([401, 402, 429]);

/** 401 reasons that mean the credential is permanently invalid upstream. */
export const TERMINAL_AUTH_REASONS: ReadonlySet<string> = new Set([
  "token_invalidated",
  "token_revoked",
  "invalid_token",
  "invalid_grant",
  "unauthorized_client",
  "refresh_token_reused",
]);

export interface PooledCredential {
  id: string;
  label: string;
  authType: CredentialAuthType;
  priority: number;
  /** Where it came from: "manual", "manual:<x>", "env:<VAR>", ... */
  source: string;
  secret: string;
  baseUrl?: string;
  lastStatus?: CredentialStatus;
  lastStatusAt?: number;
  lastErrorCode?: number;
  lastErrorReason?: string;
  lastErrorMessage?: string;
  /** Provider-supplied reset time, epoch ms. */
  lastErrorResetAt?: number;
  requestCount: number;
}

export interface CredentialErrorContext {
  reason?: unknown;
  message?: unknown;
  reset_at?: unknown;
  resets_at?: unknown;
  retry_until?: unknown;
}

export interface NormalizedCredentialError {
  reason?: string;
  message?: string;
  resetAt?: number;
}

// ---------------------------------------------------------------------------
// Pure helpers
// ---------------------------------------------------------------------------

export function isManualSource(source: string): boolean {
  const normalized = (source ?? "").trim().toLowerCase();
  return normalized === "manual" || normalized.startsWith("manual:");
}

export function exhaustedTtlMs(errorCode: number | undefined): number {
  if (errorCode === 401) return EXHAUSTED_TTL_401_MS;
  if (errorCode === 429) return EXHAUSTED_TTL_429_MS;
  return EXHAUSTED_TTL_DEFAULT_MS;
}

/**
 * Parse a provider reset timestamp into epoch ms. Accepts epoch seconds,
 * epoch milliseconds (> 1e12) and ISO-8601 strings.
 */
export function parseResetTimestamp(value: unknown): number | undefined {
  if (value === null || value === undefined || value === "") return undefined;
  let numeric: number | undefined;
  if (typeof value === "number") {
    numeric = value;
  } else if (typeof value === "string") {
    const raw = value.trim();
    if (!raw) return undefined;
    if (/^[+-]?\d+(\.\d+)?$/.test(raw)) {
      numeric = Number(raw);
    } else {
      const parsed = Date.parse(raw);
      return Number.isFinite(parsed) ? parsed : undefined;
    }
  } else {
    return undefined;
  }
  if (!Number.isFinite(numeric) || numeric <= 0) return undefined;
  return numeric > 1_000_000_000_000 ? numeric : numeric * 1000;
}

/** Extract a relative retry delay (ms) from a provider error message. */
export function extractRetryDelayMs(message: string): number | undefined {
  if (!message) return undefined;
  const delay = /quotaResetDelay[:\s"]+(\d+(?:\.\d+)?)(ms|s)/i.exec(message);
  if (delay) {
    const value = Number(delay[1]);
    return delay[2]!.toLowerCase() === "ms" ? value : value * 1000;
  }
  const sec = /retry\s+(?:after\s+)?(\d+(?:\.\d+)?)\s*(?:sec|secs|seconds|s\b)/i.exec(message);
  if (sec) return Number(sec[1]) * 1000;
  const hrMin = /resets?\s+in\s+(\d+)\s*hr\s+(\d+)\s*min/i.exec(message);
  if (hrMin) return (Number(hrMin[1]) * 3600 + Number(hrMin[2]) * 60) * 1000;
  const hr = /resets?\s+in\s+(\d+)\s*hr\b/i.exec(message);
  if (hr) return Number(hr[1]) * 3600 * 1000;
  const min = /resets?\s+in\s+(\d+)\s*min\b/i.exec(message);
  if (min) return Number(min[1]) * 60 * 1000;
  return undefined;
}

export function normalizeCredentialError(
  context: CredentialErrorContext | undefined,
  now: number,
): NormalizedCredentialError {
  if (!context || typeof context !== "object") return {};
  const out: NormalizedCredentialError = {};
  if (typeof context.reason === "string" && context.reason.trim()) out.reason = context.reason.trim();
  if (typeof context.message === "string" && context.message.trim()) out.message = context.message.trim();
  let resetAt = parseResetTimestamp(context.reset_at || context.resets_at || context.retry_until);
  if (resetAt === undefined && out.message) {
    const delay = extractRetryDelayMs(out.message);
    if (delay !== undefined) resetAt = now + delay;
  }
  if (resetAt !== undefined) out.resetAt = resetAt;
  return out;
}

export function isTerminalAuthFailure(statusCode: number | undefined, reason: string | undefined): boolean {
  if (statusCode !== 401 || typeof reason !== "string") return false;
  return TERMINAL_AUTH_REASONS.has(reason.trim().toLowerCase());
}

/** When an exhausted entry may be retried (epoch ms), or undefined if not exhausted. */
export function exhaustedUntil(entry: PooledCredential): number | undefined {
  if (entry.lastStatus !== "exhausted") return undefined;
  if (entry.lastErrorResetAt !== undefined) return entry.lastErrorResetAt;
  if (entry.lastStatusAt) return entry.lastStatusAt + exhaustedTtlMs(entry.lastErrorCode);
  return undefined;
}

/** Short, non-reversible fingerprint of a secret for logs: `sk-…a1b2#3f9c2d`. */
export function fingerprintSecret(secret: string): string {
  const digest = createHash("sha256").update(secret).digest("hex").slice(0, 6);
  const tail = secret.length >= 12 ? secret.slice(-4) : "";
  const head = secret.length >= 12 ? secret.slice(0, 3) : "";
  return tail ? `${head}…${tail}#${digest}` : `#${digest}`;
}

function clearedStatus(entry: PooledCredential): PooledCredential {
  const {
    lastStatus: _s,
    lastStatusAt: _a,
    lastErrorCode: _c,
    lastErrorReason: _r,
    lastErrorMessage: _m,
    lastErrorResetAt: _t,
    ...rest
  } = entry;
  return { ...rest };
}

function hasStatus(entry: PooledCredential): boolean {
  return entry.lastStatus !== undefined || entry.lastStatusAt !== undefined || entry.lastErrorCode !== undefined;
}

// ---------------------------------------------------------------------------
// Persistence
// ---------------------------------------------------------------------------

export interface CredentialPoolStore {
  load(provider: string): Promise<PooledCredential[]>;
  save(provider: string, entries: PooledCredential[]): Promise<void>;
}

export class MemoryCredentialPoolStore implements CredentialPoolStore {
  readonly pools = new Map<string, PooledCredential[]>();
  saves = 0;
  async load(provider: string): Promise<PooledCredential[]> {
    return (this.pools.get(provider) ?? []).map((entry) => ({ ...entry }));
  }
  async save(provider: string, entries: PooledCredential[]): Promise<void> {
    this.saves += 1;
    this.pools.set(
      provider,
      entries.map((entry) => ({ ...entry })),
    );
  }
}

interface PoolFile {
  version: 1;
  pools: Record<string, PooledCredential[]>;
}

/** One JSON file for all providers, written atomically with mode 0600. */
export class FileCredentialPoolStore implements CredentialPoolStore {
  private chain: Promise<void> = Promise.resolve();
  constructor(private readonly filePath: string) {}

  private async readFile(): Promise<PoolFile> {
    const data = await readJsonFile<PoolFile | undefined>(this.filePath, undefined);
    if (!data || typeof data !== "object" || !data.pools || typeof data.pools !== "object") {
      return { version: 1, pools: {} };
    }
    return data;
  }

  async load(provider: string): Promise<PooledCredential[]> {
    await this.chain;
    const file = await this.readFile();
    const raw = file.pools[provider];
    return Array.isArray(raw) ? raw.filter(isValidStoredEntry) : [];
  }

  save(provider: string, entries: PooledCredential[]): Promise<void> {
    const snapshot = entries.map((entry) => ({ ...entry }));
    const next = this.chain.then(async () => {
      const file = await this.readFile();
      file.pools[provider] = snapshot;
      await writeJsonAtomic(this.filePath, file);
    });
    this.chain = next.catch(() => undefined);
    return next;
  }
}

function isValidStoredEntry(value: unknown): value is PooledCredential {
  if (!value || typeof value !== "object") return false;
  const entry = value as Record<string, unknown>;
  return (
    typeof entry.id === "string" &&
    typeof entry.secret === "string" &&
    entry.secret.length > 0 &&
    typeof entry.priority === "number" &&
    typeof entry.source === "string"
  );
}

// ---------------------------------------------------------------------------
// Pool
// ---------------------------------------------------------------------------

export interface CredentialPoolOptions {
  strategy?: PoolStrategy;
  store?: CredentialPoolStore;
  now?: () => number;
  random?: () => number;
  maxConcurrentPerCredential?: number;
  /** Called after every state change, e.g. for logging. */
  onEvent?: (event: CredentialPoolEvent) => void;
}

export type CredentialPoolEvent =
  | { type: "exhausted"; id: string; label: string; statusCode?: number; until?: number }
  | { type: "dead"; id: string; label: string; reason?: string }
  | { type: "rotated"; fromId?: string; toId?: string }
  | { type: "recovered"; id: string; label: string }
  | { type: "pruned"; id: string; label: string };

export interface MarkExhaustedOptions {
  statusCode?: number;
  errorContext?: CredentialErrorContext;
  /** Exact credential that failed. Preferred over `secretHint`. */
  credentialId?: string;
  /** Secret that failed, when the id is unknown (e.g. a freshly loaded pool). */
  secretHint?: string;
}

export interface CredentialDescription {
  index: number;
  id: string;
  label: string;
  source: string;
  authType: CredentialAuthType;
  priority: number;
  fingerprint: string;
  status: CredentialStatus;
  available: boolean;
  availableAt?: number;
  lastErrorCode?: number;
  lastErrorReason?: string;
  requestCount: number;
  activeLeases: number;
}

export type NewCredential = Omit<PooledCredential, "id" | "priority" | "requestCount" | "authType" | "label"> & {
  id?: string;
  label?: string;
  authType?: CredentialAuthType;
  requestCount?: number;
};

let idCounter = 0;
function newCredentialId(secret: string): string {
  idCounter += 1;
  return createHash("sha256")
    .update(`${secret}:${process.pid}:${Date.now()}:${idCounter}`)
    .digest("hex")
    .slice(0, 12);
}

export class CredentialPool {
  readonly provider: string;
  readonly strategy: PoolStrategy;
  private entriesList: PooledCredential[];
  private currentId: string | undefined;
  private readonly leases = new Map<string, number>();
  private readonly store: CredentialPoolStore | undefined;
  private readonly now: () => number;
  private readonly random: () => number;
  private readonly maxConcurrent: number;
  private readonly onEvent: ((event: CredentialPoolEvent) => void) | undefined;
  private persistChain: Promise<void> = Promise.resolve();
  private persistError: unknown;

  constructor(provider: string, entries: PooledCredential[], options: CredentialPoolOptions = {}) {
    if (options.strategy !== undefined && !POOL_STRATEGIES.includes(options.strategy)) {
      throw new Error(`Unknown credential pool strategy: ${String(options.strategy)}`);
    }
    this.provider = provider;
    this.strategy = options.strategy ?? "fill_first";
    this.entriesList = [...entries].sort((a, b) => a.priority - b.priority);
    this.store = options.store;
    this.now = options.now ?? Date.now;
    this.random = options.random ?? Math.random;
    this.maxConcurrent = Math.max(1, Math.floor(options.maxConcurrentPerCredential ?? DEFAULT_MAX_CONCURRENT_PER_CREDENTIAL));
    this.onEvent = options.onEvent;
  }

  entries(): PooledCredential[] {
    return this.entriesList.map((entry) => ({ ...entry }));
  }

  hasCredentials(): boolean {
    return this.entriesList.length > 0;
  }

  hasAvailable(): boolean {
    return this.availableEntries(false).length > 0;
  }

  current(): PooledCredential | undefined {
    if (!this.currentId) return undefined;
    const entry = this.entriesList.find((candidate) => candidate.id === this.currentId);
    return entry ? { ...entry } : undefined;
  }

  /** Resolves once every pending store write has landed (rejects on the first failure). */
  async flush(): Promise<void> {
    await this.persistChain;
    if (this.persistError !== undefined) {
      const error = this.persistError;
      this.persistError = undefined;
      throw error;
    }
  }

  private persist(): void {
    if (!this.store) return;
    const snapshot = this.entries();
    const store = this.store;
    this.persistChain = this.persistChain.then(() =>
      store.save(this.provider, snapshot).catch((error: unknown) => {
        this.persistError ??= error;
      }),
    );
  }

  private emit(event: CredentialPoolEvent): void {
    this.onEvent?.(event);
  }

  private replaceEntry(id: string, next: PooledCredential): void {
    const index = this.entriesList.findIndex((entry) => entry.id === id);
    if (index >= 0) this.entriesList[index] = next;
  }

  /**
   * Entries not in cooldown. With `clearExpired`, entries whose cooldown has
   * elapsed are reset to OK, and manual dead entries past the prune TTL are
   * removed (both persisted).
   */
  private availableEntries(clearExpired: boolean): PooledCredential[] {
    const now = this.now();
    let changed = false;
    const prune = new Set<string>();
    const available: PooledCredential[] = [];
    for (let entry of this.entriesList) {
      if (entry.lastStatus === "dead") {
        if (clearExpired && isManualSource(entry.source)) {
          const deadAt = entry.lastStatusAt ?? 0;
          if (deadAt && now - deadAt > DEAD_MANUAL_PRUNE_TTL_MS) {
            prune.add(entry.id);
            changed = true;
            this.emit({ type: "pruned", id: entry.id, label: entry.label });
          }
        }
        continue;
      }
      if (entry.lastStatus === "exhausted") {
        const until = exhaustedUntil(entry);
        if (until !== undefined && now < until) continue;
        if (clearExpired) {
          const cleared = clearedStatus(entry);
          this.replaceEntry(entry.id, cleared);
          entry = cleared;
          changed = true;
          this.emit({ type: "recovered", id: entry.id, label: entry.label });
        }
      }
      available.push(entry);
    }
    if (prune.size > 0) {
      this.entriesList = this.entriesList.filter((entry) => !prune.has(entry.id));
      if (this.currentId && prune.has(this.currentId)) this.currentId = undefined;
    }
    if (changed) this.persist();
    return available;
  }

  /** Pick the next credential per the pool strategy. */
  select(): PooledCredential | undefined {
    const available = this.availableEntries(true);
    if (available.length === 0) {
      this.currentId = undefined;
      return undefined;
    }
    if (this.strategy === "random") {
      const entry = available[Math.min(available.length - 1, Math.floor(this.random() * available.length))]!;
      this.currentId = entry.id;
      return { ...entry };
    }
    if (this.strategy === "least_used" && available.length > 1) {
      const entry = available.reduce((best, candidate) =>
        candidate.requestCount < best.requestCount ? candidate : best,
      );
      const updated = { ...entry, requestCount: entry.requestCount + 1 };
      this.replaceEntry(entry.id, updated);
      this.currentId = entry.id;
      this.persist();
      return { ...updated };
    }
    if (this.strategy === "round_robin" && available.length > 1) {
      const entry = available[0]!;
      const rotated = this.entriesList.filter((candidate) => candidate.id !== entry.id);
      rotated.push(entry);
      this.entriesList = rotated.map((candidate, index) => ({ ...candidate, priority: index }));
      this.currentId = entry.id;
      this.persist();
      return this.current();
    }
    const entry = available[0]!;
    this.currentId = entry.id;
    return { ...entry };
  }

  /** Current credential, or the first available one, without side effects. */
  peek(): PooledCredential | undefined {
    const current = this.current();
    if (current) return current;
    const available = this.availableEntries(false);
    return available[0] ? { ...available[0] } : undefined;
  }

  /**
   * Mark the failing credential exhausted (or dead for terminal auth
   * failures) and return the next available one, if any.
   */
  markExhaustedAndRotate(options: MarkExhaustedOptions = {}): PooledCredential | undefined {
    let entry: PooledCredential | undefined;
    if (options.credentialId) {
      entry = this.entriesList.find((candidate) => candidate.id === options.credentialId);
    }
    if (!entry && options.secretHint) {
      entry = this.entriesList.find((candidate) => candidate.secret === options.secretHint);
    }
    if (!entry && !options.credentialId && !options.secretHint) {
      entry = this.current() ?? this.select();
    }
    if (!entry) return undefined;

    const now = this.now();
    const normalized = normalizeCredentialError(options.errorContext, now);
    const status: CredentialStatus = isTerminalAuthFailure(options.statusCode, normalized.reason) ? "dead" : "exhausted";
    const updated: PooledCredential = {
      ...clearedStatus(entry),
      lastStatus: status,
      lastStatusAt: now,
      ...(options.statusCode !== undefined ? { lastErrorCode: options.statusCode } : {}),
      ...(normalized.reason !== undefined ? { lastErrorReason: normalized.reason } : {}),
      ...(normalized.message !== undefined ? { lastErrorMessage: normalized.message } : {}),
      ...(normalized.resetAt !== undefined ? { lastErrorResetAt: normalized.resetAt } : {}),
    };
    this.replaceEntry(entry.id, updated);
    this.persist();
    if (status === "dead") {
      this.emit({ type: "dead", id: entry.id, label: entry.label, ...(normalized.reason ? { reason: normalized.reason } : {}) });
    } else {
      const until = exhaustedUntil(updated);
      this.emit({
        type: "exhausted",
        id: entry.id,
        label: entry.label,
        ...(options.statusCode !== undefined ? { statusCode: options.statusCode } : {}),
        ...(until !== undefined ? { until } : {}),
      });
    }
    this.currentId = undefined;
    const next = this.select();
    this.emit({ type: "rotated", fromId: entry.id, ...(next ? { toId: next.id } : {}) });
    return next;
  }

  /**
   * Soft lease: prefer the least-leased available credential (priority as the
   * tie-breaker); when every key is at the cap, still hand out the least-leased.
   */
  acquireLease(credentialId?: string): string | undefined {
    if (credentialId) {
      if (!this.entriesList.some((entry) => entry.id === credentialId)) return undefined;
      this.leases.set(credentialId, (this.leases.get(credentialId) ?? 0) + 1);
      this.currentId = credentialId;
      return credentialId;
    }
    const available = this.availableEntries(true);
    if (available.length === 0) return undefined;
    const belowCap = available.filter((entry) => (this.leases.get(entry.id) ?? 0) < this.maxConcurrent);
    const candidates = belowCap.length > 0 ? belowCap : available;
    let chosen = candidates[0]!;
    for (const candidate of candidates) {
      const a = this.leases.get(candidate.id) ?? 0;
      const b = this.leases.get(chosen.id) ?? 0;
      if (a < b || (a === b && candidate.priority < chosen.priority)) chosen = candidate;
    }
    this.leases.set(chosen.id, (this.leases.get(chosen.id) ?? 0) + 1);
    this.currentId = chosen.id;
    return chosen.id;
  }

  releaseLease(credentialId: string): void {
    const count = this.leases.get(credentialId) ?? 0;
    if (count <= 1) this.leases.delete(credentialId);
    else this.leases.set(credentialId, count - 1);
  }

  activeLeases(credentialId: string): number {
    return this.leases.get(credentialId) ?? 0;
  }

  get(credentialId: string): PooledCredential | undefined {
    const entry = this.entriesList.find((candidate) => candidate.id === credentialId);
    return entry ? { ...entry } : undefined;
  }

  /**
   * Earliest time (epoch ms) an exhausted credential comes back, or undefined
   * when a credential is available now or none can recover (all dead/empty).
   */
  nextRecoveryAt(): number | undefined {
    if (this.availableEntries(false).length > 0) return undefined;
    let earliest: number | undefined;
    for (const entry of this.entriesList) {
      const until = exhaustedUntil(entry);
      if (until !== undefined && (earliest === undefined || until < earliest)) earliest = until;
    }
    return earliest;
  }

  /** Clear every status (manual "reset"); returns how many entries changed. */
  resetStatuses(): number {
    let count = 0;
    this.entriesList = this.entriesList.map((entry) => {
      if (!hasStatus(entry)) return entry;
      count += 1;
      return clearedStatus(entry);
    });
    if (count) this.persist();
    return count;
  }

  addEntry(input: NewCredential): PooledCredential {
    const secret = input.secret?.trim();
    if (!secret) throw new Error("Credential secret must be non-empty");
    if (this.entriesList.some((entry) => entry.secret === secret)) {
      throw new Error("Credential already in pool");
    }
    const priority = this.entriesList.reduce((max, entry) => Math.max(max, entry.priority), -1) + 1;
    const id = input.id ?? newCredentialId(secret);
    const entry: PooledCredential = {
      ...input,
      id,
      secret,
      label: input.label?.trim() || `${this.provider}-${priority + 1}`,
      authType: input.authType ?? "api_key",
      priority,
      requestCount: input.requestCount ?? 0,
    };
    this.entriesList.push(entry);
    this.persist();
    return { ...entry };
  }

  /** Remove by 1-based index; priorities are renumbered. */
  removeIndex(index: number): PooledCredential | undefined {
    if (!Number.isInteger(index) || index < 1 || index > this.entriesList.length) return undefined;
    const [removed] = this.entriesList.splice(index - 1, 1);
    this.entriesList = this.entriesList.map((entry, priority) => ({ ...entry, priority }));
    if (removed && this.currentId === removed.id) this.currentId = undefined;
    if (removed) this.leases.delete(removed.id);
    this.persist();
    return removed;
  }

  /** Resolve an id, a (unique, case-insensitive) label, or a 1-based index. */
  resolveTarget(target: unknown): { index: number; entry: PooledCredential } | { error: string } {
    const raw = String(target ?? "").trim();
    if (!raw) return { error: "No credential target provided." };
    const byId = this.entriesList.findIndex((entry) => entry.id === raw);
    if (byId >= 0) return { index: byId + 1, entry: { ...this.entriesList[byId]! } };
    const labelMatches = this.entriesList
      .map((entry, index) => ({ entry, index }))
      .filter(({ entry }) => entry.label.trim().toLowerCase() === raw.toLowerCase());
    if (labelMatches.length === 1) {
      return { index: labelMatches[0]!.index + 1, entry: { ...labelMatches[0]!.entry } };
    }
    if (labelMatches.length > 1) {
      return { error: `Ambiguous credential label "${raw}". Use the numeric index or entry id instead.` };
    }
    if (/^\d+$/.test(raw)) {
      const index = Number(raw);
      if (index >= 1 && index <= this.entriesList.length) return { index, entry: { ...this.entriesList[index - 1]! } };
      return { error: `No credential #${index}.` };
    }
    return { error: `No credential matching "${raw}".` };
  }

  /** Redacted view for RPCs, status lines and logs — never includes secrets. */
  describe(): CredentialDescription[] {
    const now = this.now();
    return this.entriesList.map((entry, index) => {
      const until = exhaustedUntil(entry);
      const status: CredentialStatus = entry.lastStatus ?? "ok";
      const available = status === "ok" || (status === "exhausted" && (until === undefined || now >= until));
      return {
        index: index + 1,
        id: entry.id,
        label: entry.label,
        source: entry.source,
        authType: entry.authType,
        priority: entry.priority,
        fingerprint: fingerprintSecret(entry.secret),
        status,
        available,
        ...(!available && until !== undefined ? { availableAt: until } : {}),
        ...(entry.lastErrorCode !== undefined ? { lastErrorCode: entry.lastErrorCode } : {}),
        ...(entry.lastErrorReason !== undefined ? { lastErrorReason: entry.lastErrorReason } : {}),
        requestCount: entry.requestCount,
        activeLeases: this.leases.get(entry.id) ?? 0,
      };
    });
  }

  /**
   * Upsert `env:<VAR>` entries from `env` for each name in `varNames`, plus
   * numbered siblings `<VAR>_2` … `<VAR>_<maxNumbered>`. A changed secret
   * resets that entry's status; env entries whose variable vanished are
   * removed. Returns whether anything changed.
   */
  seedFromEnv(
    env: Readonly<Record<string, string | undefined>>,
    varNames: readonly string[],
    options: { maxNumbered?: number; baseUrl?: string } = {},
  ): boolean {
    const maxNumbered = options.maxNumbered ?? 9;
    const seen = new Set<string>();
    let changed = false;
    for (const base of varNames) {
      const names = [base];
      for (let n = 2; n <= maxNumbered; n += 1) names.push(`${base}_${n}`);
      for (const name of names) {
        const value = env[name]?.trim();
        if (!value) continue;
        const source = `env:${name}`;
        seen.add(source);
        const existing = this.entriesList.find((entry) => entry.source === source);
        if (existing) {
          if (existing.secret !== value || existing.baseUrl !== options.baseUrl) {
            const { baseUrl: _b, ...rest } = clearedStatus(existing);
            this.replaceEntry(existing.id, {
              ...rest,
              secret: value,
              ...(options.baseUrl ? { baseUrl: options.baseUrl } : {}),
            });
            changed = true;
          }
          continue;
        }
        if (this.entriesList.some((entry) => entry.secret === value)) continue;
        this.addEntry({
          source,
          secret: value,
          label: name,
          ...(options.baseUrl ? { baseUrl: options.baseUrl } : {}),
        });
        changed = true;
      }
    }
    const before = this.entriesList.length;
    this.entriesList = this.entriesList.filter((entry) => !entry.source.startsWith("env:") || seen.has(entry.source));
    if (this.entriesList.length !== before) {
      this.entriesList = this.entriesList.map((entry, priority) => ({ ...entry, priority }));
      if (this.currentId && !this.entriesList.some((entry) => entry.id === this.currentId)) this.currentId = undefined;
      changed = true;
    }
    if (changed) this.persist();
    return changed;
  }
}

export async function loadCredentialPool(
  provider: string,
  options: CredentialPoolOptions & { store: CredentialPoolStore },
): Promise<CredentialPool> {
  const entries = await options.store.load(provider);
  return new CredentialPool(provider, entries, options);
}

// ---------------------------------------------------------------------------
// Request runner
// ---------------------------------------------------------------------------

export interface CredentialFailure {
  statusCode?: number;
  errorContext?: CredentialErrorContext;
}

export class CredentialPoolExhaustedError extends Error {
  readonly provider: string;
  /** When the earliest exhausted credential recovers (epoch ms), if any can. */
  readonly retryAt: number | undefined;
  readonly lastError: unknown;
  constructor(provider: string, retryAt: number | undefined, lastError?: unknown) {
    const when = retryAt !== undefined ? ` (next recovery at ${new Date(retryAt).toISOString()})` : "";
    super(`No available credentials for ${provider}${when}`);
    this.name = "CredentialPoolExhaustedError";
    this.provider = provider;
    this.retryAt = retryAt;
    this.lastError = lastError;
  }
}

/** Default classifier: reads `status` / `statusCode` / `response.status` off an error. */
export function defaultClassifyCredentialFailure(error: unknown): CredentialFailure | undefined {
  if (!error || typeof error !== "object") return undefined;
  const record = error as Record<string, unknown>;
  const response = record.response as Record<string, unknown> | undefined;
  const status = [record.status, record.statusCode, response?.status].find(
    (value): value is number => typeof value === "number" && Number.isInteger(value),
  );
  if (status === undefined) return undefined;
  const body = (record.error ?? record.body) as Record<string, unknown> | undefined;
  const inner = (body && typeof body === "object" ? (body.error ?? body) : undefined) as Record<string, unknown> | undefined;
  const reason = typeof inner?.code === "string" ? inner.code : typeof inner?.type === "string" ? inner.type : undefined;
  const message = typeof inner?.message === "string" ? inner.message : typeof record.message === "string" ? record.message : undefined;
  return {
    statusCode: status,
    errorContext: {
      ...(reason !== undefined ? { reason } : {}),
      ...(message !== undefined ? { message } : {}),
    },
  };
}

export interface RunWithCredentialOptions {
  /** Max credentials to try (default: pool size). */
  maxAttempts?: number;
  classify?: (error: unknown) => CredentialFailure | undefined;
  rotatableStatusCodes?: readonly number[];
}

/**
 * Lease a credential, run `fn` with it, and on a rotatable failure mark that
 * exact credential exhausted and retry on the next. Non-rotatable errors are
 * rethrown untouched. Throws `CredentialPoolExhaustedError` (with `retryAt`)
 * when no credential is left.
 */
export async function runWithCredential<T>(
  pool: CredentialPool,
  fn: (credential: PooledCredential, attempt: number) => Promise<T>,
  options: RunWithCredentialOptions = {},
): Promise<T> {
  const classify = options.classify ?? defaultClassifyCredentialFailure;
  const rotatable = new Set(options.rotatableStatusCodes ?? DEFAULT_ROTATABLE_STATUS_CODES);
  const maxAttempts = Math.max(1, options.maxAttempts ?? Math.max(1, pool.entries().length));
  let lastError: unknown;
  for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
    const id = pool.acquireLease();
    if (id === undefined) throw new CredentialPoolExhaustedError(pool.provider, pool.nextRecoveryAt(), lastError);
    const credential = pool.get(id)!;
    try {
      return await fn(credential, attempt);
    } catch (error) {
      const failure = classify(error);
      if (!failure || failure.statusCode === undefined || !rotatable.has(failure.statusCode)) throw error;
      lastError = error;
      pool.markExhaustedAndRotate({
        credentialId: id,
        statusCode: failure.statusCode,
        ...(failure.errorContext ? { errorContext: failure.errorContext } : {}),
      });
    } finally {
      pool.releaseLease(id);
    }
  }
  throw new CredentialPoolExhaustedError(pool.provider, pool.nextRecoveryAt(), lastError);
}
