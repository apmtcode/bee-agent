import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  CredentialPool,
  CredentialPoolExhaustedError,
  EXHAUSTED_TTL_401_MS,
  EXHAUSTED_TTL_429_MS,
  DEAD_MANUAL_PRUNE_TTL_MS,
  FileCredentialPoolStore,
  MemoryCredentialPoolStore,
  defaultClassifyCredentialFailure,
  extractRetryDelayMs,
  fingerprintSecret,
  loadCredentialPool,
  normalizeCredentialError,
  parseResetTimestamp,
  runWithCredential,
  type PoolStrategy,
} from "./credential-pool.js";

function clock(start = 1_800_000_000_000) {
  let t = start;
  return { now: () => t, advance: (ms: number) => (t += ms) };
}

function makePool(strategy: PoolStrategy = "fill_first", keys = ["sk-ant-key-aaaa1111", "sk-ant-key-bbbb2222", "sk-ant-key-cccc3333"]) {
  const c = clock();
  const store = new MemoryCredentialPoolStore();
  const pool = new CredentialPool("anthropic", [], { strategy, now: c.now, store });
  const ids = keys.map((secret, i) => pool.addEntry({ id: `k${i + 1}`, source: "manual", secret, label: `key${i + 1}` }).id);
  return { pool, ids, clock: c, store };
}

describe("reset parsing", () => {
  it("parses epoch seconds, epoch ms and ISO strings to ms", () => {
    expect(parseResetTimestamp(1_800_000_000)).toBe(1_800_000_000_000);
    expect(parseResetTimestamp(1_800_000_000_123)).toBe(1_800_000_000_123);
    expect(parseResetTimestamp("1800000000")).toBe(1_800_000_000_000);
    expect(parseResetTimestamp("2027-01-01T00:00:00Z")).toBe(Date.parse("2027-01-01T00:00:00Z"));
    expect(parseResetTimestamp("")).toBeUndefined();
    expect(parseResetTimestamp(-5)).toBeUndefined();
    expect(parseResetTimestamp("not a date")).toBeUndefined();
    expect(parseResetTimestamp({})).toBeUndefined();
  });

  it("extracts relative retry delays from messages", () => {
    expect(extractRetryDelayMs('quotaResetDelay: "1500ms"')).toBe(1500);
    expect(extractRetryDelayMs("quotaResetDelay 3s")).toBe(3000);
    expect(extractRetryDelayMs("Please retry after 30 seconds")).toBe(30_000);
    expect(extractRetryDelayMs("Usage limit. Resets in 4hr 5min")).toBe((4 * 3600 + 5 * 60) * 1000);
    expect(extractRetryDelayMs("resets in 2hr")).toBe(2 * 3600 * 1000);
    expect(extractRetryDelayMs("resets in 15min")).toBe(15 * 60 * 1000);
    expect(extractRetryDelayMs("nothing useful")).toBeUndefined();
  });

  it("normalizes error context, preferring absolute reset over message hints", () => {
    const now = 1_000_000;
    expect(normalizeCredentialError({ reason: " rate_limit ", message: "retry after 10s" }, now)).toEqual({
      reason: "rate_limit",
      message: "retry after 10s",
      resetAt: now + 10_000,
    });
    expect(normalizeCredentialError({ resets_at: 1_800_000_000, message: "retry after 10s" }, now).resetAt).toBe(
      1_800_000_000_000,
    );
    expect(normalizeCredentialError(undefined, now)).toEqual({});
  });
});

describe("CredentialPool rotation", () => {
  it("fill_first sticks to the highest-priority key until it is exhausted", () => {
    const { pool } = makePool();
    expect(pool.select()?.id).toBe("k1");
    expect(pool.select()?.id).toBe("k1");
    const next = pool.markExhaustedAndRotate({ statusCode: 429 });
    expect(next?.id).toBe("k2");
    expect(pool.select()?.id).toBe("k2");
  });

  it("429 cools down for an hour, 401 for five minutes, then recovers", () => {
    const { pool, clock: c } = makePool("fill_first", ["sk-one-0000000001", "sk-two-0000000002"]);
    pool.select();
    pool.markExhaustedAndRotate({ credentialId: "k1", statusCode: 429 });
    pool.markExhaustedAndRotate({ credentialId: "k2", statusCode: 401 });
    expect(pool.select()).toBeUndefined();
    expect(pool.nextRecoveryAt()).toBe(c.now() + EXHAUSTED_TTL_401_MS);
    c.advance(EXHAUSTED_TTL_401_MS);
    expect(pool.select()?.id).toBe("k2");
    expect(pool.get("k2")?.lastStatus).toBeUndefined();
    expect(pool.get("k1")?.lastStatus).toBe("exhausted");
    c.advance(EXHAUSTED_TTL_429_MS);
    expect(pool.select()?.id).toBe("k1");
  });

  it("provider reset time overrides the default TTL", () => {
    const { pool, clock: c } = makePool("fill_first", ["sk-only-key-00001"]);
    pool.markExhaustedAndRotate({ credentialId: "k1", statusCode: 429, errorContext: { message: "retry after 20s" } });
    expect(pool.nextRecoveryAt()).toBe(c.now() + 20_000);
    c.advance(20_000);
    expect(pool.select()?.id).toBe("k1");
  });

  it("terminal 401 reasons mark the key dead and it never recovers on a timer", () => {
    const { pool, clock: c } = makePool("fill_first", ["sk-only-key-00001"]);
    const events: string[] = [];
    const p = new CredentialPool("x", pool.entries(), { now: c.now, onEvent: (e) => events.push(e.type) });
    expect(p.markExhaustedAndRotate({ credentialId: "k1", statusCode: 401, errorContext: { reason: "token_revoked" } })).toBeUndefined();
    expect(p.get("k1")?.lastStatus).toBe("dead");
    expect(p.nextRecoveryAt()).toBeUndefined();
    c.advance(EXHAUSTED_TTL_429_MS * 5);
    expect(p.select()).toBeUndefined();
    expect(events).toEqual(["dead", "rotated"]);
    // a 429 with the same reason string is not terminal
    const q = new CredentialPool("y", pool.entries(), { now: c.now });
    q.markExhaustedAndRotate({ credentialId: "k1", statusCode: 429, errorContext: { reason: "token_revoked" } });
    expect(q.get("k1")?.lastStatus).toBe("exhausted");
  });

  it("prunes manual dead keys after 24h but keeps non-manual ones", () => {
    const c = clock();
    const pool = new CredentialPool("p", [], { now: c.now });
    pool.addEntry({ id: "m", source: "manual", secret: "sk-manual-000001" });
    pool.addEntry({ id: "e", source: "env:KEY", secret: "sk-env-00000002" });
    for (const id of ["m", "e"]) {
      pool.markExhaustedAndRotate({ credentialId: id, statusCode: 401, errorContext: { reason: "invalid_grant" } });
    }
    c.advance(DEAD_MANUAL_PRUNE_TTL_MS + 1);
    expect(pool.select()).toBeUndefined();
    expect(pool.entries().map((e) => e.id)).toEqual(["e"]);
  });

  it("marks the exact failing key via secretHint even when another is current", () => {
    const { pool } = makePool();
    pool.select(); // k1 current
    pool.markExhaustedAndRotate({ secretHint: "sk-ant-key-cccc3333", statusCode: 402 });
    expect(pool.get("k3")?.lastStatus).toBe("exhausted");
    expect(pool.get("k1")?.lastStatus).toBeUndefined();
    // unknown hint marks nothing
    expect(pool.markExhaustedAndRotate({ secretHint: "nope", statusCode: 429 })).toBeUndefined();
    expect(pool.get("k1")?.lastStatus).toBeUndefined();
  });

  it("round_robin cycles and renumbers priorities", () => {
    const { pool } = makePool("round_robin");
    expect([pool.select()?.id, pool.select()?.id, pool.select()?.id, pool.select()?.id]).toEqual(["k1", "k2", "k3", "k1"]);
    expect(pool.entries().map((e) => e.priority)).toEqual([0, 1, 2]);
  });

  it("least_used spreads requests evenly", () => {
    const { pool } = makePool("least_used");
    const picks = Array.from({ length: 6 }, () => pool.select()?.id);
    expect(picks.filter((id) => id === "k1")).toHaveLength(2);
    expect(picks.filter((id) => id === "k2")).toHaveLength(2);
    expect(picks.filter((id) => id === "k3")).toHaveLength(2);
  });

  it("random uses the injected generator", () => {
    const pool = new CredentialPool("p", [], { strategy: "random", random: () => 0.99 });
    pool.addEntry({ id: "a", source: "manual", secret: "sk-aaaaaaaaaaaa" });
    pool.addEntry({ id: "b", source: "manual", secret: "sk-bbbbbbbbbbbb" });
    expect(pool.select()?.id).toBe("b");
  });

  it("rejects unknown strategies", () => {
    expect(() => new CredentialPool("p", [], { strategy: "bogus" as PoolStrategy })).toThrow(/Unknown/);
  });
});

describe("leases", () => {
  it("spreads concurrent leases, then hands out the least-leased at the cap", () => {
    const { pool } = makePool("fill_first", ["sk-one-0000000001", "sk-two-0000000002"]);
    const a = pool.acquireLease();
    const b = pool.acquireLease();
    expect(new Set([a, b])).toEqual(new Set(["k1", "k2"]));
    const c = pool.acquireLease();
    expect(c).toBe("k1");
    expect(pool.activeLeases("k1")).toBe(2);
    pool.releaseLease("k1");
    pool.releaseLease("k1");
    expect(pool.activeLeases("k1")).toBe(0);
    expect(pool.acquireLease("missing")).toBeUndefined();
  });
});

describe("management", () => {
  it("adds, resolves, removes and resets", () => {
    const { pool } = makePool();
    expect(() => pool.addEntry({ source: "manual", secret: "sk-ant-key-aaaa1111" })).toThrow(/already/);
    expect(() => pool.addEntry({ source: "manual", secret: "  " })).toThrow(/non-empty/);
    expect(pool.resolveTarget("KEY2")).toMatchObject({ index: 2 });
    expect(pool.resolveTarget("k3")).toMatchObject({ index: 3 });
    expect(pool.resolveTarget("1")).toMatchObject({ index: 1 });
    expect(pool.resolveTarget("9")).toEqual({ error: "No credential #9." });
    expect(pool.resolveTarget("")).toEqual({ error: "No credential target provided." });
    pool.markExhaustedAndRotate({ credentialId: "k1", statusCode: 429 });
    pool.markExhaustedAndRotate({ credentialId: "k2", statusCode: 429 });
    expect(pool.resetStatuses()).toBe(2);
    expect(pool.resetStatuses()).toBe(0);
    expect(pool.removeIndex(1)?.id).toBe("k1");
    expect(pool.entries().map((e) => [e.id, e.priority])).toEqual([
      ["k2", 0],
      ["k3", 1],
    ]);
    expect(pool.removeIndex(5)).toBeUndefined();
  });

  it("flags ambiguous labels", () => {
    const pool = new CredentialPool("p", []);
    pool.addEntry({ source: "manual", secret: "sk-aaaaaaaaaaaa", label: "work" });
    pool.addEntry({ source: "manual", secret: "sk-bbbbbbbbbbbb", label: "Work" });
    expect(pool.resolveTarget("work")).toEqual({ error: expect.stringMatching(/Ambiguous/) });
  });

  it("describe() never leaks secrets and reports availability", () => {
    const { pool, clock: c } = makePool();
    pool.markExhaustedAndRotate({ credentialId: "k1", statusCode: 429 });
    const described = pool.describe();
    for (const secret of ["sk-ant-key-aaaa1111", "sk-ant-key-bbbb2222"]) {
      expect(JSON.stringify(described)).not.toContain(secret);
    }
    expect(described[0]).toMatchObject({ status: "exhausted", available: false, availableAt: c.now() + EXHAUSTED_TTL_429_MS, lastErrorCode: 429 });
    expect(described[1]).toMatchObject({ status: "ok", available: true });
    expect(fingerprintSecret("sk-ant-key-aaaa1111")).toMatch(/^sk-…1111#[0-9a-f]{6}$/);
    expect(fingerprintSecret("short")).toMatch(/^#[0-9a-f]{6}$/);
  });
});

describe("seedFromEnv", () => {
  it("reads base and numbered vars, updates changed secrets, prunes vanished vars", () => {
    const pool = new CredentialPool("anthropic", []);
    pool.addEntry({ id: "manual", source: "manual", secret: "sk-manual-xxxxxx" });
    expect(
      pool.seedFromEnv({ ANTHROPIC_API_KEY: "sk-env-1111111111", ANTHROPIC_API_KEY_2: " sk-env-2222222222 ", ANTHROPIC_API_KEY_3: "" }, [
        "ANTHROPIC_API_KEY",
      ]),
    ).toBe(true);
    expect(pool.entries().map((e) => e.label)).toEqual(["anthropic-1", "ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY_2"]);
    expect(pool.entries()[2]!.secret).toBe("sk-env-2222222222");
    // no-op when unchanged
    expect(pool.seedFromEnv({ ANTHROPIC_API_KEY: "sk-env-1111111111", ANTHROPIC_API_KEY_2: "sk-env-2222222222" }, ["ANTHROPIC_API_KEY"])).toBe(false);
    // rotate secret clears status; removing _2 prunes it
    const envEntry = pool.entries()[1]!;
    pool.markExhaustedAndRotate({ credentialId: envEntry.id, statusCode: 429 });
    expect(pool.seedFromEnv({ ANTHROPIC_API_KEY: "sk-env-NEW-111111" }, ["ANTHROPIC_API_KEY"])).toBe(true);
    const after = pool.entries();
    expect(after.map((e) => e.source)).toEqual(["manual", "env:ANTHROPIC_API_KEY"]);
    expect(after[1]).toMatchObject({ id: envEntry.id, secret: "sk-env-NEW-111111", priority: 1 });
    expect(after[1]!.lastStatus).toBeUndefined();
  });

  it("skips env values already present as manual keys", () => {
    const pool = new CredentialPool("p", []);
    pool.addEntry({ source: "manual", secret: "sk-dup-000000001" });
    expect(pool.seedFromEnv({ KEY: "sk-dup-000000001" }, ["KEY"])).toBe(false);
    expect(pool.entries()).toHaveLength(1);
  });
});

describe("persistence", () => {
  it("persists state changes and reloads them", async () => {
    const { pool, store } = makePool();
    pool.markExhaustedAndRotate({ credentialId: "k1", statusCode: 429 });
    await pool.flush();
    const reloaded = await loadCredentialPool("anthropic", { store });
    expect(reloaded.get("k1")?.lastStatus).toBe("exhausted");
    expect(reloaded.entries()).toHaveLength(3);
  });

  it("file store writes 0600 JSON per provider and ignores malformed entries", async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "cred-pool-"));
    const file = path.join(dir, "pools.json");
    const store = new FileCredentialPoolStore(file);
    const a = new CredentialPool("anthropic", [], { store });
    a.addEntry({ id: "a1", source: "manual", secret: "sk-aaaaaaaaaaaa" });
    const b = new CredentialPool("openai", [], { store });
    b.addEntry({ id: "b1", source: "manual", secret: "sk-bbbbbbbbbbbb" });
    await Promise.all([a.flush(), b.flush()]);
    expect(fs.statSync(file).mode & 0o777).toBe(0o600);
    expect((await store.load("anthropic")).map((e) => e.id)).toEqual(["a1"]);
    expect((await store.load("openai")).map((e) => e.id)).toEqual(["b1"]);
    const raw = JSON.parse(fs.readFileSync(file, "utf8"));
    raw.pools.anthropic.push({ id: 5 }, null, { id: "x", secret: "", priority: 1, source: "manual" });
    fs.writeFileSync(file, JSON.stringify(raw));
    expect((await store.load("anthropic")).map((e) => e.id)).toEqual(["a1"]);
    expect(await new FileCredentialPoolStore(path.join(dir, "missing.json")).load("x")).toEqual([]);
  });

  it("flush surfaces store failures", async () => {
    const pool = new CredentialPool("p", [], {
      store: { load: async () => [], save: async () => Promise.reject(new Error("disk full")) },
    });
    pool.addEntry({ source: "manual", secret: "sk-aaaaaaaaaaaa" });
    await expect(pool.flush()).rejects.toThrow("disk full");
    await expect(pool.flush()).resolves.toBeUndefined();
  });
});

describe("runWithCredential", () => {
  function httpError(status: number, message = "err", code?: string) {
    return Object.assign(new Error(message), { status, error: { error: { message, ...(code ? { code } : {}) } } });
  }

  it("rotates past quota failures and returns the first success", async () => {
    const { pool } = makePool();
    const tried: string[] = [];
    const result = await runWithCredential(pool, async (cred) => {
      tried.push(cred.id);
      if (cred.id !== "k3") throw httpError(cred.id === "k1" ? 429 : 402);
      return "ok";
    });
    expect(result).toBe("ok");
    expect(tried).toEqual(["k1", "k2", "k3"]);
    expect(pool.get("k1")?.lastErrorCode).toBe(429);
    expect(pool.get("k2")?.lastErrorCode).toBe(402);
    expect(pool.activeLeases("k1") + pool.activeLeases("k2") + pool.activeLeases("k3")).toBe(0);
  });

  it("rethrows non-rotatable errors without marking the key", async () => {
    const { pool } = makePool();
    await expect(
      runWithCredential(pool, async () => {
        throw httpError(500, "boom");
      }),
    ).rejects.toThrow("boom");
    expect(pool.get("k1")?.lastStatus).toBeUndefined();
    await expect(
      runWithCredential(pool, async () => {
        throw new Error("network");
      }),
    ).rejects.toThrow("network");
  });

  it("throws CredentialPoolExhaustedError with retryAt when every key is spent", async () => {
    const { pool, clock: c } = makePool("fill_first", ["sk-one-0000000001", "sk-two-0000000002"]);
    const error = await runWithCredential(pool, async () => {
      throw httpError(429, "Rate limited, retry after 90 seconds");
    }).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(CredentialPoolExhaustedError);
    expect((error as CredentialPoolExhaustedError).retryAt).toBe(c.now() + 90_000);
    await expect(runWithCredential(pool, async () => "never")).rejects.toBeInstanceOf(CredentialPoolExhaustedError);
  });

  it("default classifier reads status and OAuth reason", () => {
    expect(defaultClassifyCredentialFailure(httpError(401, "revoked", "token_revoked"))).toEqual({
      statusCode: 401,
      errorContext: { reason: "token_revoked", message: "revoked" },
    });
    expect(defaultClassifyCredentialFailure({ response: { status: 429 } })).toEqual({ statusCode: 429, errorContext: {} });
    expect(defaultClassifyCredentialFailure(new Error("x"))).toBeUndefined();
    expect(defaultClassifyCredentialFailure(null)).toBeUndefined();
  });
});
