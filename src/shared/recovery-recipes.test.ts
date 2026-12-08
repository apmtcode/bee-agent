import { describe, expect, it, vi } from "vitest";

import { classifyApiError, type ClassifiedError } from "./error-classifier.js";
import {
  RECOVERY_SCENARIOS,
  RecoveryEngine,
  recipeFor,
  scenarioFromClassifiedError,
  type RecoveryEvent,
  type StepExecutors,
} from "./recovery-recipes.js";

const okAll: StepExecutors = {
  retry_after: () => ({ ok: true }),
  compress_context: () => ({ ok: true }),
  rotate_credential: () => ({ ok: true }),
  sanitize_tool_schemas: () => ({ ok: true }),
  fallback_model: () => ({ ok: true }),
  retry_mcp_handshake: () => ({ ok: true }),
  restart_plugin: () => ({ ok: true }),
  rebase_branch: () => ({ ok: true }),
  clean_build: () => ({ ok: true }),
  reread_file: () => ({ ok: true }),
  restart_worker: () => ({ ok: true }),
};

function classified(partial: Partial<ClassifiedError> & Pick<ClassifiedError, "reason">): ClassifiedError {
  return {
    message: "",
    retryable: false,
    shouldCompress: false,
    shouldRotateCredential: false,
    shouldFallback: false,
    ...partial,
  };
}

describe("recipeFor", () => {
  it("has a non-empty recipe with >=1 attempt for every scenario", () => {
    for (const scenario of RECOVERY_SCENARIOS) {
      const recipe = recipeFor(scenario);
      expect(recipe.scenario).toBe(scenario);
      expect(recipe.steps.length).toBeGreaterThan(0);
      expect(recipe.maxAttempts).toBeGreaterThanOrEqual(1);
    }
  });

  it("uses and clamps the server retry delay", () => {
    expect(recipeFor("tool_timeout", { retryAfterMs: 7_500 }).steps[0]).toEqual({ kind: "retry_after", delayMs: 7_500 });
    expect(recipeFor("tool_timeout", { retryAfterMs: 10_000_000 }).steps[0]).toEqual({ kind: "retry_after", delayMs: 120_000 });
    expect(recipeFor("tool_timeout", { retryAfterMs: -1 }).steps[0]).toEqual({ kind: "retry_after", delayMs: 2_000 });
  });

  it("threads plugin name and path hints", () => {
    expect(recipeFor("partial_plugin_startup", { pluginName: "mcp-git" }).steps[0]).toEqual({ kind: "restart_plugin", name: "mcp-git" });
    expect(recipeFor("stale_read", { path: "a.ts" }).steps[0]).toEqual({ kind: "reread_file", path: "a.ts" });
  });

  it("allows schema rejection exactly one retry", () => {
    expect(recipeFor("schema_rejection").maxAttempts).toBe(1);
  });
});

describe("RecoveryEngine", () => {
  it("recovers, emits attempted+succeeded, and records a ledger entry", async () => {
    const events: RecoveryEvent[] = [];
    const engine = new RecoveryEngine({ executors: okAll, now: () => 1_000, onEvent: (e) => events.push(e) });
    const result = await engine.attempt("compile_red");
    expect(result).toEqual({ kind: "recovered", stepsTaken: 1 });
    expect(events.map((e) => e.type)).toEqual(["recovery_attempted", "recovery_succeeded"]);
    expect(engine.events()).toHaveLength(2);
    const entry = engine.ledgerEntry("compile_red");
    expect(entry?.state).toBe("succeeded");
    expect(entry?.attemptCount).toBe(1);
    expect(entry?.attemptsRemaining).toBe(0);
    expect(entry?.commandResults[0]?.status).toBe("succeeded");
  });

  it("escalates once the attempt budget is spent", async () => {
    const engine = new RecoveryEngine({ executors: okAll });
    await engine.attempt("compile_red");
    const second = await engine.attempt("compile_red");
    expect(second).toEqual({
      kind: "escalation_required",
      reason: "max recovery attempts (1) exceeded for compile_red",
      policy: "alert_human",
    });
    expect(engine.statusReport("compile_red")).toMatchObject({
      attempted: true,
      state: "exhausted",
      attemptCount: 1,
      attemptsRemaining: 0,
      escalationReason: "max recovery attempts (1) exceeded for compile_red",
    });
    expect(engine.events().at(-1)?.type).toBe("escalated");
  });

  it("reports partial recovery when a later step fails", async () => {
    const engine = new RecoveryEngine({
      executors: { ...okAll, clean_build: () => ({ ok: false, detail: "tsc exited 2" }) },
    });
    const result = await engine.attempt("stale_branch");
    expect(result.kind).toBe("partial_recovery");
    if (result.kind !== "partial_recovery") throw new Error("unreachable");
    expect(result.recovered).toEqual([{ kind: "rebase_branch" }]);
    expect(result.remaining).toEqual([{ kind: "clean_build" }]);
    expect(result.reason).toContain("tsc exited 2");
    const entry = engine.ledgerEntry("stale_branch");
    expect(entry?.state).toBe("failed");
    expect(entry?.lastFailureSummary).toMatch(/^1 step\(s\) remaining/);
    expect(engine.events().map((e) => e.type)).toEqual(["recovery_attempted", "recovery_failed"]);
  });

  it("escalates immediately when the first step fails, including thrown errors", async () => {
    const engine = new RecoveryEngine({
      executors: {
        ...okAll,
        rotate_credential: () => {
          throw new Error("pool exhausted");
        },
      },
    });
    const result = await engine.attempt("credential_rejected");
    expect(result).toMatchObject({ kind: "escalation_required", policy: "alert_human" });
    if (result.kind !== "escalation_required") throw new Error("unreachable");
    expect(result.reason).toContain("pool exhausted");
    expect(engine.statusReport("credential_rejected").escalationReason).toContain("pool exhausted");
  });

  it("never pretends to recover when no executor is registered", async () => {
    const engine = new RecoveryEngine();
    const result = await engine.attempt("compile_red");
    expect(result.kind).toBe("escalation_required");
    if (result.kind !== "escalation_required") throw new Error("unreachable");
    expect(result.reason).toContain("no executor for clean_build");
  });

  it("passes the triggering error and attempt number to executors", async () => {
    const seen: unknown[] = [];
    const engine = new RecoveryEngine({
      executors: {
        compress_context: (_step, ctx) => {
          seen.push([ctx.scenario, ctx.attempt, ctx.error?.reason]);
        },
      },
    });
    const error = classified({ reason: "context_overflow" });
    await engine.attempt("context_overflow", { error });
    await engine.attempt("context_overflow", { error });
    expect(seen).toEqual([
      ["context_overflow", 1, "context_overflow"],
      ["context_overflow", 2, "context_overflow"],
    ]);
    expect((await engine.attempt("context_overflow")).kind).toBe("escalation_required");
  });

  it("decays the attempt budget after attemptWindowMs", async () => {
    let t = 0;
    const engine = new RecoveryEngine({ executors: okAll, attemptWindowMs: 60_000, now: () => t });
    await engine.attempt("compile_red");
    t = 30_000;
    expect((await engine.attempt("compile_red")).kind).toBe("escalation_required");
    t = 30_000 + 60_000;
    expect(await engine.attempt("compile_red")).toEqual({ kind: "recovered", stepsTaken: 1 });
    expect(engine.attemptCount("compile_red")).toBe(1);
  });

  it("without a window keeps claw semantics (no decay)", async () => {
    let t = 0;
    const engine = new RecoveryEngine({ executors: okAll, now: () => t });
    await engine.attempt("compile_red");
    t = 10 ** 12;
    expect((await engine.attempt("compile_red")).kind).toBe("escalation_required");
  });

  it("coalesces concurrent attempts for the same scenario", async () => {
    let release!: () => void;
    const gate = new Promise<void>((r) => (release = r));
    const executor = vi.fn(async () => {
      await gate;
      return { ok: true as const };
    });
    const engine = new RecoveryEngine({ executors: { clean_build: executor } });
    const a = engine.attempt("compile_red");
    const b = engine.attempt("compile_red");
    release();
    const [ra, rb] = await Promise.all([a, b]);
    expect(ra).toEqual(rb);
    expect(executor).toHaveBeenCalledTimes(1);
    expect(engine.attemptCount("compile_red")).toBe(1);
  });

  it("supports recipe overrides and validates them", async () => {
    const engine = new RecoveryEngine({
      executors: okAll,
      recipes: { compile_red: { scenario: "compile_red", steps: [{ kind: "clean_build" }], maxAttempts: 3, escalationPolicy: "abort" } },
    });
    for (let i = 0; i < 3; i += 1) expect((await engine.attempt("compile_red")).kind).toBe("recovered");
    expect(await engine.attempt("compile_red")).toMatchObject({ kind: "escalation_required", policy: "abort" });
    expect(
      () =>
        new RecoveryEngine({
          recipes: { compile_red: { scenario: "compile_red", steps: [], maxAttempts: 0, escalationPolicy: "abort" } },
        }),
    ).toThrow(RangeError);
    expect(() => new RecoveryEngine({ attemptWindowMs: 0 })).toThrow(RangeError);
  });

  it("reset clears a scenario and unattempted scenarios report attempted=false", async () => {
    const engine = new RecoveryEngine({ executors: okAll });
    await engine.attempt("compile_red");
    await engine.attempt("stale_read");
    expect(engine.ledgerEntries().map((e) => e.recipeId)).toEqual(["compile_red", "stale_read"]);
    engine.reset("compile_red");
    expect(engine.statusReport("compile_red")).toEqual({ scenario: "compile_red", attempted: false, attemptCount: 0 });
    engine.reset();
    expect(engine.ledgerEntries()).toEqual([]);
  });

  it("ledger snapshots are copies and listener errors are swallowed", async () => {
    const engine = new RecoveryEngine({
      executors: okAll,
      onEvent: () => {
        throw new Error("listener broke");
      },
    });
    await engine.attempt("compile_red");
    const snap = engine.ledgerEntry("compile_red");
    if (snap) snap.attemptCount = 99;
    expect(engine.attemptCount("compile_red")).toBe(1);
  });

  it("caps the in-memory event log", async () => {
    const engine = new RecoveryEngine({ executors: okAll, maxEvents: 3 });
    for (let i = 0; i < 4; i += 1) {
      engine.reset();
      await engine.attempt("compile_red");
    }
    expect(engine.events()).toHaveLength(3);
  });
});

describe("scenarioFromClassifiedError", () => {
  it("maps provider reasons to scenarios with retry hints", () => {
    expect(scenarioFromClassifiedError(classified({ reason: "rate_limit", retryAfterMs: 3_000 }))).toEqual({
      scenario: "rate_limited",
      hints: { retryAfterMs: 3_000 },
    });
    expect(scenarioFromClassifiedError(classified({ reason: "overloaded" }))?.scenario).toBe("rate_limited");
    expect(scenarioFromClassifiedError(classified({ reason: "server_error" }))?.scenario).toBe("provider_failure");
    expect(scenarioFromClassifiedError(classified({ reason: "context_overflow" }))?.scenario).toBe("context_overflow");
    expect(scenarioFromClassifiedError(classified({ reason: "payload_too_large" }))?.scenario).toBe("context_overflow");
    expect(scenarioFromClassifiedError(classified({ reason: "auth" }))?.scenario).toBe("credential_rejected");
    expect(scenarioFromClassifiedError(classified({ reason: "timeout" }))?.scenario).toBe("tool_timeout");
  });

  it("only treats format errors as schema rejections when they mention schemas", () => {
    expect(
      scenarioFromClassifiedError(classified({ reason: "format_error", message: "tools.0.input_schema: invalid" }))?.scenario,
    ).toBe("schema_rejection");
    expect(scenarioFromClassifiedError(classified({ reason: "format_error", message: "messages: roles must alternate" }))).toBeUndefined();
  });

  it("leaves unrecoverable reasons alone", () => {
    for (const reason of ["auth_permanent", "content_policy_blocked", "provider_policy_blocked", "aborted", "unknown"] as const) {
      expect(scenarioFromClassifiedError(classified({ reason }))).toBeUndefined();
    }
  });

  it("works end to end with classifyApiError + attemptForError", async () => {
    const error = classifyApiError({ status: 429, message: "rate limit exceeded", headers: { "retry-after": "4" } });
    const delays: number[] = [];
    const engine = new RecoveryEngine({
      executors: {
        rotate_credential: () => ({ ok: true }),
        retry_after: (step) => {
          delays.push(step.delayMs);
        },
      },
    });
    const outcome = await engine.attemptForError(error);
    expect(outcome?.scenario).toBe("rate_limited");
    expect(outcome?.result).toEqual({ kind: "recovered", stepsTaken: 2 });
    expect(delays).toHaveLength(1);
    expect(await engine.attemptForError(classified({ reason: "aborted" }))).toBeUndefined();
  });
});
