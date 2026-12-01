import { describe, expect, it } from "vitest";
import {
  appendToolGuardGuidance,
  canonicalJson,
  classifyToolFailure,
  decisionAllowsExecution,
  decisionShouldHalt,
  fileMutationResultLanded,
  IterationBudget,
  ToolCallGuardrailController,
  toolCallSignature,
  toolGuardrailConfigFrom,
  toolGuardSyntheticResult,
} from "./tool-guardrails.js";

const ERR = JSON.stringify({ error: "ENOENT: no such file" });

describe("canonicalJson / toolCallSignature", () => {
  it("is key-order independent at every depth", () => {
    expect(canonicalJson({ b: 1, a: { d: 2, c: [{ y: 1, x: 2 }] } })).toBe(
      canonicalJson({ a: { c: [{ x: 2, y: 1 }], d: 2 }, b: 1 }),
    );
    expect(toolCallSignature("Read", { path: "/a", limit: 5 })).toEqual(
      toolCallSignature("Read", { limit: 5, path: "/a" }),
    );
  });

  it("hashes args so raw values never appear and survives cycles", () => {
    const sig = toolCallSignature("Bash", { command: "echo sekret" });
    expect(sig.argsHash).toMatch(/^[0-9a-f]{64}$/);
    expect(JSON.stringify(sig)).not.toContain("sekret");
    const cyclic: Record<string, unknown> = { a: 1 };
    cyclic.self = cyclic;
    expect(() => toolCallSignature("x", cyclic)).not.toThrow();
    expect(toolCallSignature("x", null)).toEqual(toolCallSignature("x", {}));
  });
});

describe("classifyToolFailure", () => {
  it("detects error payloads, terminal exit codes, and memory-full", () => {
    expect(classifyToolFailure("read_file", ERR)).toEqual([true, " [error]"]);
    expect(classifyToolFailure("read_file", "Error: boom")[0]).toBe(true);
    expect(classifyToolFailure("terminal", JSON.stringify({ exit_code: 2 }))).toEqual([true, " [exit 2]"]);
    expect(classifyToolFailure("terminal", JSON.stringify({ exit_code: 0 }))[0]).toBe(false);
    expect(classifyToolFailure("Bash", JSON.stringify({ exitCode: 1 }))[0]).toBe(true);
    expect(
      classifyToolFailure("memory", JSON.stringify({ success: false, error: "would exceed the limit" })),
    ).toEqual([true, " [full]"]);
    expect(classifyToolFailure("read_file", "hello world")[0]).toBe(false);
    expect(classifyToolFailure("read_file", undefined)[0]).toBe(false);
  });

  it("treats landed file mutations as success even if content mentions errors", () => {
    const landed = JSON.stringify({ bytes_written: 10, note: '"error" handling added' });
    expect(fileMutationResultLanded("write_file", landed)).toBe(true);
    expect(classifyToolFailure("write_file", landed)[0]).toBe(false);
    expect(fileMutationResultLanded("patch", JSON.stringify({ success: true }))).toBe(true);
    expect(fileMutationResultLanded("patch", JSON.stringify({ success: true, error: "x" }))).toBe(false);
  });
});

describe("ToolCallGuardrailController", () => {
  it("warns on repeated exact failures but never blocks by default", () => {
    const c = new ToolCallGuardrailController();
    const args = { path: "/missing" };
    expect(c.afterCall("read_file", args, ERR).action).toBe("allow");
    const second = c.afterCall("read_file", args, ERR);
    expect(second.action).toBe("warn");
    expect(second.code).toBe("repeated_exact_failure_warning");
    for (let i = 0; i < 10; i++) c.afterCall("read_file", args, ERR);
    const before = c.beforeCall("read_file", args);
    expect(before.action).toBe("allow");
    expect(c.haltDecision).toBeUndefined();
  });

  it("blocks identical failing calls once hard stops are enabled", () => {
    const c = new ToolCallGuardrailController({ hardStopEnabled: true, exactFailureBlockAfter: 3 });
    const args = { command: "make" };
    for (let i = 0; i < 3; i++) {
      expect(decisionAllowsExecution(c.beforeCall("Edit", args))).toBe(true);
      c.afterCall("Edit", args, "x", { failed: true });
    }
    const blocked = c.beforeCall("Edit", args);
    expect(blocked.action).toBe("block");
    expect(blocked.code).toBe("repeated_exact_failure_block");
    expect(decisionShouldHalt(blocked)).toBe(true);
    expect(c.haltDecision).toBe(blocked);
    // different args are still allowed
    expect(c.beforeCall("Edit", { command: "make test" }).action).toBe("allow");
  });

  it("warns with a recovery hint on same-tool failures with varying args, then halts", () => {
    const c = new ToolCallGuardrailController({ hardStopEnabled: true, sameToolFailureHaltAfter: 4 });
    const d1 = c.afterCall("terminal", { cmd: "a" }, "", { failed: true });
    const d2 = c.afterCall("terminal", { cmd: "b" }, "", { failed: true });
    expect([d1.action, d2.action]).toEqual(["allow", "allow"]);
    const d3 = c.afterCall("terminal", { cmd: "c" }, "", { failed: true });
    expect(d3.code).toBe("same_tool_failure_warning");
    expect(d3.message).toContain("pwd && ls -la");
    const d4 = c.afterCall("terminal", { cmd: "d" }, "", { failed: true });
    expect(d4.action).toBe("halt");
    expect(c.haltDecision?.code).toBe("same_tool_failure_halt");
  });

  it("a success resets failure counters for that signature and tool", () => {
    const c = new ToolCallGuardrailController();
    const args = { q: 1 };
    c.afterCall("Bash", args, "", { failed: true });
    c.afterCall("Bash", args, "ok", { failed: false });
    expect(c.afterCall("Bash", args, "", { failed: true }).action).toBe("allow");
  });

  it("detects idempotent no-progress only for read-only tools with identical results", () => {
    const c = new ToolCallGuardrailController({ hardStopEnabled: true, noProgressBlockAfter: 3 });
    const args = { pattern: "foo" };
    // JSON results compare canonically
    expect(c.afterCall("Grep", args, '{"a":1,"b":2}').action).toBe("allow");
    expect(c.afterCall("Grep", args, '{"b":2,"a":1}').code).toBe("idempotent_no_progress_warning");
    // a changed result resets the streak
    expect(c.afterCall("Grep", args, "different").action).toBe("allow");
    c.afterCall("Grep", args, "different");
    c.afterCall("Grep", args, "different");
    expect(c.beforeCall("Grep", args).code).toBe("idempotent_no_progress_block");

    // mutating tools never accumulate no-progress
    const m = new ToolCallGuardrailController({ hardStopEnabled: true, noProgressBlockAfter: 2 });
    for (let i = 0; i < 5; i++) expect(m.afterCall("Write", { p: 1 }, "same").action).toBe("allow");
    expect(m.beforeCall("Write", { p: 1 }).action).toBe("allow");
  });

  it("resetForTurn clears all state", () => {
    const c = new ToolCallGuardrailController({ hardStopEnabled: true, exactFailureBlockAfter: 1 });
    c.afterCall("Read", { a: 1 }, ERR);
    expect(c.beforeCall("Read", { a: 1 }).action).toBe("block");
    c.resetForTurn();
    expect(c.haltDecision).toBeUndefined();
    expect(c.beforeCall("Read", { a: 1 }).action).toBe("allow");
  });
});

describe("result shaping", () => {
  it("builds synthetic block results and appends guidance only for warn/halt", () => {
    const c = new ToolCallGuardrailController({ hardStopEnabled: true, exactFailureBlockAfter: 1 });
    c.afterCall("Read", { path: "/secret-path" }, ERR);
    const blocked = c.beforeCall("Read", { path: "/secret-path" });
    const synthetic = JSON.parse(toolGuardSyntheticResult(blocked));
    expect(synthetic.error).toContain("Blocked Read");
    expect(synthetic.guardrail.signature.args_hash).toMatch(/^[0-9a-f]{64}$/);
    expect(JSON.stringify(synthetic)).not.toContain("/secret-path");

    const warn = new ToolCallGuardrailController().afterCall("Grep", {}, "x");
    expect(appendToolGuardGuidance("out", warn)).toBe("out");
    const c2 = new ToolCallGuardrailController();
    c2.afterCall("Grep", {}, "x");
    const w = c2.afterCall("Grep", {}, "x");
    expect(appendToolGuardGuidance("out", w)).toMatch(/^out\n\n\[Tool loop warning: idempotent_no_progress_warning; count=2;/);
    expect(appendToolGuardGuidance(undefined, w).startsWith("\n\n[Tool loop warning")).toBe(true);
  });
});

describe("toolGuardrailConfigFrom", () => {
  it("parses nested and flat keys, falling back on invalid values", () => {
    const cfg = toolGuardrailConfigFrom({
      hardStopEnabled: "yes",
      warningsEnabled: "off",
      warnAfter: { exactFailure: 4 },
      hardStopAfter: { sameToolFailure: "12", idempotentNoProgress: 0 },
      noProgressWarnAfter: -3,
      exactFailureBlockAfter: 7,
    });
    expect(cfg.hardStopEnabled).toBe(true);
    expect(cfg.warningsEnabled).toBe(false);
    expect(cfg.exactFailureWarnAfter).toBe(4);
    expect(cfg.sameToolFailureHaltAfter).toBe(12);
    expect(cfg.noProgressBlockAfter).toBe(5);
    expect(cfg.noProgressWarnAfter).toBe(2);
    expect(cfg.exactFailureBlockAfter).toBe(7);
    expect(toolGuardrailConfigFrom("nope").hardStopEnabled).toBe(false);
  });
});

describe("IterationBudget", () => {
  it("consumes up to the cap, refunds, and never goes negative", () => {
    const b = new IterationBudget(2);
    expect(b.consume()).toBe(true);
    expect(b.consume()).toBe(true);
    expect(b.consume()).toBe(false);
    expect(b.exhausted).toBe(true);
    expect(b.remaining).toBe(0);
    b.refund();
    expect(b.used).toBe(1);
    expect(b.consume()).toBe(true);
    b.refund();
    b.refund();
    b.refund();
    expect(b.used).toBe(0);
    expect(b.remaining).toBe(2);
    expect(() => new IterationBudget(-1)).toThrow(RangeError);
    expect(new IterationBudget(0).consume()).toBe(false);
  });
});
