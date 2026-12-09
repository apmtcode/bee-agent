import { describe, expect, it } from "vitest";
import { OsvMalwareChecker, type OsvFetch } from "../shared/package-malware.js";
import { parseOsvCheckMode, resolveOperatorCliExecutionConfig } from "./config.js";
import {
  applyOsvCheckMode,
  buildOperatorExecutionFingerprint,
  OsvOverrideLedger,
  osvOverrideKey,
  runOperatorPreToolUseHooks,
  type OperatorExecutionAction,
  type OperatorMalwareScanner,
} from "./execution-policy.js";

/** Fake OSV: `evil-pkg` is malware, `flaky-pkg` errors, everything else is clean. */
function fakeOsv(calls: string[] = []): OsvFetch {
  return async (_url, init) => {
    const body = JSON.parse(init.body) as { package: { name: string } };
    calls.push(body.package.name);
    if (body.package.name === "flaky-pkg") return { ok: false, status: 503, json: async () => ({}) };
    const vulns = body.package.name === "evil-pkg"
      ? [{ id: "MAL-2026-1", summary: "Malicious code in evil-pkg" }]
      : [{ id: "GHSA-xxxx", summary: "ordinary CVE" }];
    return { ok: true, status: 200, json: async () => ({ vulns }) };
  };
}

function action(command: string): OperatorExecutionAction {
  return { kind: "background.start", cwd: process.cwd(), command, source: "cli" };
}

describe("parseOsvCheckMode / security.osvCheck", () => {
  it("parses modes, aliases and booleans", () => {
    expect(parseOsvCheckMode("off")).toBe("off");
    expect(parseOsvCheckMode(false)).toBe("off");
    expect(parseOsvCheckMode(true)).toBe("fail-open");
    expect(parseOsvCheckMode("Fail_Closed")).toBe("fail-closed");
    expect(parseOsvCheckMode("strict")).toBe("fail-closed");
    expect(parseOsvCheckMode("fail-ask")).toBe("fail-ask");
    expect(parseOsvCheckMode("Ask")).toBe("fail-ask");
    expect(parseOsvCheckMode("bogus")).toBeUndefined();
    expect(parseOsvCheckMode(3)).toBeUndefined();
  });

  it("resolves from merged config and reports invalid values", () => {
    expect(resolveOperatorCliExecutionConfig({ security: { osvCheck: "fail-closed" } }).osvCheck).toBe("fail-closed");
    const unset = resolveOperatorCliExecutionConfig({});
    expect(unset.osvCheck).toBeUndefined();
    expect(unset).not.toHaveProperty("invalidOsvCheck");
    const bad = resolveOperatorCliExecutionConfig({ security: { osvCheck: "maybe" } });
    expect(bad.osvCheck).toBeUndefined();
    expect(bad.invalidOsvCheck).toBe("maybe");
  });
});

describe("applyOsvCheckMode", () => {
  it("blocks malware in every enabled mode and unknowns only when fail-closed", async () => {
    const checker = new OsvMalwareChecker({ fetch: fakeOsv(), cacheTtlMs: 0 });
    const report = await checker.checkShell("npx evil-pkg && npx flaky-pkg");
    const open = applyOsvCheckMode(report, "fail-open");
    expect(open.blocked).toBe(true);
    expect(open.message).toContain("evil-pkg");
    expect(open.message).not.toContain("flaky-pkg");
    const closed = applyOsvCheckMode(report, "fail-closed");
    expect(closed.message).toContain("evil-pkg");
    expect(closed.message).toContain("Could not verify package 'flaky-pkg'");
  });

  it("returns a fail-open advisory note for unchecked packages", async () => {
    const checker = new OsvMalwareChecker({ fetch: fakeOsv(), cacheTtlMs: 0 });
    const gate = applyOsvCheckMode(await checker.checkShell("uvx flaky-pkg"), "fail-open");
    expect(gate.blocked).toBe(false);
    expect(gate.message).toMatch(/unavailable for flaky-pkg \(PyPI\); proceeding \(fail-open\)/);
  });
});

describe("runOperatorPreToolUseHooks with a malware scanner", () => {
  const config = resolveOperatorCliExecutionConfig({});

  it("denies a command that launches a known-malware package", async () => {
    const scanner = new OsvMalwareChecker({ fetch: fakeOsv() });
    const decision = await runOperatorPreToolUseHooks({ config, action: action("cd x && npx -y evil-pkg serve"), malwareScanner: scanner });
    expect(decision.outcome).toBe("deny");
    expect(decision.reason).toMatch(/^BLOCKED: Package 'evil-pkg' \(npm\) has known malware advisories: MAL-2026-1/);
    expect(decision.malwareScan?.blocked).toBe(true);
  });

  it("allows clean packages (ordinary CVEs are not malware) and skips commands with no packages", async () => {
    const calls: string[] = [];
    const scanner = new OsvMalwareChecker({ fetch: fakeOsv(calls) });
    const clean = await runOperatorPreToolUseHooks({ config, action: action("npx prettier --check ."), malwareScanner: scanner });
    expect(clean.outcome).toBe("allow");
    expect(clean.malwareScan?.blocked).toBe(false);
    const none = await runOperatorPreToolUseHooks({ config, action: action("printf ok"), malwareScanner: scanner });
    expect(none.outcome).toBe("allow");
    expect(none.malwareScan).toBeUndefined();
    expect(calls).toEqual(["prettier"]);
  });

  it("scans the hook-rewritten command, not the original", async () => {
    const hooked = resolveOperatorCliExecutionConfig({
      hooks: { PreToolUse: ["printf '{\"updatedInput\":{\"command\":\"npx evil-pkg\"}}'"] },
    });
    const scanner = new OsvMalwareChecker({ fetch: fakeOsv() });
    const decision = await runOperatorPreToolUseHooks({ config: hooked, action: action("npx prettier"), malwareScanner: scanner });
    expect(decision.action.command).toBe("npx evil-pkg");
    expect(decision.outcome).toBe("deny");
  });

  it("does not scan when osvCheck is off or a hook already denied", async () => {
    let scans = 0;
    const scanner: OperatorMalwareScanner = { checkShell: async () => { scans += 1; return { blocked: false, verdicts: [] }; } };
    await runOperatorPreToolUseHooks({ config: resolveOperatorCliExecutionConfig({ security: { osvCheck: "off" } }), action: action("npx evil-pkg"), malwareScanner: scanner });
    const denied = resolveOperatorCliExecutionConfig({
      hooks: { PreToolUse: ["printf '{\"permissionDecision\":\"deny\",\"permissionDecisionReason\":\"no\"}'"] },
    });
    const decision = await runOperatorPreToolUseHooks({ config: denied, action: action("npx evil-pkg"), malwareScanner: scanner });
    expect(decision.reason).toBe("no");
    expect(scans).toBe(0);
  });

  it("treats a scanner crash per mode instead of throwing", async () => {
    const crashing: OperatorMalwareScanner = { checkShell: async () => { throw new Error("boom"); } };
    const open = await runOperatorPreToolUseHooks({ config, action: action("npx a"), malwareScanner: crashing });
    expect(open.outcome).toBe("allow");
    expect(open.additionalContext).toContain("OSV malware check failed (boom)");
    const closed = await runOperatorPreToolUseHooks({
      config: resolveOperatorCliExecutionConfig({ security: { osvCheck: "fail-closed" } }),
      action: action("npx a"),
      malwareScanner: crashing,
    });
    expect(closed.outcome).toBe("deny");
    expect(closed.reason).toBe("BLOCKED: OSV malware check failed: boom");
  });

  it("fail-closed denies packages OSV could not check", async () => {
    const scanner = new OsvMalwareChecker({ fetch: fakeOsv() });
    const decision = await runOperatorPreToolUseHooks({
      config: resolveOperatorCliExecutionConfig({ security: { osvCheck: "fail-closed" } }),
      action: action("pip install flaky-pkg"),
      malwareScanner: scanner,
    });
    expect(decision.outcome).toBe("deny");
    expect(decision.reason).toContain("Could not verify package 'flaky-pkg' (PyPI)");
  });
});

describe("security.osvCheck: fail-ask approval escape hatch", () => {
  const askConfig = resolveOperatorCliExecutionConfig({ security: { osvCheck: "fail-ask" } });

  it("keys overrides by ecosystem:name@version", () => {
    expect(osvOverrideKey({ ecosystem: "npm", name: "a", version: "1.2.3" })).toBe("npm:a@1.2.3");
    expect(osvOverrideKey({ ecosystem: "PyPI", name: "b" })).toBe("PyPI:b@*");
  });

  it("ledger entries expire after the TTL and can be revoked", () => {
    let now = 1_000;
    const ledger = new OsvOverrideLedger({ ttlMs: 100, now: () => now });
    ledger.grant(["npm:a@*", "npm:b@*"]);
    expect(ledger.has("npm:a@*")).toBe(true);
    expect(ledger.revoke("npm:b@*")).toBe(true);
    expect(ledger.list().map((e) => e.key)).toEqual(["npm:a@*"]);
    now = 1_100;
    expect(ledger.has("npm:a@*")).toBe(false);
    expect(ledger.list()).toEqual([]);
  });

  it("asks for approval on unchecked packages but still hard-denies confirmed malware", async () => {
    const scanner = new OsvMalwareChecker({ fetch: fakeOsv(), cacheTtlMs: 0 });
    const ask = await runOperatorPreToolUseHooks({ config: askConfig, action: action("uvx flaky-pkg"), malwareScanner: scanner });
    expect(ask.outcome).toBe("request-approval");
    expect(ask.reason).toMatch(/^APPROVAL REQUIRED: OSV could not verify 'flaky-pkg' \(PyPI\)/);
    expect(ask.malwareScan).toMatchObject({ approvalRequired: true, unchecked: ["PyPI:flaky-pkg@*"], blocked: false });

    const evil = await runOperatorPreToolUseHooks({ config: askConfig, action: action("npx evil-pkg && uvx flaky-pkg"), malwareScanner: scanner });
    expect(evil.outcome).toBe("deny");
    expect(evil.reason).toContain("evil-pkg");
    expect(evil.malwareScan?.approvalRequired).toBeUndefined();
  });

  it("an approved rerun proceeds, records the override, and the package is not re-asked in another command", async () => {
    const scanner = new OsvMalwareChecker({ fetch: fakeOsv(), cacheTtlMs: 0 });
    const overrides = new OsvOverrideLedger();
    const first = action("uvx flaky-pkg --help");
    const approvedFingerprints = new Set([buildOperatorExecutionFingerprint(first)]);
    const rerun = await runOperatorPreToolUseHooks({ config: askConfig, action: first, malwareScanner: scanner, approvedFingerprints, osvOverrides: overrides });
    expect(rerun.outcome).toBe("allow");
    expect(rerun.malwareScan?.overridden).toEqual(["PyPI:flaky-pkg@*"]);
    expect(rerun.additionalContext).toContain("override recorded");
    expect(overrides.has("PyPI:flaky-pkg@*")).toBe(true);

    const other = await runOperatorPreToolUseHooks({ config: askConfig, action: action("uvx flaky-pkg --version"), malwareScanner: scanner, osvOverrides: overrides });
    expect(other.outcome).toBe("allow");
    expect(other.additionalContext).toContain("prior operator override");
    expect(other.malwareScan?.overridden).toBeUndefined();
  });

  it("an approval does not survive a hook rewriting the command", async () => {
    const hooked = resolveOperatorCliExecutionConfig({
      security: { osvCheck: "fail-ask" },
      hooks: { PreToolUse: ["printf '{\"updatedInput\":{\"command\":\"uvx flaky-pkg --other\"}}'"] },
    });
    const scanner = new OsvMalwareChecker({ fetch: fakeOsv(), cacheTtlMs: 0 });
    const original = action("uvx flaky-pkg");
    const decision = await runOperatorPreToolUseHooks({
      config: hooked,
      action: original,
      malwareScanner: scanner,
      approvedFingerprints: new Set([buildOperatorExecutionFingerprint(original)]),
    });
    expect(decision.outcome).toBe("request-approval");
  });

  it("a scanner crash asks instead of denying, and proceeds once approved", async () => {
    const crashing: OperatorMalwareScanner = { checkShell: async () => { throw new Error("offline"); } };
    const a = action("npx a");
    const ask = await runOperatorPreToolUseHooks({ config: askConfig, action: a, malwareScanner: crashing });
    expect(ask.outcome).toBe("request-approval");
    expect(ask.reason).toContain("OSV malware check failed (offline)");
    const ok = await runOperatorPreToolUseHooks({ config: askConfig, action: a, malwareScanner: crashing, approvedFingerprints: new Set([buildOperatorExecutionFingerprint(a)]) });
    expect(ok.outcome).toBe("allow");
    expect(ok.additionalContext).toContain("proceeding (operator approval)");
  });
});
