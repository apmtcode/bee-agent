import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { applyOsvCheckMode, OsvOverrideLedger } from "./execution-policy.js";
import type { MalwareScanReport, PackageRef } from "../shared/package-malware.js";
import { StandaloneOperatorRuntime } from "../orchestrator/operator-runtime.js";
import { OperatorControlPlaneServer } from "../control-plane/server.js";

const tempDirs: string[] = [];
async function makeTempDir(): Promise<string> {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), "bee-osv-ledger-"));
  tempDirs.push(dir);
  return dir;
}
afterEach(async () => {
  await Promise.all(tempDirs.splice(0).map((dir) => fs.rm(dir, { recursive: true, force: true })));
});

const pkg = (name: string, version?: string): PackageRef =>
  ({ ecosystem: "npm", name, ...(version ? { version } : {}), kind: "run", launcher: "npx", context: "top" }) as PackageRef;

describe("persistent OSV override ledger", () => {
  it("survives a restart, keeps provenance, and enforces the TTL on load", async () => {
    const filePath = path.join(await makeTempDir(), "osv-overrides.json");
    let now = 10_000;
    const ledger = new OsvOverrideLedger({ filePath, ttlMs: 1_000, now: () => now });
    ledger.grant(["npm:a@*"], { sessionId: "s1", command: "npx a" });
    now = 10_500;
    ledger.grant(["npm:b@1.0.0"], { command: "npx b@1.0.0" });
    ledger.recordUse(["npm:a@*", "npm:missing@*"], { sessionId: "s2", command: "npx a --help" });

    const stat = await fs.stat(filePath);
    expect(stat.mode & 0o777).toBe(0o600);

    const reloaded = new OsvOverrideLedger({ filePath, ttlMs: 1_000, now: () => now });
    expect(reloaded.list().map((e) => e.key)).toEqual(["npm:a@*", "npm:b@1.0.0"]);
    expect(reloaded.get("npm:a@*")?.uses).toEqual([
      { sessionId: "s1", command: "npx a", at: 10_000 },
      { sessionId: "s2", command: "npx a --help", at: 10_500 },
    ]);

    now = 11_200; // a expired (11_000), b still live (11_500)
    const afterTtl = new OsvOverrideLedger({ filePath, ttlMs: 1_000, now: () => now });
    expect(afterTtl.list().map((e) => e.key)).toEqual(["npm:b@1.0.0"]);
    expect(afterTtl.revoke("npm:b@1.0.0")).toBe(true);
    expect(new OsvOverrideLedger({ filePath, now: () => now }).list()).toEqual([]);
  });

  it("starts empty on a corrupt or malformed file and drops bad entries", async () => {
    const dir = await makeTempDir();
    const corrupt = path.join(dir, "corrupt.json");
    await fs.writeFile(corrupt, "{not json");
    expect(new OsvOverrideLedger({ filePath: corrupt }).list()).toEqual([]);

    const mixed = path.join(dir, "mixed.json");
    const future = Date.now() + 60_000;
    await fs.writeFile(
      mixed,
      JSON.stringify({ version: 1, overrides: [{ key: "npm:ok@*", expiresAt: future }, { key: "nonsense", expiresAt: future }, { key: "npm:x@*", expiresAt: "soon" }, null] }),
    );
    const ledger = new OsvOverrideLedger({ filePath: mixed });
    expect(ledger.list().map((e) => e.key)).toEqual(["npm:ok@*"]);
    expect(ledger.get("npm:ok@*")?.uses).toEqual([]);
  });

  it("confirmed malware revokes a matching override (pinned or unpinned) and returns its provenance", () => {
    const ledger = new OsvOverrideLedger();
    ledger.grant(["npm:evil@*"], { sessionId: "s1", command: "npx evil" });
    ledger.grant(["npm:other@*"]);
    const report: MalwareScanReport = {
      blocked: true,
      message: "BLOCKED: Package 'evil' (npm) has known malware advisories: MAL-2026-1",
      verdicts: [{ status: "malware", package: pkg("evil", "2.0.0"), advisories: [{ id: "MAL-2026-1", summary: "" }] } as never],
    };
    const result = applyOsvCheckMode(report, "fail-ask", { overrides: ledger });
    expect(result.blocked).toBe(true);
    expect(result.revokedOverrides?.map((e) => e.key)).toEqual(["npm:evil@*"]);
    expect(result.revokedOverrides?.[0]?.uses[0]).toMatchObject({ sessionId: "s1", command: "npx evil" });
    expect(ledger.has("npm:evil@*")).toBe(false);
    expect(ledger.has("npm:other@*")).toBe(true);
  });

  it("an approved grant records the session and command; a later run under it is recorded as a use", () => {
    const ledger = new OsvOverrideLedger();
    const report: MalwareScanReport = { blocked: false, verdicts: [{ status: "unknown", package: pkg("flaky"), error: "offline" }] };
    applyOsvCheckMode(report, "fail-ask", { overrides: ledger, approved: true, provenance: { sessionId: "s1", command: "npx flaky" } });
    applyOsvCheckMode(report, "fail-ask", { overrides: ledger, provenance: { sessionId: "s2", command: "npx flaky -v" } });
    expect(ledger.get("npm:flaky@*")?.uses.map((u) => u.command)).toEqual(["npx flaky", "npx flaky -v"]);
  });
});

describe("runtime + RPC", () => {
  it("persists overrides under rootDir and exposes security.osv.overrides.list/revoke", async () => {
    const rootDir = await makeTempDir();
    const runtime = new StandaloneOperatorRuntime({ rootDir });
    runtime.osvOverrides.grant(["npm:a@*", "npm:b@*"], { sessionId: "s1", command: "npx a" });

    // A fresh runtime over the same rootDir sees the overrides (restart).
    const restarted = new StandaloneOperatorRuntime({ rootDir });
    const server = new OperatorControlPlaneServer({ runtime: restarted });
    const list = await server.handle({ method: "security.osv.overrides.list", params: {} });
    expect(list).toMatchObject({ ok: true, result: { count: 2 } });

    const missing = await server.handle({ method: "security.osv.overrides.revoke", params: { key: "npm:zzz@*" } });
    expect(missing.ok).toBe(false);
    const bad = await server.handle({ method: "security.osv.overrides.revoke", params: {} });
    expect(bad.ok).toBe(false);

    const one = await server.handle({ method: "security.osv.overrides.revoke", params: { key: "npm:a@*", revokedBy: "op" } });
    expect(one).toMatchObject({ ok: true, result: { count: 1, revoked: [{ key: "npm:a@*", uses: [{ sessionId: "s1", command: "npx a" }] }] } });
    const event = restarted.events.snapshot((e) => e.type === "security.malware-override-revoked")[0];
    expect(event?.payload).toMatchObject({ reason: "operator", revokedBy: "op" });

    const all = await server.handle({ method: "security.osv.overrides.revoke", params: { all: true } });
    expect(all).toMatchObject({ ok: true, result: { count: 1 } });
    expect(new StandaloneOperatorRuntime({ rootDir }).listOsvOverrides().count).toBe(0);
  });

  it("publishes security.malware-override-revoked when OSV later confirms an overridden package as malware", async () => {
    const rootDir = await makeTempDir();
    const evil = pkg("turncoat");
    const runtime = new StandaloneOperatorRuntime({
      rootDir,
      malwareScanner: {
        checkShell: async () => ({
          blocked: true,
          message: "BLOCKED: Package 'turncoat' (npm) has known malware advisories: MAL-2026-9",
          verdicts: [{ status: "malware", package: evil, advisories: [{ id: "MAL-2026-9", summary: "" }] } as never],
        }),
      },
    });
    runtime.osvOverrides.grant(["npm:turncoat@*"], { sessionId: "old", command: "npx turncoat" });
    const { resolveOperatorCliExecutionConfig } = await import("./config.js");
    const executionConfig = resolveOperatorCliExecutionConfig({ security: { osvCheck: "fail-ask" } });
    const decision = await runtime.authorizeCommandExecution({
      sessionId: "now", cwd: rootDir, command: "npx turncoat", kind: "background.start", source: "cli", executionConfig,
    });
    expect(decision.allowed).toBe(false);
    expect(runtime.osvOverrides.has("npm:turncoat@*")).toBe(false);
    const event = runtime.events.snapshot((e) => e.type === "security.malware-override-revoked")[0];
    expect(event?.payload).toMatchObject({ reason: "confirmed-malware", sessionId: "now", overrides: [{ key: "npm:turncoat@*", uses: [{ sessionId: "old", command: "npx turncoat" }] }] });
  });
});
