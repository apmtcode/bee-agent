import { describe, expect, it } from "vitest";

import {
  diffLockfiles,
  isLockfileMutatingCommand,
  LockfileGuard,
  parsePackageLock,
  parsePnpmLock,
  parseRequirements,
  parseTomlPackageLock,
  parseYarnLock,
  scanLockfileDelta,
  snapshotLockfiles,
  type LockedPackage,
} from "./lockfile-scan.js";
import { OsvMalwareChecker, osvBatchEndpoint, type OsvFetch } from "./package-malware.js";

const ids = (list: LockedPackage[]) => list.map((p) => `${p.ecosystem}:${p.name}@${p.version}`);

describe("lockfile parsers", () => {
  it("parses package-lock v2/v3 flat packages, nested, aliased, skipping root/links/git", () => {
    const lock = JSON.stringify({
      lockfileVersion: 3,
      packages: {
        "": { name: "app", version: "1.0.0" },
        "node_modules/express": { version: "4.19.2" },
        "node_modules/express/node_modules/@types/node": { version: "20.1.0" },
        "node_modules/my-alias": { name: "real-pkg", version: "2.0.0" },
        "node_modules/local": { link: true, resolved: "packages/local" },
        "node_modules/from-git": { version: "1.0.0", resolved: "git+ssh://git@github.com/x/y.git" },
        "packages/local": { version: "0.0.1" },
      },
    });
    expect(ids(parsePackageLock(lock))).toEqual([
      "npm:@types/node@20.1.0",
      "npm:express@4.19.2",
      "npm:real-pkg@2.0.0",
    ]);
  });

  it("parses package-lock v1 nested dependencies and npm: aliases", () => {
    const lock = JSON.stringify({
      lockfileVersion: 1,
      dependencies: {
        a: { version: "1.0.0", dependencies: { b: { version: "2.0.0" } } },
        c: { version: "npm:@s/real@3.0.0" },
        d: { version: "file:../d" },
      },
    });
    expect(ids(parsePackageLock(lock))).toEqual(["npm:@s/real@3.0.0", "npm:a@1.0.0", "npm:b@2.0.0"]);
  });

  it("parses pnpm-lock v5, v6 and v9 package keys", () => {
    const v5 = "lockfileVersion: 5.4\npackages:\n  /react-dom/17.0.2_react@17.0.2:\n    resolution: {}\n  /@babel/core/7.22.0:\n    dev: true\n";
    const v6 = "lockfileVersion: '6.0'\npackages:\n  /string_decoder@1.3.0:\n    resolution: {}\n  /@scope/pkg@2.0.0(react@18.2.0):\n    dev: false\n";
    const v9 = "lockfileVersion: '9.0'\nimporters:\n  .:\n    dependencies: {}\npackages:\n  'is-odd@3.0.1':\n    resolution: {}\nsnapshots:\n  'other@9.9.9':\n    dependencies: {}\n";
    expect(ids(parsePnpmLock(v5))).toEqual(["npm:@babel/core@7.22.0", "npm:react-dom@17.0.2"]);
    expect(ids(parsePnpmLock(v6))).toEqual(["npm:@scope/pkg@2.0.0", "npm:string_decoder@1.3.0"]);
    expect(ids(parsePnpmLock(v9))).toEqual(["npm:is-odd@3.0.1"]);
  });

  it("parses classic and berry yarn.lock, skipping workspace entries", () => {
    const classic = '# yarn lockfile v1\n\n"@babel/code-frame@^7.0.0", "@babel/code-frame@^7.10.4":\n  version "7.22.5"\n  resolved "https://x"\n\nleft-pad@^1.3.0:\n  version "1.3.0"\n';
    const berry = '__metadata:\n  version: 6\n\n"lodash@npm:^4.17.21":\n  version: 4.17.21\n  resolution: "lodash@npm:4.17.21"\n\n"app@workspace:.":\n  version: 0.0.0-use.local\n';
    expect(ids(parseYarnLock(classic))).toEqual(["npm:@babel/code-frame@7.22.5", "npm:left-pad@1.3.0"]);
    expect(ids(parseYarnLock(berry))).toEqual(["npm:lodash@4.17.21"]);
  });

  it("parses uv.lock and poetry.lock, skipping local/editable/non-PyPI sources", () => {
    const uv = [
      "version = 1",
      "[[package]]",
      'name = "app"',
      'version = "0.1.0"',
      'source = { editable = "." }',
      'dependencies = [ { name = "requests" } ]',
      "",
      "[[package]]",
      'name = "Requests"',
      'version = "2.32.3"',
      'source = { registry = "https://pypi.org/simple" }',
      "",
      "[package.optional-dependencies]",
      'socks = [ { name = "pysocks" } ]',
    ].join("\n");
    const poetry = [
      "[[package]]",
      'name = "urllib3"',
      'version = "2.2.1"',
      "",
      "[package.extras]",
      'brotli = ["brotli"]',
      "",
      "[[package]]",
      'name = "private-lib"',
      'version = "1.0.0"',
      "",
      "[package.source]",
      'type = "legacy"',
      "",
      "[metadata]",
      'lock-version = "2.0"',
    ].join("\n");
    expect(ids(parseTomlPackageLock(uv))).toEqual(["PyPI:requests@2.32.3"]);
    expect(ids(parseTomlPackageLock(poetry))).toEqual(["PyPI:urllib3@2.2.1"]);
  });

  it("parses pinned requirements and ignores ranges, options and comments", () => {
    const req = "# generated\n-r base.txt\nDjango==5.0.1 ; python_version>'3.9'\nrequests[socks]==2.31.0  # via x\nflask>=2\n--hash=sha256:abc\n";
    expect(ids(parseRequirements(req))).toEqual(["PyPI:django@5.0.1", "PyPI:requests@2.31.0"]);
  });
});

function fsFake(files: Record<string, string>) {
  return (file: string) => files[file];
}

describe("snapshot + diff", () => {
  it("reports only packages that newly appeared and counts removals", () => {
    const files: Record<string, string> = {
      "/p/package-lock.json": JSON.stringify({ packages: { "node_modules/a": { version: "1.0.0" }, "node_modules/b": { version: "1.0.0" } } }),
    };
    const before = snapshotLockfiles("/p", { read: fsFake(files) });
    files["/p/package-lock.json"] = JSON.stringify({ packages: { "node_modules/a": { version: "1.0.0" }, "node_modules/b": { version: "1.1.0" }, "node_modules/evil": { version: "6.6.6" } } });
    files["/p/requirements.txt"] = "six==1.16.0\n";
    const after = snapshotLockfiles("/p", { read: fsFake(files) });
    const delta = diffLockfiles(before, after);
    expect(delta.added.map((p) => `${p.name}@${p.version}:${p.lockfile}`)).toEqual([
      "b@1.1.0:package-lock.json",
      "evil@6.6.6:package-lock.json",
      "six@1.16.0:requirements.txt",
    ]);
    expect(delta.removed).toBe(1);
    expect(delta.newLockfiles).toEqual(["requirements.txt"]);
  });

  it("records parse errors instead of throwing", () => {
    const snap = snapshotLockfiles("/p", { read: fsFake({ "/p/package-lock.json": "{not json" }) });
    expect(snap.files).toEqual({});
    expect(Object.keys(snap.errors)).toEqual(["package-lock.json"]);
  });
});

type BatchCall = { url: string; body: any };

/** OSV fake: `/querybatch` returns ids only; `/query` returns full records. */
function osvFake(db: Record<string, Array<{ id: string; aliases?: string[]; summary?: string }>>, calls: BatchCall[] = [], opts: { batchFails?: boolean } = {}): OsvFetch {
  const key = (q: any) => `${q.package.ecosystem}:${q.package.name}@${q.version ?? "*"}`;
  return async (url, init) => {
    const body = JSON.parse(init.body);
    calls.push({ url, body });
    if (url.endsWith("/querybatch")) {
      if (opts.batchFails) return { ok: false, status: 503, json: async () => ({}) };
      return {
        ok: true,
        status: 200,
        json: async () => ({ results: body.queries.map((q: any) => ({ vulns: (db[key(q)] ?? []).map((v) => ({ id: v.id, modified: "x" })) })) }),
      };
    }
    return { ok: true, status: 200, json: async () => ({ vulns: db[key(body)] ?? [] }) };
  };
}

describe("batched OSV scan of a lockfile delta", () => {
  it("derives the batch endpoint", () => {
    expect(osvBatchEndpoint("https://api.osv.dev/v1/query")).toBe("https://api.osv.dev/v1/querybatch");
    expect(osvBatchEndpoint("http://mirror/osv/")).toBe("http://mirror/osvbatch");
  });

  it("batches the delta, refines only hits, and finds a GHSA-aliased MAL advisory", async () => {
    const calls: BatchCall[] = [];
    const checker = new OsvMalwareChecker({
      fetch: osvFake(
        {
          "npm:evil@6.6.6": [{ id: "GHSA-xxxx", aliases: ["MAL-2026-42"], summary: "Malicious code in evil" }],
          "npm:old-vuln@1.0.0": [{ id: "GHSA-cve-only" }],
        },
        calls,
      ),
    });
    const files: Record<string, string> = { "/p/package-lock.json": JSON.stringify({ packages: {} }) };
    const before = snapshotLockfiles("/p", { read: fsFake(files) });
    const pkgs: Record<string, { version: string }> = {};
    for (let i = 0; i < 25; i++) pkgs[`node_modules/dep${i}`] = { version: "1.0.0" };
    pkgs["node_modules/evil"] = { version: "6.6.6" };
    pkgs["node_modules/old-vuln"] = { version: "1.0.0" };
    files["/p/package-lock.json"] = JSON.stringify({ packages: pkgs });
    const after = snapshotLockfiles("/p", { read: fsFake(files) });

    const result = await scanLockfileDelta(
      { checkPackagesBatched: (refs) => checker.checkPackagesBatched(refs, { batchSize: 10 }) },
      before,
      after,
    );
    expect(result.delta.added).toHaveLength(27);
    expect(result.report.blocked).toBe(true);
    expect(result.report.message).toContain("evil@6.6.6");
    expect(result.report.message).toContain("GHSA-xxxx");
    const batchCalls = calls.filter((c) => c.url.endsWith("/querybatch"));
    const singleCalls = calls.filter((c) => !c.url.endsWith("/querybatch"));
    expect(batchCalls).toHaveLength(3); // 27 packages / batchSize 10
    expect(singleCalls.map((c) => c.body.package.name).sort()).toEqual(["evil", "old-vuln"]);
    const statuses = Object.fromEntries(result.report.verdicts.map((v) => [v.package.name, v.status]));
    expect(statuses["old-vuln"]).toBe("clean"); // non-malware advisory
    expect(statuses["dep0"]).toBe("clean");
    expect(result.report.verdicts.find((v) => v.package.name === "evil")?.package.launcher).toBe("lockfile:package-lock.json");

    // Second scan of the same refs is served from cache: no new HTTP calls.
    const n = calls.length;
    await checker.checkPackagesBatched(result.report.verdicts.map((v) => v.package));
    expect(calls.length).toBe(n);
  });

  it("falls back to per-package queries when a batch chunk fails", async () => {
    const calls: BatchCall[] = [];
    const checker = new OsvMalwareChecker({ fetch: osvFake({ "PyPI:bad@1.0.0": [{ id: "MAL-2026-1" }] }, calls, { batchFails: true }) });
    const report = await checker.checkPackagesBatched([
      { ecosystem: "PyPI", name: "bad", version: "1.0.0", kind: "install", launcher: "lockfile:uv.lock", context: "top" },
      { ecosystem: "PyPI", name: "good", version: "1.0.0", kind: "install", launcher: "lockfile:uv.lock", context: "top" },
    ]);
    expect(report.blocked).toBe(true);
    expect(calls.filter((c) => !c.url.endsWith("/querybatch"))).toHaveLength(2);
  });

  it("does nothing when the delta is empty", async () => {
    const snap = snapshotLockfiles("/p", { read: fsFake({ "/p/requirements.txt": "six==1.16.0\n" }) });
    let called = false;
    const result = await scanLockfileDelta({ checkPackagesBatched: async () => ((called = true), { blocked: false, verdicts: [] }) }, snap, snap);
    expect(called).toBe(false);
    expect(result.report.blocked).toBe(false);
  });

  it("caps the number of packages checked", async () => {
    const after = snapshotLockfiles("/p", { read: fsFake({ "/p/requirements.txt": "a==1\nb==1\nc==1\n" }) });
    let seen = 0;
    const result = await scanLockfileDelta(
      { checkPackagesBatched: async (refs) => ((seen = refs.length), { blocked: false, verdicts: [] }) },
      undefined,
      after,
      { maxPackages: 2 },
    );
    expect(seen).toBe(2);
    expect(result.truncated).toBe(true);
  });
});

describe("LockfileGuard + install detection", () => {
  it("detects lockfile-mutating commands", () => {
    for (const c of ["npm i", "npm install express", "cd x && pnpm add zod", "yarn", "yarn add left-pad", "pip install -r req.txt", "python -m pip install x", "uv sync", "poetry lock", "bun add hono", "npm ci"]) {
      expect(isLockfileMutatingCommand(c), c).toBe(true);
    }
    for (const c of ["npm test", "npm run build", "yarn test", "ls", "git status"]) {
      expect(isLockfileMutatingCommand(c), c).toBe(false);
    }
  });

  it("diffs against the baseline once, then scans everything without one", async () => {
    const files: Record<string, string> = { "/p/requirements.txt": "a==1.0\n" };
    const guard = new LockfileGuard({ read: fsFake(files) });
    guard.baseline("/p");
    expect(guard.hasBaseline("/p")).toBe(true);
    files["/p/requirements.txt"] = "a==1.0\nb==2.0\n";
    const checked: string[][] = [];
    const scanner = { checkPackagesBatched: async (refs: readonly { name: string }[]) => (checked.push(refs.map((r) => r.name)), { blocked: false, verdicts: [] }) };
    const first = await guard.scan("/p", scanner);
    expect(first.baselineAt).toBeTypeOf("number");
    expect(guard.hasBaseline("/p")).toBe(false);
    await guard.scan("/p", scanner);
    expect(checked).toEqual([["b"], ["a", "b"]]);
    await guard.scan("/p", scanner, { rebaseline: true });
    expect(guard.hasBaseline("/p")).toBe(true);
  });
});
