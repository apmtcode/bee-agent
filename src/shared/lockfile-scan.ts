/**
 * Lockfile-diff malware scan — closes the transitive-dependency hole in the
 * OSV pre-flight (`package-malware.ts`).
 *
 * The pre-flight (hermes-agent `tools/osv_check.py` port) only sees packages
 * *typed* in a command: `npm i express` checks `express`, but not the ~60
 * packages npm resolves underneath it, which is where real-world malware
 * usually arrives (compromised transitive deps, typosquats pulled by a
 * lookalike). This module:
 *
 *  1. parses the lockfiles of the npm and PyPI ecosystems into a set of exact
 *     `(ecosystem, name, version)` triples — `package-lock.json` /
 *     `npm-shrinkwrap.json` (v1 nested + v2/v3 flat), `pnpm-lock.yaml`
 *     (v5 / v6 / v9 keys), `yarn.lock` (classic + berry), `uv.lock`,
 *     `poetry.lock` and pinned `requirements.txt`;
 *  2. snapshots a directory's lockfiles *before* an install and diffs them
 *     *after*, yielding only packages that newly appeared (new name or new
 *     version) — the delta the install actually introduced;
 *  3. checks that delta with `OsvMalwareChecker.checkPackagesBatched`
 *     (OSV `/v1/querybatch`, refine-on-hit), so a 2 000-package install costs
 *     two HTTP calls instead of 2 000.
 *
 * Local/workspace/git/path entries are skipped (OSV cannot know them). Parsers
 * are line-based and dependency-free; a lockfile that fails to parse yields
 * an `errors` entry rather than an exception, and the scan is fail-open by
 * default like the pre-flight.
 */
import fs from "node:fs";
import path from "node:path";

import type { MalwareScanReport, PackageEcosystem, PackageRef } from "./package-malware.js";
import { normalizePypiName } from "./package-malware.js";

export type LockedPackage = { ecosystem: PackageEcosystem; name: string; version: string };

export type LockfileFormat =
  | "package-lock"
  | "pnpm-lock"
  | "yarn-lock"
  | "uv-lock"
  | "poetry-lock"
  | "requirements";

/** Lockfile basenames this module understands, mapped to their format. */
export const LOCKFILE_NAMES: Readonly<Record<string, LockfileFormat>> = {
  "package-lock.json": "package-lock",
  "npm-shrinkwrap.json": "package-lock",
  "pnpm-lock.yaml": "pnpm-lock",
  "yarn.lock": "yarn-lock",
  "uv.lock": "uv-lock",
  "poetry.lock": "poetry-lock",
  "requirements.txt": "requirements",
};

const EXACT_VERSION = /^\d+(?:\.\d+)*(?:[-+.]?[0-9A-Za-z.+-]*)?$/;

function lockedKey(p: LockedPackage): string {
  return `${p.ecosystem}:${p.name}@${p.version}`;
}

function dedupe(list: LockedPackage[]): LockedPackage[] {
  const seen = new Map<string, LockedPackage>();
  for (const p of list) if (p.name && EXACT_VERSION.test(p.version)) seen.set(lockedKey(p), p);
  return [...seen.values()].sort((a, b) => lockedKey(a).localeCompare(lockedKey(b)));
}

// ---------------------------------------------------------------------------
// Parsers
// ---------------------------------------------------------------------------

/** `package-lock.json` / `npm-shrinkwrap.json`, lockfileVersion 1, 2 or 3. */
export function parsePackageLock(text: string): LockedPackage[] {
  const doc = JSON.parse(text) as { packages?: Record<string, unknown>; dependencies?: Record<string, unknown> };
  const out: LockedPackage[] = [];
  if (doc.packages && typeof doc.packages === "object") {
    for (const [key, raw] of Object.entries(doc.packages)) {
      if (!key || !raw || typeof raw !== "object") continue; // "" is the root project
      const entry = raw as { version?: unknown; name?: unknown; link?: unknown; resolved?: unknown };
      if (entry.link === true || typeof entry.version !== "string") continue;
      const idx = key.lastIndexOf("node_modules/");
      if (idx < 0) continue; // workspace source folders
      const name = typeof entry.name === "string" ? entry.name : key.slice(idx + "node_modules/".length);
      if (typeof entry.resolved === "string" && /^(file:|git\+|git:|github:)/.test(entry.resolved)) continue;
      out.push({ ecosystem: "npm", name, version: entry.version });
    }
    return dedupe(out);
  }
  const walk = (deps: Record<string, unknown> | undefined) => {
    if (!deps || typeof deps !== "object") return;
    for (const [name, raw] of Object.entries(deps)) {
      if (!raw || typeof raw !== "object") continue;
      const entry = raw as { version?: unknown; dependencies?: Record<string, unknown> };
      if (typeof entry.version === "string") {
        const alias = /^npm:((?:@[^@/]+\/)?[^@]+)@(.+)$/.exec(entry.version);
        if (alias) out.push({ ecosystem: "npm", name: alias[1]!, version: alias[2]! });
        else out.push({ ecosystem: "npm", name, version: entry.version });
      }
      walk(entry.dependencies);
    }
  };
  walk(doc.dependencies);
  return dedupe(out);
}

/** Split `name@version` where name may be scoped (`@s/n@1.0.0`). */
function splitAtVersion(spec: string): { name: string; version: string } | undefined {
  const at = spec.lastIndexOf("@");
  if (at <= 0) return undefined;
  return { name: spec.slice(0, at), version: spec.slice(at + 1) };
}

/** `pnpm-lock.yaml` `packages:` keys: `/name/1.0.0` (v5), `/name@1.0.0` (v6), `name@1.0.0` (v9). */
export function parsePnpmLock(text: string): LockedPackage[] {
  const out: LockedPackage[] = [];
  let inPackages = false;
  for (const line of text.split(/\r?\n/)) {
    if (/^\S/.test(line)) {
      inPackages = /^packages:\s*$/.test(line);
      continue;
    }
    if (!inPackages) continue;
    const m = /^ {2}(['"]?)(\S+?)\1:\s*$/.exec(line);
    if (!m) continue;
    let key = m[2]!.replace(/\(.*$/, ""); // v6/v9 peer-dep suffix `(react@18.2.0)`
    if (key.startsWith("/")) key = key.slice(1);
    const v5 = /^((?:@[^/]+\/)?[^/@]+)\/(\d[^/]*)$/.exec(key);
    if (v5) {
      out.push({ ecosystem: "npm", name: v5[1]!, version: v5[2]!.replace(/_.*$/, "") }); // v5 `_peer` suffix
      continue;
    }
    const spec = splitAtVersion(key);
    if (spec) out.push({ ecosystem: "npm", name: spec.name, version: spec.version });
  }
  return dedupe(out);
}

/** `yarn.lock`, classic (`version "1.2.3"`) and berry (`version: 1.2.3`). */
export function parseYarnLock(text: string): LockedPackage[] {
  const out: LockedPackage[] = [];
  let names: string[] = [];
  for (const line of text.split(/\r?\n/)) {
    if (!line.trim() || line.trimStart().startsWith("#")) continue;
    if (/^\S/.test(line)) {
      names = [];
      if (!line.endsWith(":")) continue;
      for (const raw of line.slice(0, -1).split(",")) {
        const spec = raw.trim().replace(/^"|"$/g, "");
        if (!spec || spec === "__metadata") continue;
        if (/@(workspace|file|link|portal|patch|git|github|https?):/.test(spec)) continue;
        const at = spec.indexOf("@", spec.startsWith("@") ? 1 : 0);
        if (at > 0) names.push(spec.slice(0, at));
      }
      continue;
    }
    const v = /^ {2}version:?\s+"?([^"\s]+)"?\s*$/.exec(line);
    if (v && names.length > 0) {
      for (const name of new Set(names)) out.push({ ecosystem: "npm", name, version: v[1]! });
      names = [];
    }
  }
  return dedupe(out);
}

/** `uv.lock` / `poetry.lock`: TOML `[[package]]` blocks with `name`/`version`. */
export function parseTomlPackageLock(text: string): LockedPackage[] {
  const out: LockedPackage[] = [];
  let cur: { name?: string; version?: string; local?: boolean } | undefined;
  const flush = () => {
    if (cur?.name && cur.version && !cur.local) {
      out.push({ ecosystem: "PyPI", name: normalizePypiName(cur.name), version: cur.version });
    }
  };
  for (const line of text.split(/\r?\n/)) {
    if (/^\[\[(?:package|distribution)\]\]\s*$/.test(line)) { // older uv: [[distribution]]
      flush();
      cur = {};
      continue;
    }
    if (/^\[(?!package\.source\])/.test(line)) {
      // Any other table ends the top-level keys of the current package.
      if (cur && !/^\[package\./.test(line)) {
        flush();
        cur = undefined;
      }
      continue;
    }
    if (!cur) continue;
    if (/^\[package\.source\]/.test(line)) {
      cur.local = true; // poetry: only non-PyPI sources get a [package.source] table
      continue;
    }
    const kv = /^(name|version)\s*=\s*"([^"]*)"/.exec(line);
    if (kv) {
      cur[kv[1] as "name" | "version"] ??= kv[2]!;
      continue;
    }
    const src = /^source\s*=\s*\{(.*)\}/.exec(line);
    if (src && !/\bregistry\s*=/.test(src[1]!)) cur.local = true; // uv: editable/virtual/path/git
  }
  flush();
  return dedupe(out);
}

/** Pinned `requirements.txt` lines (`name==1.2.3`, extras and markers allowed). */
export function parseRequirements(text: string): LockedPackage[] {
  const out: LockedPackage[] = [];
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.replace(/\s+#.*$/, "").trim();
    if (!line || line.startsWith("#") || line.startsWith("-")) continue;
    const m = /^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?\s*===?\s*([^\s;\\]+)/.exec(line);
    if (m) out.push({ ecosystem: "PyPI", name: normalizePypiName(m[1]!), version: m[2]! });
  }
  return dedupe(out);
}

export function parseLockfile(format: LockfileFormat, text: string): LockedPackage[] {
  switch (format) {
    case "package-lock":
      return parsePackageLock(text);
    case "pnpm-lock":
      return parsePnpmLock(text);
    case "yarn-lock":
      return parseYarnLock(text);
    case "uv-lock":
    case "poetry-lock":
      return parseTomlPackageLock(text);
    case "requirements":
      return parseRequirements(text);
  }
}

// ---------------------------------------------------------------------------
// Snapshots and diffs
// ---------------------------------------------------------------------------

export type LockfileSnapshot = {
  dir: string;
  takenAt: number;
  /** Lockfile basename → parsed packages (absent file = not in the map). */
  files: Record<string, LockedPackage[]>;
  /** Lockfile basename → parse error. */
  errors: Record<string, string>;
};

export type LockfileReader = (file: string) => string | undefined;

const defaultReader: LockfileReader = (file) => {
  try {
    return fs.readFileSync(file, "utf8");
  } catch {
    return undefined;
  }
};

/** Parse every known lockfile directly inside `dir`. */
export function snapshotLockfiles(
  dir: string,
  options: { read?: LockfileReader; now?: () => number } = {},
): LockfileSnapshot {
  const read = options.read ?? defaultReader;
  const snap: LockfileSnapshot = { dir, takenAt: (options.now ?? Date.now)(), files: {}, errors: {} };
  for (const [base, format] of Object.entries(LOCKFILE_NAMES)) {
    const text = read(path.join(dir, base));
    if (text === undefined) continue;
    try {
      snap.files[base] = parseLockfile(format, text);
    } catch (error) {
      snap.errors[base] = error instanceof Error ? error.message : String(error);
    }
  }
  return snap;
}

export type LockfileDelta = {
  /** Packages (exact versions) present after but not before, with the lockfile that introduced them. */
  added: Array<LockedPackage & { lockfile: string }>;
  /** Count of exact versions that disappeared (upgrades show as one added + one removed). */
  removed: number;
  /** Lockfiles that appeared since the baseline (all their packages count as added). */
  newLockfiles: string[];
};

/** Packages present in `after` and not in `before`, across all lockfiles. */
export function diffLockfiles(before: LockfileSnapshot | undefined, after: LockfileSnapshot): LockfileDelta {
  const beforeKeys = new Set<string>();
  for (const list of Object.values(before?.files ?? {})) for (const p of list) beforeKeys.add(lockedKey(p));
  const afterKeys = new Set<string>();
  const added = new Map<string, LockedPackage & { lockfile: string }>();
  const newLockfiles: string[] = [];
  for (const [base, list] of Object.entries(after.files)) {
    if (before && !(base in before.files)) newLockfiles.push(base);
    for (const p of list) {
      const key = lockedKey(p);
      afterKeys.add(key);
      if (!beforeKeys.has(key) && !added.has(key)) added.set(key, { ...p, lockfile: base });
    }
  }
  let removed = 0;
  for (const key of beforeKeys) if (!afterKeys.has(key)) removed++;
  return { added: [...added.values()], removed, newLockfiles };
}

export function lockedToPackageRef(p: LockedPackage & { lockfile?: string }): PackageRef {
  return {
    ecosystem: p.ecosystem,
    name: p.name,
    version: p.version,
    kind: "install",
    launcher: `lockfile:${p.lockfile ?? "unknown"}`,
    context: "top",
  };
}

export type LockfileBatchScanner = {
  checkPackagesBatched(refs: readonly PackageRef[]): Promise<MalwareScanReport>;
};

export type LockfileScanResult = {
  delta: LockfileDelta;
  /** True when more than `maxPackages` were added and only the first ones were checked. */
  truncated: boolean;
  report: MalwareScanReport;
};

/** OSV-check the packages a lockfile change introduced. */
export async function scanLockfileDelta(
  scanner: LockfileBatchScanner,
  before: LockfileSnapshot | undefined,
  after: LockfileSnapshot,
  options: { maxPackages?: number } = {},
): Promise<LockfileScanResult> {
  const delta = diffLockfiles(before, after);
  const max = Math.max(1, Math.floor(options.maxPackages ?? 5000));
  const refs = delta.added.slice(0, max).map(lockedToPackageRef);
  const report = refs.length > 0 ? await scanner.checkPackagesBatched(refs) : { blocked: false, verdicts: [] };
  return { delta, truncated: delta.added.length > max, report };
}

// ---------------------------------------------------------------------------
// Baseline tracking across a command
// ---------------------------------------------------------------------------

const INSTALL_COMMAND =
  /\b(?:npm\s+(?:i|install|add|ci|update|up|upgrade)|pnpm\s+(?:i|install|add|update|up)|yarn\s+(?:install|add|up|upgrade)|bun\s+(?:i|install|add)|pip3?\s+install|python3?\s+-m\s+pip\s+install|uv\s+(?:add|sync|lock|pip\s+install)|poetry\s+(?:add|install|lock|update)|pip-compile)\b/;
/** Bare `yarn` (= `yarn install`) as a whole command segment. */
const BARE_YARN = /(?:^|[;&|(]\s*)yarn\s*(?:$|[;&|)])/;

/** Heuristic: may this shell command rewrite a lockfile? */
export function isLockfileMutatingCommand(command: string): boolean {
  return INSTALL_COMMAND.test(command) || BARE_YARN.test(command.trim());
}

/**
 * Remembers a per-directory baseline snapshot taken before an install so the
 * post-install scan can diff against it. Baselines are kept until consumed
 * by `scan` (or replaced by a newer `baseline` call for the same directory).
 */
export class LockfileGuard {
  private readonly baselines = new Map<string, LockfileSnapshot>();

  constructor(
    private readonly options: { read?: LockfileReader; now?: () => number; maxPackages?: number } = {},
  ) {}

  /** Snapshot `dir` as the pre-install baseline. */
  baseline(dir: string): LockfileSnapshot {
    const snap = snapshotLockfiles(path.resolve(dir), this.options);
    this.baselines.set(snap.dir, snap);
    return snap;
  }

  hasBaseline(dir: string): boolean {
    return this.baselines.has(path.resolve(dir));
  }

  /**
   * Diff `dir`'s lockfiles against the stored baseline and OSV-check what was
   * added. Without a baseline (or with `full`) every locked package is checked.
   * The baseline is consumed; with `rebaseline` the post-scan snapshot replaces it.
   */
  async scan(
    dir: string,
    scanner: LockfileBatchScanner,
    options: { full?: boolean; rebaseline?: boolean } = {},
  ): Promise<LockfileScanResult & { baselineAt?: number }> {
    const key = path.resolve(dir);
    const before = options.full ? undefined : this.baselines.get(key);
    const after = snapshotLockfiles(key, this.options);
    this.baselines.delete(key);
    if (options.rebaseline) this.baselines.set(key, after);
    const result = await scanLockfileDelta(scanner, before, after, { maxPackages: this.options.maxPackages });
    return { ...result, ...(before ? { baselineAt: before.takenAt } : {}) };
  }
}
