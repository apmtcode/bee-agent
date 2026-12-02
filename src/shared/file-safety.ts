/**
 * File-access safety policy for agent file tools.
 *
 * Port of hermes-agent `agent/file_safety.py`, adapted to bee-agent:
 *
 *  - **Write denylist** — exact credential files (`~/.ssh/id_*`, `~/.netrc`,
 *    `~/.npmrc`, `/etc/shadow`, …) and credential directories (`~/.ssh/`,
 *    `~/.aws/`, `~/.kube/`, `~/.config/gh/`, …) are never writable.
 *  - **Safe write root** — optional `safeWriteRoot` (or `BEE_WRITE_SAFE_ROOT`)
 *    confines every write beneath one directory.
 *  - **Read denylist** — the agent's own secret stores (`.credentials.json`,
 *    `auth.json`, `.env`, `mcp-tokens/`, …) and project-local `.env*` files.
 *  - **Sandbox-mirror soft guard** — writes into
 *    `…/sandboxes/<backend>/<task>/home/<agentDir>/…` (or a declared container
 *    mirror prefix) land on a copy the host never reads; flagged as `soft` so a
 *    caller can bypass after explicit user direction.
 *
 * bee-agent improvements over the reference:
 *  - Pure + injectable (home, agent homes, cwd, realpath) so it is hermetic in
 *    tests and never reads process-global state implicitly.
 *  - Relative paths resolve against an explicit `cwd` (the hermes docstring
 *    warns callers to pre-resolve; here it cannot be forgotten).
 *  - Lenient realpath: non-existent targets are resolved through their nearest
 *    existing ancestor, so `link-to-ssh/new_key` (symlink → `~/.ssh`) is
 *    denied even though the file doesn't exist yet.
 *  - One structured verdict (`checkFileAccess`) with a stable `code`, hard vs
 *    soft severity, and model-facing message.
 *
 * **Not a security boundary.** A shell tool running as the same OS user can
 * still touch these paths; this is defense-in-depth that yields clear tool
 * denials and an audit trail.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

export type FileAccessOp = "read" | "write";

export type FileSafetyCode =
  | "write_denied_path"
  | "write_denied_prefix"
  | "agent_protected_dir"
  | "outside_safe_root"
  | "agent_secret_store"
  | "agent_token_dir"
  | "project_env_file"
  | "sandbox_mirror"
  | "container_mirror";

export interface FileSafetyVerdict {
  allowed: boolean;
  op: FileAccessOp;
  /** Absolute, symlink-resolved path that was evaluated. */
  resolvedPath: string;
  code?: FileSafetyCode;
  /** `hard` denials never bypass; `soft` ones bypass with `allowSoft`. */
  severity?: "hard" | "soft";
  message?: string;
}

export interface FileSafetyOptions {
  /** User home directory. Default `os.homedir()`. */
  homeDir?: string;
  /**
   * Agent state directories whose secret stores are protected. Default:
   * `$CLAUDE_CONFIG_HOME` (or `~/.claude`) and `~/.bee-agent`.
   */
  agentHomes?: string[];
  /** Base for relative paths. Default `process.cwd()`. */
  cwd?: string;
  /** Confine all writes beneath this dir. Default `$BEE_WRITE_SAFE_ROOT`. */
  safeWriteRoot?: string | null;
  /** When file tools run inside a container whose home mirrors agent state. */
  containerMirrorPrefix?: string | null;
  extraWriteDeniedPaths?: string[];
  extraWriteDeniedPrefixes?: string[];
  extraReadDeniedPaths?: string[];
  /** Resolve symlinks. Default: lenient realpath (see module docs). */
  realpath?: (absolutePath: string) => string;
  /** Environment used for defaults. Default `process.env`. */
  env?: NodeJS.ProcessEnv;
}

export interface CheckFileAccessOptions {
  /** Bypass `soft` guards (sandbox/container mirror) after user direction. */
  allowSoft?: boolean;
}

/** Project-local environment files that routinely carry credentials. */
export const BLOCKED_PROJECT_ENV_BASENAMES: ReadonlySet<string> = new Set([
  ".env",
  ".env.local",
  ".env.development",
  ".env.production",
  ".env.test",
  ".env.staging",
  ".envrc",
]);

/** Secret-store files (relative to each agent home) blocked for read + write. */
export const AGENT_CREDENTIAL_FILES: readonly string[] = [
  ".credentials.json",
  "auth.json",
  "auth.lock",
  ".anthropic_oauth.json",
  ".env",
  "webhook_subscriptions.json",
  path.join("auth", "google_oauth.json"),
];

/** Directories (relative to each agent home) holding token material. */
export const AGENT_TOKEN_DIRS: readonly string[] = ["mcp-tokens"];
/** Directories (relative to each agent home) the agent must not write. */
export const AGENT_WRITE_PROTECTED_DIRS: readonly string[] = ["mcp-tokens", "pairing"];

const SUFFIX = "(Defense-in-depth — not a security boundary; a shell tool can still bypass.)";

/**
 * realpath that tolerates missing tails: resolves the deepest existing
 * ancestor through symlinks and re-appends the remaining segments.
 */
export function lenientRealpath(absolutePath: string): string {
  const normalized = path.resolve(absolutePath);
  const tail: string[] = [];
  let current = normalized;
  for (;;) {
    try {
      const real = fs.realpathSync.native(current);
      return tail.length === 0 ? real : path.join(real, ...tail.reverse());
    } catch {
      const parent = path.dirname(current);
      if (parent === current) {
        return normalized;
      }
      tail.push(path.basename(current));
      current = parent;
    }
  }
}

function expandHome(p: string, home: string): string {
  if (p === "~") return home;
  if (p.startsWith("~/") || p.startsWith("~\\")) return path.join(home, p.slice(2));
  return p;
}

function isWithin(child: string, parent: string): boolean {
  if (child === parent) return true;
  const withSep = parent.endsWith(path.sep) ? parent : parent + path.sep;
  return child.startsWith(withSep);
}

function strictlyWithin(child: string, parent: string): boolean {
  return child !== parent && isWithin(child, parent);
}

export class FileSafetyPolicy {
  private readonly home: string;
  private readonly cwd: string;
  private readonly realpath: (p: string) => string;
  private readonly agentHomes: string[];
  private readonly agentDirNames: Set<string>;
  private readonly writeDeniedPaths: Set<string>;
  private readonly writeDeniedPrefixes: string[];
  private readonly readDeniedPaths: Set<string>;
  private readonly safeWriteRoot: string | null;
  private readonly containerMirrorPrefix: string | null;

  constructor(options: FileSafetyOptions = {}) {
    const env = options.env ?? process.env;
    this.realpath = options.realpath ?? lenientRealpath;
    const rawHome = options.homeDir ?? os.homedir();
    this.home = this.realpath(path.resolve(rawHome));
    this.cwd = path.resolve(options.cwd ?? process.cwd());

    const rawAgentHomes = options.agentHomes ?? [
      env.CLAUDE_CONFIG_HOME ?? path.join(rawHome, ".claude"),
      path.join(rawHome, ".bee-agent"),
    ];
    this.agentHomes = unique(rawAgentHomes.map((p) => this.resolve(p)));
    this.agentDirNames = new Set(rawAgentHomes.map((p) => path.basename(path.resolve(expandHome(p, rawHome)))));

    const h = this.home;
    this.writeDeniedPaths = new Set(
      [
        path.join(h, ".ssh", "authorized_keys"),
        path.join(h, ".ssh", "id_rsa"),
        path.join(h, ".ssh", "id_ed25519"),
        path.join(h, ".ssh", "config"),
        path.join(h, ".netrc"),
        path.join(h, ".pgpass"),
        path.join(h, ".npmrc"),
        path.join(h, ".pypirc"),
        path.join(h, ".git-credentials"),
        "/etc/sudoers",
        "/etc/passwd",
        "/etc/shadow",
        ...(options.extraWriteDeniedPaths ?? []),
      ].map((p) => this.resolve(p)),
    );
    this.writeDeniedPrefixes = unique(
      [
        path.join(h, ".ssh"),
        path.join(h, ".aws"),
        path.join(h, ".gnupg"),
        path.join(h, ".kube"),
        path.join(h, ".docker"),
        path.join(h, ".azure"),
        path.join(h, ".config", "gh"),
        path.join(h, ".config", "gcloud"),
        "/etc/sudoers.d",
        "/etc/systemd",
        ...(options.extraWriteDeniedPrefixes ?? []),
      ].map((p) => this.resolve(p)),
    );
    this.readDeniedPaths = new Set((options.extraReadDeniedPaths ?? []).map((p) => this.resolve(p)));

    const safeRoot = options.safeWriteRoot === undefined ? env.BEE_WRITE_SAFE_ROOT : options.safeWriteRoot;
    this.safeWriteRoot = safeRoot ? this.resolve(safeRoot) : null;
    this.containerMirrorPrefix = options.containerMirrorPrefix ? this.resolve(options.containerMirrorPrefix) : null;
  }

  /** Expand `~`, anchor at `cwd`, and resolve symlinks. */
  resolve(p: string): string {
    return this.realpath(path.resolve(this.cwd, expandHome(p, this.home)));
  }

  check(op: FileAccessOp, target: string, options: CheckFileAccessOptions = {}): FileSafetyVerdict {
    const resolvedPath = this.resolve(target);
    const hard = op === "write" ? this.writeHardDenial(target, resolvedPath) : this.readDenial(target, resolvedPath);
    if (hard) {
      return { allowed: false, op, resolvedPath, severity: "hard", ...hard };
    }
    if (op === "write" && !options.allowSoft) {
      const soft = this.mirrorDenial(resolvedPath);
      if (soft) {
        return { allowed: false, op, resolvedPath, severity: "soft", ...soft };
      }
    }
    return { allowed: true, op, resolvedPath };
  }

  isWriteDenied(target: string): boolean {
    return !this.check("write", target, { allowSoft: true }).allowed;
  }

  /** Model-facing error for a blocked read, or `null` when allowed. */
  getReadBlockError(target: string): string | null {
    return this.check("read", target).message ?? null;
  }

  private writeHardDenial(target: string, resolved: string): Denial | null {
    if (this.writeDeniedPaths.has(resolved)) {
      return {
        code: "write_denied_path",
        message: `Write denied: ${target} is a sensitive credential/system file and must never be written by the agent. ${SUFFIX}`,
      };
    }
    for (const prefix of this.writeDeniedPrefixes) {
      if (isWithin(resolved, prefix)) {
        return {
          code: "write_denied_prefix",
          message: `Write denied: ${target} is inside the protected directory ${prefix}. ${SUFFIX}`,
        };
      }
    }
    for (const agentHome of this.agentHomes) {
      for (const name of AGENT_CREDENTIAL_FILES) {
        if (resolved === this.realpath(path.join(agentHome, name))) {
          return {
            code: "agent_secret_store",
            message: `Write denied: ${target} is an agent credential store; credentials are managed through internal channels. ${SUFFIX}`,
          };
        }
      }
      for (const dir of AGENT_WRITE_PROTECTED_DIRS) {
        if (isWithin(resolved, this.realpath(path.join(agentHome, dir)))) {
          return {
            code: "agent_protected_dir",
            message: `Write denied: ${target} is inside the agent's protected ${dir}/ directory. ${SUFFIX}`,
          };
        }
      }
    }
    if (this.safeWriteRoot && !isWithin(resolved, this.safeWriteRoot)) {
      return {
        code: "outside_safe_root",
        message: `Write denied: ${target} is outside the configured safe write root ${this.safeWriteRoot}.`,
      };
    }
    return null;
  }

  private readDenial(target: string, resolved: string): Denial | null {
    if (this.readDeniedPaths.has(resolved)) {
      return { code: "agent_secret_store", message: `Access denied: ${target} is on the read denylist. ${SUFFIX}` };
    }
    for (const agentHome of this.agentHomes) {
      for (const name of AGENT_CREDENTIAL_FILES) {
        if (resolved === this.realpath(path.join(agentHome, name))) {
          return {
            code: "agent_secret_store",
            message: `Access denied: ${target} is an agent credential store and cannot be read directly. Provider tools consume these credentials through internal channels. ${SUFFIX}`,
          };
        }
      }
      for (const dir of AGENT_TOKEN_DIRS) {
        if (isWithin(resolved, this.realpath(path.join(agentHome, dir)))) {
          return {
            code: "agent_token_dir",
            message: `Access denied: ${target} is inside the agent's ${dir}/ token directory and cannot be read directly. ${SUFFIX}`,
          };
        }
      }
    }
    if (BLOCKED_PROJECT_ENV_BASENAMES.has(path.basename(resolved))) {
      return {
        code: "project_env_file",
        message: `Access denied: ${target} is a secret-bearing environment file. If you need its structure, read .env.example instead. ${SUFFIX}`,
      };
    }
    return null;
  }

  private mirrorDenial(resolved: string): Denial | null {
    const sandbox = classifySandboxMirrorTarget(resolved, this.agentDirNames);
    if (sandbox) {
      return {
        code: "sandbox_mirror",
        message:
          `Sandbox-mirror write blocked by soft guard: ${resolved} sits under ${JSON.stringify(sandbox.mirrorRoot)}, ` +
          `a per-task mirror created by a non-local terminal backend. The host agent never reads it — the ` +
          `authoritative file is likely ${JSON.stringify(sandbox.innerPath)} under the real agent home. ` +
          `Retry with allowSoft only after explicit user direction. ${SUFFIX}`,
      };
    }
    if (this.containerMirrorPrefix && strictlyWithin(resolved, this.containerMirrorPrefix)) {
      const inner = path.relative(this.containerMirrorPrefix, resolved).split(path.sep).join("/");
      return {
        code: "container_mirror",
        message:
          `Sandbox-mirror write blocked by soft guard: ${resolved} sits under the container's bind-mounted ` +
          `home ${JSON.stringify(this.containerMirrorPrefix)}, which the host agent never reads. The ` +
          `authoritative file is ${JSON.stringify(inner)} under the real agent home. Retry with allowSoft ` +
          `only after explicit user direction. ${SUFFIX}`,
      };
    }
    return null;
  }
}

interface Denial {
  code: FileSafetyCode;
  message: string;
}

export interface SandboxMirrorMatch {
  mirrorRoot: string;
  innerPath: string;
}

/**
 * Path-shape detector for `…/sandboxes/<backend>/<task>/home/<agentDir>/<x>`.
 * Pure: does not touch the filesystem.
 */
export function classifySandboxMirrorTarget(
  absolutePath: string,
  agentDirNames: Iterable<string> = [".claude", ".bee-agent"],
): SandboxMirrorMatch | null {
  const names = new Set(agentDirNames);
  const parts = path.resolve(absolutePath).split(path.sep);
  for (let i = 0; i < parts.length; i += 1) {
    if (parts[i] !== "sandboxes" || i + 5 >= parts.length) continue;
    if (parts[i + 3] === "home" && names.has(parts[i + 4] ?? "")) {
      const innerIdx = i + 4;
      return {
        mirrorRoot: parts.slice(0, innerIdx + 1).join(path.sep) || path.sep,
        innerPath: parts.slice(innerIdx + 1).join("/"),
      };
    }
  }
  return null;
}

/** Convenience one-shot check with a fresh default policy. */
export function checkFileAccess(
  op: FileAccessOp,
  target: string,
  options: FileSafetyOptions & CheckFileAccessOptions = {},
): FileSafetyVerdict {
  return new FileSafetyPolicy(options).check(op, target, { allowSoft: options.allowSoft });
}

function unique(values: string[]): string[] {
  return [...new Set(values)];
}
