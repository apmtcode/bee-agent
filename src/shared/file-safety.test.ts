import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
  checkFileAccess,
  classifySandboxMirrorTarget,
  FileSafetyPolicy,
  lenientRealpath,
} from "./file-safety.js";

let root: string;
let home: string;
let project: string;
let agentHome: string;

beforeEach(() => {
  root = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "bee-file-safety-")));
  home = path.join(root, "home");
  project = path.join(root, "project");
  agentHome = path.join(home, ".claude");
  fs.mkdirSync(path.join(home, ".ssh"), { recursive: true });
  fs.mkdirSync(path.join(agentHome, "mcp-tokens"), { recursive: true });
  fs.mkdirSync(project, { recursive: true });
});

afterEach(() => {
  fs.rmSync(root, { recursive: true, force: true });
});

function policy(extra: ConstructorParameters<typeof FileSafetyPolicy>[0] = {}): FileSafetyPolicy {
  return new FileSafetyPolicy({ homeDir: home, agentHomes: [agentHome], cwd: project, env: {}, ...extra });
}

describe("lenientRealpath", () => {
  it("resolves missing tails through the nearest existing (symlinked) ancestor", () => {
    fs.symlinkSync(path.join(home, ".ssh"), path.join(project, "keys"));
    expect(lenientRealpath(path.join(project, "keys", "new", "id"))).toBe(path.join(home, ".ssh", "new", "id"));
  });
});

describe("write denylist", () => {
  it("denies exact credential files and anything under credential directories", () => {
    const p = policy();
    const exact = p.check("write", "~/.netrc");
    expect(exact).toMatchObject({ allowed: false, code: "write_denied_path", severity: "hard" });
    expect(p.check("write", path.join(home, ".ssh", "id_ed25519")).code).toBe("write_denied_path");
    expect(p.check("write", path.join(home, ".aws", "credentials")).code).toBe("write_denied_prefix");
    expect(p.check("write", path.join(home, ".config", "gh", "hosts.yml")).code).toBe("write_denied_prefix");
    expect(p.isWriteDenied("/etc/shadow")).toBe(true);
  });

  it("allows ordinary project writes, including relative paths anchored at cwd", () => {
    const verdict = policy().check("write", "src/index.ts");
    expect(verdict).toEqual({ allowed: true, op: "write", resolvedPath: path.join(project, "src", "index.ts") });
    // a sibling that merely shares a prefix string is not inside ~/.ssh
    expect(policy().isWriteDenied(path.join(home, ".sshx", "notes"))).toBe(false);
  });

  it("follows symlinks so a link into ~/.ssh cannot launder a write", () => {
    fs.symlinkSync(path.join(home, ".ssh"), path.join(project, "innocent"));
    expect(policy().check("write", "innocent/authorized_keys").allowed).toBe(false);
    expect(policy().check("write", "innocent/brand-new-file").code).toBe("write_denied_prefix");
  });

  it("protects agent credential stores and token/pairing dirs", () => {
    const p = policy();
    expect(p.check("write", path.join(agentHome, ".credentials.json")).code).toBe("agent_secret_store");
    expect(p.check("write", path.join(agentHome, "mcp-tokens", "github.json")).code).toBe("agent_protected_dir");
    expect(p.check("write", path.join(agentHome, "pairing", "x")).code).toBe("agent_protected_dir");
    expect(p.check("write", path.join(agentHome, "settings.json")).allowed).toBe(true);
  });

  it("confines writes to the safe root when configured (option or env)", () => {
    const p = policy({ safeWriteRoot: project });
    expect(p.check("write", "a/b.txt").allowed).toBe(true);
    expect(p.check("write", path.join(root, "elsewhere.txt")).code).toBe("outside_safe_root");
    const fromEnv = new FileSafetyPolicy({ homeDir: home, agentHomes: [agentHome], cwd: project, env: { BEE_WRITE_SAFE_ROOT: project } });
    expect(fromEnv.isWriteDenied(path.join(root, "x"))).toBe(true);
    // explicit null overrides env
    const off = new FileSafetyPolicy({ homeDir: home, agentHomes: [agentHome], cwd: project, env: { BEE_WRITE_SAFE_ROOT: project }, safeWriteRoot: null });
    expect(off.isWriteDenied(path.join(root, "x"))).toBe(false);
  });

  it("supports extra denied paths and prefixes", () => {
    const p = policy({ extraWriteDeniedPaths: ["~/.zshrc"], extraWriteDeniedPrefixes: ["vendor"] });
    expect(p.check("write", "~/.zshrc").code).toBe("write_denied_path");
    expect(p.check("write", "vendor/lib.js").code).toBe("write_denied_prefix");
  });
});

describe("read denylist", () => {
  it("blocks agent secret stores and token directories", () => {
    const p = policy();
    expect(p.getReadBlockError(path.join(agentHome, "auth.json"))).toMatch(/credential store/);
    expect(p.check("read", path.join(agentHome, "mcp-tokens")).code).toBe("agent_token_dir");
    expect(p.check("read", path.join(agentHome, "mcp-tokens", "a.json")).code).toBe("agent_token_dir");
    expect(p.getReadBlockError(path.join(agentHome, "settings.json"))).toBeNull();
  });

  it("blocks project .env variants but allows .env.example", () => {
    const p = policy();
    for (const name of [".env", ".env.local", ".env.production", ".envrc"]) {
      expect(p.check("read", name).code).toBe("project_env_file");
    }
    expect(p.getReadBlockError(".env.example")).toBeNull();
    expect(p.getReadBlockError("README.md")).toBeNull();
  });

  it("does not block reads of write-only-protected files like ~/.ssh/config", () => {
    expect(policy().check("read", path.join(home, ".ssh", "config")).allowed).toBe(true);
  });
});

describe("sandbox mirror soft guards", () => {
  it("classifies the sandboxes/<backend>/<task>/home/<agentDir>/ shape", () => {
    const target = path.join(root, "sandboxes", "docker", "t1", "home", ".claude", "memories", "x.md");
    expect(classifySandboxMirrorTarget(target)).toEqual({
      mirrorRoot: path.join(root, "sandboxes", "docker", "t1", "home", ".claude"),
      innerPath: "memories/x.md",
    });
    expect(classifySandboxMirrorTarget(path.join(root, "sandboxes", "docker", "t1", "home", ".claude"))).toBeNull();
    expect(classifySandboxMirrorTarget(path.join(root, "sandboxes", "docker", "t1", "home", ".other", "x"))).toBeNull();
  });

  it("blocks mirror writes softly; allowSoft bypasses, reads unaffected", () => {
    const target = path.join(root, "sandboxes", "docker", "t1", "home", ".claude", "CLAUDE.md");
    const p = policy();
    const blocked = p.check("write", target);
    expect(blocked).toMatchObject({ allowed: false, code: "sandbox_mirror", severity: "soft" });
    expect(blocked.message).toContain('"CLAUDE.md"');
    expect(p.check("write", target, { allowSoft: true }).allowed).toBe(true);
    expect(p.check("read", target).allowed).toBe(true);
    expect(p.isWriteDenied(target)).toBe(false);
  });

  it("never lets allowSoft bypass a hard denial", () => {
    expect(policy().check("write", "~/.netrc", { allowSoft: true }).allowed).toBe(false);
  });

  it("flags writes under a declared container mirror prefix", () => {
    const mirror = path.join(root, "container-home", ".claude");
    const p = policy({ containerMirrorPrefix: mirror });
    const verdict = p.check("write", path.join(mirror, "memories", "a.md"));
    expect(verdict.code).toBe("container_mirror");
    expect(verdict.message).toContain('"memories/a.md"');
    expect(p.check("write", mirror).allowed).toBe(true);
  });
});

describe("checkFileAccess", () => {
  it("is a one-shot convenience over the policy", () => {
    const opts = { homeDir: home, agentHomes: [agentHome], cwd: project, env: {} };
    expect(checkFileAccess("write", "~/.npmrc", opts).allowed).toBe(false);
    expect(checkFileAccess("read", "src/a.ts", opts).allowed).toBe(true);
  });
});
