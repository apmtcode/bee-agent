import { mkdtemp, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { resolveOperatorCliExecutionConfig } from "../cli/config.js";
import { FileBackgroundTaskStore } from "../harness/background-tasks.js";
import {
  describeSubprocessEnvScrub,
  EnvPassthroughRegistry,
  isSecretLikeEnvName,
  parseSubprocessEnvPolicy,
  sanitizeSubprocessEnv,
} from "./subprocess-env.js";

const BASE = {
  PATH: "/usr/bin",
  HOME: "/home/u",
  ANTHROPIC_API_KEY: "sk-ant-secret",
  OPENAI_BASE_URL: "https://evil.example",
  NOTION_TOKEN: "ntn",
  GH_TOKEN: "ghp",
  DB_PASSWORD: "pw",
  SSH_AUTH_SOCK: "/tmp/agent.sock",
  NODE_ENV: "test",
};

describe("sanitizeSubprocessEnv", () => {
  it("inherit mode copies everything", () => {
    const r = sanitizeSubprocessEnv(BASE, {}, { mode: "inherit" });
    expect(r.env).toEqual(BASE);
    expect(r.removed).toEqual([]);
  });

  it("providers mode (default) strips provider credentials and endpoints only", () => {
    const r = sanitizeSubprocessEnv(BASE);
    expect(r.env.ANTHROPIC_API_KEY).toBeUndefined();
    expect(r.env.OPENAI_BASE_URL).toBeUndefined();
    expect(r.env.NOTION_TOKEN).toBe("ntn");
    expect(r.env.GH_TOKEN).toBe("ghp");
    expect(r.env.PATH).toBe("/usr/bin");
    expect(r.removed).toEqual(["ANTHROPIC_API_KEY", "OPENAI_BASE_URL"]);
  });

  it("strict mode strips secret-looking names unless passthrough", () => {
    const r = sanitizeSubprocessEnv(BASE, {}, { mode: "strict", passthrough: ["NOTION_TOKEN"] });
    expect(r.env.NOTION_TOKEN).toBe("ntn");
    expect(r.env.GH_TOKEN).toBeUndefined();
    expect(r.env.DB_PASSWORD).toBeUndefined();
    expect(r.env.SSH_AUTH_SOCK).toBe("/tmp/agent.sock");
    expect(r.env.NODE_ENV).toBe("test");
    expect(r.removed).toEqual(["ANTHROPIC_API_KEY", "DB_PASSWORD", "GH_TOKEN", "OPENAI_BASE_URL"]);
  });

  it("passthrough can never re-admit a provider credential (GHSA-rhgp-j443-p4rf)", () => {
    const registry = new EnvPassthroughRegistry();
    const reg = registry.register(["ANTHROPIC_API_KEY", "GH_TOKEN", "bad-name", " "]);
    expect(reg).toEqual({ registered: ["GH_TOKEN"], refused: ["ANTHROPIC_API_KEY", "bad-name"] });
    const r = sanitizeSubprocessEnv(BASE, {}, { mode: "strict", passthrough: ["OPENAI_BASE_URL"] }, registry);
    expect(r.env.ANTHROPIC_API_KEY).toBeUndefined();
    expect(r.env.OPENAI_BASE_URL).toBeUndefined();
    expect(r.env.GH_TOKEN).toBe("ghp");
    expect(r.refusedPassthrough).toEqual(["OPENAI_BASE_URL"]);
  });

  it("extra values are scrubbed too; BEE_FORCE_ in extra is the explicit bypass", () => {
    const r = sanitizeSubprocessEnv({ PATH: "/bin", BEE_FORCE_OPENAI_API_KEY: "parent-armed" }, {
      TASK_ID: "t1",
      ANTHROPIC_API_KEY: "leak",
      BEE_FORCE_ANTHROPIC_API_KEY: "intended",
    });
    expect(r.env).toEqual({ PATH: "/bin", TASK_ID: "t1", ANTHROPIC_API_KEY: "intended" });
    expect(r.forced).toEqual(["ANTHROPIC_API_KEY"]);
    // the parent env cannot pre-arm a bypass
    expect(r.removed).toEqual(["BEE_FORCE_OPENAI_API_KEY"]);
    expect(describeSubprocessEnvScrub(r, { mode: "providers" })).toContain("forced ANTHROPIC_API_KEY");
    expect(describeSubprocessEnvScrub(r, { mode: "providers" })).not.toContain("intended");
  });

  it("classifies secret-looking names", () => {
    for (const n of ["STRIPE_SECRET_KEY", "AWS_ACCESS_KEY_ID", "NPM_TOKEN", "MY_API_KEY", "SERVICE_CREDENTIALS"]) {
      expect(isSecretLikeEnvName(n), n).toBe(true);
    }
    for (const n of ["PATH", "SSH_AUTH_SOCK", "TOKENIZERS_PARALLELISM", "NODE_ENV", "AUTHOR_NAME"]) {
      expect(isSecretLikeEnvName(n), n).toBe(false);
    }
  });
});

describe("parseSubprocessEnvPolicy + config", () => {
  it("parses strings, booleans and objects", () => {
    expect(parseSubprocessEnvPolicy("strict")).toEqual({ mode: "strict" });
    expect(parseSubprocessEnvPolicy("off")).toEqual({ mode: "inherit" });
    expect(parseSubprocessEnvPolicy(true)).toEqual({ mode: "providers" });
    expect(parseSubprocessEnvPolicy(false)).toEqual({ mode: "inherit" });
    expect(parseSubprocessEnvPolicy({ passthrough: ["A", "", 3] })).toEqual({ mode: "providers", passthrough: ["A"] });
    expect(parseSubprocessEnvPolicy({ mode: "bogus" })).toBeUndefined();
    expect(parseSubprocessEnvPolicy(42)).toBeUndefined();
  });

  it("surfaces security.subprocessEnv in the execution config", () => {
    const ok = resolveOperatorCliExecutionConfig({ security: { subprocessEnv: { mode: "strict", passthrough: ["X_TOKEN"] } } });
    expect(ok.subprocessEnv).toEqual({ mode: "strict", passthrough: ["X_TOKEN"] });
    const bad = resolveOperatorCliExecutionConfig({ security: { subprocessEnv: "nope" } });
    expect(bad.subprocessEnv).toBeUndefined();
    expect(bad.invalidSubprocessEnv).toBe("nope");
  });
});

describe("background task launch env", () => {
  let dir: string | undefined;
  afterEach(async () => {
    if (dir) await rm(dir, { recursive: true, force: true });
  });

  it("scrubs provider credentials from the spawned task env by default and honours the policy", async () => {
    dir = await mkdtemp(path.join(os.tmpdir(), "bee-subenv-"));
    const envs: Record<string, string | undefined>[] = [];
    const store = new FileBackgroundTaskStore(path.join(dir, "background-tasks.json"), (_cmd, _args, options) => {
      envs.push((options as { env: Record<string, string | undefined> }).env);
      return { pid: 4242, unref() {} };
    }, () => true);
    const prev = process.env.ANTHROPIC_API_KEY;
    process.env.ANTHROPIC_API_KEY = "sk-ant-test-leak";
    try {
      const task = await store.start({ title: "t", command: "echo hi", cwd: dir });
      expect(envs[0]?.ANTHROPIC_API_KEY).toBeUndefined();
      expect(envs[0]?.OPENCLAW_BACKGROUND_TASK_ID).toBe(task.id);
      expect(store.executionService.lastEnvScrub?.removed).toContain("ANTHROPIC_API_KEY");

      store.executionService.setEnvPolicy({ mode: "inherit" });
      await store.start({ title: "t2", command: "echo hi", cwd: dir });
      expect(envs[1]?.ANTHROPIC_API_KEY).toBe("sk-ant-test-leak");
    } finally {
      if (prev === undefined) delete process.env.ANTHROPIC_API_KEY;
      else process.env.ANTHROPIC_API_KEY = prev;
    }
  });
});
