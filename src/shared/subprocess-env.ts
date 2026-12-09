/**
 * Subprocess environment scrubbing — keep the agent's own provider credentials
 * out of the commands it runs.
 *
 * Ported from hermes-agent `tools/environments/local.py`
 * (`_HERMES_PROVIDER_ENV_BLOCKLIST`, `_sanitize_subprocess_env`) and
 * `tools/env_passthrough.py` (session passthrough allowlist, GHSA-rhgp-j443-p4rf).
 *
 * bee-agent used to launch background tasks with `{ ...process.env }`, so every
 * command the model ran (and every script that command pulled in — a malicious
 * `postinstall`, a prompt-injected `curl`) could read `ANTHROPIC_API_KEY` and
 * friends. This module builds the child environment instead:
 *
 * - `inherit`   — legacy behaviour, the parent env is copied verbatim.
 * - `providers` — (default) drop LLM-provider credentials and bee-agent's own
 *                 secrets (`PROVIDER_CREDENTIAL_ENV_BLOCKLIST`).
 * - `strict`    — additionally drop anything whose *name* looks secret
 *                 (`*_API_KEY`, `*_TOKEN`, `*_SECRET`, `*_PASSWORD`, …).
 *
 * A passthrough allowlist re-admits names stripped by the `strict` heuristic
 * (e.g. a skill that needs `NOTION_TOKEN`), but — exactly like hermes — it can
 * never re-admit a blocklisted provider credential: a skill or config entry
 * asking for `ANTHROPIC_API_KEY` is refused and reported. The only way to hand
 * a provider key to a child is an explicit `BEE_FORCE_<NAME>` entry in the
 * per-launch `extra` env, which is a deliberate call-site decision rather than
 * something a skill manifest can smuggle in.
 */

export type SubprocessEnvMode = "inherit" | "providers" | "strict";

export type SubprocessEnvPolicy = {
  mode: SubprocessEnvMode;
  /** Names allowed through the `strict` heuristic. Blocklisted names are ignored. */
  passthrough?: readonly string[];
};

export const DEFAULT_SUBPROCESS_ENV_POLICY: SubprocessEnvPolicy = { mode: "providers" };

/** Prefix on an `extra` key that forces the un-prefixed name through any scrub. */
export const FORCE_ENV_PREFIX = "BEE_FORCE_";

/**
 * LLM-provider credentials / endpoints and bee-agent's own secrets. These are
 * the agent's keys, not the user's project's, so a child process never needs
 * them implicitly. Endpoint overrides (`*_BASE_URL`) are included because
 * redirecting a child's SDK to an attacker host is as bad as leaking the key.
 */
export const PROVIDER_CREDENTIAL_ENV_BLOCKLIST: ReadonlySet<string> = new Set([
  // Anthropic / Claude
  "ANTHROPIC_API_KEY",
  "ANTHROPIC_AUTH_TOKEN",
  "ANTHROPIC_TOKEN",
  "ANTHROPIC_BASE_URL",
  "CLAUDE_CODE_OAUTH_TOKEN",
  "CLAUDE_API_KEY",
  // OpenAI-compatible
  "OPENAI_API_KEY",
  "OPENAI_BASE_URL",
  "OPENAI_API_BASE",
  "OPENAI_ORG_ID",
  "OPENAI_ORGANIZATION",
  "AZURE_OPENAI_API_KEY",
  "AZURE_OPENAI_ENDPOINT",
  "OPENROUTER_API_KEY",
  // Other model providers
  "GOOGLE_API_KEY",
  "GEMINI_API_KEY",
  "DEEPSEEK_API_KEY",
  "MISTRAL_API_KEY",
  "GROQ_API_KEY",
  "TOGETHER_API_KEY",
  "PERPLEXITY_API_KEY",
  "COHERE_API_KEY",
  "FIREWORKS_API_KEY",
  "XAI_API_KEY",
  "MOONSHOT_API_KEY",
  "HELICONE_API_KEY",
  "FIRECRAWL_API_KEY",
  "AWS_BEARER_TOKEN_BEDROCK",
  // bee-agent / operator secrets
  "OPERATOR_VAPID_PRIVATE_KEY",
  "OPERATOR_CONTROL_TOKEN",
  "BEE_AGENT_API_KEY",
]);

/** Name fragments that mark an env var as secret-looking (strict mode). */
const SECRET_NAME_PATTERN =
  /(?:^|_)(?:API_?KEY|ACCESS_?KEY|SECRET(?:_?KEY)?|TOKEN|PASSWORD|PASSWD|PRIVATE_?KEY|CREDENTIALS?|AUTH|SESSION_?KEY)(?:_|$)/i;

/** Process/deployment settings that are never treated as secrets, even in strict mode. */
const ALWAYS_SAFE_ENV = new Set([
  "PATH",
  "HOME",
  "USER",
  "LOGNAME",
  "SHELL",
  "LANG",
  "LC_ALL",
  "TZ",
  "PWD",
  "TMPDIR",
  "TERM",
  "SSH_AUTH_SOCK", // a socket path, not key material; git/ssh need it
  "GPG_AGENT_INFO",
]);

export function isProviderCredentialEnv(name: string): boolean {
  return PROVIDER_CREDENTIAL_ENV_BLOCKLIST.has(name);
}

export function isSecretLikeEnvName(name: string): boolean {
  if (ALWAYS_SAFE_ENV.has(name)) return false;
  if (isProviderCredentialEnv(name)) return true;
  return SECRET_NAME_PATTERN.test(name);
}

/**
 * Parse a raw `security.subprocessEnv` value. Accepts a mode string, a boolean
 * (`true` → providers, `false` → inherit), or `{ mode, passthrough }`.
 * Returns `undefined` for an unrecognised value.
 */
export function parseSubprocessEnvPolicy(raw: unknown): SubprocessEnvPolicy | undefined {
  if (raw === true) return { mode: "providers" };
  if (raw === false) return { mode: "inherit" };
  if (typeof raw === "string") {
    const mode = parseMode(raw);
    return mode ? { mode } : undefined;
  }
  if (raw && typeof raw === "object" && !Array.isArray(raw)) {
    const obj = raw as Record<string, unknown>;
    const mode = obj.mode === undefined ? "providers" : parseMode(obj.mode);
    if (!mode) return undefined;
    const passthrough = Array.isArray(obj.passthrough)
      ? obj.passthrough.filter((v): v is string => typeof v === "string" && v.trim() !== "").map((v) => v.trim())
      : [];
    return passthrough.length > 0 ? { mode, passthrough } : { mode };
  }
  return undefined;
}

function parseMode(raw: unknown): SubprocessEnvMode | undefined {
  if (typeof raw !== "string") return undefined;
  switch (raw.trim().toLowerCase().replace(/[_\s]+/g, "-")) {
    case "inherit":
    case "off":
    case "none":
      return "inherit";
    case "providers":
    case "scrub":
    case "scrub-providers":
    case "on":
    case "default":
      return "providers";
    case "strict":
    case "scrub-secrets":
      return "strict";
    default:
      return undefined;
  }
}

/**
 * Session-scoped passthrough allowlist (hermes `register_env_passthrough`).
 * Provider credentials are refused so a skill manifest cannot defeat the scrub.
 */
export class EnvPassthroughRegistry {
  private readonly allowed = new Set<string>();

  /** Register names; returns the ones that were refused (provider credentials / invalid). */
  register(names: Iterable<string>): { registered: string[]; refused: string[] } {
    const registered: string[] = [];
    const refused: string[] = [];
    for (const raw of names) {
      const name = raw.trim();
      if (!name) continue;
      if (isProviderCredentialEnv(name) || !/^[A-Za-z_][A-Za-z0-9_]*$/.test(name)) {
        refused.push(name);
        continue;
      }
      if (!this.allowed.has(name)) registered.push(name);
      this.allowed.add(name);
    }
    return { registered, refused };
  }

  has(name: string): boolean {
    return this.allowed.has(name);
  }

  list(): string[] {
    return [...this.allowed].sort();
  }

  clear(): void {
    this.allowed.clear();
  }
}

export type SanitizedSubprocessEnv = {
  env: Record<string, string>;
  /** Names removed from the child env (sorted; values are never reported). */
  removed: string[];
  /** Passthrough entries that were refused because they name provider credentials. */
  refusedPassthrough: string[];
  /** Names admitted via a `BEE_FORCE_` extra entry. */
  forced: string[];
};

/**
 * Build a child-process environment from `base` (usually `process.env`) plus
 * per-launch `extra` values. `extra` is subject to the same scrub — a launcher
 * that wants to hand a provider credential to a child must use
 * `BEE_FORCE_<NAME>` explicitly.
 */
export function sanitizeSubprocessEnv(
  base: Record<string, string | undefined>,
  extra: Record<string, string | undefined> = {},
  policy: SubprocessEnvPolicy = DEFAULT_SUBPROCESS_ENV_POLICY,
  registry?: EnvPassthroughRegistry,
): SanitizedSubprocessEnv {
  const refusedPassthrough: string[] = [];
  const passthrough = new Set<string>();
  for (const name of policy.passthrough ?? []) {
    if (isProviderCredentialEnv(name)) refusedPassthrough.push(name);
    else passthrough.add(name);
  }
  for (const name of registry?.list() ?? []) passthrough.add(name);

  const keep = (name: string): boolean => {
    if (policy.mode === "inherit") return true;
    if (isProviderCredentialEnv(name)) return false;
    if (policy.mode === "strict" && isSecretLikeEnvName(name)) return passthrough.has(name);
    return true;
  };

  const env: Record<string, string> = {};
  const removed = new Set<string>();
  const forced: string[] = [];
  const admit = (name: string, value: string | undefined) => {
    if (value === undefined) return;
    if (name.startsWith(FORCE_ENV_PREFIX) && name.length > FORCE_ENV_PREFIX.length) {
      // Only honoured in `extra`; a forced name in the inherited env is dropped
      // so the parent shell cannot pre-arm a bypass for every child.
      removed.add(name);
      return;
    }
    if (keep(name)) {
      env[name] = value;
      removed.delete(name);
    } else {
      removed.add(name);
    }
  };

  for (const [name, value] of Object.entries(base)) admit(name, value);
  for (const [name, value] of Object.entries(extra)) {
    if (value === undefined) continue;
    if (name.startsWith(FORCE_ENV_PREFIX) && name.length > FORCE_ENV_PREFIX.length) {
      const real = name.slice(FORCE_ENV_PREFIX.length);
      env[real] = value;
      removed.delete(real);
      forced.push(real);
      continue;
    }
    admit(name, value);
  }

  return {
    env,
    removed: [...removed].sort(),
    refusedPassthrough: refusedPassthrough.sort(),
    forced: forced.sort(),
  };
}

/** Human-readable one-liner for logs/events; never includes values. */
export function describeSubprocessEnvScrub(result: SanitizedSubprocessEnv, policy: SubprocessEnvPolicy): string {
  if (policy.mode === "inherit") return "subprocess env: inherit (no scrubbing)";
  const parts = [`subprocess env: ${policy.mode}, removed ${result.removed.length}`];
  if (result.removed.length > 0) parts.push(`(${result.removed.join(", ")})`);
  if (result.forced.length > 0) parts.push(`forced ${result.forced.join(", ")}`);
  if (result.refusedPassthrough.length > 0) parts.push(`refused passthrough ${result.refusedPassthrough.join(", ")}`);
  return parts.join(" ");
}
