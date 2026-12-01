/**
 * Pattern-based secret redaction for logs, tool output, transcripts, and
 * training exports.
 *
 * Ported (and adapted) from hermes-agent `agent/redact.py`. bee-agent's
 * capture/training pipeline previously relied solely on *manually supplied*
 * redacted fields during review; anything a reviewer missed (an API key echoed
 * by a tool, an `Authorization:` header in a curl transcript, a DB connection
 * string) flowed straight into exported training manifests. This module is the
 * automatic, defence-in-depth backstop.
 *
 * Design notes:
 * - Pure, synchronous, dependency-free; safe to call on any string.
 * - Every regex is gated behind a cheap substring pre-check so clean text
 *   (the overwhelmingly common case) costs a handful of `includes` calls.
 * - Long tokens keep a 6-char head / 4-char tail for debuggability; short
 *   tokens are fully masked.
 * - URL query-string redaction is intentionally OFF (as in hermes): magic
 *   links / OAuth callbacks the agent must follow would break. Known
 *   credential shapes inside URLs are still caught by prefix/JWT patterns.
 */

export type SecretKind =
  | "prefixed-token"
  | "env-assignment"
  | "json-field"
  | "authorization-header"
  | "api-key-header"
  | "telegram-token"
  | "private-key"
  | "connection-string"
  | "url-userinfo"
  | "jwt";

export type RedactOptions = {
  /**
   * Text is known to be source code: skip the ENV-assignment and JSON-field
   * heuristics, which false-positive on constants (`MAX_TOKENS=4096`) and
   * fixtures (`"apiKey": "test"`). All other patterns still apply.
   */
  codeFile?: boolean;
  /** Restrict redaction to these kinds (default: all). */
  kinds?: readonly SecretKind[];
};

export type MaskOptions = {
  head?: number;
  tail?: number;
  /** Values shorter than this are fully replaced with `placeholder`. */
  floor?: number;
  placeholder?: string;
  empty?: string;
};

/** Mask a secret for display, keeping `head`/`tail` chars when long enough. */
export function maskSecret(value: string | null | undefined, options: MaskOptions = {}): string {
  const { head = 4, tail = 4, floor = 12, placeholder = "***", empty = "" } = options;
  if (!value) return empty;
  if (value.length < floor) return placeholder;
  return `${value.slice(0, head)}...${value.slice(value.length - tail)}`;
}

function maskToken(token: string): string {
  if (!token) return "***";
  return maskSecret(token, { head: 6, tail: 4, floor: 18 });
}

// Known vendor credential prefixes. Every entry must start with a literal
// (no regex metachar before the first literal run) so the substring pre-screen
// derived below can never produce a false negative.
const PREFIX_PATTERNS: readonly string[] = [
  "sk-[A-Za-z0-9_-]{10,}", // OpenAI / OpenRouter / Anthropic (sk-ant-*)
  "ghp_[A-Za-z0-9]{10,}", // GitHub PAT (classic)
  "github_pat_[A-Za-z0-9_]{10,}", // GitHub PAT (fine-grained)
  "gho_[A-Za-z0-9]{10,}",
  "ghu_[A-Za-z0-9]{10,}",
  "ghs_[A-Za-z0-9]{10,}",
  "ghr_[A-Za-z0-9]{10,}",
  "xox[baprs]-[A-Za-z0-9-]{10,}", // Slack
  "AIza[A-Za-z0-9_-]{30,}", // Google API keys
  "pplx-[A-Za-z0-9]{10,}", // Perplexity
  "fc-[A-Za-z0-9]{10,}", // Firecrawl
  "AKIA[A-Z0-9]{16}", // AWS access key id
  "sk_live_[A-Za-z0-9]{10,}", // Stripe
  "sk_test_[A-Za-z0-9]{10,}",
  "rk_live_[A-Za-z0-9]{10,}",
  "SG\\.[A-Za-z0-9_-]{10,}", // SendGrid
  "hf_[A-Za-z0-9]{10,}", // HuggingFace
  "r8_[A-Za-z0-9]{10,}", // Replicate
  "npm_[A-Za-z0-9]{10,}", // npm
  "pypi-[A-Za-z0-9_-]{10,}", // PyPI
  "dop_v1_[A-Za-z0-9]{10,}", // DigitalOcean
  "doo_v1_[A-Za-z0-9]{10,}",
  "gsk_[A-Za-z0-9]{10,}", // Groq
  "xai-[A-Za-z0-9]{30,}", // xAI
  "tvly-[A-Za-z0-9]{10,}", // Tavily
  "exa_[A-Za-z0-9]{10,}", // Exa
  "ntn_[A-Za-z0-9]{10,}", // Notion
  "glpat-[A-Za-z0-9_-]{10,}", // GitLab PAT
  "vercel_[A-Za-z0-9_-]{10,}", // Vercel (vercel_blob_rw_* etc.)
];

const PREFIX_RE = new RegExp(`(?<![A-Za-z0-9_-])(${PREFIX_PATTERNS.join("|")})(?![A-Za-z0-9_-])`, "g");

function literalPrefix(pattern: string): string {
  const meta = "[(\\.?*+|{^$";
  for (let i = 0; i < pattern.length; i++) {
    if (meta.includes(pattern[i]!)) return pattern.slice(0, i);
  }
  return pattern;
}

/** Literal substrings every prefix match must contain (pre-screen). */
export const PREFIX_SUBSTRINGS: readonly string[] = Object.freeze(PREFIX_PATTERNS.map(literalPrefix));

const SECRET_ENV_NAMES = "(?:API_?KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH)";
const ENV_ASSIGN_RE = new RegExp(
  `([A-Z0-9_]{0,50}${SECRET_ENV_NAMES}[A-Z0-9_]{0,50})\\s*=\\s*(['"]?)(\\S+?)\\2(?=\\s|$|[;,])`,
  "g",
);

const JSON_KEY_NAMES =
  "(?:api_?key|token|secret|password|access_token|refresh_token|auth_token|bearer|client_secret|private_key|secret_value|key_material)";
const JSON_FIELD_RE = new RegExp(`("${JSON_KEY_NAMES}")\\s*:\\s*"([^"]+)"`, "gi");

const AUTH_HEADER_RE = /((?:Proxy-)?Authorization:\s*)([A-Za-z][\w.+-]*\s+)?(\S+)/gi;
const SECRET_HEADER_RE =
  /((?:x-api-key|x-goog-api-key|api-key|apikey|x-api-token|x-auth-token|x-access-token)\s*:\s*)(\S+)/gi;
const TELEGRAM_RE = /(bot)?(\d{8,}):([-A-Za-z0-9_]{30,})/g;
const PRIVATE_KEY_RE = /-----BEGIN[A-Z ]*PRIVATE KEY-----[\s\S]*?-----END[A-Z ]*PRIVATE KEY-----/g;
const DB_CONNSTR_RE = /((?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|rediss|amqps?):\/\/[^:\s/]+:)([^@\s]+)(@)/gi;
const URL_USERINFO_RE = /((?:https?|wss?|ftp):\/\/[^/\s:@]+:)([^/\s@]+)(@)/gi;
const JWT_RE = /eyJ[A-Za-z0-9_-]{10,}(?:\.[A-Za-z0-9_=-]{4,}){0,2}/g;

type Rule = {
  kind: SecretKind;
  gate: (text: string) => boolean;
  re: RegExp;
  replace: (match: string, ...groups: string[]) => string;
  skipForCode?: boolean;
};

const RULES: readonly Rule[] = [
  {
    kind: "private-key",
    gate: (t) => t.includes("BEGIN") && t.includes("-----"),
    re: PRIVATE_KEY_RE,
    replace: () => "[REDACTED PRIVATE KEY]",
  },
  {
    kind: "prefixed-token",
    gate: (t) => PREFIX_SUBSTRINGS.some((p) => t.includes(p)),
    re: PREFIX_RE,
    replace: (_m, token) => maskToken(token!),
  },
  {
    kind: "env-assignment",
    gate: (t) => t.includes("="),
    re: ENV_ASSIGN_RE,
    replace: (_m, name, quote, value) => `${name}=${quote}${maskToken(value!)}${quote}`,
    skipForCode: true,
  },
  {
    kind: "json-field",
    gate: (t) => t.includes(":") && t.includes('"'),
    re: JSON_FIELD_RE,
    replace: (_m, key, value) => `${key}: "${maskToken(value!)}"`,
    skipForCode: true,
  },
  {
    kind: "authorization-header",
    gate: (t) => /uthorization/i.test(t),
    re: AUTH_HEADER_RE,
    replace: (_m, prefix, scheme, value) => `${prefix}${scheme ?? ""}${maskToken(value!)}`,
  },
  {
    kind: "api-key-header",
    gate: (t) => t.includes(":"),
    re: SECRET_HEADER_RE,
    replace: (_m, prefix, value) => `${prefix}${maskToken(value!)}`,
  },
  {
    kind: "telegram-token",
    gate: (t) => t.includes(":"),
    re: TELEGRAM_RE,
    replace: (_m, bot, digits) => `${bot ?? ""}${digits}:***`,
  },
  {
    kind: "connection-string",
    gate: (t) => t.includes("://"),
    re: DB_CONNSTR_RE,
    replace: (_m, head, _pw, at) => `${head}***${at}`,
  },
  {
    kind: "url-userinfo",
    gate: (t) => t.includes("://") && t.includes("@"),
    re: URL_USERINFO_RE,
    replace: (_m, head, _pw, at) => `${head}***${at}`,
  },
  {
    kind: "jwt",
    gate: (t) => t.includes("eyJ"),
    re: JWT_RE,
    replace: (m) => maskToken(m),
  },
];

function activeRules(options: RedactOptions): Rule[] {
  const kinds = options.kinds ? new Set(options.kinds) : undefined;
  return RULES.filter((rule) => (!kinds || kinds.has(rule.kind)) && !(options.codeFile && rule.skipForCode));
}

/** Apply every redaction pattern to `text`. Non-matching text is returned unchanged. */
export function redactSecrets(text: string, options: RedactOptions = {}): string {
  if (!text) return text;
  let out = text;
  for (const rule of activeRules(options)) {
    if (!rule.gate(out)) continue;
    rule.re.lastIndex = 0;
    out = out.replace(rule.re, (match: string, ...rest: unknown[]) => {
      // `rest` ends with (offset, input[, groups]); keep only capture groups.
      const groups = rest.filter((_, i) => i < rest.length - 2).map((g) => g as string);
      return rule.replace(match, ...groups);
    });
  }
  return out;
}

export type SecretFinding = { kind: SecretKind; index: number; length: number };

/**
 * Locate secrets without modifying text (for gating / reporting). Findings are
 * computed against the original text per rule, so overlapping matches across
 * kinds may both be reported.
 */
export function findSecrets(text: string, options: RedactOptions = {}): SecretFinding[] {
  if (!text) return [];
  const findings: SecretFinding[] = [];
  for (const rule of activeRules(options)) {
    if (!rule.gate(text)) continue;
    const re = new RegExp(rule.re.source, rule.re.flags);
    for (const match of text.matchAll(re)) {
      findings.push({ kind: rule.kind, index: match.index ?? 0, length: match[0].length });
    }
  }
  return findings.sort((a, b) => a.index - b.index);
}

export function containsSecrets(text: string, options: RedactOptions = {}): boolean {
  return findSecrets(text, options).length > 0;
}

/**
 * Object keys whose values are always fully masked by `redactSecretsDeep`.
 * Exact (case-insensitive) match — `token_count` / `session_id` must NOT match.
 */
export const SENSITIVE_KEYS: ReadonlySet<string> = new Set([
  "access_token",
  "refresh_token",
  "id_token",
  "token",
  "api_key",
  "apikey",
  "client_secret",
  "password",
  "passwd",
  "secret",
  "private_key",
  "authorization",
  "jwt",
]);

function normalizeKey(key: string): string {
  // camelCase → snake_case so `apiKey`, `clientSecret`, `accessToken` match.
  return key.replace(/([a-z0-9])([A-Z])/g, "$1_$2").replace(/-/g, "_").toLowerCase();
}

export type RedactDeepOptions = RedactOptions & {
  /** Extra exact key names (normalized snake_case) to fully mask. */
  sensitiveKeys?: Iterable<string>;
  /** Stop descending past this depth (cycle/size guard). Default 64. */
  maxDepth?: number;
};

/**
 * Return a structurally identical deep copy of `value` with every string
 * redacted and every value under a sensitive key masked. Handles cycles.
 * Non-plain objects (Date, Map, class instances) are returned as-is except
 * Arrays and plain objects, which are traversed.
 */
export function redactSecretsDeep<T>(value: T, options: RedactDeepOptions = {}): T {
  const keys = new Set(SENSITIVE_KEYS);
  for (const k of options.sensitiveKeys ?? []) keys.add(normalizeKey(k));
  const maxDepth = options.maxDepth ?? 64;
  const seen = new WeakMap<object, unknown>();

  const visit = (node: unknown, depth: number): unknown => {
    if (typeof node === "string") return redactSecrets(node, options);
    if (node === null || typeof node !== "object" || depth > maxDepth) return node;
    if (seen.has(node)) return seen.get(node);
    if (Array.isArray(node)) {
      const out: unknown[] = [];
      seen.set(node, out);
      for (const item of node) out.push(visit(item, depth + 1));
      return out;
    }
    const proto = Object.getPrototypeOf(node);
    if (proto !== Object.prototype && proto !== null) return node;
    const out: Record<string, unknown> = {};
    seen.set(node, out);
    for (const [key, child] of Object.entries(node as Record<string, unknown>)) {
      if (keys.has(normalizeKey(key)) && (typeof child === "string" || typeof child === "number")) {
        out[key] = typeof child === "string" ? maskToken(child) : "***";
      } else {
        out[key] = visit(child, depth + 1);
      }
    }
    return out;
  };

  return visit(value, 0) as T;
}
