import { describe, expect, it } from "vitest";
import {
  containsSecrets,
  findSecrets,
  maskSecret,
  PREFIX_SUBSTRINGS,
  redactSecrets,
  redactSecretsDeep,
} from "./redact.js";

const OPENAI = "sk-proj-abcdefghijklmnopqrstuvwxyz0123";
const GH = "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ012345";
const JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U";

describe("maskSecret", () => {
  it("keeps head/tail for long values and fully masks short ones", () => {
    expect(maskSecret("sk-proj-abcdef1234567890")).toBe("sk-p...7890");
    expect(maskSecret("short")).toBe("***");
    expect(maskSecret("")).toBe("");
    expect(maskSecret(undefined, { empty: "(not set)" })).toBe("(not set)");
  });
});

describe("redactSecrets", () => {
  it("masks vendor-prefixed tokens without touching surrounding text", () => {
    const out = redactSecrets(`use ${OPENAI} and ${GH} please`);
    expect(out).not.toContain(OPENAI);
    expect(out).not.toContain(GH);
    expect(out).toContain("sk-pro...0123");
    expect(out.startsWith("use ")).toBe(true);
    expect(out.endsWith(" please")).toBe(true);
  });

  it("does not match prefixes embedded in longer identifiers", () => {
    const text = "task-abcdefghijklmnop and mask-abcdefghijklmnop";
    expect(redactSecrets(text)).toBe(text);
  });

  it("masks env assignments, JSON fields, and auth headers", () => {
    const out = redactSecrets(
      [
        'OPENAI_API_KEY="opaque-value-1234567890abcd"',
        'DB_PASSWORD=hunter2',
        '{"apiKey": "opaque-value-1234567890abcd", "token_count": 12}',
        "Authorization: Basic dXNlcjpwYXNzd29yZDEyMzQ1Njc4",
        "x-api-key: local-backend-key-0000000000",
      ].join("\n"),
    );
    expect(out).not.toContain("opaque-value-1234567890abcd");
    expect(out).not.toContain("hunter2");
    expect(out).toContain("DB_PASSWORD=***");
    expect(out).toContain('"token_count": 12');
    expect(out).toContain("Authorization: Basic ");
    expect(out).not.toContain("dXNlcjpwYXNzd29yZDEyMzQ1Njc4");
    expect(out).not.toContain("local-backend-key-0000000000");
  });

  it("masks private keys, connection strings, URL userinfo, JWTs, telegram tokens", () => {
    const pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEow\nabc\n-----END RSA PRIVATE KEY-----";
    const out = redactSecrets(
      `${pem}\npostgres://app:s3cretpw@db:5432/x\nhttps://bob:tok3n@api.example.com/v1\njwt ${JWT}\nbot123456789:AAEhBP0av28AAEhBP0av28AAEhBP0av28AA`,
    );
    expect(out).toContain("[REDACTED PRIVATE KEY]");
    expect(out).not.toContain("MIIEow");
    expect(out).toContain("postgres://app:***@db:5432/x");
    expect(out).toContain("https://bob:***@api.example.com/v1");
    expect(out).not.toContain(JWT);
    expect(out).toContain("bot123456789:***");
  });

  it("leaves URL query strings alone (magic links must keep working)", () => {
    const url = "https://example.com/cb?code=abc123&state=xyz";
    expect(redactSecrets(url)).toBe(url);
  });

  it("codeFile skips env/json heuristics but still masks real tokens", () => {
    const code = `const MAX_TOKENS=4096;\nconst fixture = {"apiKey": "test-fixture-value-123456"};\nconst k = "${OPENAI}";`;
    const out = redactSecrets(code, { codeFile: true });
    expect(out).toContain("MAX_TOKENS=4096");
    expect(out).toContain("test-fixture-value-123456");
    expect(out).not.toContain(OPENAI);
  });

  it("is idempotent and returns clean text unchanged", () => {
    const clean = "Deploy workflow repaired and ready to reuse: 12 steps, token_count=40";
    expect(redactSecrets(clean)).toBe(clean);
    const once = redactSecrets(`key ${OPENAI}`);
    expect(redactSecrets(once)).toBe(once);
  });

  it("every prefix pre-screen substring is non-empty (no false-negative gate)", () => {
    for (const p of PREFIX_SUBSTRINGS) expect(p.length).toBeGreaterThan(1);
  });
});

describe("findSecrets / containsSecrets", () => {
  it("reports kinds and positions without modifying text", () => {
    const text = `a ${GH} b postgres://u:pw@h/db`;
    const findings = findSecrets(text);
    expect(findings.map((f) => f.kind)).toEqual(["prefixed-token", "connection-string"]);
    expect(text.slice(findings[0]!.index, findings[0]!.index + findings[0]!.length)).toBe(GH);
    expect(containsSecrets("nothing here")).toBe(false);
    expect(containsSecrets(text, { kinds: ["jwt"] })).toBe(false);
  });
});

describe("redactSecretsDeep", () => {
  it("masks sensitive keys (camelCase aware), redacts nested strings, keeps structure", () => {
    const input = {
      apiKey: "plain-opaque-value",
      clientSecret: "another-opaque-value-123456",
      tokenCount: 42,
      sessionId: "sess-1",
      nested: [{ note: `leaked ${GH}` }, 3, null],
      when: new Date(0),
    };
    const out = redactSecretsDeep(input);
    expect(out.apiKey).toBe("plain-...alue");
    expect(out.clientSecret).not.toContain("opaque");
    expect(out.tokenCount).toBe(42);
    expect(out.sessionId).toBe("sess-1");
    expect(out.nested[0]).toEqual({ note: expect.not.stringContaining(GH) });
    expect(out.nested.slice(1)).toEqual([3, null]);
    expect(out.when).toBe(input.when);
    expect(input.nested[0]).toEqual({ note: `leaked ${GH}` }); // input untouched
  });

  it("handles cycles and custom sensitive keys", () => {
    const a: Record<string, unknown> = { pin: "123456" };
    a.self = a;
    const out = redactSecretsDeep(a, { sensitiveKeys: ["pin"] });
    expect(out.pin).toBe("***");
    expect(out.self).toBe(out);
  });
});
