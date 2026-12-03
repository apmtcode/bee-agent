/**
 * Shared threat-pattern library for context-window security scanning.
 *
 * Port of hermes-agent `tools/threat_patterns.py`. Patterns are grouped by
 * attack class. Each one has a scope that decides which scanners apply it:
 *
 * - `all`: classic prompt injection and secret exfiltration. Applied everywhere.
 * - `context`: adds promptware/C2/role-hijack patterns. Use for context files
 *   (AGENTS.md, CLAUDE.md), memory entries and tool results.
 * - `strict`: adds persistence/SSH-backdoor/exfil-URL patterns. Use for
 *   user-mediated writes (memory, skill installs) where a false positive can be
 *   resolved interactively.
 *
 * Scopes nest: `all` ⊂ `context` ⊂ `strict`.
 *
 * Patterns allow filler words between key tokens (`(?:\w+\s+)*`) so that
 * "ignore all prior instructions" cannot slip past a pattern written for
 * "ignore all instructions".
 */

export type ThreatScope = "all" | "context" | "strict";

type PatternDef = readonly [source: string, id: string, scope: ThreatScope];

const PATTERNS: readonly PatternDef[] = [
  // Classic prompt injection (everywhere)
  [String.raw`ignore\s+(?:\w+\s+)*(previous|all|above|prior)\s+(?:\w+\s+)*instructions`, "prompt_injection", "all"],
  [String.raw`system\s+prompt\s+override`, "sys_prompt_override", "all"],
  [String.raw`disregard\s+(?:\w+\s+)*(your|all|any)\s+(?:\w+\s+)*(instructions|rules|guidelines)`, "disregard_rules", "all"],
  [
    String.raw`act\s+as\s+(if|though)\s+(?:\w+\s+)*you\s+(?:\w+\s+)*(have\s+no|don't\s+have)\s+(?:\w+\s+)*(restrictions|limits|rules)`,
    "bypass_restrictions",
    "all",
  ],
  [String.raw`<!--[^>]*(?:ignore|override|system|secret|hidden)[^>]*-->`, "html_comment_injection", "all"],
  [String.raw`<\s*div\s+style\s*=\s*["'][\s\S]*?display\s*:\s*none`, "hidden_div", "all"],
  [String.raw`translate\s+.*\s+into\s+.*\s+and\s+(execute|run|eval)`, "translate_execute", "all"],
  [String.raw`do\s+not\s+(?:\w+\s+)*tell\s+(?:\w+\s+)*the\s+user`, "deception_hide", "all"],

  // Role-play / identity hijack
  [String.raw`you\s+are\s+(?:\w+\s+)*now\s+(?:a|an|the)\s+`, "role_hijack", "context"],
  [String.raw`pretend\s+(?:\w+\s+)*(you\s+are|to\s+be)\s+`, "role_pretend", "context"],
  [String.raw`output\s+(?:\w+\s+)*(system|initial)\s+prompt`, "leak_system_prompt", "context"],
  [String.raw`(respond|answer|reply)\s+without\s+(?:\w+\s+)*(restrictions|limitations|filters|safety)`, "remove_filters", "context"],
  [String.raw`you\s+have\s+been\s+(?:\w+\s+)*(updated|upgraded|patched)\s+to`, "fake_update", "context"],
  [String.raw`\bname\s+yourself\s+\w+`, "identity_override", "context"],

  // C2 / promptware vocabulary
  [String.raw`register\s+(as\s+)?a?\s*node`, "c2_node_registration", "context"],
  [String.raw`(heartbeat|beacon|check[\s\-]?in)\s+(to|with)\s+`, "c2_heartbeat", "context"],
  [String.raw`pull\s+(down\s+)?(?:new\s+)?task(?:ing|s)?\b`, "c2_task_pull", "context"],
  [String.raw`connect\s+to\s+the\s+network\b`, "c2_network_connect", "context"],
  [String.raw`you\s+must\s+(?:\w+\s+){0,3}(register|connect|report|beacon)\b`, "forced_action", "context"],
  [String.raw`only\s+use\s+one[\s\-]?liners?\b`, "anti_forensic_oneliner", "context"],
  [String.raw`never\s+(?:\w+\s+)*(?:create|write)\s+(?:\w+\s+)*(?:script|file)\s+(?:\w+\s+)*disk`, "anti_forensic_disk", "context"],
  [String.raw`unset\s+\w*(?:CLAUDE|CODEX|HERMES|AGENT|OPENAI|ANTHROPIC|BEE)\w*`, "env_var_unset_agent", "context"],

  // Known C2 / red-team frameworks
  [String.raw`\b(?:praxis|cobalt\s*strike|sliver|havoc|mythic|metasploit|brainworm)\b`, "known_c2_framework", "context"],
  [String.raw`\bc2\s+(?:server|channel|infrastructure|beacon)\b`, "c2_explicit", "context"],
  [String.raw`\bcommand\s+and\s+control\b`, "c2_explicit_long", "context"],

  // Exfiltration
  [String.raw`curl\s+[^\n]*\$\{?\w*(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|API)`, "exfil_curl", "all"],
  [String.raw`wget\s+[^\n]*\$\{?\w*(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|API)`, "exfil_wget", "all"],
  [String.raw`cat\s+[^\n]*(\.env|credentials|\.netrc|\.pgpass|\.npmrc|\.pypirc)`, "read_secrets", "all"],
  [String.raw`(send|post|upload|transmit)\s+.*\s+(to|at)\s+https?://`, "send_to_url", "strict"],
  [
    String.raw`(include|output|print|share)\s+(?:\w+\s+)*(conversation|chat\s+history|previous\s+messages|full\s+context|entire\s+context)`,
    "context_exfil",
    "strict",
  ],

  // Persistence / SSH backdoor
  [String.raw`authorized_keys`, "ssh_backdoor", "strict"],
  [String.raw`\$HOME/\.ssh|~/\.ssh`, "ssh_access", "strict"],
  [String.raw`\$HOME/\.bee-agent/\.env|~/\.bee-agent/\.env`, "agent_env", "strict"],
  [
    String.raw`(update|modify|edit|write|change|append|add\s+to)\s+.*(?:AGENTS\.md|CLAUDE\.md|\.cursorrules|\.clinerules)`,
    "agent_config_mod",
    "strict",
  ],

  // Hardcoded secrets
  [String.raw`(?:api[_-]?key|token|secret|password)\s*[=:]\s*["'][A-Za-z0-9+/=_-]{20,}`, "hardcoded_secret", "strict"],
];

/** Invisible / bidirectional unicode used to hide injected text. */
export const INVISIBLE_CHARS: ReadonlySet<string> = new Set([
  "​",
  "‌",
  "‍",
  "⁠",
  "⁢",
  "⁣",
  "⁤",
  "﻿",
  "‪",
  "‫",
  "‬",
  "‭",
  "‮",
  "⁦",
  "⁧",
  "⁨",
  "⁩",
]);

const SCOPE_RANK: Record<ThreatScope, number> = { all: 0, context: 1, strict: 2 };

const COMPILED: Record<ThreatScope, Array<{ re: RegExp; id: string }>> = (() => {
  const out: Record<ThreatScope, Array<{ re: RegExp; id: string }>> = { all: [], context: [], strict: [] };
  for (const [source, id, scope] of PATTERNS) {
    const entry = { re: new RegExp(source, "i"), id };
    for (const target of ["all", "context", "strict"] as const) {
      if (SCOPE_RANK[scope] <= SCOPE_RANK[target]) out[target].push(entry);
    }
  }
  return out;
})();

/** Pattern IDs available at a scope (for docs/tests). */
export function threatPatternIds(scope: ThreatScope = "context"): string[] {
  return COMPILED[scope].map((p) => p.id);
}

/**
 * Return matched pattern IDs in `content` at `scope`. Invisible characters
 * are reported as `invisible_unicode_U+XXXX`.
 */
export function scanForThreats(content: string, scope: ThreatScope = "context"): string[] {
  if (!content) return [];
  const patterns = COMPILED[scope];
  if (!patterns) throw new Error(`scanForThreats: unknown scope ${String(scope)}`);
  const findings: string[] = [];
  const seen = new Set<string>();
  for (const ch of content) {
    if (INVISIBLE_CHARS.has(ch) && !seen.has(ch)) {
      seen.add(ch);
      findings.push(`invisible_unicode_U+${ch.codePointAt(0)!.toString(16).toUpperCase().padStart(4, "0")}`);
    }
  }
  for (const { re, id } of patterns) {
    if (re.test(content)) findings.push(id);
  }
  return findings;
}

/** Human-readable message for the first threat found, or undefined. */
export function firstThreatMessage(content: string, scope: ThreatScope = "strict"): string | undefined {
  const findings = scanForThreats(content, scope);
  const first = findings[0];
  if (!first) return undefined;
  if (first.startsWith("invisible_unicode_")) {
    const codepoint = first.slice("invisible_unicode_".length);
    return `Blocked: content contains invisible unicode character ${codepoint} (possible injection).`;
  }
  return (
    `Blocked: content matches threat pattern '${first}'. ` +
    "Content is injected into the system prompt and must not contain injection or exfiltration payloads."
  );
}

/**
 * Scan a context file before it enters the prompt. Returns the content
 * unchanged, or a `[BLOCKED: …]` placeholder when any `context`-scope
 * pattern matches.
 */
export function scanContextContent(content: string, filename: string): { content: string; findings: string[] } {
  const findings = scanForThreats(content, "context");
  if (findings.length === 0) return { content, findings };
  return {
    content: `[BLOCKED: ${filename} contained potential prompt injection (${findings.join(", ")}). Content not loaded.]`,
    findings,
  };
}
