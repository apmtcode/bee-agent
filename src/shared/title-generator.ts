/**
 * Auto-generate short session titles from the first user/assistant exchange.
 *
 * Port of hermes-agent `agent/title_generator.py`. The LLM call is injected
 * (`TitleCompletion`) so this module stays provider-agnostic and testable.
 *
 * Preserved from hermes:
 *   - 3–7 word title prompt, "same language as the user" or a pinned language;
 *   - 500-char snippets of the first user message and assistant reply;
 *   - cleanup of quotes and a `Title:` prefix, 80-char cap;
 *   - only titles a session within its first two user turns, and never
 *     overwrites an existing (user-set or earlier) title;
 *   - failures are reported to a `onFailure(task, error)` callback instead of
 *     silently leaving sessions untitled.
 *
 * bee-agent extensions (not in hermes):
 *   - snippets are secret-redacted before they reach the auxiliary model;
 *   - `<think>` blocks, markdown emphasis/headings, smart quotes and trailing
 *     punctuation are stripped; only the first non-empty line is kept;
 *     truncation never splits a surrogate pair / grapheme;
 *   - a timeout that actually aborts (`AbortSignal`) the completion;
 *   - a deterministic `heuristicTitle` fallback so an aux-model outage
 *     degrades to a decent title instead of none;
 *   - compare-and-set: the store is re-checked right before writing, so a
 *     title the user set via `/title` while the model was thinking wins.
 */

import { redactSecrets } from "./redact.js";
import { stripThinkBlocks } from "./think-scrubber.js";

export interface TitleMessage {
  role: "system" | "user";
  content: string;
}

export interface TitleCompletionRequest {
  task: "title_generation";
  messages: TitleMessage[];
  maxTokens: number;
  temperature: number;
  signal: AbortSignal;
}

/** Returns the raw model text (or null/undefined for an empty completion). */
export type TitleCompletion = (request: TitleCompletionRequest) => Promise<string | null | undefined>;

export type TitleFailureCallback = (task: string, error: unknown) => void;

export const TITLE_MAX_LENGTH = 80;
export const TITLE_SNIPPET_CHARS = 500;

const BASE_PROMPT =
  "Generate a short, descriptive title (3-7 words) for a conversation that starts with the " +
  "following exchange. The title should capture the main topic or intent. ";
const PROMPT_TAIL =
  "Return ONLY the title text, nothing else. No quotes, no punctuation at the end, no prefixes.";

export function buildTitlePrompt(language?: string): string {
  const lang = language?.trim();
  const languageLine = lang
    ? `Write the title in ${lang}. `
    : "Write the title in the same language the user is writing in. ";
  return BASE_PROMPT + languageLine + PROMPT_TAIL;
}

function truncateChars(text: string, max: number): string {
  const chars = Array.from(text);
  return chars.length <= max ? text : chars.slice(0, max).join("");
}

export interface BuildTitleRequestOptions {
  language?: string;
  snippetChars?: number;
  /** Redact secrets from the snippets before they leave the process (default true). */
  redact?: boolean;
}

export function buildTitleMessages(
  userMessage: string,
  assistantResponse: string,
  options: BuildTitleRequestOptions = {},
): TitleMessage[] {
  const max = options.snippetChars ?? TITLE_SNIPPET_CHARS;
  const prep = (text: string) => {
    const clipped = truncateChars(text ?? "", max);
    return options.redact === false ? clipped : redactSecrets(clipped);
  };
  return [
    { role: "system", content: buildTitlePrompt(options.language) },
    {
      role: "user",
      content: `User: ${prep(userMessage)}\n\nAssistant: ${prep(assistantResponse)}`,
    },
  ];
}

const QUOTE_CHARS = `"'\`“”‘’«»「」『』`;
const QUOTE_RE = new RegExp(`^[${QUOTE_CHARS}\\s]+|[${QUOTE_CHARS}\\s]+$`, "gu");
const PREFIX_RE = /^(?:session\s+|conversation\s+|chat\s+)?title\s*[:：\-–—]\s*/iu;
const TRAILING_PUNCT_RE = /[\s.。!！?？,，;；:：…]+$/u;

/** Truncate to `max` user-perceived characters, appending "...". */
export function truncateTitle(title: string, max = TITLE_MAX_LENGTH): string {
  const segmenter =
    typeof Intl !== "undefined" && "Segmenter" in Intl
      ? new Intl.Segmenter(undefined, { granularity: "grapheme" })
      : undefined;
  const units = segmenter
    ? Array.from(segmenter.segment(title), (s) => s.segment)
    : Array.from(title);
  if (units.length <= max) return title;
  return units.slice(0, Math.max(0, max - 3)).join("").trimEnd() + "...";
}

/**
 * Normalize raw model output into a bare title, or null if nothing usable is
 * left.
 */
export function cleanGeneratedTitle(raw: string | null | undefined, maxLength = TITLE_MAX_LENGTH): string | null {
  if (!raw) return null;
  let text = stripThinkBlocks(raw);
  const line = text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .find((l) => l.length > 0 && !/^`{3,}/.test(l));
  if (!line) return null;
  text = line
    .replace(/^#{1,6}\s+/, "")
    .replace(/^[-*>]\s+/, "")
    .replace(/\*\*|__/g, "");
  // Quotes, then prefix, then quotes again: `Title: "Foo"` and `"Title: Foo"`.
  for (let i = 0; i < 2; i += 1) {
    text = text.replace(QUOTE_RE, "").replace(PREFIX_RE, "");
  }
  text = text.replace(TRAILING_PUNCT_RE, "").replace(/\s+/g, " ").trim();
  if (!text) return null;
  return truncateTitle(text, maxLength);
}

/** `src/a/b.ts:10-20` → `b.ts`; `src/dir/` → `dir`. */
function referenceLabel(path: string): string {
  const noRange = path.replace(/:\d+(?:-\d+)?$/, "").replace(/[\\/]+$/, "");
  const parts = noRange.split(/[\\/]/);
  return parts[parts.length - 1] ?? "";
}

const STOP_LEADERS = /^(?:(?:hi|hello|hey|please|pls|can you|could you|would you|i want to|i need to|i'd like to|help me)\b[\s,!.]*)+/i;

/**
 * Deterministic, offline title from the user's first message: drops code
 * blocks, `@` references, URLs and greetings, then keeps the first sentence's
 * first `maxWords` words. Used when the aux model is unavailable.
 */
export function heuristicTitle(userMessage: string, maxWords = 7, maxLength = TITLE_MAX_LENGTH): string | null {
  if (!userMessage) return null;
  let text = stripThinkBlocks(userMessage)
    .replace(/```[\s\S]*?(?:```|$)/g, " ")
    .replace(/`([^`]*)`/g, "$1")
    .replace(/@(?:file|folder):(?:"([^"]*)"|'([^']*)'|(\S+?))([?!.,;]*)(?=\s|$)/g, (_m, dq, sq, bare, punct) =>
      ` ${referenceLabel(dq ?? sq ?? bare ?? "")}${punct}`,
    )
    .replace(/@(?:url|git|diff|staged)(?::(?:"[^"]*"|'[^']*'|\S+?))?(?=[?!.,;]*(?:\s|$))/g, " ")
    .replace(/https?:\/\/\S+?(?=[?!.,;]*(?:\s|$))/g, " ");
  text = redactSecrets(text).replace(/\s+/g, " ").trim();
  text = text.replace(STOP_LEADERS, "").trim();
  const sentence = text.split(/(?<=[.!?。！？])\s+|\n/u)[0] ?? "";
  const words = sentence.split(" ").filter(Boolean).slice(0, maxWords);
  let title = words.join(" ").replace(TRAILING_PUNCT_RE, "").trim();
  if (!title) return null;
  title = title.charAt(0).toUpperCase() + title.slice(1);
  return truncateTitle(title, maxLength);
}

export type TitleSource = "llm" | "heuristic";

export interface GeneratedTitle {
  title: string;
  source: TitleSource;
}

export interface GenerateTitleOptions extends BuildTitleRequestOptions {
  complete?: TitleCompletion;
  timeoutMs?: number;
  onFailure?: TitleFailureCallback;
  /** Fall back to `heuristicTitle` when the model fails or returns nothing (default true). */
  heuristicFallback?: boolean;
  maxLength?: number;
}

class TitleTimeoutError extends Error {
  constructor(ms: number) {
    super(`title generation timed out after ${ms}ms`);
    this.name = "TitleTimeoutError";
  }
}

export async function generateSessionTitle(
  userMessage: string,
  assistantResponse: string,
  options: GenerateTitleOptions = {},
): Promise<GeneratedTitle | null> {
  const maxLength = options.maxLength ?? TITLE_MAX_LENGTH;
  const fallback = (): GeneratedTitle | null => {
    if (options.heuristicFallback === false) return null;
    const title = heuristicTitle(userMessage, 7, maxLength);
    return title ? { title, source: "heuristic" } : null;
  };
  if (!options.complete) return fallback();

  const timeoutMs = options.timeoutMs ?? 30_000;
  const controller = new AbortController();
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    const timeout = new Promise<never>((_, reject) => {
      timer = setTimeout(() => {
        const err = new TitleTimeoutError(timeoutMs);
        controller.abort(err);
        reject(err);
      }, timeoutMs);
    });
    const raw = await Promise.race([
      options.complete({
        task: "title_generation",
        messages: buildTitleMessages(userMessage, assistantResponse, options),
        maxTokens: 500,
        temperature: 0.3,
        signal: controller.signal,
      }),
      timeout,
    ]);
    const title = cleanGeneratedTitle(raw, maxLength);
    if (title) return { title, source: "llm" };
    return fallback();
  } catch (error) {
    try {
      options.onFailure?.("title generation", error);
    } catch {
      // a broken failure callback must not break titling
    }
    return fallback();
  } finally {
    if (timer) clearTimeout(timer);
  }
}

export interface SessionTitleStore {
  getTitle(sessionId: string): Promise<string | null | undefined> | string | null | undefined;
  setTitle(sessionId: string, title: string): Promise<void> | void;
}

export interface HistoryMessage {
  role: string;
}

/** hermes is generous: title during the first two user turns only. */
export function shouldAutoTitle(history: readonly HistoryMessage[] | undefined, maxUserTurns = 2): boolean {
  const users = (history ?? []).filter((m) => m.role === "user").length;
  return users <= maxUserTurns;
}

export interface AutoTitleParams extends GenerateTitleOptions {
  store: SessionTitleStore | null | undefined;
  sessionId: string;
  userMessage: string;
  assistantResponse: string;
  history?: readonly HistoryMessage[];
  onTitle?: (title: string, source: TitleSource) => void;
}

export type AutoTitleOutcome =
  | { status: "titled"; title: string; source: TitleSource }
  | { status: "skipped"; reason: "missing-input" | "not-first-exchange" | "already-titled" | "store-error" }
  | { status: "no-title" }
  | { status: "raced"; existing: string };

/**
 * Generate and persist a title if the session has none. Never throws; returns
 * what happened so callers/tests can observe it. Fire-and-forget by calling
 * without awaiting (`void autoTitleSession(...)`).
 */
export async function autoTitleSession(params: AutoTitleParams): Promise<AutoTitleOutcome> {
  const { store, sessionId, userMessage, assistantResponse } = params;
  if (!store || !sessionId || !userMessage || !assistantResponse) {
    return { status: "skipped", reason: "missing-input" };
  }
  if (params.history && !shouldAutoTitle(params.history)) {
    return { status: "skipped", reason: "not-first-exchange" };
  }
  try {
    if (await store.getTitle(sessionId)) return { status: "skipped", reason: "already-titled" };
  } catch {
    return { status: "skipped", reason: "store-error" };
  }

  const generated = await generateSessionTitle(userMessage, assistantResponse, params);
  if (!generated) return { status: "no-title" };

  try {
    const existing = await store.getTitle(sessionId);
    if (existing) return { status: "raced", existing };
    await store.setTitle(sessionId, generated.title);
  } catch {
    return { status: "skipped", reason: "store-error" };
  }
  try {
    params.onTitle?.(generated.title, generated.source);
  } catch {
    // UI callback failures are not titling failures
  }
  return { status: "titled", title: generated.title, source: generated.source };
}
