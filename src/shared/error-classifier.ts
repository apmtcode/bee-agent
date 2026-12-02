/**
 * Provider/API error classification + jittered retry.
 *
 * Ported (and adapted) from hermes-agent `agent/error_classifier.py` and
 * `agent/retry_utils.py`. bee-agent previously had no central notion of *why*
 * an LLM/provider call failed: callers either surfaced the raw status or
 * retried blindly. That burns paid attempts on deterministic failures
 * (content-policy refusals, bad parameters, exhausted billing) and hammers
 * rate-limited providers in lock-step.
 *
 * This module gives every caller one priority-ordered pipeline that maps an
 * error (thrown exception, SDK error, or a plain HTTP response) to a
 * `FailoverReason` plus recovery hints (`retryable`, `shouldCompress`,
 * `shouldRotateCredential`, `shouldFallback`), and a `retryWithClassification`
 * loop that only retries what is actually retryable, with decorrelated
 * exponential backoff that honours `Retry-After`.
 *
 * Pure and dependency-free; randomness, sleeping and clocks are injectable.
 */

import type { HeaderSource, PacingDecision, PacingRequest, RateLimitBucketKey } from "./rate-limit-tracker.js";

export type FailoverReason =
  | "auth"
  | "auth_permanent"
  | "billing"
  | "rate_limit"
  | "overloaded"
  | "server_error"
  | "timeout"
  | "context_overflow"
  | "payload_too_large"
  | "image_too_large"
  | "model_not_found"
  | "provider_policy_blocked"
  | "content_policy_blocked"
  | "format_error"
  | "invalid_encrypted_content"
  | "multimodal_tool_content_unsupported"
  | "thinking_signature"
  | "long_context_tier"
  | "oauth_long_context_beta_forbidden"
  | "llama_cpp_grammar_pattern"
  | "aborted"
  | "unknown";

export type ClassifiedError = {
  reason: FailoverReason;
  statusCode?: number;
  errorCode?: string;
  provider?: string;
  model?: string;
  /** Most informative message, truncated to 500 chars. */
  message: string;
  retryable: boolean;
  shouldCompress: boolean;
  shouldRotateCredential: boolean;
  shouldFallback: boolean;
  /** Server-requested delay (from `Retry-After` / `retry_after`), if any. */
  retryAfterMs?: number;
};

export type ClassifyContext = {
  provider?: string;
  model?: string;
  /** Approximate token count of the current context. */
  approxTokens?: number;
  /** Max context length of the current model (default 200k). */
  contextLength?: number;
  numMessages?: number;
};

// ── Pattern tables (lower-case substrings) ─────────────────────────────

const BILLING = [
  "insufficient credits", "insufficient_quota", "insufficient balance", "credit balance",
  "credits exhausted", "credits have been exhausted", "no usable credits", "top up your credits",
  "payment required", "billing hard limit", "exceeded your current quota", "account is deactivated",
  "plan does not include", "out of funds", "run out of funds", "balance_depleted",
  "model_not_supported_on_free_tier", "not available on the free tier",
];
const RATE_LIMIT = [
  "rate limit", "rate_limit", "too many requests", "throttled", "requests per minute",
  "tokens per minute", "requests per day", "try again in", "please retry after",
  "resource_exhausted", "rate increased too quickly", "throttlingexception",
  "too many concurrent requests", "servicequotaexceededexception",
];
const USAGE_LIMIT = ["usage limit", "quota", "limit exceeded", "key limit exceeded"];
const USAGE_LIMIT_TRANSIENT = [
  "try again", "retry", "resets at", "reset in", "wait", "requests remaining", "periodic", "window",
];
const PAYLOAD_TOO_LARGE = ["request entity too large", "payload too large", "error code: 413"];
const IMAGE_TOO_LARGE = [
  "image exceeds", "image too large", "image_too_large", "image size exceeds",
  "image dimensions exceed", "dimensions exceed max allowed size", "max allowed size: 8000",
];
const MULTIMODAL_TOOL_CONTENT = [
  "text is not set", "tool message content must be a string", "tool content must be a string",
  "tool message must be a string", "expected string, got list", "expected string, got array",
  "tool_call.content must be string",
];
const CONTEXT_OVERFLOW = [
  "context length", "context size", "maximum context", "token limit", "too many tokens",
  "reduce the length", "exceeds the limit", "context window", "prompt is too long",
  "prompt exceeds max length", "max_tokens", "maximum number of tokens", "exceeds the max_model_len",
  "max_model_len", "prompt length", "input is too long", "maximum model length",
  "context length exceeded", "truncating input", "slot context", "n_ctx_slot", "超过最大长度",
  "上下文长度", "max input token", "input token", "exceeds the maximum number of input tokens",
];
const MODEL_NOT_FOUND = [
  "is not a valid model", "invalid model", "model not found", "model_not_found", "does not exist",
  "no such model", "unknown model", "unsupported model",
];
const REQUEST_VALIDATION = [
  "unknown parameter", "unsupported parameter", "unrecognized request argument",
  "invalid_request_error", "unknown_parameter", "unsupported_parameter",
];
const PROVIDER_POLICY_BLOCKED = [
  "no endpoints available matching your guardrail",
  "no endpoints available matching your data policy",
  "no endpoints found matching your data policy",
];
const CONTENT_POLICY_BLOCKED = [
  "flagged for possible cybersecurity risk", "trusted access for cyber", "violates our usage policies",
  "violates openai's usage policies", "your request was flagged by", "prompt was flagged by our safety",
  "responses cannot be generated due to safety", "content_filter", "responsibleaipolicyviolation",
];
const AUTH = [
  "invalid api key", "invalid_api_key", "authentication", "unauthorized", "forbidden",
  "invalid token", "token expired", "token revoked", "access denied",
];
const TIMEOUT_MESSAGE = [
  "timed out", "deadline exceeded", "operation timed out", "upstream timed out",
];
const SERVER_DISCONNECT = [
  "server disconnected", "peer closed connection", "connection reset by peer", "connection was closed",
  "network connection lost", "unexpected eof", "incomplete chunked read", "socket hang up",
  "other side closed",
];
const SSL_TRANSIENT = [
  "bad record mac", "ssl alert", "tls alert", "ssl handshake failure", "tlsv1 alert", "sslv3 alert",
  "bad_record_mac", "ssl_alert", "tls_alert", "[ssl:",
];
/** Node/undici/fetch transport error codes and names. */
const TRANSPORT_CODES = new Set([
  "ECONNRESET", "ECONNREFUSED", "ECONNABORTED", "ETIMEDOUT", "EPIPE", "ENOTFOUND", "EAI_AGAIN",
  "ENETUNREACH", "EHOSTUNREACH", "UND_ERR_SOCKET", "UND_ERR_CONNECT_TIMEOUT",
  "UND_ERR_HEADERS_TIMEOUT", "UND_ERR_BODY_TIMEOUT", "UND_ERR_CLOSED",
]);
const TRANSPORT_NAMES = new Set([
  "TimeoutError", "ConnectTimeoutError", "HeadersTimeoutError", "BodyTimeoutError", "SocketError",
  "APIConnectionError", "APIConnectionTimeoutError", "APITimeoutError", "FetchError",
]);

const has = (msg: string, patterns: readonly string[]): boolean => patterns.some((p) => msg.includes(p));

// ── Extraction helpers ─────────────────────────────────────────────────

type Rec = Record<string, unknown>;
const isRec = (v: unknown): v is Rec => typeof v === "object" && v !== null && !Array.isArray(v);

function tryParseJson(text: unknown): Rec | undefined {
  if (typeof text !== "string") return undefined;
  const trimmed = text.trim();
  if (!trimmed.startsWith("{")) return undefined;
  try {
    const parsed: unknown = JSON.parse(trimmed);
    return isRec(parsed) ? parsed : undefined;
  } catch {
    return undefined;
  }
}

/** Walk the error and its `cause` chain for an HTTP status code. */
export function extractStatusCode(error: unknown): number | undefined {
  let current: unknown = error;
  for (let depth = 0; depth < 5 && isRec(current); depth += 1) {
    for (const key of ["status", "statusCode", "status_code"]) {
      const value = current[key];
      if (typeof value === "number" && Number.isInteger(value) && value >= 100 && value < 600) return value;
    }
    const response = current.response;
    if (isRec(response) && typeof response.status === "number" && response.status >= 100 && response.status < 600) {
      return response.status;
    }
    const cause = current.cause;
    if (cause === undefined || cause === current) break;
    current = cause;
  }
  return undefined;
}

function extractBody(error: unknown): Rec {
  if (!isRec(error)) return {};
  for (const key of ["body", "error", "data"]) {
    const candidate = error[key];
    if (isRec(candidate)) return key === "error" && !isRec(candidate.error) ? { error: candidate } : candidate;
    const parsed = tryParseJson(candidate);
    if (parsed) return parsed;
  }
  const response = error.response;
  if (isRec(response)) {
    if (isRec(response.data)) return response.data;
    const parsed = tryParseJson(response.data) ?? tryParseJson(response.body);
    if (parsed) return parsed;
  }
  return {};
}

function codeFrom(payload: unknown): string {
  if (!isRec(payload)) return "";
  const err = payload.error;
  if (isRec(err)) {
    const nested = err.code ?? err.type;
    if (typeof nested === "string" && nested.trim() && nested.trim() !== "400") return nested.trim();
    const inner = tryParseJson(err.message);
    const innerCode = inner ? codeFrom(inner) : "";
    if (innerCode) return innerCode;
  }
  const code = payload.code ?? payload.error_code;
  if (typeof code === "string" || typeof code === "number") {
    const text = String(code).trim();
    if (text && text !== "400") return text;
  }
  return "";
}

function bodyMessage(body: Rec): string {
  const err = body.error;
  if (isRec(err) && typeof err.message === "string" && err.message.trim()) return err.message.trim();
  if (typeof err === "string" && err.trim()) return err.trim();
  if (typeof body.message === "string" && body.message.trim()) return body.message.trim();
  return "";
}

/** OpenRouter wraps upstream errors in `error.metadata.raw` (a JSON string). */
function metadataMessage(body: Rec): string {
  const err = body.error;
  if (!isRec(err) || !isRec(err.metadata)) return "";
  const inner = tryParseJson(err.metadata.raw);
  return inner ? bodyMessage(inner) : "";
}

function errorText(error: unknown): string {
  if (error instanceof Error) return error.message || error.name;
  if (typeof error === "string") return error;
  if (isRec(error) && typeof error.message === "string") return error.message;
  return "";
}

function errorName(error: unknown): string {
  if (isRec(error) && typeof error.name === "string") return error.name;
  return error instanceof Error ? error.constructor.name : "";
}

function errorSysCode(error: unknown): string {
  let current: unknown = error;
  for (let depth = 0; depth < 5 && isRec(current); depth += 1) {
    if (typeof current.code === "string") return current.code;
    current = current.cause;
  }
  return "";
}

/**
 * Parse a `Retry-After` value (delta-seconds or HTTP-date) into milliseconds.
 * Returns undefined for missing/invalid values; never negative.
 */
export function parseRetryAfter(value: unknown, now: number = Date.now()): number | undefined {
  if (typeof value === "number") return Number.isFinite(value) && value >= 0 ? value * 1000 : undefined;
  if (typeof value !== "string" || !value.trim()) return undefined;
  const trimmed = value.trim();
  if (/^\d+(\.\d+)?$/.test(trimmed)) return Number(trimmed) * 1000;
  const at = Date.parse(trimmed);
  return Number.isNaN(at) ? undefined : Math.max(0, at - now);
}

function extractRetryAfter(error: unknown, body: Rec): number | undefined {
  const fromHeaders = (headers: unknown): unknown => {
    if (!headers) return undefined;
    if (typeof (headers as { get?: unknown }).get === "function") {
      return (headers as { get: (n: string) => unknown }).get("retry-after") ?? undefined;
    }
    if (isRec(headers)) {
      for (const [k, v] of Object.entries(headers)) if (k.toLowerCase() === "retry-after") return v;
    }
    return undefined;
  };
  if (isRec(error)) {
    const direct = parseRetryAfter(fromHeaders(error.headers) ?? (isRec(error.response) ? fromHeaders(error.response.headers) : undefined));
    if (direct !== undefined) return direct;
  }
  const err = isRec(body.error) ? body.error : body;
  return parseRetryAfter(err.retry_after ?? err.retryAfter);
}

// ── Classification pipeline ────────────────────────────────────────────

type Hints = Partial<Pick<ClassifiedError, "retryable" | "shouldCompress" | "shouldRotateCredential" | "shouldFallback">>;

const ROTATE_FALLBACK: Hints = { shouldRotateCredential: true, shouldFallback: true };

/**
 * Classify an API error into a structured recovery recommendation.
 *
 * Priority order (mirrors hermes):
 *  0. caller abort
 *  1. provider-specific signatures (content policy, thinking sig, tier gates)
 *  2. HTTP status + message-aware refinement
 *  3. structured error code
 *  4. message patterns (billing vs rate limit vs context vs auth …)
 *  5. SSL/TLS transient → timeout
 *  6. server disconnect (+ large session → context overflow)
 *  7. transport heuristics
 *  8. unknown (retryable)
 */
export function classifyApiError(error: unknown, ctx: ClassifyContext = {}): ClassifiedError {
  let statusCode = extractStatusCode(error);
  const name = errorName(error);
  if (statusCode === undefined && name === "RateLimitError") statusCode = 429;
  const body = extractBody(error);
  const errorCode = codeFrom(body);
  const raw = errorText(error).toLowerCase();
  const parts = [raw];
  const bMsg = bodyMessage(body).toLowerCase();
  if (bMsg && !raw.includes(bMsg)) parts.push(bMsg);
  const mMsg = metadataMessage(body).toLowerCase();
  if (mMsg && !parts.some((p) => p.includes(mMsg))) parts.push(mMsg);
  const msg = parts.join(" ");
  const approxTokens = ctx.approxTokens ?? 0;
  const contextLength = ctx.contextLength ?? 200_000;
  const numMessages = ctx.numMessages ?? 0;
  const retryAfterMs = extractRetryAfter(error, body);

  const result = (reason: FailoverReason, hints: Hints = {}): ClassifiedError => ({
    reason,
    ...(statusCode !== undefined ? { statusCode } : {}),
    ...(errorCode ? { errorCode } : {}),
    ...(ctx.provider ? { provider: ctx.provider } : {}),
    ...(ctx.model ? { model: ctx.model } : {}),
    message: (bodyMessage(body) || errorText(error)).slice(0, 500),
    retryable: hints.retryable ?? true,
    shouldCompress: hints.shouldCompress ?? false,
    shouldRotateCredential: hints.shouldRotateCredential ?? false,
    shouldFallback: hints.shouldFallback ?? false,
    ...(retryAfterMs !== undefined ? { retryAfterMs } : {}),
  });

  // 0. Caller-initiated abort is never retried.
  if (name === "AbortError" || (isRec(error) && error.name === "AbortError")) {
    return result("aborted", { retryable: false });
  }

  // 1. Provider-specific signatures.
  if (has(msg, CONTENT_POLICY_BLOCKED)) return result("content_policy_blocked", { retryable: false, shouldFallback: true });
  if (
    statusCode === 400 &&
    msg.includes("thinking") &&
    (msg.includes("signature") || msg.includes("cannot be modified") || msg.includes("must remain as they were"))
  ) {
    return result("thinking_signature");
  }
  if (statusCode === 429 && msg.includes("extra usage") && msg.includes("long context")) {
    return result("long_context_tier", { shouldCompress: true });
  }
  if (statusCode === 400 && msg.includes("long context beta") && msg.includes("not yet available")) {
    return result("oauth_long_context_beta_forbidden");
  }
  if (
    statusCode === 400 &&
    (msg.includes("error parsing grammar") ||
      msg.includes("json-schema-to-grammar") ||
      (msg.includes("unable to generate parser") && msg.includes("template")))
  ) {
    return result("llama_cpp_grammar_pattern");
  }

  // 2. Status code.
  if (statusCode !== undefined) {
    const byStatus = classifyByStatus(statusCode, msg, errorCode, body, { approxTokens, contextLength, numMessages }, result);
    if (byStatus) return byStatus;
  }

  // 3. Error code.
  if (errorCode) {
    const byCode = classifyByErrorCode(errorCode, result);
    if (byCode) return byCode;
  }

  // 4. Message patterns.
  const byMsg = classifyByMessage(msg, result);
  if (byMsg) return byMsg;

  // 5. SSL transient.
  if (has(msg, SSL_TRANSIENT)) return result("timeout");

  // 6. Disconnect (+ large session → overflow).
  if (has(msg, SERVER_DISCONNECT) && statusCode === undefined) {
    const isLarge =
      approxTokens > contextLength * 0.6 ||
      (contextLength <= 256_000 && (approxTokens > 120_000 || numMessages > 200));
    return isLarge ? result("context_overflow", { shouldCompress: true }) : result("timeout");
  }

  // 7. Transport heuristics.
  const sysCode = errorSysCode(error);
  if (TRANSPORT_NAMES.has(name) || TRANSPORT_CODES.has(sysCode) || (name === "TypeError" && raw === "fetch failed")) {
    return result("timeout");
  }

  // 8. Unknown.
  return result("unknown");
}

type ResultFn = (reason: FailoverReason, hints?: Hints) => ClassifiedError;

function classifyByStatus(
  status: number,
  msg: string,
  errorCode: string,
  body: Rec,
  size: { approxTokens: number; contextLength: number; numMessages: number },
  result: ResultFn,
): ClassifiedError | undefined {
  if (status === 401) return result("auth", { retryable: false, ...ROTATE_FALLBACK });
  if (status === 403) {
    if (msg.includes("key limit exceeded") || msg.includes("spending limit") || has(msg, BILLING)) {
      return result("billing", { retryable: false, ...ROTATE_FALLBACK });
    }
    return result("auth", { retryable: false, shouldFallback: true });
  }
  if (status === 402) return classifyUsageLimit(msg, result, true);
  if (status === 404) {
    if (has(msg, BILLING)) return result("billing", { retryable: false, ...ROTATE_FALLBACK });
    if (has(msg, PROVIDER_POLICY_BLOCKED)) return result("provider_policy_blocked", { retryable: false });
    if (has(msg, MODEL_NOT_FOUND)) return result("model_not_found", { retryable: false, shouldFallback: true });
    // Generic 404: likely a misconfigured endpoint, not a missing model.
    return result("unknown");
  }
  if (status === 408) return result("timeout");
  if (status === 413) return result("payload_too_large", { shouldCompress: true });
  if (status === 429) return result("rate_limit", ROTATE_FALLBACK);
  if (status === 400) return classify400(msg, errorCode, body, size, result);
  if (status === 500 || status === 502) {
    if (
      has(msg, REQUEST_VALIDATION) ||
      ["invalid_request_error", "unknown_parameter", "unsupported_parameter"].includes(errorCode.toLowerCase())
    ) {
      return result("format_error", { retryable: false, shouldFallback: true });
    }
    return result("server_error");
  }
  if (status === 503 || status === 529) return result("overloaded");
  if (status === 504) return result("timeout");
  if (status >= 400 && status < 500) return result("format_error", { retryable: false, shouldFallback: true });
  if (status >= 500 && status < 600) return result("server_error");
  return undefined;
}

/** 402 and status-less "usage limit": transient quota vs real billing exhaustion. */
function classifyUsageLimit(msg: string, result: ResultFn, defaultBilling: boolean): ClassifiedError | undefined {
  const usage = has(msg, USAGE_LIMIT);
  if (usage && has(msg, USAGE_LIMIT_TRANSIENT)) return result("rate_limit", ROTATE_FALLBACK);
  if (usage || defaultBilling) return result("billing", { retryable: false, ...ROTATE_FALLBACK });
  return undefined;
}

function classify400(
  msg: string,
  errorCode: string,
  body: Rec,
  size: { approxTokens: number; contextLength: number; numMessages: number },
  result: ResultFn,
): ClassifiedError {
  const code = errorCode.toLowerCase();
  if (has(msg, MULTIMODAL_TOOL_CONTENT)) return result("multimodal_tool_content_unsupported");
  if (has(msg, IMAGE_TOO_LARGE)) return result("image_too_large");
  if (
    code === "invalid_encrypted_content" ||
    msg.includes("invalid_encrypted_content") ||
    (msg.includes("encrypted content for item") && msg.includes("could not be verified"))
  ) {
    return result("invalid_encrypted_content");
  }
  // Must precede context overflow: "Unsupported parameter: 'max_tokens'" contains "max_tokens".
  if (
    has(msg, REQUEST_VALIDATION.filter((p) => p !== "invalid_request_error")) ||
    code === "unknown_parameter" ||
    code === "unsupported_parameter"
  ) {
    return result("format_error", { retryable: false, shouldFallback: true });
  }
  if (has(msg, CONTEXT_OVERFLOW)) return result("context_overflow", { shouldCompress: true });
  if (has(msg, PROVIDER_POLICY_BLOCKED)) return result("provider_policy_blocked", { retryable: false });
  if (has(msg, MODEL_NOT_FOUND)) return result("model_not_found", { retryable: false, shouldFallback: true });
  if (has(msg, RATE_LIMIT)) return result("rate_limit", ROTATE_FALLBACK);
  if (has(msg, BILLING)) return result("billing", { retryable: false, ...ROTATE_FALLBACK });
  const bMsg = bodyMessage(body).toLowerCase();
  const isGeneric = bMsg.length < 30 || bMsg === "error";
  const isLarge =
    size.approxTokens > size.contextLength * 0.4 ||
    (size.contextLength <= 256_000 && (size.approxTokens > 80_000 || size.numMessages > 80));
  if (isGeneric && isLarge) return result("context_overflow", { shouldCompress: true });
  return result("format_error", { retryable: false, shouldFallback: true });
}

function classifyByErrorCode(errorCode: string, result: ResultFn): ClassifiedError | undefined {
  const code = errorCode.toLowerCase();
  if (["resource_exhausted", "throttled", "rate_limit_exceeded", "rate_limit_error"].includes(code)) {
    return result("rate_limit", { shouldRotateCredential: true });
  }
  if (code === "overloaded_error") return result("overloaded");
  if (code === "authentication_error") return result("auth", { retryable: false, ...ROTATE_FALLBACK });
  if (
    [
      "insufficient_quota", "billing_not_active", "payment_required", "insufficient_credits",
      "no_usable_credits", "balance_depleted", "model_not_supported_on_free_tier",
    ].includes(code)
  ) {
    return result("billing", { retryable: false, ...ROTATE_FALLBACK });
  }
  if (["model_not_found", "model_not_available", "invalid_model"].includes(code)) {
    return result("model_not_found", { retryable: false, shouldFallback: true });
  }
  if (["context_length_exceeded", "max_tokens_exceeded"].includes(code)) {
    return result("context_overflow", { shouldCompress: true });
  }
  if (code === "invalid_encrypted_content") return result("invalid_encrypted_content");
  return undefined;
}

function classifyByMessage(msg: string, result: ResultFn): ClassifiedError | undefined {
  if (has(msg, PAYLOAD_TOO_LARGE)) return result("payload_too_large", { shouldCompress: true });
  if (has(msg, MULTIMODAL_TOOL_CONTENT)) return result("multimodal_tool_content_unsupported");
  if (has(msg, IMAGE_TOO_LARGE)) return result("image_too_large");
  const usage = classifyUsageLimit(msg, result, false);
  if (usage) return usage;
  if (has(msg, BILLING)) return result("billing", { retryable: false, ...ROTATE_FALLBACK });
  if (has(msg, RATE_LIMIT)) return result("rate_limit", ROTATE_FALLBACK);
  if (has(msg, CONTEXT_OVERFLOW)) return result("context_overflow", { shouldCompress: true });
  if (has(msg, AUTH)) return result("auth", { retryable: false, ...ROTATE_FALLBACK });
  if (has(msg, PROVIDER_POLICY_BLOCKED)) return result("provider_policy_blocked", { retryable: false });
  if (has(msg, MODEL_NOT_FOUND)) return result("model_not_found", { retryable: false, shouldFallback: true });
  if (has(msg, TIMEOUT_MESSAGE)) return result("timeout");
  return undefined;
}

/**
 * Classify a non-throwing HTTP response (e.g. `forwardAnthropicMessagesRequest`
 * returns `{ status, headers, body }` instead of throwing). Returns undefined
 * for 2xx/3xx.
 */
export function classifyHttpResponse(
  response: { status: number; headers?: Record<string, string> | Headers; body?: string },
  ctx: ClassifyContext = {},
): ClassifiedError | undefined {
  if (response.status < 400) return undefined;
  const parsed = tryParseJson(response.body);
  return classifyApiError(
    {
      name: "HttpError",
      message: parsed ? bodyMessage(parsed) || `HTTP ${response.status}` : (response.body ?? `HTTP ${response.status}`).slice(0, 2000),
      status: response.status,
      headers: response.headers,
      body: parsed ?? {},
    },
    ctx,
  );
}

// ── Jittered backoff + retry loop ──────────────────────────────────────

export type BackoffOptions = {
  /** Delay for attempt 1, ms (default 5000). */
  baseDelayMs?: number;
  /** Cap on the exponential part, ms (default 120000). */
  maxDelayMs?: number;
  /** Jitter is uniform in [0, ratio * delay] (default 0.5). */
  jitterRatio?: number;
  /** Uniform [0,1) source; inject for determinism. */
  random?: () => number;
};

/**
 * Decorrelated exponential backoff: `min(base * 2^(attempt-1), max) + U(0, ratio*delay)`.
 * `attempt` is 1-based. Jitter prevents concurrent sessions retrying a shared
 * rate-limited provider at the same instant (thundering herd).
 */
export function jitteredBackoff(attempt: number, opts: BackoffOptions = {}): number {
  const base = opts.baseDelayMs ?? 5000;
  const max = opts.maxDelayMs ?? 120_000;
  const ratio = opts.jitterRatio ?? 0.5;
  const random = opts.random ?? Math.random;
  const exponent = Math.max(0, Math.floor(attempt) - 1);
  const delay = exponent >= 63 || base <= 0 ? max : Math.min(base * 2 ** exponent, max);
  return delay + random() * ratio * delay;
}

export class RetryExhaustedError extends Error {
  readonly classified: ClassifiedError;
  readonly attempts: number;
  constructor(classified: ClassifiedError, attempts: number, cause: unknown) {
    super(`${classified.reason} after ${attempts} attempt(s): ${classified.message}`, { cause });
    this.name = "RetryExhaustedError";
    this.classified = classified;
    this.attempts = attempts;
  }
}

export type RetryOptions = BackoffOptions & {
  /** Total attempts including the first (default 3). */
  maxAttempts?: number;
  /** Upper bound on any single wait, including Retry-After (default 300000). */
  maxWaitMs?: number;
  classifyContext?: ClassifyContext;
  /** Override retry decision (default: `classified.retryable`). */
  shouldRetry?: (classified: ClassifiedError, attempt: number) => boolean;
  onRetry?: (info: {
    attempt: number;
    delayMs: number;
    classified: ClassifiedError;
    error: unknown;
    /** True when the wait came from observed rate-limit windows rather than backoff. */
    paced?: boolean;
    blockedBy?: RateLimitBucketKey;
  }) => void;
  sleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
  signal?: AbortSignal;
  /**
   * Rate-limit-aware pacing. Headers on failed attempts are fed into the
   * tracker; a rate-limited retry then sleeps until the blocking window resets
   * (plus a small jitter) instead of a blind exponential guess, and the first
   * attempt waits pre-flight when the last observed state says it would 429.
   */
  pacing?: RetryPacing;
};

/** Structural subset of `RateLimitTracker` used by the retry loop. */
export type RetryPacingTracker = {
  observe(provider: string, headers: HeaderSource): unknown;
  recommendDelay(provider: string, req?: PacingRequest): PacingDecision;
};

export type RetryPacing = {
  tracker: RetryPacingTracker;
  provider: string;
  /** Size of the request being retried (default: one request, no token estimate). */
  request?: PacingRequest;
  /** Wait before the first attempt when the tracker predicts a block (default true). */
  preflight?: boolean;
  /** Called when a pre-flight wait happens. */
  onPreflight?: (info: { delayMs: number; blockedBy?: RateLimitBucketKey }) => void;
};

/**
 * Pull response headers off a thrown provider error (`error.headers` or
 * `error.response.headers`, plain object or `Headers`-like). Undefined when absent.
 */
export function extractErrorHeaders(error: unknown): HeaderSource | undefined {
  const usable = (h: unknown): HeaderSource | undefined => {
    if (!h || typeof h !== "object") return undefined;
    if (typeof (h as { forEach?: unknown }).forEach === "function") return h as HeaderSource;
    if (typeof (h as { [Symbol.iterator]?: unknown })[Symbol.iterator] === "function") return h as HeaderSource;
    if (isRec(h)) return h as HeaderSource;
    return undefined;
  };
  if (!isRec(error)) return undefined;
  return usable(error.headers) ?? (isRec(error.response) ? usable(error.response.headers) : undefined);
}

function defaultSleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason);
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = (): void => {
      clearTimeout(timer);
      reject(signal?.reason);
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

/**
 * Run `fn`, retrying only classified-retryable failures with jittered backoff.
 * A server `Retry-After` wins over computed backoff when longer. Non-retryable
 * or exhausted failures throw `RetryExhaustedError` carrying the
 * classification (with the original error as `cause`), so callers can branch
 * on `shouldFallback` / `shouldCompress` / `shouldRotateCredential`.
 */
export async function retryWithClassification<T>(
  fn: (attempt: number) => Promise<T>,
  opts: RetryOptions = {},
): Promise<T> {
  const maxAttempts = Math.max(1, opts.maxAttempts ?? 3);
  const maxWait = opts.maxWaitMs ?? 300_000;
  const sleep = opts.sleep ?? defaultSleep;
  const pacing = opts.pacing;
  if (pacing && pacing.preflight !== false) {
    if (opts.signal?.aborted) throw opts.signal.reason;
    const decision = pacing.tracker.recommendDelay(pacing.provider, pacing.request);
    if (decision.delayMs > 0) {
      const delayMs = Math.min(maxWait, decision.delayMs);
      pacing.onPreflight?.({ delayMs, blockedBy: decision.blockedBy });
      await sleep(delayMs, opts.signal);
    }
  }
  for (let attempt = 1; ; attempt += 1) {
    if (opts.signal?.aborted) throw opts.signal.reason;
    try {
      return await fn(attempt);
    } catch (error) {
      if (opts.signal?.aborted) throw opts.signal.reason;
      if (pacing) {
        const headers = extractErrorHeaders(error);
        if (headers) pacing.tracker.observe(pacing.provider, headers);
      }
      const classified = classifyApiError(error, opts.classifyContext);
      const wants = opts.shouldRetry ? opts.shouldRetry(classified, attempt) : classified.retryable;
      if (!wants || attempt >= maxAttempts) {
        throw new RetryExhaustedError(classified, attempt, error);
      }
      const retryAfter = classified.retryAfterMs ?? 0;
      const pace = pacing ? pacing.tracker.recommendDelay(pacing.provider, pacing.request) : undefined;
      let delayMs: number;
      let paced = false;
      if (pace && pace.delayMs > 0 && classified.reason === "rate_limit") {
        // Known reset: wait exactly that long plus a small de-synchronising jitter.
        const random = opts.random ?? Math.random;
        const jitter = random() * Math.min(1000, pace.delayMs * 0.1);
        delayMs = Math.max(pace.delayMs + jitter, retryAfter);
        paced = true;
      } else {
        delayMs = Math.max(jitteredBackoff(attempt, opts), retryAfter, pace?.delayMs ?? 0);
        paced = (pace?.delayMs ?? 0) > 0 && delayMs === pace?.delayMs;
      }
      delayMs = Math.min(maxWait, delayMs);
      opts.onRetry?.({ attempt, delayMs, classified, error, paced, blockedBy: paced ? pace?.blockedBy : undefined });
      await sleep(delayMs, opts.signal);
    }
  }
}
