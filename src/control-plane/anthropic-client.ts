import { repairAnthropicToolPairing, type AnthropicPairingRepair } from "../shared/anthropic-pairing.js";

const DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com";
const ANTHROPIC_VERSION = "2023-06-01";

type AnthropicMessageRole = "user" | "assistant";

type AnthropicMessageBlock = {
  type?: unknown;
  text?: unknown;
  id?: unknown;
  tool_use_id?: unknown;
  [key: string]: unknown;
};

type AnthropicMessage = {
  role: AnthropicMessageRole;
  content: AnthropicMessageBlock[];
};

export type EnvReader = (name: string) => string | undefined;

export type AnthropicAuthConfig = {
  apiKey?: string;
  authToken?: string;
  baseUrl: string;
};

export type AnthropicHttpRequest = {
  body: string;
  headers: Record<string, string>;
  url: string;
};

export type AnthropicMessageForwardResponse = {
  status: number;
  headers: Record<string, string>;
  body: string;
};

export type AnthropicMessageStreamForwardResponse = {
  status: number;
  headers: Record<string, string>;
  bodyStream: ReadableStream<Uint8Array> | null;
};

function readNonEmptyEnv(env: EnvReader, names: string[]): string | undefined {
  for (const name of names) {
    const value = env(name)?.trim();
    if (value) {
      return value;
    }
  }
  return undefined;
}

export function resolveAnthropicAuthConfig(env: EnvReader = readProcessEnv): AnthropicAuthConfig {
  const apiKey = readNonEmptyEnv(env, ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"]);
  if (!apiKey) {
    throw new Error("Missing Anthropic API key.");
  }
  return {
    apiKey,
    authToken: readNonEmptyEnv(env, ["ANTHROPIC_AUTH_TOKEN"]),
    baseUrl: readNonEmptyEnv(env, ["ANTHROPIC_BASE_URL"]) ?? DEFAULT_ANTHROPIC_BASE_URL,
  };
}

export function buildAnthropicMessagesRequest(params: {
  body: string;
  config: AnthropicAuthConfig;
  headers?: Record<string, string | undefined>;
}): AnthropicHttpRequest {
  const headers: Record<string, string> = {
    "anthropic-version": ANTHROPIC_VERSION,
    "content-type": "application/json",
  };
  if (params.config.apiKey) {
    headers["x-api-key"] = params.config.apiKey;
  }
  if (params.config.authToken) {
    headers.authorization = `Bearer ${params.config.authToken}`;
  }
  const betaHeader = readIncomingHeader(params.headers, "anthropic-beta");
  if (betaHeader) {
    headers["anthropic-beta"] = betaHeader;
  }
  return {
    body: params.body,
    headers,
    url: `${params.config.baseUrl.replace(/\/+$/, "")}/v1/messages`,
  };
}

export type AnthropicPayloadNormalizeOptions = {
  /**
   * Called when the adjacency-aware pairing pass had to change the transcript
   * (placeholder results inserted, late/duplicate results dropped, results
   * moved ahead of other content). Useful for telemetry: a non-zero rate means
   * an upstream producer (interrupts, compaction) is splitting tool pairs.
   */
  onPairingRepair?: (repair: AnthropicPairingRepair) => void;
};

export function normalizeAnthropicMessagesPayload(
  payload: Record<string, unknown>,
  options: AnthropicPayloadNormalizeOptions = {},
): Record<string, unknown> {
  const normalizedMessages = Array.isArray(payload.messages)
    ? normalizeAnthropicMessages(payload.messages, options)
    : payload.messages;
  return stripTrailingAssistantPrefillForThinking({
    ...payload,
    ...(normalizedMessages === undefined ? {} : { messages: normalizedMessages }),
  });
}

export async function forwardAnthropicMessagesRequest(params: {
  body: string;
  fetchImpl?: typeof fetch;
  env?: EnvReader;
  headers?: Record<string, string | undefined>;
}): Promise<AnthropicMessageForwardResponse> {
  const request = buildAnthropicMessagesRequest({
    body: params.body,
    config: resolveAnthropicAuthConfig(params.env),
    headers: params.headers,
  });
  const response = await (params.fetchImpl ?? fetch)(request.url, {
    method: "POST",
    headers: request.headers,
    body: request.body,
    signal: AbortSignal.timeout(30_000),
  });
  return {
    status: response.status,
    headers: copyAnthropicResponseHeaders(response, "application/json"),
    body: await response.text(),
  };
}

export async function forwardAnthropicMessagesStreamRequest(params: {
  body: string;
  fetchImpl?: typeof fetch;
  env?: EnvReader;
  headers?: Record<string, string | undefined>;
}): Promise<AnthropicMessageStreamForwardResponse> {
  const request = buildAnthropicMessagesRequest({
    body: params.body,
    config: resolveAnthropicAuthConfig(params.env),
    headers: params.headers,
  });
  const response = await (params.fetchImpl ?? fetch)(request.url, {
    method: "POST",
    headers: request.headers,
    body: request.body,
    signal: AbortSignal.timeout(30_000),
  });
  return {
    status: response.status,
    headers: copyAnthropicResponseHeaders(response, "text/event-stream"),
    bodyStream: response.body,
  };
}

function copyAnthropicResponseHeaders(response: Response, defaultContentType: string): Record<string, string> {
  const headers: Record<string, string> = {
    "content-type": response.headers.get("content-type") ?? defaultContentType,
  };
  for (const name of [
    "request-id",
    "anthropic-request-id",
    "anthropic-organization-id",
    "anthropic-ratelimit-requests-limit",
    "anthropic-ratelimit-requests-remaining",
    "anthropic-ratelimit-requests-reset",
    "anthropic-ratelimit-tokens-limit",
    "anthropic-ratelimit-tokens-remaining",
    "anthropic-ratelimit-tokens-reset",
    "anthropic-ratelimit-input-tokens-limit",
    "anthropic-ratelimit-input-tokens-remaining",
    "anthropic-ratelimit-input-tokens-reset",
    "anthropic-ratelimit-output-tokens-limit",
    "anthropic-ratelimit-output-tokens-remaining",
    "anthropic-ratelimit-output-tokens-reset",
    "retry-after",
  ]) {
    const value = response.headers.get(name);
    if (value) {
      headers[name] = value;
    }
  }
  return headers;
}

function readIncomingHeader(
  headers: Record<string, string | undefined> | undefined,
  name: string,
): string | undefined {
  if (!headers) {
    return undefined;
  }
  const target = name.toLowerCase();
  for (const [key, value] of Object.entries(headers)) {
    if (key.toLowerCase() === target && value?.trim()) {
      return value.trim();
    }
  }
  return undefined;
}

function stripTrailingAssistantPrefillForThinking(payload: Record<string, unknown>): Record<string, unknown> {
  if (!isThinkingEnabled(payload.thinking) || !Array.isArray(payload.messages) || payload.messages.length === 0) {
    return payload;
  }
  const messages = payload.messages.filter((message): message is AnthropicMessage => isAnthropicMessage(message));
  if (messages.length === 0) {
    return {
      ...payload,
      messages,
    };
  }
  const lastMessage = messages.at(-1);
  if (!lastMessage || lastMessage.role !== "assistant" || hasToolUseBlock(lastMessage.content)) {
    return {
      ...payload,
      messages,
    };
  }
  return {
    ...payload,
    messages: messages.slice(0, -1),
  };
}

function isThinkingEnabled(thinking: unknown): boolean {
  return !!thinking && typeof thinking === "object";
}

function isAnthropicMessage(value: unknown): value is AnthropicMessage {
  return !!value
    && typeof value === "object"
    && (((value as { role?: unknown }).role === "user") || ((value as { role?: unknown }).role === "assistant"))
    && Array.isArray((value as { content?: unknown }).content);
}

function hasToolUseBlock(content: AnthropicMessageBlock[]): boolean {
  return content.some((block) => block.type === "tool_use");
}

function normalizeAnthropicMessages(
  messages: unknown[],
  options: AnthropicPayloadNormalizeOptions = {},
): AnthropicMessage[] {
  const normalized = messages.flatMap((message) => normalizeAnthropicMessage(message));

  const precedingToolUseIds = new Set<string>();
  for (const message of normalized) {
    if (message.role === "assistant") {
      for (const block of message.content) {
        if (block.type === "tool_use" && typeof block.id === "string" && block.id.trim()) {
          precedingToolUseIds.add(block.id);
        }
      }
      continue;
    }
    message.content = message.content.filter(
      (block) => block.type !== "tool_result" || (typeof block.tool_use_id === "string" && precedingToolUseIds.has(block.tool_use_id)),
    );
  }

  const toolResultIds = new Set<string>();
  for (const message of normalized) {
    if (message.role !== "user") {
      continue;
    }
    for (const block of message.content) {
      if (block.type === "tool_result" && typeof block.tool_use_id === "string" && block.tool_use_id.trim()) {
        toolResultIds.add(block.tool_use_id);
      }
    }
  }

  for (const message of normalized) {
    if (message.role !== "assistant") {
      continue;
    }
    message.content = message.content.filter(
      (block) => block.type !== "tool_use" || (typeof block.id === "string" && toolResultIds.has(block.id)),
    );
  }

  const merged = mergeSameRoleMessages(normalized);

  // The id-set filters above are global: a tool_result anywhere after its
  // tool_use survives even when it is not in the *very next* user message, and
  // merging can leave text ahead of tool_result blocks. Both are 400s. The
  // adjacency-aware pass answers such calls with an is_error placeholder, drops
  // the late result, and moves results to the front of their message.
  const repair = repairAnthropicToolPairing(merged);
  if (!repair.changed) {
    return merged;
  }
  options.onPairingRepair?.(repair);
  // Dropping an emptied user turn can leave two assistant turns adjacent;
  // such a user turn never answers tool calls, so re-merging is safe.
  return mergeSameRoleMessages(repair.value as AnthropicMessage[]);
}

function mergeSameRoleMessages(messages: AnthropicMessage[]): AnthropicMessage[] {
  const merged: AnthropicMessage[] = [];
  for (const message of messages.filter((item) => item.content.length > 0)) {
    const previous = merged.at(-1);
    if (previous && previous.role === message.role) {
      previous.content = [...previous.content, ...message.content];
      continue;
    }
    merged.push({
      role: message.role,
      content: [...message.content],
    });
  }
  return merged;
}

function normalizeAnthropicMessage(message: unknown): AnthropicMessage[] {
  if (!message || typeof message !== "object") {
    return [];
  }
  const role = (message as { role?: unknown }).role;
  if (role !== "user" && role !== "assistant") {
    return [];
  }
  return [{
    role,
    content: normalizeAnthropicContent((message as { content?: unknown }).content),
  }];
}

function normalizeAnthropicContent(content: unknown): AnthropicMessageBlock[] {
  if (Array.isArray(content)) {
    const blocks = content.flatMap((block) => normalizeAnthropicBlock(block));
    return blocks.length > 0 ? blocks : [textBlock("(empty message)")];
  }
  if (typeof content === "string") {
    return [textBlock(content.trim() || "(empty message)")];
  }
  return [textBlock("(empty message)")];
}

function normalizeAnthropicBlock(block: unknown): AnthropicMessageBlock[] {
  if (typeof block === "string") {
    return [textBlock(block.trim() || "(empty message)")];
  }
  if (!block || typeof block !== "object") {
    return [];
  }
  const candidate = { ...(block as AnthropicMessageBlock) };
  if (candidate.type === "text") {
    candidate.text = typeof candidate.text === "string" && candidate.text.trim()
      ? candidate.text
      : "(empty message)";
  }
  return [candidate];
}

function textBlock(text: string): AnthropicMessageBlock {
  return {
    type: "text",
    text,
  };
}

function readProcessEnv(name: string): string | undefined {
  return process.env[name];
}
