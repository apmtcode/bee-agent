/**
 * Anthropic-native tool_use / tool_result pairing repair.
 *
 * The Messages API requires every `tool_use` block in an assistant turn to be
 * answered by a `tool_result` block (matching `tool_use_id`) in the *very next*
 * user message, with all tool_result blocks placed before any other content in
 * that message. Interrupted turns, transcript truncation, and compaction often
 * break this invariant and the API rejects the whole request with a 400.
 *
 * `repairAnthropicToolPairing` is the native-format counterpart of the
 * OpenAI-format `repairToolCallPairing` in `message-sanitization.ts`:
 *  - unanswered tool_use ids get a placeholder `tool_result` (is_error: true),
 *    either prepended to the following user message or in a synthesized one;
 *  - tool_result blocks that answer no pending tool_use (orphans, duplicates,
 *    or results separated from their call) are dropped;
 *  - tool_result blocks are moved ahead of other blocks in their message;
 *  - user messages emptied by orphan removal are dropped.
 * Pure: the input is never mutated.
 */

import { MISSING_TOOL_RESULT_PLACEHOLDER } from "./message-sanitization.js";

export type AnthropicBlock = { type?: string; [key: string]: unknown };
export type AnthropicMessage = { role?: string; content?: unknown; [key: string]: unknown };

export type AnthropicPairingRepair = {
  value: AnthropicMessage[];
  /** tool_use ids that received a placeholder result. */
  insertedResults: string[];
  /** tool_use_ids of dropped orphan / duplicate tool_result blocks. */
  droppedOrphans: string[];
  /** Messages whose tool_result blocks were moved to the front. */
  reordered: number;
  /** User messages removed because orphan removal left them empty. */
  droppedEmptyMessages: number;
  changed: boolean;
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function clone<T>(value: T): T {
  return value === undefined ? value : (JSON.parse(JSON.stringify(value)) as T);
}

function blocksOf(content: unknown): AnthropicBlock[] {
  if (Array.isArray(content)) return content.filter(isRecord) as AnthropicBlock[];
  if (typeof content === "string") return content.length > 0 ? [{ type: "text", text: content }] : [];
  return [];
}

function toolUseIds(msg: AnthropicMessage): string[] {
  if (msg.role !== "assistant" || !Array.isArray(msg.content)) return [];
  const ids: string[] = [];
  for (const block of msg.content) {
    if (isRecord(block) && block.type === "tool_use" && typeof block.id === "string" && !ids.includes(block.id)) {
      ids.push(block.id);
    }
  }
  return ids;
}

function placeholder(id: string): AnthropicBlock {
  return { type: "tool_result", tool_use_id: id, content: MISSING_TOOL_RESULT_PLACEHOLDER, is_error: true };
}

/** True when the content contains at least one tool_result block. */
function hasToolResults(content: unknown): boolean {
  return Array.isArray(content) && content.some((b) => isRecord(b) && b.type === "tool_result");
}

export function repairAnthropicToolPairing(messages: readonly AnthropicMessage[]): AnthropicPairingRepair {
  const value: AnthropicMessage[] = [];
  const insertedResults: string[] = [];
  const droppedOrphans: string[] = [];
  let reordered = 0;
  let droppedEmptyMessages = 0;
  let pending: string[] = [];

  for (const raw of messages) {
    if (!isRecord(raw)) {
      value.push(raw);
      continue;
    }
    const msg = clone(raw);

    if (msg.role === "user") {
      const original = msg.content;
      const blocks = blocksOf(original);
      const results: AnthropicBlock[] = [];
      const others: AnthropicBlock[] = [];
      for (const block of blocks) {
        if (block.type !== "tool_result") {
          others.push(block);
          continue;
        }
        const id = typeof block.tool_use_id === "string" ? block.tool_use_id : "";
        const at = pending.indexOf(id);
        if (at === -1) {
          droppedOrphans.push(id);
          continue;
        }
        pending.splice(at, 1);
        results.push(block);
      }
      // Answer any calls the user turn left unanswered, in call order.
      for (const id of pending) {
        results.push(placeholder(id));
        insertedResults.push(id);
      }
      pending = [];

      const touched = results.length > 0 || hasToolResults(original);
      if (touched) {
        // Detect a result that appeared after non-result content.
        if (Array.isArray(original)) {
          let seenOther = false;
          for (const b of original) {
            if (!isRecord(b)) continue;
            if (b.type === "tool_result") {
              if (seenOther) {
                reordered += 1;
                break;
              }
            } else {
              seenOther = true;
            }
          }
        }
        const merged = [...results, ...others];
        if (merged.length === 0) {
          droppedEmptyMessages += 1;
          continue;
        }
        msg.content = merged;
      }
      value.push(msg);
      continue;
    }

    // Any non-user message: unanswered calls need a synthesized user turn first.
    if (pending.length > 0) {
      value.push({ role: "user", content: pending.map(placeholder) });
      insertedResults.push(...pending);
      pending = [];
    }
    value.push(msg);
    pending = toolUseIds(msg);
  }

  if (pending.length > 0) {
    value.push({ role: "user", content: pending.map(placeholder) });
    insertedResults.push(...pending);
  }

  return {
    value,
    insertedResults,
    droppedOrphans,
    reordered,
    droppedEmptyMessages,
    changed:
      insertedResults.length > 0 || droppedOrphans.length > 0 || reordered > 0 || droppedEmptyMessages > 0,
  };
}

/**
 * Cheap validator: list every pairing violation without repairing. Useful for
 * logging/telemetry and for asserting a payload is clean before sending.
 */
export function findAnthropicPairingViolations(messages: readonly AnthropicMessage[]): string[] {
  const violations: string[] = [];
  for (let i = 0; i < messages.length; i += 1) {
    const msg = messages[i];
    if (!isRecord(msg)) continue;
    const ids = toolUseIds(msg);
    if (ids.length > 0) {
      const next = messages[i + 1];
      const answered = new Set(
        isRecord(next) && next.role === "user"
          ? blocksOf(next.content)
              .filter((b) => b.type === "tool_result")
              .map((b) => String(b.tool_use_id))
          : [],
      );
      for (const id of ids) if (!answered.has(id)) violations.push(`unanswered tool_use ${id} at message ${i}`);
    }
    if (msg.role === "user" && Array.isArray(msg.content)) {
      const prev = i > 0 ? messages[i - 1] : undefined;
      const allowed = new Set(isRecord(prev) ? toolUseIds(prev) : []);
      const seen = new Set<string>();
      let seenOther = false;
      for (const b of msg.content) {
        if (!isRecord(b)) continue;
        if (b.type !== "tool_result") {
          seenOther = true;
          continue;
        }
        const id = String(b.tool_use_id);
        if (!allowed.has(id) || seen.has(id)) violations.push(`orphan tool_result ${id} at message ${i}`);
        if (seenOther) violations.push(`tool_result ${id} after other content at message ${i}`);
        seen.add(id);
      }
    }
  }
  return violations;
}
