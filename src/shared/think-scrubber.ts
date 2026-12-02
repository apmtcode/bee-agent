/**
 * Stateful scrubber for reasoning/thinking blocks in streamed assistant text.
 *
 * Port of hermes-agent `agent/think_scrubber.py`. Models such as MiniMax,
 * DeepSeek-R1, QwQ, and many local GGUF builds emit their chain of thought
 * inline as `<think>…</think>` (or `<thinking>`, `<reasoning>`, `<thought>`,
 * `<REASONING_SCRATCHPAD>`) inside ordinary text deltas. A per-delta regex
 * can't remove these safely, because tags often arrive split across deltas
 * (`"<thi"` + `"nk>"`). The scrubber therefore keeps state across deltas:
 *
 *   - partial tags at a delta boundary are held back until the next delta
 *     resolves them, and surface at `flush()` if they turn out to be prose;
 *   - an unterminated open tag is only honoured at a *block boundary* (start of
 *     stream, or only whitespace since the last newline), so prose that merely
 *     mentions `<think>` mid-sentence is not swallowed;
 *   - closed pairs `<think>X</think>` are always removed;
 *   - orphan close tags are stripped (with trailing whitespace);
 *   - an unterminated block at end of stream is discarded. Leaking partial
 *     reasoning is worse than a truncated answer.
 *
 * bee-agent extension (not in hermes): suppressed reasoning is routed to an
 * optional `onReasoning` sidecar and accumulated in `reasoning`, instead of
 * being thrown away. A verbose UI, transcript, or debugging tool can keep the
 * model's thinking without it ever reaching the user-visible stream.
 *
 * Usage:
 *   const scrubber = new StreamingThinkScrubber();
 *   for await (const delta of stream) emit(scrubber.feed(delta));
 *   emit(scrubber.flush());
 *   scrubber.reset(); // at the top of every new turn
 */

export const THINK_TAG_NAMES = [
  "think",
  "thinking",
  "reasoning",
  "thought",
  "REASONING_SCRATCHPAD",
] as const;

export interface StreamingThinkScrubberOptions {
  /** Extra tag names to treat as reasoning blocks (case-insensitive). */
  extraTagNames?: readonly string[];
  /** Receives each suppressed chunk of reasoning text, in stream order. */
  onReasoning?: (chunk: string) => void;
  /** Keep suppressed reasoning in `scrubber.reasoning`. Default true. */
  captureReasoning?: boolean;
}

interface ClosedPair {
  start: number;
  end: number;
  innerStart: number;
  innerEnd: number;
}

export class StreamingThinkScrubber {
  private readonly openTags: string[];
  private readonly closeTags: string[];
  private readonly maxTagLen: number;
  private readonly onReasoning?: (chunk: string) => void;
  private readonly captureReasoning: boolean;

  private inBlock = false;
  private buf = "";
  private lastEmittedEndedNewline = true;
  private reasoningParts: string[] = [];

  constructor(options: StreamingThinkScrubberOptions = {}) {
    const names = [...THINK_TAG_NAMES, ...(options.extraTagNames ?? [])]
      .map((name) => name.trim().toLowerCase())
      .filter((name, i, all) => name.length > 0 && /^[a-z0-9_-]+$/.test(name) && all.indexOf(name) === i);
    // Tags are matched against a lower-cased buffer; store them lower-cased.
    this.openTags = names.map((name) => `<${name}>`);
    this.closeTags = names.map((name) => `</${name}>`);
    this.maxTagLen = Math.max(...this.openTags.map((t) => t.length), ...this.closeTags.map((t) => t.length));
    this.onReasoning = options.onReasoning;
    this.captureReasoning = options.captureReasoning ?? true;
  }

  /** True while inside an opened reasoning block awaiting its close tag. */
  get insideBlock(): boolean {
    return this.inBlock;
  }

  /** All reasoning suppressed since the last `reset()`. */
  get reasoning(): string {
    return this.reasoningParts.join("");
  }

  /** Reset all state. Call at the top of every new turn. */
  reset(): void {
    this.inBlock = false;
    this.buf = "";
    this.lastEmittedEndedNewline = true;
    this.reasoningParts = [];
  }

  /**
   * Feed one delta; return the scrubbed visible portion. May return "" when the
   * whole delta is reasoning or is held back pending a partial tag.
   */
  feed(text: string): string {
    if (!text) return "";
    let buf = this.buf + text;
    this.buf = "";
    const out: string[] = [];

    while (buf) {
      if (this.inBlock) {
        const [closeIdx, closeLen] = findFirstTag(buf, this.closeTags);
        if (closeIdx === -1) {
          const held = this.maxPartialSuffix(buf, this.closeTags);
          this.recordReasoning(held ? buf.slice(0, -held) : buf);
          this.buf = held ? buf.slice(-held) : "";
          return out.join("");
        }
        this.recordReasoning(buf.slice(0, closeIdx));
        buf = buf.slice(closeIdx + closeLen);
        this.inBlock = false;
        continue;
      }

      const pair = this.findEarliestClosedPair(buf);
      const [openIdx, openLen] = this.findOpenAtBoundary(buf, out);

      if (pair && (openIdx === -1 || pair.start <= openIdx)) {
        this.emit(out, buf.slice(0, pair.start));
        this.recordReasoning(buf.slice(pair.innerStart, pair.innerEnd));
        buf = buf.slice(pair.end);
        continue;
      }

      if (openIdx !== -1) {
        this.emit(out, buf.slice(0, openIdx));
        this.inBlock = true;
        buf = buf.slice(openIdx + openLen);
        continue;
      }

      const held = Math.max(
        this.maxPartialSuffix(buf, this.openTags),
        this.maxPartialSuffix(buf, this.closeTags),
      );
      this.buf = held ? buf.slice(-held) : "";
      this.emit(out, held ? buf.slice(0, -held) : buf);
      return out.join("");
    }

    return out.join("");
  }

  /**
   * End-of-stream flush. Inside an unterminated block the held-back content is
   * discarded (it goes to the reasoning sidecar). Otherwise the held-back tail
   * turned out not to be a tag and is emitted verbatim.
   */
  flush(): string {
    if (this.inBlock) {
      this.recordReasoning(this.buf);
      this.buf = "";
      this.inBlock = false;
      return "";
    }
    const tail = stripOrphanCloseTags(this.buf, this.closeTags);
    this.buf = "";
    if (tail) this.lastEmittedEndedNewline = tail.endsWith("\n");
    return tail;
  }

  private emit(out: string[], text: string): void {
    if (!text) return;
    const cleaned = stripOrphanCloseTags(text, this.closeTags);
    if (!cleaned) return;
    out.push(cleaned);
    this.lastEmittedEndedNewline = cleaned.endsWith("\n");
  }

  private recordReasoning(chunk: string): void {
    if (!chunk) return;
    if (this.captureReasoning) this.reasoningParts.push(chunk);
    this.onReasoning?.(chunk);
  }

  private findEarliestClosedPair(buf: string): ClosedPair | undefined {
    const lower = buf.toLowerCase();
    let best: ClosedPair | undefined;
    for (let i = 0; i < this.openTags.length; i++) {
      const open = this.openTags[i];
      const close = this.closeTags[i];
      const openIdx = lower.indexOf(open);
      if (openIdx === -1) continue;
      const closeIdx = lower.indexOf(close, openIdx + open.length);
      if (closeIdx === -1) continue;
      if (!best || openIdx < best.start) {
        best = {
          start: openIdx,
          end: closeIdx + close.length,
          innerStart: openIdx + open.length,
          innerEnd: closeIdx,
        };
      }
    }
    return best;
  }

  private findOpenAtBoundary(buf: string, emitted: string[]): [number, number] {
    const lower = buf.toLowerCase();
    let bestIdx = -1;
    let bestLen = 0;
    for (const tag of this.openTags) {
      let from = 0;
      for (;;) {
        const idx = lower.indexOf(tag, from);
        if (idx === -1) break;
        if (this.isBlockBoundary(buf, idx, emitted)) {
          if (bestIdx === -1 || idx < bestIdx) {
            bestIdx = idx;
            bestLen = tag.length;
          }
          break;
        }
        from = idx + 1;
      }
    }
    return [bestIdx, bestLen];
  }

  private isBlockBoundary(buf: string, idx: number, emitted: string[]): boolean {
    const priorNewline = emitted.length > 0
      ? emitted[emitted.length - 1].endsWith("\n")
      : this.lastEmittedEndedNewline;
    if (idx === 0) return priorNewline;
    const preceding = buf.slice(0, idx);
    const lastNl = preceding.lastIndexOf("\n");
    if (lastNl === -1) return priorNewline && preceding.trim() === "";
    return preceding.slice(lastNl + 1).trim() === "";
  }

  /** Longest buffer suffix that is a strict prefix of any tag (case-insensitive). */
  private maxPartialSuffix(buf: string, tags: readonly string[]): number {
    if (!buf) return 0;
    const lower = buf.toLowerCase();
    const maxCheck = Math.min(lower.length, this.maxTagLen - 1);
    for (let i = maxCheck; i > 0; i--) {
      const suffix = lower.slice(-i);
      for (const tag of tags) {
        if (tag.length > i && tag.startsWith(suffix)) return i;
      }
    }
    return 0;
  }
}

function findFirstTag(buf: string, tags: readonly string[]): [number, number] {
  const lower = buf.toLowerCase();
  let bestIdx = -1;
  let bestLen = 0;
  for (const tag of tags) {
    const idx = lower.indexOf(tag);
    if (idx !== -1 && (bestIdx === -1 || idx < bestIdx)) {
      bestIdx = idx;
      bestLen = tag.length;
    }
  }
  return [bestIdx, bestLen];
}

function stripOrphanCloseTags(text: string, closeTags: readonly string[]): string {
  if (!text.includes("</")) return text;
  const lower = text.toLowerCase();
  let out = "";
  let i = 0;
  while (i < text.length) {
    let matched = false;
    if (lower.startsWith("</", i)) {
      for (const tag of closeTags) {
        if (lower.startsWith(tag, i)) {
          let j = i + tag.length;
          while (j < text.length && " \t\n\r".includes(text[j])) j++;
          i = j;
          matched = true;
          break;
        }
      }
    }
    if (!matched) {
      out += text[i];
      i++;
    }
  }
  return out;
}

export interface StripThinkResult {
  visible: string;
  reasoning: string;
}

/** One-shot scrub of a complete string; returns visible text and the removed reasoning. */
export function splitThinkBlocks(text: string, options: Omit<StreamingThinkScrubberOptions, "onReasoning" | "captureReasoning"> = {}): StripThinkResult {
  const scrubber = new StreamingThinkScrubber(options);
  const visible = scrubber.feed(text) + scrubber.flush();
  return { visible, reasoning: scrubber.reasoning };
}

/** One-shot scrub of a complete string; returns only the visible text. */
export function stripThinkBlocks(text: string, options: Omit<StreamingThinkScrubberOptions, "onReasoning" | "captureReasoning"> = {}): string {
  return splitThinkBlocks(text, options).visible;
}

/**
 * Wrap an async stream of text deltas, yielding only the visible text. Empty
 * chunks are skipped; the final flush is yielded when the source ends, and the
 * generator's return value is the accumulated reasoning.
 */
export async function* scrubThinkStream(
  source: AsyncIterable<string>,
  options: StreamingThinkScrubberOptions = {},
): AsyncGenerator<string, string, void> {
  const scrubber = new StreamingThinkScrubber(options);
  for await (const delta of source) {
    const visible = scrubber.feed(delta);
    if (visible) yield visible;
  }
  const tail = scrubber.flush();
  if (tail) yield tail;
  return scrubber.reasoning;
}
