/**
 * Display-width-aware re-alignment of model-emitted markdown tables.
 *
 * Port of hermes-agent `agent/markdown_tables.py`, with these changes:
 *  - No `wcwidth` dependency. `displayWidth` works per grapheme cluster
 *    (Intl.Segmenter), so emoji ZWJ sequences, flags and
 *    variation-selector emoji (e.g. "⚠️") count as 2 cells. Hermes clamps
 *    those to 0 and accepts a 1-cell drift.
 *  - Fenced code blocks (``` / ~~~) are never rewritten. Hermes would
 *    realign a pipe table shown inside a code sample.
 *  - Escaped pipes (`\|`) inside cells don't split the cell.
 *  - The divider's alignment markers (`:---`, `:---:`, `---:`) are kept,
 *    and cells are padded to match (left, center, right).
 *  - `StreamingTableRealigner` buffers table rows across stream deltas and
 *    emits each table once it is complete. Other lines pass through with at
 *    most a one-line delay.
 *
 * Wide terminals: tables keep their pipe-and-dash form, so they still read
 * as plain text. Narrow terminals (`availableWidth`): a table wider than
 * the budget is rendered as vertical `Header: value` blocks, so the
 * terminal never soft-wraps in the middle of a cell.
 */

export type ColumnAlignment = "left" | "center" | "right" | "none";

const DIVIDER_CELL_RE = /^\s*:?-{3,}:?\s*$/;
const FENCE_RE = /^\s{0,3}(`{3,}|~{3,})/;
const MIN_COL_WIDTH = 3;

const segmenter: Intl.Segmenter | undefined =
  typeof Intl !== "undefined" && typeof Intl.Segmenter === "function"
    ? new Intl.Segmenter(undefined, { granularity: "grapheme" })
    : undefined;

function isZeroWidthCodePoint(cp: number): boolean {
  return (
    cp < 0x20 ||
    (cp >= 0x7f && cp < 0xa0) ||
    cp === 0xad ||
    (cp >= 0x0300 && cp <= 0x036f) || // combining diacritics
    (cp >= 0x0483 && cp <= 0x0489) ||
    (cp >= 0x0591 && cp <= 0x05bd) ||
    (cp >= 0x0610 && cp <= 0x061a) ||
    (cp >= 0x064b && cp <= 0x065f) ||
    (cp >= 0x1ab0 && cp <= 0x1aff) ||
    (cp >= 0x1dc0 && cp <= 0x1dff) ||
    (cp >= 0x200b && cp <= 0x200f) || // zero-width space/joiners, marks
    (cp >= 0x2028 && cp <= 0x202e) ||
    (cp >= 0x2060 && cp <= 0x2064) ||
    (cp >= 0x20d0 && cp <= 0x20ff) ||
    (cp >= 0xfe00 && cp <= 0xfe0f) || // variation selectors
    (cp >= 0xfe20 && cp <= 0xfe2f) ||
    cp === 0xfeff ||
    (cp >= 0xe0000 && cp <= 0xe0fff) // tags, VS supplement
  );
}

function isWideCodePoint(cp: number): boolean {
  return (
    (cp >= 0x1100 && cp <= 0x115f) || // Hangul Jamo initials
    cp === 0x2329 ||
    cp === 0x232a ||
    (cp >= 0x231a && cp <= 0x231b) || // watch, hourglass
    (cp >= 0x23e9 && cp <= 0x23ec) ||
    cp === 0x23f0 ||
    cp === 0x23f3 ||
    (cp >= 0x25fd && cp <= 0x25fe) ||
    (cp >= 0x2614 && cp <= 0x2615) ||
    (cp >= 0x2648 && cp <= 0x2653) ||
    cp === 0x267f ||
    cp === 0x2693 ||
    cp === 0x26a1 ||
    (cp >= 0x26aa && cp <= 0x26ab) ||
    (cp >= 0x26bd && cp <= 0x26be) ||
    (cp >= 0x26c4 && cp <= 0x26c5) ||
    cp === 0x26ce ||
    cp === 0x26d4 ||
    cp === 0x26ea ||
    (cp >= 0x26f2 && cp <= 0x26f3) ||
    cp === 0x26f5 ||
    cp === 0x26fa ||
    cp === 0x26fd ||
    cp === 0x2705 ||
    (cp >= 0x270a && cp <= 0x270b) ||
    cp === 0x2728 ||
    cp === 0x274c ||
    cp === 0x274e ||
    (cp >= 0x2753 && cp <= 0x2755) ||
    cp === 0x2757 ||
    (cp >= 0x2795 && cp <= 0x2797) ||
    cp === 0x27b0 ||
    cp === 0x27bf ||
    (cp >= 0x2b1b && cp <= 0x2b1c) ||
    cp === 0x2b50 ||
    cp === 0x2b55 ||
    (cp >= 0x2e80 && cp <= 0x303e) || // CJK radicals, punctuation
    (cp >= 0x3041 && cp <= 0x33ff) || // kana, CJK compat
    (cp >= 0x3400 && cp <= 0x4dbf) || // CJK ext A
    (cp >= 0x4e00 && cp <= 0x9fff) || // CJK unified
    (cp >= 0xa000 && cp <= 0xa4cf) || // Yi
    (cp >= 0xa960 && cp <= 0xa97f) ||
    (cp >= 0xac00 && cp <= 0xd7a3) || // Hangul syllables
    (cp >= 0xf900 && cp <= 0xfaff) || // CJK compat ideographs
    (cp >= 0xfe10 && cp <= 0xfe19) ||
    (cp >= 0xfe30 && cp <= 0xfe6f) ||
    (cp >= 0xff00 && cp <= 0xff60) || // fullwidth forms
    (cp >= 0xffe0 && cp <= 0xffe6) ||
    (cp >= 0x16fe0 && cp <= 0x18aff) ||
    (cp >= 0x1b000 && cp <= 0x1b2ff) ||
    cp === 0x1f004 ||
    cp === 0x1f0cf ||
    cp === 0x1f18e ||
    (cp >= 0x1f191 && cp <= 0x1f19a) ||
    (cp >= 0x1f200 && cp <= 0x1f251) ||
    (cp >= 0x1f300 && cp <= 0x1f64f) || // pictographs, emoticons
    (cp >= 0x1f680 && cp <= 0x1f6ff) || // transport
    (cp >= 0x1f7e0 && cp <= 0x1f7eb) ||
    (cp >= 0x1f900 && cp <= 0x1faff) || // supplemental symbols
    (cp >= 0x20000 && cp <= 0x3fffd) // CJK ext B+
  );
}

function graphemeWidth(cluster: string): number {
  let first = -1;
  let hasEmojiPresentation = false;
  let regionalIndicators = 0;
  for (const ch of cluster) {
    const cp = ch.codePointAt(0)!;
    if (cp === 0xfe0f) hasEmojiPresentation = true;
    if (cp >= 0x1f1e6 && cp <= 0x1f1ff) regionalIndicators += 1;
    if (first === -1 && !isZeroWidthCodePoint(cp)) first = cp;
  }
  if (first === -1) return 0;
  if (regionalIndicators >= 2) return 2; // flag
  if (isWideCodePoint(first)) return 2;
  if (hasEmojiPresentation) return 2; // e.g. ⚠️, ❤️
  return 1;
}

/** Terminal display columns occupied by `text` (never negative). */
export function displayWidth(text: string): number {
  if (!text) return 0;
  let width = 0;
  if (segmenter) {
    for (const { segment } of segmenter.segment(text)) {
      width += graphemeWidth(segment);
    }
    return width;
  }
  for (const ch of text) width += graphemeWidth(ch);
  return width;
}

function padCell(text: string, target: number, alignment: ColumnAlignment): string {
  const gap = Math.max(0, target - displayWidth(text));
  if (alignment === "right") return " ".repeat(gap) + text;
  if (alignment === "center") {
    const left = Math.floor(gap / 2);
    return " ".repeat(left) + text + " ".repeat(gap - left);
  }
  return text + " ".repeat(gap);
}

/** Split `| a | b \| c |` into `["a", "b \| c"]` (escaped pipes stay in the cell). */
export function splitTableRow(row: string): string[] {
  let s = row.trim();
  if (s.startsWith("|")) s = s.slice(1);
  if (s.endsWith("|") && !s.endsWith("\\|")) s = s.slice(0, -1);
  const cells: string[] = [];
  let current = "";
  for (let i = 0; i < s.length; i += 1) {
    const ch = s[i];
    if (ch === "\\" && s[i + 1] === "|") {
      current += "\\|";
      i += 1;
      continue;
    }
    if (ch === "|") {
      cells.push(current.trim());
      current = "";
      continue;
    }
    current += ch;
  }
  cells.push(current.trim());
  return cells;
}

/** True when `row` is a markdown table divider such as `|---|:--:|`. */
export function isTableDivider(row: string): boolean {
  if (!row.includes("-")) return false;
  const cells = splitTableRow(row);
  return cells.length > 1 && cells.every((c) => DIVIDER_CELL_RE.test(c));
}

/**
 * True when `row` could be a table row. Deliberately permissive: the
 * realigner only rewrites blocks that have a divider, so a false positive
 * only delays printing one line.
 */
export function looksLikeTableRow(row: string): boolean {
  if (!row.includes("|")) return false;
  const stripped = row.trim();
  if (!stripped) return false;
  if (stripped.startsWith("|")) return true;
  return (stripped.match(/\|/g) ?? []).length >= 2;
}

export function parseDividerAlignments(row: string): ColumnAlignment[] {
  return splitTableRow(row).map((cell) => {
    const c = cell.trim();
    const left = c.startsWith(":");
    const right = c.endsWith(":");
    if (left && right) return "center";
    if (right) return "right";
    if (left) return "left";
    return "none";
  });
}

function dividerCell(width: number, alignment: ColumnAlignment): string {
  // `width + 2` keeps the divider flush with `| cell |` padding.
  const total = width + 2;
  switch (alignment) {
    case "left":
      return ":" + "-".repeat(total - 1);
    case "right":
      return "-".repeat(total - 1) + ":";
    case "center":
      return ":" + "-".repeat(total - 2) + ":";
    default:
      return "-".repeat(total);
  }
}

/** Soft-wrap at word boundaries to `width` cells; hard-breaks overlong words. */
export function wrapToWidth(text: string, width: number): string[] {
  if (width <= 0 || !text) return [text];
  const words = text.split(/\s+/).filter(Boolean);
  if (words.length === 0) return [""];

  const hardBreak = (word: string): string[] => {
    const out: string[] = [];
    let buf = "";
    let bw = 0;
    const units = segmenter ? [...segmenter.segment(word)].map((s) => s.segment) : [...word];
    for (const unit of units) {
      const cw = displayWidth(unit) || 1;
      if (bw + cw > width && buf) {
        out.push(buf);
        buf = unit;
        bw = cw;
      } else {
        buf += unit;
        bw += cw;
      }
    }
    if (buf) out.push(buf);
    return out;
  };

  const lines: string[] = [];
  let current = "";
  let currentW = 0;
  const startWith = (word: string) => {
    const ww = displayWidth(word);
    if (ww <= width) {
      current = word;
      currentW = ww;
      return;
    }
    const pieces = hardBreak(word);
    lines.push(...pieces.slice(0, -1));
    current = pieces.at(-1) ?? "";
    currentW = displayWidth(current);
  };

  for (const word of words) {
    if (!current) {
      startWith(word);
      continue;
    }
    const ww = displayWidth(word);
    if (currentW + 1 + ww <= width) {
      current += " " + word;
      currentW += 1 + ww;
    } else {
      lines.push(current);
      startWith(word);
    }
  }
  if (current) lines.push(current);
  return lines.length > 0 ? lines : [""];
}

function renderVertical(rows: string[][], ncols: number, availableWidth: number): string[] {
  const headers = rows[0];
  const labels = headers.map((h, i) => h || `Column ${i + 1}`);
  const separator = "─".repeat(Math.max(20, Math.min(40, availableWidth - 2)));
  const indent = "  ";
  const out: string[] = [];
  rows.slice(1).forEach((row, ri) => {
    if (ri > 0) out.push(separator);
    for (let ci = 0; ci < ncols; ci += 1) {
      const label = labels[ci];
      const value = row[ci] ?? "";
      if (!value) {
        out.push(`${label}:`);
        continue;
      }
      const firstBudget = Math.max(10, availableWidth - displayWidth(label) - 2);
      const contBudget = Math.max(10, availableWidth - indent.length);
      const wrapped = wrapToWidth(value, firstBudget);
      out.push(`${label}: ${wrapped[0]}`);
      if (wrapped.length > 1) {
        for (const line of wrapToWidth(wrapped.slice(1).join(" "), contBudget)) {
          if (line.trim()) out.push(indent + line);
        }
      }
    }
  });
  return out;
}

export interface RenderTableOptions {
  /** Terminal cells available. Wider tables fall back to vertical rendering. */
  availableWidth?: number;
}

/** Render header + body rows at uniform display widths. */
export function renderTable(
  rows: string[][],
  alignments: ColumnAlignment[] = [],
  options: RenderTableOptions = {},
): string[] {
  if (rows.length === 0) return [];
  const ncols = Math.max(...rows.map((r) => r.length), alignments.length);
  const padded = rows.map((r) => [...r, ...Array<string>(ncols - r.length).fill("")]);
  const aligns = Array.from({ length: ncols }, (_, i) => alignments[i] ?? "none");
  const widths = Array.from({ length: ncols }, (_, c) =>
    Math.max(MIN_COL_WIDTH, ...padded.map((r) => displayWidth(r[c]))),
  );
  const horizontalWidth = widths.reduce((a, b) => a + b, 0) + 3 * ncols + 1;
  const { availableWidth } = options;
  if (availableWidth !== undefined && horizontalWidth > Math.max(availableWidth, 20)) {
    return renderVertical(padded, ncols, availableWidth);
  }
  const renderRow = (cells: string[]) =>
    "| " + cells.map((c, k) => padCell(c, widths[k], aligns[k])).join(" | ") + " |";
  return [
    renderRow(padded[0]),
    "|" + widths.map((w, k) => dividerCell(w, aligns[k])).join("|") + "|",
    ...padded.slice(1).map(renderRow),
  ];
}

/**
 * Rewrite every header + divider + body table block with display-width-aware
 * padding. Lines outside a recognised table, and everything inside fenced
 * code blocks, are returned verbatim, so this is safe on arbitrary prose.
 */
export function realignMarkdownTables(text: string, options: RenderTableOptions = {}): string {
  if (!text.includes("|")) return text;
  const lines = text.split("\n");
  const out: string[] = [];
  let fence: string | null = null;
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const fenceMatch = FENCE_RE.exec(line);
    if (fenceMatch) {
      const marker = fenceMatch[1];
      if (fence === null) fence = marker[0].repeat(marker.length);
      else if (marker[0] === fence[0] && marker.length >= fence.length) fence = null;
      out.push(line);
      i += 1;
      continue;
    }
    if (fence === null && line.includes("|") && i + 1 < lines.length && isTableDivider(lines[i + 1])) {
      const header = splitTableRow(line);
      const alignments = parseDividerAlignments(lines[i + 1]);
      const body: string[][] = [];
      let j = i + 2;
      while (j < lines.length && lines[j].includes("|") && lines[j].trim() && !FENCE_RE.test(lines[j])) {
        if (!isTableDivider(lines[j])) body.push(splitTableRow(lines[j]));
        j += 1;
      }
      if (header.some(Boolean) || body.length > 0) {
        out.push(...renderTable([header, ...body], alignments, options));
        i = j;
        continue;
      }
    }
    out.push(line);
    i += 1;
  }
  return out.join("\n");
}

export interface StreamingTableRealignerOptions extends RenderTableOptions {
  /** Flush a table early once it holds this many rows (default 200). */
  maxBufferedRows?: number;
}

/**
 * Incremental realigner for streamed model output. `push(delta)` returns
 * the text that is safe to print now. Table rows are held until the table
 * ends, then printed realigned. Prose that merely contains a pipe is held
 * for at most one line. `flush()` returns whatever is still buffered at end
 * of stream (a trailing table is realigned too).
 */
export class StreamingTableRealigner {
  private partial = "";
  private pending: string[] = [];
  private fence: string | null = null;
  private readonly maxRows: number;

  constructor(private readonly options: StreamingTableRealignerOptions = {}) {
    this.maxRows = Math.max(3, options.maxBufferedRows ?? 200);
  }

  /** True while table rows are buffered (useful for "rendering…" indicators). */
  get buffering(): boolean {
    return this.pending.length > 0;
  }

  push(delta: string): string {
    if (!delta) return "";
    const text = this.partial + delta;
    const parts = text.split("\n");
    this.partial = parts.pop() ?? "";
    let out = "";
    for (const line of parts) out += this.acceptLine(line);
    // Nothing is buffered and the partial line can't start a table or a
    // fence: let it stream through right away (typing-speed output for prose).
    if (this.pending.length === 0 && this.partial && !this.partialMayMatter()) {
      out += this.partial;
      this.emittedPartial += this.partial;
      this.partial = "";
    }
    return out;
  }

  flush(): string {
    let out = "";
    if (this.partial) {
      // End of stream with no trailing newline.
      const last = this.partial;
      this.partial = "";
      out += this.acceptLine(last, false);
    }
    out += this.drainPending(false);
    this.emittedPartial = "";
    return out;
  }

  /** Text already printed for the current line before its newline arrived. */
  private emittedPartial = "";

  private partialMayMatter(): boolean {
    const p = this.emittedPartial + this.partial;
    if (p.includes("|")) return true;
    // A line that could still grow into a fence marker.
    return /^\s{0,3}[`~]*$/.test(p);
  }

  private acceptLine(line: string, newline = true): string {
    const nl = newline ? "\n" : "";
    if (this.emittedPartial) {
      // Head of this line was already printed as prose; print the rest.
      const rest = line;
      const full = this.emittedPartial + rest;
      this.emittedPartial = "";
      this.trackFence(full);
      return rest + nl;
    }
    if (this.fence !== null || FENCE_RE.test(line)) {
      const out = this.drainPending(true);
      this.trackFence(line);
      return out + line + nl;
    }
    if (this.pending.length === 0) {
      if (looksLikeTableRow(line)) {
        this.pending.push(line);
        return "";
      }
      return line + nl;
    }
    if (this.pending.length === 1) {
      if (isTableDivider(line)) {
        this.pending.push(line);
        return "";
      }
      // The candidate header wasn't a table: release it, re-handle this line.
      const head = this.pending[0] + "\n";
      this.pending = [];
      return head + this.acceptLine(line, newline);
    }
    if (line.includes("|") && line.trim()) {
      this.pending.push(line);
      if (this.pending.length >= this.maxRows) return this.drainPending(true);
      return "";
    }
    return this.drainPending(true) + this.acceptLine(line, newline);
  }

  private drainPending(trailingNewline: boolean): string {
    if (this.pending.length === 0) return "";
    const block = this.pending.join("\n");
    this.pending = [];
    const rendered = realignMarkdownTables(block, this.options);
    return rendered + (trailingNewline ? "\n" : "");
  }

  private trackFence(line: string): void {
    const m = FENCE_RE.exec(line);
    if (!m) return;
    const marker = m[1];
    if (this.fence === null) this.fence = marker[0].repeat(marker.length);
    else if (marker[0] === this.fence[0] && marker.length >= this.fence.length) this.fence = null;
  }
}

/** One-shot helper: run `chunks` through a streaming realigner. */
export function realignTableStream(chunks: Iterable<string>, options?: StreamingTableRealignerOptions): string {
  const realigner = new StreamingTableRealigner(options);
  let out = "";
  for (const chunk of chunks) out += realigner.push(chunk);
  return out + realigner.flush();
}
