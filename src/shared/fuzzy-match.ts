/**
 * Fuzzy find-and-replace for file edits — a port of hermes-agent's
 * `tools/fuzzy_match.py` (itself inspired by OpenCode / Roo Code).
 *
 * LLM-authored `oldString`s routinely drift from the file on disk: different
 * indentation, collapsed whitespace, smart quotes, literal `\n` escapes,
 * trimmed boundaries. Instead of failing the edit outright we try a chain of
 * increasingly permissive strategies, in order:
 *
 *   1. exact                 – direct substring match
 *   2. line_trimmed          – per-line trim of leading/trailing whitespace
 *   3. whitespace_normalized – runs of spaces/tabs collapsed to one space
 *   4. indentation_flexible  – leading whitespace ignored
 *   5. escape_normalized     – `\n` / `\t` / `\r` literals in the pattern unescaped
 *   6. trimmed_boundary      – only first/last line trimmed
 *   7. unicode_normalized    – smart quotes, dashes, ellipsis, NBSP → ASCII
 *   8. block_anchor          – first+last line anchor, similar middle
 *   9. context_aware         – ≥50% of lines ≥0.8 similar
 *
 * Safety rails carried over from hermes:
 *   - ambiguity: >1 match without `replaceAll` is an error;
 *   - escape drift: `\'` / `\"` in both strings but not in the matched file
 *     region is treated as transport corruption and refused;
 *   - `\t` / `\r` literals in `newString` become real control bytes only when
 *     the matched region actually contains them;
 *   - non-exact matches re-indent `newString` onto the file's base indent.
 *
 * bee-agent additions:
 *   - `maxStrategy` caps how fuzzy a match may get (e.g. stop before the
 *     similarity-based strategies for unattended edits);
 *   - results carry every replaced span with 1-based line ranges;
 *   - whitespace-normalized spans no longer swallow the whitespace *after* a
 *     match unless the pattern itself ended in whitespace;
 *   - `applyFuzzyEdits` applies an ordered list of edits atomically
 *     (all-or-nothing, like a MultiEdit tool) and reports the failing index.
 *
 * Pure string logic — no filesystem access.
 */

export const FUZZY_STRATEGIES = [
  "exact",
  "line_trimmed",
  "whitespace_normalized",
  "indentation_flexible",
  "escape_normalized",
  "trimmed_boundary",
  "unicode_normalized",
  "block_anchor",
  "context_aware",
] as const;

export type FuzzyStrategy = (typeof FUZZY_STRATEGIES)[number];

/** Strategies that rely on similarity scores rather than normalization. */
export const SIMILARITY_STRATEGIES: readonly FuzzyStrategy[] = ["block_anchor", "context_aware"];

export type Span = readonly [start: number, end: number];

export interface FuzzyMatchSpan {
  start: number;
  end: number;
  /** 1-based first line of the match in the original content. */
  startLine: number;
  /** 1-based last line of the match in the original content. */
  endLine: number;
}

export interface FuzzyReplaceOptions {
  replaceAll?: boolean;
  /** Last strategy (inclusive) that may be tried. Defaults to `context_aware`. */
  maxStrategy?: FuzzyStrategy;
}

export type FuzzyReplaceErrorKind =
  | "empty"
  | "identical"
  | "ambiguous"
  | "escape_drift"
  | "not_found";

export type FuzzyReplaceResult =
  | {
      ok: true;
      content: string;
      matchCount: number;
      strategy: FuzzyStrategy;
      matches: FuzzyMatchSpan[];
    }
  | {
      ok: false;
      content: string;
      matchCount: 0;
      errorKind: FuzzyReplaceErrorKind;
      error: string;
      /** Number of candidates for `ambiguous`, else 0. */
      candidates: number;
      /** Strategy that produced the candidates for `ambiguous`/`escape_drift`. */
      strategy?: FuzzyStrategy;
    };

export const UNICODE_MAP: Readonly<Record<string, string>> = {
  "\u201c": '"',
  "\u201d": '"',
  "\u2018": "'",
  "\u2019": "'",
  "\u2014": "--",
  "\u2013": "-",
  "\u2026": "...",
  "\u00a0": " ",
};

const UNICODE_RE = /[\u201c\u201d\u2018\u2019\u2014\u2013\u2026\u00a0]/g;

export function unicodeNormalize(text: string): string {
  return text.replace(UNICODE_RE, (ch) => UNICODE_MAP[ch] ?? ch);
}

// ---------------------------------------------------------------------------
// Similarity (difflib.SequenceMatcher.ratio, without the autojunk heuristic)
// ---------------------------------------------------------------------------

/**
 * Ratcliff/Obershelp similarity in [0, 1]: 2·M / (|a| + |b|) where M is the
 * total size of recursively found longest common blocks. Matches Python's
 * `SequenceMatcher(None, a, b).ratio()` for inputs where autojunk does not
 * kick in (|b| < 200), and is a close approximation beyond.
 */
export function similarityRatio(a: string, b: string): number {
  const total = a.length + b.length;
  if (total === 0) return 1;
  return (2 * matchingCharacters(a, b)) / total;
}

function matchingCharacters(a: string, b: string): number {
  const b2j = new Map<string, number[]>();
  for (let j = 0; j < b.length; j++) {
    const ch = b[j]!;
    const list = b2j.get(ch);
    if (list) list.push(j);
    else b2j.set(ch, [j]);
  }
  let matched = 0;
  const queue: Array<[number, number, number, number]> = [[0, a.length, 0, b.length]];
  while (queue.length > 0) {
    const [alo, ahi, blo, bhi] = queue.pop()!;
    let bestI = alo;
    let bestJ = blo;
    let bestSize = 0;
    let j2len = new Map<number, number>();
    for (let i = alo; i < ahi; i++) {
      const next = new Map<number, number>();
      const indices = b2j.get(a[i]!);
      if (indices) {
        for (const j of indices) {
          if (j < blo) continue;
          if (j >= bhi) break;
          const k = (j2len.get(j - 1) ?? 0) + 1;
          next.set(j, k);
          if (k > bestSize) {
            bestI = i - k + 1;
            bestJ = j - k + 1;
            bestSize = k;
          }
        }
      }
      j2len = next;
    }
    if (bestSize === 0) continue;
    matched += bestSize;
    if (alo < bestI && blo < bestJ) queue.push([alo, bestI, blo, bestJ]);
    if (bestI + bestSize < ahi && bestJ + bestSize < bhi) {
      queue.push([bestI + bestSize, ahi, bestJ + bestSize, bhi]);
    }
  }
  return matched;
}

/** Cheap upper bound on `similarityRatio` from lengths alone. */
function ratioUpperBound(a: string, b: string): number {
  const total = a.length + b.length;
  return total === 0 ? 1 : (2 * Math.min(a.length, b.length)) / total;
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

export function fuzzyFindAndReplace(
  content: string,
  oldString: string,
  newString: string,
  options: FuzzyReplaceOptions = {},
): FuzzyReplaceResult {
  const fail = (
    errorKind: FuzzyReplaceErrorKind,
    error: string,
    candidates = 0,
    strategy?: FuzzyStrategy,
  ): FuzzyReplaceResult => ({
    ok: false,
    content,
    matchCount: 0,
    errorKind,
    error,
    candidates,
    ...(strategy ? { strategy } : {}),
  });

  if (!oldString) return fail("empty", "oldString cannot be empty");
  if (oldString === newString) return fail("identical", "oldString and newString are identical");

  const found = fuzzyFind(content, oldString, options.maxStrategy);
  if (!found) return fail("not_found", "Could not find a match for oldString in the file");
  const { strategy, spans } = found;

  if (spans.length > 1 && !options.replaceAll) {
    return fail(
      "ambiguous",
      `Found ${spans.length} matches for oldString. Provide more context to make it unique, or use replaceAll.`,
      spans.length,
      strategy,
    );
  }

  if (strategy !== "exact") {
    const drift = detectEscapeDrift(content, spans, oldString, newString);
    if (drift) return fail("escape_drift", drift, spans.length, strategy);
  }

  const effectiveNew = maybeUnescapeNewString(newString, content, spans);
  const replaced = applyReplacements(
    content,
    spans,
    effectiveNew,
    strategy !== "exact" ? oldString : undefined,
  );
  return {
    ok: true,
    content: replaced,
    matchCount: spans.length,
    strategy,
    matches: spans.map(([start, end]) => toMatchSpan(content, start, end)),
  };
}

/**
 * Run the strategy chain and return the first strategy that finds any match,
 * with its spans (sorted, non-overlapping). `undefined` when nothing matches.
 */
export function fuzzyFind(
  content: string,
  pattern: string,
  maxStrategy: FuzzyStrategy = "context_aware",
): { strategy: FuzzyStrategy; spans: Span[] } | undefined {
  if (!pattern) return undefined;
  const limit = FUZZY_STRATEGIES.indexOf(maxStrategy);
  for (let s = 0; s <= limit; s++) {
    const strategy = FUZZY_STRATEGIES[s]!;
    const spans = dedupeSpans(STRATEGY_FNS[strategy](content, pattern));
    if (spans.length > 0) return { strategy, spans };
  }
  return undefined;
}

export interface FuzzyEdit {
  oldString: string;
  newString: string;
  replaceAll?: boolean;
}

export type FuzzyEditsResult =
  | {
      ok: true;
      content: string;
      applied: Array<{ strategy: FuzzyStrategy; matchCount: number }>;
    }
  | {
      ok: false;
      /** The untouched original content. */
      content: string;
      failedIndex: number;
      errorKind: FuzzyReplaceErrorKind;
      error: string;
    };

/**
 * Apply edits in order, each against the output of the previous one. Atomic:
 * if any edit fails, the original content is returned untouched along with
 * the index of the failing edit.
 */
export function applyFuzzyEdits(
  content: string,
  edits: readonly FuzzyEdit[],
  options: Pick<FuzzyReplaceOptions, "maxStrategy"> = {},
): FuzzyEditsResult {
  let current = content;
  const applied: Array<{ strategy: FuzzyStrategy; matchCount: number }> = [];
  for (let i = 0; i < edits.length; i++) {
    const edit = edits[i]!;
    const result = fuzzyFindAndReplace(current, edit.oldString, edit.newString, {
      replaceAll: edit.replaceAll,
      maxStrategy: options.maxStrategy,
    });
    if (!result.ok) {
      return {
        ok: false,
        content,
        failedIndex: i,
        errorKind: result.errorKind,
        error: `edit ${i + 1}/${edits.length}: ${result.error}`,
      };
    }
    current = result.content;
    applied.push({ strategy: result.strategy, matchCount: result.matchCount });
  }
  return { ok: true, content: current, applied };
}

// ---------------------------------------------------------------------------
// "Did you mean?" feedback
// ---------------------------------------------------------------------------

export function findClosestLines(
  oldString: string,
  content: string,
  contextLines = 2,
  maxResults = 3,
): string {
  if (!oldString || !content) return "";
  const oldLines = splitLines(oldString);
  const contentLines = splitLines(content);
  if (oldLines.length === 0 || contentLines.length === 0) return "";

  const anchor = oldLines.map((l) => l.trim()).find((l) => l.length > 0);
  if (!anchor) return "";

  const scored: Array<[number, number]> = [];
  contentLines.forEach((line, i) => {
    const stripped = line.trim();
    if (!stripped) return;
    const ratio = similarityRatio(anchor, stripped);
    if (ratio > 0.3) scored.push([ratio, i]);
  });
  if (scored.length === 0) return "";
  scored.sort((x, y) => y[0] - x[0] || x[1] - y[1]);

  const parts: string[] = [];
  const seen = new Set<string>();
  for (const [, lineIdx] of scored.slice(0, maxResults)) {
    const start = Math.max(0, lineIdx - contextLines);
    const end = Math.min(contentLines.length, lineIdx + oldLines.length + contextLines);
    const key = `${start}:${end}`;
    if (seen.has(key)) continue;
    seen.add(key);
    const snippet: string[] = [];
    for (let j = start; j < end; j++) {
      snippet.push(`${String(j + 1).padStart(4, " ")}| ${contentLines[j]}`);
    }
    parts.push(snippet.join("\n"));
  }
  return parts.join("\n---\n");
}

/**
 * A "\n\nDid you mean one of these sections?" hint for plain not-found
 * failures only — ambiguous, drift and identical-string failures get nothing,
 * since a nearest-lines snippet would mislead there.
 */
export function formatNoMatchHint(result: FuzzyReplaceResult, oldString: string, content: string): string {
  if (result.ok || result.errorKind !== "not_found") return "";
  const hint = findClosestLines(oldString, content);
  return hint ? `\n\nDid you mean one of these sections?\n${hint}` : "";
}

// ---------------------------------------------------------------------------
// Safety helpers
// ---------------------------------------------------------------------------

function matchedRegions(content: string, spans: readonly Span[]): string {
  return spans.map(([s, e]) => content.slice(s, e)).join("");
}

export function detectEscapeDrift(
  content: string,
  spans: readonly Span[],
  oldString: string,
  newString: string,
): string | undefined {
  if (!newString.includes("\\'") && !newString.includes('\\"')) return undefined;
  const regions = matchedRegions(content, spans);
  for (const suspect of ["\\'", '\\"']) {
    if (newString.includes(suspect) && oldString.includes(suspect) && !regions.includes(suspect)) {
      const plain = suspect[1];
      return (
        `Escape-drift detected: oldString and newString contain the literal sequence ${JSON.stringify(suspect)} ` +
        `but the matched region of the file does not. This is almost always a tool-call serialization ` +
        `artifact where a quote got a spurious backslash. Re-read the file and pass oldString/newString ` +
        `without backslash-escaping ${JSON.stringify(plain)} characters.`
      );
    }
  }
  return undefined;
}

function maybeUnescapeNewString(newString: string, content: string, spans: readonly Span[]): string {
  if (!newString.includes("\\t") && !newString.includes("\\r")) return newString;
  const regions = matchedRegions(content, spans);
  let out = newString;
  if (out.includes("\\t") && regions.includes("\t")) out = out.split("\\t").join("\t");
  if (out.includes("\\r") && regions.includes("\r")) out = out.split("\\r").join("\r");
  return out;
}

function leadingWhitespace(line: string): string {
  const m = /^[ \t]*/.exec(line);
  return m ? m[0] : "";
}

function firstMeaningfulLine(text: string): string | undefined {
  return text.split("\n").find((l) => l.trim().length > 0);
}

/** Shift `newString` from the LLM's base indent onto the file region's base indent. */
export function reindentReplacement(fileRegion: string, oldString: string, newString: string): string {
  if (!newString) return newString;
  const oldFirst = firstMeaningfulLine(oldString);
  const fileFirst = firstMeaningfulLine(fileRegion);
  if (oldFirst === undefined || fileFirst === undefined) return newString;
  const oldIndent = leadingWhitespace(oldFirst);
  const fileIndent = leadingWhitespace(fileFirst);
  if (oldIndent === fileIndent) return newString;
  return newString
    .split("\n")
    .map((line) => {
      if (!line.trim()) return line;
      if (leadingWhitespace(line).startsWith(oldIndent)) return fileIndent + line.slice(oldIndent.length);
      return fileIndent + line.replace(/^[ \t]+/, "");
    })
    .join("\n");
}

function applyReplacements(
  content: string,
  spans: readonly Span[],
  newString: string,
  oldStringForReindent: string | undefined,
): string {
  let result = content;
  for (const [start, end] of [...spans].sort((a, b) => b[0] - a[0])) {
    const adjusted =
      oldStringForReindent !== undefined
        ? reindentReplacement(content.slice(start, end), oldStringForReindent, newString)
        : newString;
    result = result.slice(0, start) + adjusted + result.slice(end);
  }
  return result;
}

function toMatchSpan(content: string, start: number, end: number): FuzzyMatchSpan {
  const startLine = countNewlines(content, 0, start) + 1;
  const endLine = startLine + countNewlines(content, start, Math.max(start, end - 1));
  return { start, end, startLine, endLine };
}

function countNewlines(text: string, from: number, to: number): number {
  let n = 0;
  for (let i = from; i < to; i++) if (text.charCodeAt(i) === 10) n++;
  return n;
}

function splitLines(text: string): string[] {
  const lines = text.split(/\r\n|\n|\r/);
  if (lines.length > 0 && lines[lines.length - 1] === "") lines.pop();
  return lines;
}

/** Sort and drop spans that overlap an earlier one (keeps replacements well-defined). */
function dedupeSpans(spans: Span[]): Span[] {
  const sorted = [...spans].sort((a, b) => a[0] - b[0] || b[1] - a[1]);
  const out: Span[] = [];
  let lastEnd = -1;
  for (const span of sorted) {
    if (span[0] < lastEnd) continue;
    out.push(span);
    lastEnd = span[1];
  }
  return out;
}

// ---------------------------------------------------------------------------
// Strategies
// ---------------------------------------------------------------------------

type StrategyFn = (content: string, pattern: string) => Span[];

function exact(content: string, pattern: string): Span[] {
  const out: Span[] = [];
  if (!pattern) return out;
  let from = 0;
  for (;;) {
    const pos = content.indexOf(pattern, from);
    if (pos === -1) break;
    out.push([pos, pos + pattern.length]);
    from = pos + 1;
  }
  return out;
}

function linePositions(lines: readonly string[], startLine: number, endLine: number, contentLength: number): Span {
  let start = 0;
  for (let i = 0; i < startLine; i++) start += lines[i]!.length + 1;
  let end = start;
  for (let i = startLine; i < endLine; i++) end += lines[i]!.length + 1;
  return [start, Math.min(contentLength, end - 1)];
}

function blockMatches(content: string, normalize: (line: string) => string, pattern: string): Span[] {
  const contentLines = content.split("\n");
  const normContent = contentLines.map(normalize);
  const normPattern = pattern.split("\n").map(normalize);
  const n = normPattern.length;
  const target = normPattern.join("\n");
  const out: Span[] = [];
  for (let i = 0; i + n <= normContent.length; i++) {
    if (normContent.slice(i, i + n).join("\n") === target) {
      out.push(linePositions(contentLines, i, i + n, content.length));
    }
  }
  return out;
}

function lineTrimmed(content: string, pattern: string): Span[] {
  return blockMatches(content, (l) => l.trim(), pattern);
}

function indentationFlexible(content: string, pattern: string): Span[] {
  return blockMatches(content, (l) => l.replace(/^\s+/, ""), pattern);
}

/**
 * Collapse runs of spaces/tabs to a single space while recording, for each
 * normalized character, the original [start, end) it came from.
 */
function collapseWhitespace(text: string): { norm: string; origStart: number[]; origEnd: number[] } {
  let norm = "";
  const origStart: number[] = [];
  const origEnd: number[] = [];
  let i = 0;
  while (i < text.length) {
    const ch = text[i]!;
    if (ch === " " || ch === "\t") {
      let j = i;
      while (j < text.length && (text[j] === " " || text[j] === "\t")) j++;
      norm += " ";
      origStart.push(i);
      origEnd.push(j);
      i = j;
    } else {
      norm += ch;
      origStart.push(i);
      origEnd.push(i + 1);
      i++;
    }
  }
  return { norm, origStart, origEnd };
}

function whitespaceNormalized(content: string, pattern: string): Span[] {
  const normPattern = pattern.replace(/[ \t]+/g, " ");
  const { norm, origStart, origEnd } = collapseWhitespace(content);
  return exact(norm, normPattern).map(([s, e]) => [origStart[s]!, origEnd[e - 1]!] as Span);
}

function escapeNormalized(content: string, pattern: string): Span[] {
  const unescaped = pattern.replace(/\\n/g, "\n").replace(/\\t/g, "\t").replace(/\\r/g, "\r");
  if (unescaped === pattern) return [];
  return exact(content, unescaped);
}

function trimmedBoundary(content: string, pattern: string): Span[] {
  const trimEnds = (lines: string[]): string => {
    const copy = [...lines];
    copy[0] = copy[0]!.trim();
    if (copy.length > 1) copy[copy.length - 1] = copy[copy.length - 1]!.trim();
    return copy.join("\n");
  };
  const patternLines = pattern.split("\n");
  const target = trimEnds(patternLines);
  const contentLines = content.split("\n");
  const n = patternLines.length;
  const out: Span[] = [];
  for (let i = 0; i + n <= contentLines.length; i++) {
    if (trimEnds(contentLines.slice(i, i + n)) === target) {
      out.push(linePositions(contentLines, i, i + n, content.length));
    }
  }
  return out;
}

function unicodeNormalized(content: string, pattern: string): Span[] {
  const normPattern = unicodeNormalize(pattern);
  const normContent = unicodeNormalize(content);
  if (normPattern === pattern && normContent === content) return [];
  let normSpans = exact(normContent, normPattern);
  if (normSpans.length === 0) normSpans = lineTrimmed(normContent, normPattern);
  if (normSpans.length === 0) return [];

  // origToNorm[i] = normalized index where original char i starts (+ sentinel).
  const origToNorm: number[] = [];
  let pos = 0;
  // Code-unit walk: every mapped char is a single BMP unit, everything else
  // (including surrogate halves) maps 1:1.
  for (let i = 0; i < content.length; i++) {
    origToNorm.push(pos);
    const repl = UNICODE_MAP[content[i]!];
    pos += repl !== undefined ? repl.length : 1;
  }
  origToNorm.push(pos);
  const normToOrig = new Map<number, number>();
  for (let i = 0; i < content.length; i++) if (!normToOrig.has(origToNorm[i]!)) normToOrig.set(origToNorm[i]!, i);

  const out: Span[] = [];
  for (const [ns, ne] of normSpans) {
    const start = normToOrig.get(ns);
    if (start === undefined) continue; // match begins mid-expansion
    let end = start;
    while (end < content.length && origToNorm[end]! < ne) end++;
    out.push([start, end]);
  }
  return out;
}

function blockAnchor(content: string, pattern: string): Span[] {
  const patternLines = unicodeNormalize(pattern).split("\n");
  if (patternLines.length < 2) return [];
  const first = patternLines[0]!.trim();
  const last = patternLines[patternLines.length - 1]!.trim();
  const normLines = unicodeNormalize(content).split("\n");
  const origLines = content.split("\n");
  const n = patternLines.length;

  const candidates: number[] = [];
  for (let i = 0; i + n <= normLines.length; i++) {
    if (normLines[i]!.trim() === first && normLines[i + n - 1]!.trim() === last) candidates.push(i);
  }
  const threshold = candidates.length === 1 ? 0.5 : 0.7;
  const patternMiddle = patternLines.slice(1, -1).join("\n");
  const out: Span[] = [];
  for (const i of candidates) {
    let similarity = 1;
    if (n > 2) {
      const contentMiddle = normLines.slice(i + 1, i + n - 1).join("\n");
      similarity =
        ratioUpperBound(contentMiddle, patternMiddle) < threshold ? 0 : similarityRatio(contentMiddle, patternMiddle);
    }
    if (similarity >= threshold) out.push(linePositions(origLines, i, i + n, content.length));
  }
  return out;
}

function contextAware(content: string, pattern: string): Span[] {
  const patternLines = pattern.split("\n").map((l) => l.trim());
  const contentLines = content.split("\n");
  const trimmed = contentLines.map((l) => l.trim());
  const n = patternLines.length;
  const needed = n * 0.5;
  const out: Span[] = [];
  for (let i = 0; i + n <= contentLines.length; i++) {
    let high = 0;
    for (let k = 0; k < n; k++) {
      const p = patternLines[k]!;
      const c = trimmed[i + k]!;
      if (ratioUpperBound(p, c) >= 0.8 && similarityRatio(p, c) >= 0.8) high++;
      // Early exit when the remaining lines can no longer reach the bar.
      if (high + (n - k - 1) < needed) break;
    }
    if (high >= needed) out.push(linePositions(contentLines, i, i + n, content.length));
  }
  return out;
}

const STRATEGY_FNS: Record<FuzzyStrategy, StrategyFn> = {
  exact,
  line_trimmed: lineTrimmed,
  whitespace_normalized: whitespaceNormalized,
  indentation_flexible: indentationFlexible,
  escape_normalized: escapeNormalized,
  trimmed_boundary: trimmedBoundary,
  unicode_normalized: unicodeNormalized,
  block_anchor: blockAnchor,
  context_aware: contextAware,
};
