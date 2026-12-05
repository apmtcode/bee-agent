/**
 * Line-based unified diff (Myers O(ND) with common prefix/suffix trimming).
 *
 * Used by the file-edit tool to show the model and the operator exactly what
 * an edit changed — the same artifact claude-code's Edit tool returns as a
 * structured patch. Pure, dependency-free.
 */

export type DiffOp = { kind: "equal" | "delete" | "insert"; line: string };

export interface DiffHunk {
  oldStart: number;
  oldLines: number;
  newStart: number;
  newLines: number;
  lines: string[];
}

export interface UnifiedDiffOptions {
  /** Lines of unchanged context around each change. Default 3. */
  context?: number;
  /** Header path for `---` (default `a/file`). */
  oldPath?: string;
  /** Header path for `+++` (default `b/file`). */
  newPath?: string;
}

export interface UnifiedDiffResult {
  text: string;
  hunks: DiffHunk[];
  additions: number;
  deletions: number;
}

/** Split text into lines, without a phantom trailing empty line. */
export function splitDiffLines(text: string): string[] {
  if (text === "") return [];
  const lines = text.split("\n");
  if (lines[lines.length - 1] === "") lines.pop();
  return lines;
}

/** Minimal edit script between two line arrays. */
export function diffLines(a: readonly string[], b: readonly string[]): DiffOp[] {
  let prefix = 0;
  while (prefix < a.length && prefix < b.length && a[prefix] === b[prefix]) prefix++;
  let suffix = 0;
  while (
    suffix < a.length - prefix &&
    suffix < b.length - prefix &&
    a[a.length - 1 - suffix] === b[b.length - 1 - suffix]
  ) {
    suffix++;
  }
  const ops: DiffOp[] = [];
  for (let i = 0; i < prefix; i++) ops.push({ kind: "equal", line: a[i]! });
  ops.push(...myers(a.slice(prefix, a.length - suffix), b.slice(prefix, b.length - suffix)));
  for (let i = a.length - suffix; i < a.length; i++) ops.push({ kind: "equal", line: a[i]! });
  return ops;
}

function myers(a: readonly string[], b: readonly string[]): DiffOp[] {
  const n = a.length;
  const m = b.length;
  if (n === 0) return b.map((line) => ({ kind: "insert", line }));
  if (m === 0) return a.map((line) => ({ kind: "delete", line }));
  const max = n + m;
  const offset = max;
  let v: Int32Array = new Int32Array(2 * max + 2);
  const trace: Int32Array[] = [];
  let found = false;
  for (let d = 0; d <= max && !found; d++) {
    trace.push(v.slice());
    for (let k = -d; k <= d; k += 2) {
      let x: number;
      if (k === -d || (k !== d && v[offset + k - 1]! < v[offset + k + 1]!)) {
        x = v[offset + k + 1]!;
      } else {
        x = v[offset + k - 1]! + 1;
      }
      let y = x - k;
      while (x < n && y < m && a[x] === b[y]) {
        x++;
        y++;
      }
      v[offset + k] = x;
      if (x >= n && y >= m) {
        found = true;
        break;
      }
    }
  }
  // Backtrack.
  const ops: DiffOp[] = [];
  let x = n;
  let y = m;
  for (let d = trace.length - 1; d >= 0; d--) {
    v = trace[d]!;
    const k = x - y;
    let prevK: number;
    if (k === -d || (k !== d && v[offset + k - 1]! < v[offset + k + 1]!)) {
      prevK = k + 1;
    } else {
      prevK = k - 1;
    }
    const prevX = d === 0 ? 0 : v[offset + prevK]!;
    const prevY = prevX - prevK;
    while (x > prevX && y > prevY) {
      ops.push({ kind: "equal", line: a[x - 1]! });
      x--;
      y--;
    }
    if (d > 0) {
      if (x === prevX) {
        ops.push({ kind: "insert", line: b[y - 1]! });
      } else {
        ops.push({ kind: "delete", line: a[x - 1]! });
      }
      x = prevX;
      y = prevY;
    }
  }
  return ops.reverse();
}

/** Render a git-style unified diff. Empty `text` when the inputs are equal. */
export function unifiedDiff(oldText: string, newText: string, options: UnifiedDiffOptions = {}): UnifiedDiffResult {
  const context = Math.max(0, options.context ?? 3);
  const ops = diffLines(splitDiffLines(oldText), splitDiffLines(newText));
  let additions = 0;
  let deletions = 0;
  for (const op of ops) {
    if (op.kind === "insert") additions++;
    else if (op.kind === "delete") deletions++;
  }
  if (additions === 0 && deletions === 0) return { text: "", hunks: [], additions, deletions };

  // Group change indices into hunks separated by > 2*context equal lines.
  const changeIdx: number[] = [];
  ops.forEach((op, i) => {
    if (op.kind !== "equal") changeIdx.push(i);
  });
  const ranges: Array<[number, number]> = [];
  let start = Math.max(0, changeIdx[0]! - context);
  let end = Math.min(ops.length, changeIdx[0]! + context + 1);
  for (const i of changeIdx.slice(1)) {
    if (i - context <= end) {
      end = Math.min(ops.length, i + context + 1);
    } else {
      ranges.push([start, end]);
      start = Math.max(0, i - context);
      end = Math.min(ops.length, i + context + 1);
    }
  }
  ranges.push([start, end]);

  // Line counters before each op index.
  const oldBefore = new Array<number>(ops.length + 1);
  const newBefore = new Array<number>(ops.length + 1);
  oldBefore[0] = 0;
  newBefore[0] = 0;
  ops.forEach((op, i) => {
    oldBefore[i + 1] = oldBefore[i]! + (op.kind === "insert" ? 0 : 1);
    newBefore[i + 1] = newBefore[i]! + (op.kind === "delete" ? 0 : 1);
  });

  const hunks: DiffHunk[] = ranges.map(([s, e]) => {
    const lines: string[] = [];
    let oldLines = 0;
    let newLines = 0;
    for (let i = s; i < e; i++) {
      const op = ops[i]!;
      if (op.kind === "equal") {
        lines.push(` ${op.line}`);
        oldLines++;
        newLines++;
      } else if (op.kind === "delete") {
        lines.push(`-${op.line}`);
        oldLines++;
      } else {
        lines.push(`+${op.line}`);
        newLines++;
      }
    }
    // Unified-diff convention: start is 0 when the side has no lines.
    const oldStart = oldLines === 0 ? oldBefore[s]! : oldBefore[s]! + 1;
    const newStart = newLines === 0 ? newBefore[s]! : newBefore[s]! + 1;
    return { oldStart, oldLines, newStart, newLines, lines };
  });

  const header = [`--- ${options.oldPath ?? "a/file"}`, `+++ ${options.newPath ?? "b/file"}`];
  const body = hunks.flatMap((h) => [
    `@@ -${h.oldStart},${h.oldLines} +${h.newStart},${h.newLines} @@`,
    ...h.lines,
  ]);
  return { text: [...header, ...body].join("\n") + "\n", hunks, additions, deletions };
}
