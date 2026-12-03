/**
 * Progressive subdirectory hint discovery.
 *
 * Port of hermes-agent `agent/subdirectory_hints.py` (which is itself based on
 * goose's SubdirectoryHintTracker). Startup prompt assembly only loads
 * CLAUDE.md files from the cwd and its ancestors. As the agent's tool calls
 * reach into subdirectories (read a file, run `ls packages/api`, write into
 * `apps/web/src`), this tracker finds the AGENTS.md / CLAUDE.md /
 * .cursorrules files there, the first time each directory is touched. The
 * caller appends the returned text to the tool result. The system prompt is
 * never modified, so prompt caching keeps working.
 *
 * Differences from hermes:
 * - Paths are pulled from shell commands with the segment-aware
 *   `analyzeBashCommand`. That covers `cd a && cat b`, `$(…)`, `sh -c`,
 *   `xargs`, `find -exec`, script paths and write-redirection targets.
 * - Glob tokens (`src/**\/*.ts`) are cut back to their literal directory prefix.
 * - Ancestors are emitted outermost-first, so a parent's hints come before a
 *   child's.
 * - Every loaded file goes through the shared threat-pattern scanner
 *   (`scanContextContent`). Blocked files are recorded in `blocked()`.
 * - The filesystem is injectable for tests and sandboxes.
 */

import * as nodeFs from "node:fs";
import * as path from "node:path";
import { analyzeBashCommand } from "./bash-validation.js";
import { scanContextContent } from "./threat-patterns.js";

export const DEFAULT_HINT_FILENAMES = ["AGENTS.md", "agents.md", "CLAUDE.md", "claude.md", ".cursorrules"] as const;
export const DEFAULT_PATH_ARG_KEYS = ["path", "file_path", "filePath", "workdir", "cwd", "directory", "dir", "paths"] as const;
export const DEFAULT_COMMAND_TOOLS = ["terminal", "bash", "Bash", "shell", "exec"] as const;

export interface HintFileSystem {
  /** Canonical absolute path (symlinks resolved). Throws if missing. */
  realpath(p: string): string;
  isDirectory(p: string): boolean;
  isFile(p: string): boolean;
  readText(p: string): string;
}

export const nodeHintFileSystem: HintFileSystem = {
  realpath: (p) => nodeFs.realpathSync(p),
  isDirectory: (p) => {
    try {
      return nodeFs.statSync(p).isDirectory();
    } catch {
      return false;
    }
  },
  isFile: (p) => {
    try {
      return nodeFs.statSync(p).isFile();
    } catch {
      return false;
    }
  },
  readText: (p) => nodeFs.readFileSync(p, "utf8"),
};

export interface SubdirectoryHintTrackerOptions {
  workingDir?: string;
  fs?: HintFileSystem;
  /** Highest-priority first; the first file found in a directory wins. */
  hintFilenames?: readonly string[];
  /** Maximum characters kept per hint file (default 8000). */
  maxHintChars?: number;
  /** How many directories up from a touched path to search (default 5). */
  maxAncestorWalk?: number;
  pathArgKeys?: readonly string[];
  commandTools?: readonly string[];
  /** Scan hint content for prompt injection (default true). */
  scanContent?: boolean;
}

export interface DiscoveredHint {
  /** Directory holding the hint, relative to the working dir. */
  directory: string;
  /** Hint file path, relative to the working dir. */
  file: string;
  truncated: boolean;
}

export interface BlockedHint {
  file: string;
  findings: string[];
}

export class SubdirectoryHintTracker {
  readonly workingDir: string;
  private readonly fs: HintFileSystem;
  private readonly hintFilenames: readonly string[];
  private readonly maxHintChars: number;
  private readonly maxAncestorWalk: number;
  private readonly pathArgKeys: readonly string[];
  private readonly commandTools: ReadonlySet<string>;
  private readonly scan: boolean;
  private readonly loaded = new Set<string>();
  private readonly discoveredHints: DiscoveredHint[] = [];
  private readonly blockedHints: BlockedHint[] = [];

  constructor(options: SubdirectoryHintTrackerOptions = {}) {
    this.fs = options.fs ?? nodeHintFileSystem;
    const raw = path.resolve(options.workingDir ?? process.cwd());
    this.workingDir = this.canonical(raw);
    this.hintFilenames = options.hintFilenames ?? DEFAULT_HINT_FILENAMES;
    this.maxHintChars = options.maxHintChars ?? 8_000;
    this.maxAncestorWalk = options.maxAncestorWalk ?? 5;
    this.pathArgKeys = options.pathArgKeys ?? DEFAULT_PATH_ARG_KEYS;
    this.commandTools = new Set(options.commandTools ?? DEFAULT_COMMAND_TOOLS);
    this.scan = options.scanContent ?? true;
    // Startup prompt assembly already covers the working dir.
    this.loaded.add(this.workingDir);
  }

  /**
   * Check a tool call's arguments for directories not seen yet and load their
   * hint files. Returns text to append to the tool result, or undefined.
   */
  checkToolCall(toolName: string, args: Record<string, unknown>): string | undefined {
    const dirs = this.extractDirectories(toolName, args);
    const sections: string[] = [];
    for (const dir of dirs) {
      const hint = this.loadHintsForDirectory(dir);
      if (hint) sections.push(hint);
    }
    return sections.length > 0 ? `\n\n${sections.join("\n\n")}` : undefined;
  }

  /** Hint files loaded so far, in load order. */
  discovered(): readonly DiscoveredHint[] {
    return this.discoveredHints;
  }

  /** Hint files withheld because they matched threat patterns. */
  blocked(): readonly BlockedHint[] {
    return this.blockedHints;
  }

  /** Forget visited directories, e.g. after context compaction drops the hints. */
  reset(): void {
    this.loaded.clear();
    this.loaded.add(this.workingDir);
    this.discoveredHints.length = 0;
    this.blockedHints.length = 0;
  }

  /** Directories (outermost first) that a tool call touches and have not been checked yet. */
  extractDirectories(toolName: string, args: Record<string, unknown>): string[] {
    const ordered: string[] = [];
    const seen = new Set<string>();
    const add = (raw: string) => {
      for (const dir of this.candidatesFor(raw)) {
        if (!seen.has(dir)) {
          seen.add(dir);
          ordered.push(dir);
        }
      }
    };

    for (const key of this.pathArgKeys) {
      const value = args[key];
      if (typeof value === "string" && value.trim()) add(value.trim());
      else if (Array.isArray(value)) {
        for (const v of value) if (typeof v === "string" && v.trim()) add(v.trim());
      }
    }

    if (this.commandTools.has(toolName) && typeof args.command === "string") {
      for (const token of pathTokensFromCommand(args.command)) add(token);
    }

    // Outermost first so parent context precedes child context.
    return ordered.sort((a, b) => depth(a) - depth(b));
  }

  private canonical(p: string): string {
    try {
      return this.fs.realpath(p);
    } catch {
      // Nonexistent: canonicalise the deepest existing ancestor and re-append.
      const parent = path.dirname(p);
      if (parent === p) return p;
      return path.join(this.canonical(parent), path.basename(p));
    }
  }

  private candidatesFor(raw: string): string[] {
    let expanded = raw;
    if (expanded === "~" || expanded.startsWith("~/")) {
      expanded = path.join(process.env.HOME ?? "~", expanded.slice(1));
    }
    expanded = stripGlob(expanded);
    if (!expanded) return [];
    let p = this.canonical(path.isAbsolute(expanded) ? expanded : path.join(this.workingDir, expanded));
    if (!this.fs.isDirectory(p)) p = path.dirname(p);

    const out: string[] = [];
    for (let i = 0; i < this.maxAncestorWalk; i += 1) {
      if (this.loaded.has(p)) break;
      if (this.isValidSubdir(p)) out.push(p);
      const parent = path.dirname(p);
      if (parent === p) break;
      p = parent;
    }
    return out;
  }

  private isValidSubdir(p: string): boolean {
    if (this.loaded.has(p)) return false;
    // Never load hints outside the workspace (e.g. ~/.claude/CLAUDE.md):
    // that mixes in another agent's instructions.
    if (!isWithin(this.workingDir, p)) return false;
    return this.fs.isDirectory(p);
  }

  private loadHintsForDirectory(dir: string): string | undefined {
    if (this.loaded.has(dir)) return undefined;
    this.loaded.add(dir);
    if (!isWithin(this.workingDir, dir)) return undefined;

    for (const name of this.hintFilenames) {
      const file = path.join(dir, name);
      if (!this.fs.isFile(file)) continue;
      let content: string;
      try {
        content = this.fs.readText(file).trim();
      } catch {
        continue;
      }
      if (!content) continue;
      const rel = path.relative(this.workingDir, file) || name;
      if (this.scan) {
        const scanned = scanContextContent(content, rel);
        if (scanned.findings.length > 0) this.blockedHints.push({ file: rel, findings: scanned.findings });
        content = scanned.content;
      }
      let truncated = false;
      if (content.length > this.maxHintChars) {
        truncated = true;
        content = `${content.slice(0, this.maxHintChars)}\n\n[...truncated ${name}: ${content.length.toLocaleString("en-US")} chars total]`;
      }
      this.discoveredHints.push({ directory: path.relative(this.workingDir, dir), file: rel, truncated });
      // First match wins per directory, as at startup.
      return `[Subdirectory context discovered: ${rel}]\n${content}`;
    }
    return undefined;
  }
}

/** Path-looking tokens from every segment of a shell command (incl. hidden ones). */
export function pathTokensFromCommand(command: string): string[] {
  const tokens: string[] = [];
  let analysis;
  try {
    analysis = analyzeBashCommand(command);
  } catch {
    return command.split(/\s+/).filter(looksLikePath);
  }
  for (const seg of analysis.segments) {
    // Script invoked by path, e.g. ./scripts/build.sh
    const first = seg.text.trim().split(/\s+/)[0] ?? "";
    if (first.includes("/") && looksLikePath(first)) tokens.push(first);
    for (const arg of seg.args) if (looksLikePath(arg)) tokens.push(arg);
  }
  for (const r of analysis.redirections) if (looksLikePath(r.target)) tokens.push(r.target);
  return [...new Set(tokens)];
}

function looksLikePath(token: string): boolean {
  if (!token || token.startsWith("-")) return false;
  if (!token.includes("/") && !token.includes(".")) return false;
  if (/^(?:https?|ftp|ssh|git):\/\//i.test(token) || token.startsWith("git@")) return false;
  if (token.includes("$")) return false;
  return true;
}

/** Cut a glob back to its literal directory prefix: `src/**\/*.ts` → `src`. */
function stripGlob(p: string): string {
  const idx = p.search(/[*?[{]/);
  if (idx === -1) return p;
  const prefix = p.slice(0, idx);
  const slash = prefix.lastIndexOf("/");
  if (slash === -1) return ".";
  return prefix.slice(0, slash) || "/";
}

function isWithin(root: string, p: string): boolean {
  const rel = path.relative(root, p);
  return rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel));
}

function depth(p: string): number {
  return p.split(path.sep).length;
}
