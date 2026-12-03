/**
 * Bash command validation + semantic intent classification.
 *
 * Port of claw-code `rust/crates/runtime/src/bash_validation.rs` (itself a port
 * of the upstream BashTool validators: readOnlyValidation,
 * destructiveCommandWarning, modeValidation, sedValidation, pathValidation,
 * commandSemantics).
 *
 * bee-agent improvements over the reference — the reference only inspects the
 * *first word* of the command line and uses raw substring matching, so:
 *
 *  - **Every segment is analysed.** `ls && rm -rf x`, `cat f | sudo tee /etc/x`
 *    and `true; shutdown now` are split (quote-aware) on `;`, `&&`, `||`, `|`,
 *    `|&`, `&` and newlines; the overall intent is the most severe segment.
 *  - **Hidden commands are surfaced.** Bodies of `$(…)`, backticks, `<(…)`,
 *    `>(…)`, `bash|sh|zsh -c "…"`, `eval …`, `find … -exec …` and `xargs …` are
 *    recursively analysed and tagged with their `context`.
 *  - **Wrappers are unwrapped.** `sudo -u x`, `doas`, `env A=1`, `nice -n 5`,
 *    `nohup`, `time`, `timeout 5`, `command`, `exec`, `stdbuf`, and absolute
 *    paths (`/bin/rm` → `rm`).
 *  - **Quote-aware redirection detection.** `echo "a > b"`, `cmd 2>&1` and
 *    `cmd >/dev/null` are not writes (the reference blocks `ls 2>&1` in
 *    read-only mode because the string contains `>&`).
 *  - **Git flags with values** (`git -C path status`, `git -c k=v log`) no
 *    longer mis-read the flag value as the subcommand; `branch -D`,
 *    `tag -d`, `stash drop` are writes; `reset --hard`, `clean -f`,
 *    `push --force` are destructive.
 *  - **Read-only package queries** (`npm ls`, `pip list`, `go version`, …) are
 *    read-only instead of blanket "package management".
 *  - `curl -o`, `wget` (without `-O -`/`--spider`) and `sed -i` are writes;
 *    `find -delete` is destructive.
 *  - Path checks resolve `..` against the workspace and only warn when the path
 *    actually escapes it.
 *
 * **Not a security boundary.** Shell is Turing-complete; this is a heuristic
 * pre-flight that yields clear approvals/denials and audit reasons.
 */
import path from "node:path";

export type CommandIntent =
  | "read_only"
  | "write"
  | "destructive"
  | "network"
  | "process_management"
  | "package_management"
  | "system_admin"
  | "unknown";

/** Mirrors claw-code `PermissionMode` at the granularity validation needs. */
export type BashValidationMode = "read_only" | "workspace_write" | "full_access";

export type BashSegmentContext =
  | "top"
  | "substitution"
  | "shell_c"
  | "eval"
  | "find_exec"
  | "xargs";

export type BashSegment = {
  /** Raw segment text. */
  text: string;
  /** Normalised command name (wrappers stripped, basename). Empty if none. */
  name: string;
  /** Arguments after the command name (quotes removed). */
  args: string[];
  intent: CommandIntent;
  /** Ran under sudo/doas. */
  elevated: boolean;
  context: BashSegmentContext;
};

export type BashRedirection = {
  operator: string;
  target: string;
};

export type DestructiveFinding = {
  code: string;
  severity: "critical" | "warn";
  message: string;
  segment?: string;
};

export type BashCommandAnalysis = {
  command: string;
  segments: BashSegment[];
  /** Most severe intent across all segments (and write redirections). */
  intent: CommandIntent;
  /** Write redirections (fd dups and /dev/null etc. excluded). */
  redirections: BashRedirection[];
  destructive: DestructiveFinding[];
};

export type BashValidationResult =
  | { verdict: "allow" }
  | { verdict: "block"; code: string; reason: string }
  | { verdict: "warn"; code: string; message: string };

export type BashValidationReport = {
  /** First non-allow result in pipeline order (mode → destructive → paths). */
  result: BashValidationResult;
  /** Every non-allow finding, for audit/UI. */
  findings: Array<Exclude<BashValidationResult, { verdict: "allow" }>>;
  analysis: BashCommandAnalysis;
};

// ---------------------------------------------------------------------------
// Command tables
// ---------------------------------------------------------------------------

const WRITE_COMMANDS = new Set([
  "cp", "mv", "mkdir", "rmdir", "touch", "chmod", "chown", "chgrp", "ln", "install", "tee",
  "truncate", "mkfifo", "mknod", "dd", "patch", "unzip", "tar", "rsync",
]);

const ALWAYS_DESTRUCTIVE = new Set(["rm", "shred", "wipefs", "srm"]);

const READ_ONLY_COMMANDS = new Set([
  "ls", "cat", "head", "tail", "less", "more", "wc", "sort", "uniq", "grep", "egrep", "fgrep",
  "rg", "ag", "find", "fd", "which", "whereis", "whatis", "type", "man", "info", "file", "stat",
  "du", "df", "free", "uptime", "uname", "hostname", "whoami", "id", "groups", "printenv",
  "echo", "printf", "date", "cal", "bc", "expr", "test", "[", "[[", "true", "false", "pwd",
  "tree", "diff", "cmp", "md5sum", "md5", "sha256sum", "sha1sum", "shasum", "xxd", "od",
  "hexdump", "strings", "readlink", "realpath", "basename", "dirname", "seq", "yes", "tput",
  "column", "jq", "yq", "tr", "cut", "paste", "awk", "sed", "ps", "top", "htop", "pgrep",
  "jobs", "lsof", "lsblk", "blkid", "dmesg", "journalctl", "sleep", "wait", "cd", "pushd",
  "popd", "export", "set", "unset", "source", ".", "alias", "history", "nl", "fold", "rev",
  "tac", "comm", "join", "base64", "zcat", "gzcat", "bat", "exa", "eza",
]);

const NETWORK_COMMANDS = new Set([
  "curl", "wget", "ssh", "scp", "sftp", "ftp", "nc", "ncat", "telnet", "ping", "traceroute",
  "dig", "nslookup", "host", "whois", "ifconfig", "ip", "netstat", "ss", "nmap", "http", "xh",
]);

const PROCESS_COMMANDS = new Set(["kill", "pkill", "killall", "bg", "fg", "disown", "renice"]);

const PACKAGE_COMMANDS = new Set([
  "apt", "apt-get", "yum", "dnf", "pacman", "brew", "pip", "pip3", "pipx", "uv", "npm", "npx",
  "yarn", "pnpm", "bun", "cargo", "gem", "go", "rustup", "snap", "flatpak", "port", "conda",
]);

/** Package-manager subcommands that only read. */
const PACKAGE_READ_ONLY: Record<string, Set<string>> = {
  npm: new Set(["ls", "list", "view", "info", "show", "outdated", "why", "explain", "help", "config", "root", "prefix", "search", "--version", "-v"]),
  pnpm: new Set(["ls", "list", "view", "info", "outdated", "why", "help", "root", "--version", "-v"]),
  yarn: new Set(["list", "info", "why", "outdated", "help", "--version", "-v"]),
  bun: new Set(["pm", "--version", "-v"]),
  pip: new Set(["list", "show", "freeze", "check", "help", "--version", "-V"]),
  pip3: new Set(["list", "show", "freeze", "check", "help", "--version", "-V"]),
  brew: new Set(["list", "ls", "info", "search", "outdated", "deps", "uses", "doctor", "config", "--version", "--prefix"]),
  cargo: new Set(["tree", "metadata", "search", "--version", "-V", "help"]),
  go: new Set(["version", "env", "list", "doc", "help"]),
  gem: new Set(["list", "search", "info", "help", "--version"]),
  apt: new Set(["list", "search", "show", "policy"]),
  "apt-get": new Set([]),
};

const SYSTEM_ADMIN_COMMANDS = new Set([
  "sudo", "doas", "su", "chroot", "mount", "umount", "fdisk", "parted", "systemctl", "service",
  "launchctl", "modprobe", "insmod", "rmmod", "iptables", "ufw", "firewall-cmd", "sysctl",
  "crontab", "at", "useradd", "userdel", "usermod", "groupadd", "groupdel", "passwd", "visudo",
  "reboot", "shutdown", "halt", "poweroff", "diskutil", "csrutil", "nvram", "defaults", "mkfs",
]);

const GIT_READ_ONLY = new Set([
  "status", "log", "diff", "show", "branch", "tag", "stash", "remote", "fetch", "ls-files",
  "ls-tree", "ls-remote", "cat-file", "rev-parse", "rev-list", "describe", "shortlog", "blame",
  "reflog", "config", "grep", "help", "version", "whatchanged", "merge-base", "name-rev",
  "for-each-ref", "show-ref", "count-objects", "worktree",
]);

const SHELLS = new Set(["bash", "sh", "zsh", "dash", "ksh", "fish"]);

const SYSTEM_PATH_PREFIXES = [
  "/etc/", "/usr/", "/var/", "/boot/", "/sys/", "/proc/", "/dev/", "/sbin/", "/bin/", "/lib/",
  "/opt/", "/System/", "/Library/", "/private/",
];

const HARMLESS_REDIRECT_TARGETS = new Set(["/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty"]);

const INTENT_SEVERITY: Record<CommandIntent, number> = {
  read_only: 0,
  unknown: 1,
  network: 2,
  write: 3,
  package_management: 4,
  process_management: 5,
  system_admin: 6,
  destructive: 7,
};

// ---------------------------------------------------------------------------
// Lexing
// ---------------------------------------------------------------------------

type ScanResult = {
  segments: string[];
  substitutions: string[];
  redirections: BashRedirection[];
};

/** Index of the `)` matching the `(` at `open`, quote-aware; -1 if unbalanced. */
function findClosingParen(s: string, open: number): number {
  let depth = 0;
  let quote: "'" | '"' | null = null;
  for (let i = open; i < s.length; i += 1) {
    const c = s[i]!;
    if (quote === "'") {
      if (c === "'") quote = null;
      continue;
    }
    if (c === "\\") {
      i += 1;
      continue;
    }
    if (quote === '"') {
      if (c === '"') quote = null;
      continue;
    }
    if (c === "'" || c === '"') {
      quote = c;
    } else if (c === "(") {
      depth += 1;
    } else if (c === ")") {
      depth -= 1;
      if (depth === 0) return i;
    }
  }
  return -1;
}

function readWord(s: string, start: number): { word: string; end: number } {
  let i = start;
  while (i < s.length && (s[i] === " " || s[i] === "\t")) i += 1;
  let word = "";
  let quote: "'" | '"' | null = null;
  for (; i < s.length; i += 1) {
    const c = s[i]!;
    if (quote) {
      if (c === quote) quote = null;
      else word += c;
      continue;
    }
    if (c === "'" || c === '"') {
      quote = c;
      continue;
    }
    if (/[\s;&|<>()]/.test(c)) break;
    word += c;
  }
  return { word, end: i };
}

/**
 * Quote-aware scan: split into command segments, collect substitution bodies
 * and write redirections.
 */
function scanShell(command: string): ScanResult {
  const segments: string[] = [];
  const substitutions: string[] = [];
  const redirections: BashRedirection[] = [];
  let cur = "";
  let quote: "'" | '"' | null = null;
  const flush = () => {
    if (cur.trim()) segments.push(cur.trim());
    cur = "";
  };

  for (let i = 0; i < command.length; i += 1) {
    const c = command[i]!;
    const next = command[i + 1];

    if (quote === "'") {
      cur += c;
      if (c === "'") quote = null;
      continue;
    }
    if (c === "\\" && i + 1 < command.length) {
      cur += c + command[i + 1];
      i += 1;
      continue;
    }
    // Command substitution: active unquoted and inside double quotes.
    if (c === "$" && next === "(") {
      const close = findClosingParen(command, i + 1);
      if (close === -1) {
        cur += command.slice(i);
        break;
      }
      const isArithmetic = command[i + 2] === "(";
      if (!isArithmetic) substitutions.push(command.slice(i + 2, close));
      cur += "__SUBST__";
      i = close;
      continue;
    }
    if (c === "`") {
      let end = i + 1;
      while (end < command.length && !(command[end] === "`" && command[end - 1] !== "\\")) end += 1;
      substitutions.push(command.slice(i + 1, end));
      cur += "__SUBST__";
      i = end;
      continue;
    }
    if (quote === '"') {
      cur += c;
      if (c === '"') quote = null;
      continue;
    }
    if (c === "'" || c === '"') {
      quote = c;
      cur += c;
      continue;
    }
    // Process substitution <(…) / >(…).
    if ((c === "<" || c === ">") && next === "(") {
      const close = findClosingParen(command, i + 1);
      if (close === -1) {
        cur += command.slice(i);
        break;
      }
      substitutions.push(command.slice(i + 2, close));
      cur += "__SUBST__";
      i = close;
      continue;
    }
    // Output redirection.
    if (c === ">" || (c === "&" && next === ">")) {
      let j = i;
      let op = "";
      if (c === "&") {
        op = "&";
        j += 1;
      }
      op += ">";
      j += 1;
      if (command[j] === ">") {
        op += ">";
        j += 1;
      } else if (command[j] === "|") {
        op += "|";
        j += 1;
      }
      // fd duplication: >&2, >&-, 2>&1
      if (op === ">" && command[j] === "&") {
        const dup = readWord(command, j + 1);
        if (/^(\d+|-)$/.test(dup.word)) {
          cur += command.slice(i, dup.end);
          i = dup.end - 1;
          continue;
        }
        op = ">&";
        j += 1;
      }
      const target = readWord(command, j);
      if (target.word && !HARMLESS_REDIRECT_TARGETS.has(target.word)) {
        redirections.push({ operator: op, target: target.word });
      }
      cur += command.slice(i, target.end);
      i = target.end - 1;
      continue;
    }
    // Separators.
    if (c === ";" || c === "\n") {
      flush();
      continue;
    }
    if (c === "|") {
      flush();
      if (next === "|" || next === "&") i += 1;
      continue;
    }
    if (c === "&") {
      flush();
      if (next === "&") i += 1;
      continue;
    }
    cur += c;
  }
  flush();
  return { segments, substitutions, redirections };
}

/** Split a segment into words, removing quotes. */
export function tokenizeShellWords(segment: string): string[] {
  const words: string[] = [];
  let word = "";
  let inWord = false;
  let quote: "'" | '"' | null = null;
  for (let i = 0; i < segment.length; i += 1) {
    const c = segment[i]!;
    if (quote) {
      if (c === quote) quote = null;
      else if (c === "\\" && quote === '"' && i + 1 < segment.length) {
        word += segment[i + 1];
        i += 1;
      } else word += c;
      continue;
    }
    if (c === "'" || c === '"') {
      quote = c;
      inWord = true;
      continue;
    }
    if (c === "\\" && i + 1 < segment.length) {
      word += segment[i + 1];
      inWord = true;
      i += 1;
      continue;
    }
    if (/\s/.test(c)) {
      if (inWord) words.push(word);
      word = "";
      inWord = false;
      continue;
    }
    word += c;
    inWord = true;
  }
  if (inWord) words.push(word);
  return words;
}

// ---------------------------------------------------------------------------
// Segment parsing
// ---------------------------------------------------------------------------

const ENV_ASSIGN = /^[A-Za-z_][A-Za-z0-9_]*=/;
const SHELL_KEYWORDS = new Set(["(", ")", "{", "}", "!", "then", "do", "else", "elif", "if", "while", "until", "time", "coproc"]);

/** Wrapper → flags that consume a following value. */
const WRAPPERS: Record<string, Set<string>> = {
  sudo: new Set(["-u", "-g", "-h", "-p", "-C", "-U", "-r", "-t", "-D", "-R"]),
  doas: new Set(["-u", "-C"]),
  env: new Set(["-u", "-C", "-S", "--unset", "--chdir"]),
  nice: new Set(["-n"]),
  ionice: new Set(["-c", "-n", "-p"]),
  nohup: new Set(),
  time: new Set(["-f", "-o"]),
  command: new Set(),
  builtin: new Set(),
  exec: new Set(["-a"]),
  stdbuf: new Set(["-i", "-o", "-e"]),
  caffeinate: new Set(["-t", "-w"]),
};

const XARGS_VALUE_FLAGS = new Set(["-I", "-n", "-P", "-L", "-d", "-E", "-s", "-a", "--max-args", "--max-procs", "--delimiter"]);

type ParsedSegment = { name: string; args: string[]; elevated: boolean };

function stripWrappers(words: string[]): ParsedSegment {
  let i = 0;
  let elevated = false;
  while (i < words.length) {
    const w = words[i]!;
    if (SHELL_KEYWORDS.has(w) || ENV_ASSIGN.test(w)) {
      i += 1;
      continue;
    }
    const base = path.posix.basename(w);
    const valueFlags = WRAPPERS[base];
    if (valueFlags) {
      if (base === "sudo" || base === "doas") elevated = true;
      i += 1;
      while (i < words.length) {
        const a = words[i]!;
        if (a === "--") {
          i += 1;
          break;
        }
        if (base === "env" && ENV_ASSIGN.test(a)) {
          i += 1;
          continue;
        }
        if (!a.startsWith("-")) break;
        i += valueFlags.has(a) ? 2 : 1;
      }
      continue;
    }
    if (base === "timeout" || base === "gtimeout") {
      i += 1;
      while (i < words.length && words[i]!.startsWith("-")) {
        i += ["-s", "-k", "--signal", "--kill-after"].includes(words[i]!) ? 2 : 1;
      }
      i += 1; // duration
      continue;
    }
    break;
  }
  const name = i < words.length ? path.posix.basename(words[i]!) : "";
  return { name, args: words.slice(i + 1), elevated };
}

function firstNonFlag(args: string[], valueFlags: Set<string> = new Set()): string | undefined {
  for (let i = 0; i < args.length; i += 1) {
    const a = args[i]!;
    if (valueFlags.has(a)) {
      i += 1;
      continue;
    }
    if (!a.startsWith("-")) return a;
  }
  return undefined;
}

function hasShortFlag(args: string[], letter: string): boolean {
  return args.some((a) => /^-[A-Za-z]+$/.test(a) && a.includes(letter));
}

function classifyGit(args: string[]): CommandIntent {
  const sub = firstNonFlag(args, new Set(["-C", "-c", "--git-dir", "--work-tree", "--namespace"]));
  if (!sub) return "read_only";
  const rest = args.slice(args.indexOf(sub) + 1);
  if (sub === "reset" && rest.includes("--hard")) return "destructive";
  if (sub === "clean" && (hasShortFlag(rest, "f") || rest.includes("--force"))) return "destructive";
  if (sub === "push" && rest.some((a) => a === "--force" || a === "-f" || a === "--mirror" || a === "--delete" || /^\+/.test(a))) {
    return "destructive";
  }
  if (sub === "checkout" && rest.includes("--")) return "destructive";
  if (sub === "branch" && rest.some((a) => /^-(d|D|m|M|c|C|f)$/.test(a) || a === "--delete" || a === "--move" || a === "--force")) {
    return "write";
  }
  if (sub === "tag" && rest.some((a) => a === "-d" || a === "--delete" || a === "-f" || a === "-a" || a === "-s")) return "write";
  if (sub === "stash") return rest.length === 0 || ["list", "show"].includes(rest[0]!) ? "read_only" : "write";
  if (sub === "remote") return rest.length === 0 || rest[0] === "-v" || rest[0] === "show" || rest[0] === "get-url" ? "read_only" : "write";
  if (sub === "config") {
    const writes = rest.filter((a) => !a.startsWith("-"));
    const isGet = rest.some((a) => ["--get", "--get-all", "--list", "-l", "--get-regexp"].includes(a));
    return isGet || writes.length <= 1 ? "read_only" : "write";
  }
  if (sub === "worktree") return rest[0] === "list" ? "read_only" : "write";
  return GIT_READ_ONLY.has(sub) ? "read_only" : "write";
}

function classifyParsed(seg: ParsedSegment): CommandIntent {
  const { name, args } = seg;
  if (!name || name === "__SUBST__") return "read_only";
  if (name === "sed") return args.some((a) => /^-[A-Za-z]*i/.test(a) || a.startsWith("--in-place")) ? "write" : "read_only";
  if (name === "find") {
    if (args.includes("-delete")) return "destructive";
    if (args.some((a) => ["-fprint", "-fprintf", "-fls"].includes(a))) return "write";
    return "read_only";
  }
  if (name === "curl") {
    return args.some((a) => a === "-o" || a === "-O" || a === "--output" || a === "--remote-name" || /^-[A-Za-z]*[oO]$/.test(a))
      ? "write"
      : "network";
  }
  if (name === "wget") {
    const toStdout = args.some((a, i) => (a === "-O" && args[i + 1] === "-") || a === "-O-" || /^-[A-Za-z]*O-$/.test(a) || a === "--spider");
    return toStdout ? "network" : "write";
  }
  if (name === "git") return classifyGit(args);
  if (name === "awk" && args.some((a) => /system\s*\(|print[^|]*>\s*"/.test(a))) return "write";
  if (READ_ONLY_COMMANDS.has(name)) return "read_only";
  if (ALWAYS_DESTRUCTIVE.has(name) || name.startsWith("mkfs")) return "destructive";
  if (WRITE_COMMANDS.has(name)) return "write";
  if (NETWORK_COMMANDS.has(name)) return "network";
  if (PROCESS_COMMANDS.has(name)) return "process_management";
  if (PACKAGE_COMMANDS.has(name)) {
    const sub = args[0];
    if (sub !== undefined && PACKAGE_READ_ONLY[name]?.has(sub)) return "read_only";
    return "package_management";
  }
  if (SYSTEM_ADMIN_COMMANDS.has(name)) return "system_admin";
  if (name === "xargs" || name === "eval" || SHELLS.has(name)) return "unknown";
  return "unknown";
}

function maxIntent(a: CommandIntent, b: CommandIntent): CommandIntent {
  return INTENT_SEVERITY[b] > INTENT_SEVERITY[a] ? b : a;
}

// ---------------------------------------------------------------------------
// Analysis
// ---------------------------------------------------------------------------

const MAX_DEPTH = 6;

function analyzeInto(
  command: string,
  context: BashSegmentContext,
  depth: number,
  out: { segments: BashSegment[]; redirections: BashRedirection[] },
  inheritedElevated = false,
): void {
  if (depth > MAX_DEPTH || !command.trim()) return;
  const scan = scanShell(command);
  out.redirections.push(...scan.redirections);
  for (const body of scan.substitutions) analyzeInto(body, "substitution", depth + 1, out, inheritedElevated);

  for (const text of scan.segments) {
    const words = tokenizeShellWords(text);
    const parsed = stripWrappers(words);
    const elevated = parsed.elevated || inheritedElevated;
    out.segments.push({
      text,
      name: parsed.name,
      args: parsed.args,
      intent: classifyParsed(parsed),
      elevated,
      context,
    });

    // Nested command carriers.
    if (SHELLS.has(parsed.name)) {
      const cIdx = parsed.args.findIndex((a) => /^-[A-Za-z]*c[A-Za-z]*$/.test(a));
      const script = cIdx >= 0 ? parsed.args[cIdx + 1] : undefined;
      if (script) analyzeInto(script, "shell_c", depth + 1, out, elevated);
    } else if (parsed.name === "eval") {
      analyzeInto(parsed.args.join(" "), "eval", depth + 1, out, elevated);
    } else if (parsed.name === "find") {
      for (let i = 0; i < parsed.args.length; i += 1) {
        const a = parsed.args[i]!;
        if (a === "-exec" || a === "-execdir" || a === "-ok" || a === "-okdir") {
          const inner: string[] = [];
          for (i += 1; i < parsed.args.length && parsed.args[i] !== ";" && parsed.args[i] !== "+"; i += 1) {
            inner.push(parsed.args[i]!);
          }
          pushNested(inner, "find_exec", out, elevated);
        }
      }
    } else if (parsed.name === "xargs") {
      let i = 0;
      while (i < parsed.args.length && parsed.args[i]!.startsWith("-")) {
        i += XARGS_VALUE_FLAGS.has(parsed.args[i]!) ? 2 : 1;
      }
      const inner = parsed.args.slice(i);
      if (inner.length > 0) pushNested(inner, "xargs", out, elevated);
    }
  }
}

function pushNested(
  words: string[],
  context: BashSegmentContext,
  out: { segments: BashSegment[] },
  inheritedElevated: boolean,
): void {
  const parsed = stripWrappers(words);
  if (!parsed.name) return;
  out.segments.push({
    text: words.join(" "),
    name: parsed.name,
    args: parsed.args,
    intent: classifyParsed(parsed),
    elevated: parsed.elevated || inheritedElevated,
    context,
  });
}

function detectDestructive(command: string, segments: BashSegment[], redirections: BashRedirection[]): DestructiveFinding[] {
  const findings: DestructiveFinding[] = [];
  const compact = command.replace(/\s+/g, "");
  if (compact.includes(":(){:|:&};:")) {
    findings.push({ code: "fork_bomb", severity: "critical", message: "Fork bomb — will exhaust process table" });
  }
  for (const seg of segments) {
    const { name, args } = seg;
    if (name === "rm") {
      const recursive = hasShortFlag(args, "r") || hasShortFlag(args, "R") || args.includes("--recursive");
      const force = hasShortFlag(args, "f") || args.includes("--force");
      const targets = args.filter((a) => !a.startsWith("-"));
      const broad = targets.find((t) => ["/", "/*", "~", "~/", "~/*", "*", ".", "./", "..", "../", "$HOME", "${HOME}", "$HOME/"].includes(t));
      if (recursive && broad) {
        findings.push({
          code: "rm_recursive_broad",
          severity: "critical",
          message: `Recursive deletion of '${broad}' — catastrophic data loss`,
          segment: seg.text,
        });
      } else if (recursive && force) {
        findings.push({
          code: "rm_recursive_force",
          severity: "warn",
          message: "Recursive forced deletion — verify the target path is correct",
          segment: seg.text,
        });
      }
    } else if (name === "shred" || name === "wipefs" || name === "srm") {
      findings.push({ code: "inherently_destructive", severity: "warn", message: `'${name}' irreversibly destroys data`, segment: seg.text });
    } else if (name.startsWith("mkfs") || (name === "diskutil" && args.some((a) => /^(erase|zero|secureErase|partition)/i.test(a)))) {
      findings.push({ code: "filesystem_format", severity: "critical", message: "Filesystem creation/erase destroys existing data on the device", segment: seg.text });
    } else if (name === "dd" && args.some((a) => a.startsWith("of="))) {
      findings.push({ code: "dd_write", severity: "warn", message: "dd with of= writes raw bytes — can overwrite partitions or devices", segment: seg.text });
    } else if (name === "chmod" && (hasShortFlag(args, "R") || args.includes("--recursive")) && args.some((a) => /^(0?777|0?000|a\+rwx)$/.test(a))) {
      findings.push({ code: "chmod_recursive_extreme", severity: "warn", message: "Recursive world-writable or zero permissions", segment: seg.text });
    } else if (name === "find" && args.includes("-delete")) {
      findings.push({ code: "find_delete", severity: "warn", message: "find -delete removes every match", segment: seg.text });
    } else if (name === "git" && seg.intent === "destructive") {
      findings.push({ code: "git_destructive", severity: "warn", message: "Git command discards work or rewrites remote history", segment: seg.text });
    } else if (["reboot", "shutdown", "halt", "poweroff"].includes(name)) {
      findings.push({ code: "power_state", severity: "warn", message: `'${name}' changes machine power state`, segment: seg.text });
    }
  }
  for (const r of redirections) {
    if (/^\/dev\/(sd|hd|nvme|disk|rdisk|mmcblk|xvd|vd)/.test(r.target)) {
      findings.push({ code: "raw_device_write", severity: "critical", message: `Writing to raw disk device ${r.target}` });
    }
  }
  return findings;
}

/** Full structural analysis of a shell command line. */
export function analyzeBashCommand(command: string): BashCommandAnalysis {
  const out = { segments: [] as BashSegment[], redirections: [] as BashRedirection[] };
  analyzeInto(command, "top", 0, out);
  let intent: CommandIntent = "read_only";
  for (const s of out.segments) intent = maxIntent(intent, s.intent);
  if (out.redirections.length > 0) intent = maxIntent(intent, "write");
  return {
    command,
    segments: out.segments,
    intent,
    redirections: out.redirections,
    destructive: detectDestructive(command, out.segments, out.redirections),
  };
}

/** Most severe semantic intent across every segment of the command. */
export function classifyCommand(command: string): CommandIntent {
  return analyzeBashCommand(command).intent;
}

// ---------------------------------------------------------------------------
// Validators
// ---------------------------------------------------------------------------

const READ_ONLY_BLOCKED: ReadonlySet<CommandIntent> = new Set([
  "write",
  "destructive",
  "package_management",
  "process_management",
  "system_admin",
]);

function contextSuffix(seg: BashSegment): string {
  return seg.context === "top" ? "" : ` (hidden in ${seg.context.replace("_", " ")})`;
}

export function validateReadOnly(analysis: BashCommandAnalysis): BashValidationResult {
  for (const seg of analysis.segments) {
    if (READ_ONLY_BLOCKED.has(seg.intent)) {
      return {
        verdict: "block",
        code: `read_only_${seg.intent}`,
        reason: `Command '${seg.name}' (${seg.intent.replace("_", " ")}) is not allowed in read-only mode${contextSuffix(seg)}`,
      };
    }
  }
  const redir = analysis.redirections[0];
  if (redir) {
    return {
      verdict: "block",
      code: "read_only_redirection",
      reason: `Write redirection '${redir.operator} ${redir.target}' is not allowed in read-only mode`,
    };
  }
  return { verdict: "allow" };
}

function isSystemPath(p: string): boolean {
  return SYSTEM_PATH_PREFIXES.some((prefix) => p === prefix.slice(0, -1) || p.startsWith(prefix));
}

function resolveArgPath(arg: string, workspace: string, home?: string): string | undefined {
  let p = arg;
  if (p.includes("=") && !p.startsWith("/")) p = p.slice(p.indexOf("=") + 1); // of=/dev/x, --file=...
  if (p.startsWith("~")) {
    if (!home) return undefined;
    p = path.posix.join(home, p.slice(1));
  } else if (p.startsWith("$HOME") || p.startsWith("${HOME}")) {
    if (!home) return undefined;
    p = path.posix.join(home, p.replace(/^\$\{?HOME\}?/, ""));
  }
  if (p.startsWith("/")) return path.posix.normalize(p);
  if (p.includes("..")) return path.posix.resolve(workspace, p);
  return undefined;
}

function isInside(child: string, parent: string): boolean {
  const rel = path.posix.relative(parent, child);
  return rel === "" || (!rel.startsWith("..") && !path.posix.isAbsolute(rel));
}

/**
 * Workspace-write scope: mutating segments and redirections must not reach
 * system paths, and (when `workspace` is given) must stay inside it.
 */
export function validateWorkspaceScope(
  analysis: BashCommandAnalysis,
  options: { workspace?: string; home?: string } = {},
): BashValidationResult {
  const targets: Array<{ target: string; label: string }> = [];
  for (const seg of analysis.segments) {
    if (seg.intent === "read_only" || seg.intent === "network" || seg.intent === "unknown") continue;
    for (const a of seg.args) if (!a.startsWith("-") || a.includes("=")) targets.push({ target: a, label: seg.name });
  }
  for (const r of analysis.redirections) targets.push({ target: r.target, label: `redirection ${r.operator}` });

  for (const { target, label } of targets) {
    const abs = target.startsWith("/") ? path.posix.normalize(target) : undefined;
    const candidate = abs ?? (target.includes("=") ? target.slice(target.indexOf("=") + 1) : undefined);
    if (candidate?.startsWith("/") && isSystemPath(path.posix.normalize(candidate))) {
      return {
        verdict: "warn",
        code: "system_path_write",
        message: `'${label}' targets system path ${candidate} — requires elevated permission`,
      };
    }
    if (options.workspace) {
      const resolved = resolveArgPath(target, options.workspace, options.home);
      if (resolved && !isInside(resolved, options.workspace)) {
        return {
          verdict: "warn",
          code: "outside_workspace_write",
          message: `'${label}' targets ${target} outside the workspace — requires elevated permission`,
        };
      }
    }
  }
  return { verdict: "allow" };
}

/**
 * Path hygiene (claw `pathValidation`): warns when a mutating segment uses `..`
 * that escapes the workspace or touches the home directory. Read-only commands
 * (e.g. `cat ~/.bashrc`) are not flagged.
 */
export function validatePaths(
  analysis: BashCommandAnalysis,
  options: { workspace?: string; home?: string } = {},
): BashValidationResult {
  for (const seg of analysis.segments) {
    if (seg.intent === "read_only") continue;
    for (const a of seg.args) {
      if (a.includes("../") || a === "..") {
        if (!options.workspace) {
          return { verdict: "warn", code: "path_traversal", message: `'${seg.name}' uses '..' traversal — verify the target resolves within the workspace` };
        }
        const resolved = path.posix.resolve(options.workspace, a);
        if (!isInside(resolved, options.workspace)) {
          return { verdict: "warn", code: "path_traversal", message: `'${seg.name}' path ${a} escapes the workspace` };
        }
      }
      if (/^(~\/|~$|\$HOME|\$\{HOME\})/.test(a)) {
        return { verdict: "warn", code: "home_reference", message: `'${seg.name}' references the home directory — verify it stays within scope` };
      }
    }
  }
  return { verdict: "allow" };
}

export function checkDestructive(analysis: BashCommandAnalysis): BashValidationResult {
  const sorted = [...analysis.destructive].sort((a, b) => (a.severity === b.severity ? 0 : a.severity === "critical" ? -1 : 1));
  const top = sorted[0];
  if (!top) return { verdict: "allow" };
  return { verdict: "warn", code: `destructive_${top.code}`, message: `Destructive command detected: ${top.message}` };
}

/**
 * Run the full validation pipeline (claw `validate_command`): mode → destructive
 * → paths. Returns the first non-allow result plus every finding.
 */
export function validateBashCommand(
  command: string,
  options: { mode?: BashValidationMode; workspace?: string; home?: string } = {},
): BashValidationReport {
  const mode = options.mode ?? "workspace_write";
  const analysis = analyzeBashCommand(command);
  const results: BashValidationResult[] = [];
  if (mode === "read_only") results.push(validateReadOnly(analysis));
  if (mode === "workspace_write") results.push(validateWorkspaceScope(analysis, options));
  results.push(checkDestructive(analysis));
  results.push(validatePaths(analysis, options));
  const findings = results.filter((r): r is Exclude<BashValidationResult, { verdict: "allow" }> => r.verdict !== "allow");
  return { result: findings[0] ?? { verdict: "allow" }, findings, analysis };
}

/**
 * Human-readable reasons for hidden or destructive operations that a naive
 * first-word / regex check would miss. Used by the CLI execution policy.
 */
export function describeBashRisks(command: string): string[] {
  const analysis = analyzeBashCommand(command);
  const reasons: string[] = [];
  for (const f of analysis.destructive) reasons.push(`destructive: ${f.message}`);
  for (const seg of analysis.segments) {
    if (seg.context === "top") continue;
    if (seg.intent === "read_only" || seg.intent === "unknown" || seg.intent === "network") continue;
    reasons.push(`hidden ${seg.intent.replace("_", " ")} command '${seg.name}' in ${seg.context.replace("_", " ")}`);
  }
  return [...new Set(reasons)];
}
