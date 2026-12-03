import { describe, expect, it } from "vitest";
import { resolveOperatorCliExecutionConfig } from "./config.js";
import { assessPlanModeReadOnly, describeWorkspaceScopeRisks, evaluateOperatorExecutionAction, runOperatorHooks, runOperatorPreToolUseHooks } from "./execution-policy.js";

function buildEnvDumpCommand(): string {
  const script = [
    "const payload = {",
    "  event: process.env.OPERATOR_HOOK_EVENT,",
    "  cwd: process.env.OPERATOR_CWD,",
    "  permissionMode: process.env.OPERATOR_PERMISSION_MODE,",
    "  sessionId: process.env.OPERATOR_SESSION_ID,",
    "  runId: process.env.OPERATOR_RUN_ID,",
    "  approvalId: process.env.OPERATOR_APPROVAL_ID,",
    "  input: JSON.parse(process.env.OPERATOR_HOOK_INPUT || '{}'),",
    "};",
    "process.stdout.write(JSON.stringify(payload));",
  ].join(" ");
  return `node -e ${JSON.stringify(script)}`;
}

describe("runOperatorHooks", () => {
  it("passes generic lifecycle hook context through the environment", async () => {
    const config = resolveOperatorCliExecutionConfig({
      permissionMode: "acceptEdits",
      hooks: {
        SessionStart: [buildEnvDumpCommand()],
      },
    });

    const results = await runOperatorHooks({
      config,
      context: {
        event: "SessionStart",
        cwd: process.cwd(),
        permissionMode: config.permissionMode,
        sessionId: "sess-1",
        runId: "run-1",
        approvalId: "approval-1",
        input: {
          session: {
            id: "sess-1",
            status: "active",
          },
        },
      },
    });

    expect(results).toHaveLength(1);
    const [result] = results;
    if (!result) {
      throw new Error("expected hook result");
    }
    expect(result.event).toBe("SessionStart");
    expect(JSON.parse(result.stdout)).toEqual({
      event: "SessionStart",
      cwd: process.cwd(),
      permissionMode: "acceptEdits",
      sessionId: "sess-1",
      runId: "run-1",
      approvalId: "approval-1",
      input: {
        session: {
          id: "sess-1",
          status: "active",
        },
      },
    });
  });
});

describe("runOperatorPreToolUseHooks", () => {
  it("treats non-json stdout as a no-op", async () => {
    const config = resolveOperatorCliExecutionConfig({
      hooks: {
        PreToolUse: ["printf 'plain output'"] ,
      },
    });

    const result = await runOperatorPreToolUseHooks({
      config,
      action: {
        kind: "background.start",
        cwd: process.cwd(),
        command: "printf ok",
        source: "cli",
      },
    });

    expect(result.outcome).toBe("allow");
    expect(result.action.command).toBe("printf ok");
    expect(result.results[0]?.parsed).toBeUndefined();
  });

  it("parses the last stdout line json and applies the last updated input", async () => {
    const config = resolveOperatorCliExecutionConfig({
      hooks: {
        PreToolUse: [
          "printf 'noise\\n{\"updatedInput\":{\"command\":\"printf first\",\"title\":\"First\"}}'",
          "printf '{\"updatedInput\":{\"command\":\"printf second\",\"title\":\"Second\"}}'",
        ],
      },
    });

    const result = await runOperatorPreToolUseHooks({
      config,
      action: {
        kind: "background.start",
        cwd: process.cwd(),
        command: "printf ok",
        title: "Original",
        source: "cli",
      },
    });

    expect(result.outcome).toBe("allow");
    expect(result.action.command).toBe("printf second");
    expect(result.action.title).toBe("Second");
  });

  it("gives deny precedence over request-approval", async () => {
    const config = resolveOperatorCliExecutionConfig({
      hooks: {
        PreToolUse: [
          "printf '{\"permissionDecision\":\"request-approval\",\"permissionDecisionReason\":\"needs review\"}'",
          "printf '{\"permissionDecision\":\"deny\",\"permissionDecisionReason\":\"blocked\"}'",
        ],
      },
    });

    const result = await runOperatorPreToolUseHooks({
      config,
      action: {
        kind: "background.start",
        cwd: process.cwd(),
        command: "printf ok",
        source: "cli",
      },
    });

    expect(result.outcome).toBe("deny");
    expect(result.reason).toBe("blocked");
  });

  it("preserves request-approval when no deny is present", async () => {
    const config = resolveOperatorCliExecutionConfig({
      hooks: {
        PreToolUse: [
          "printf '{\"permissionDecision\":\"allow\"}'",
          "printf '{\"permissionDecision\":\"request-approval\",\"permissionDecisionReason\":\"needs review\",\"additionalContext\":\"explain why\"}'",
        ],
      },
    });

    const result = await runOperatorPreToolUseHooks({
      config,
      action: {
        kind: "background.start",
        cwd: process.cwd(),
        command: "printf ok",
        source: "cli",
      },
    });

    expect(result.outcome).toBe("request-approval");
    expect(result.reason).toBe("needs review");
    expect(result.additionalContext).toBe("explain why");
  });
});

describe("evaluateOperatorExecutionAction structural risk analysis", () => {
  const config = resolveOperatorCliExecutionConfig({ permissionMode: "default" });
  const action = (command: string) => ({ kind: "background.start" as const, cwd: "/w", command, source: "cli" as const });

  it("requests approval for destructive commands hidden from the legacy regexes", () => {
    const hidden = evaluateOperatorExecutionAction({ action: action("echo $(rm -rf /)"), config });
    expect(hidden.outcome).toBe("request-approval");
    expect(hidden.dangerousReasons).toContain("hidden destructive command 'rm' in substitution");

    const shc = evaluateOperatorExecutionAction({ action: action("bash -c 'mkfs.ext4 /dev/sdb1'"), config });
    expect(shc.outcome).toBe("request-approval");
    expect(shc.reason).toContain("Filesystem creation");
  });

  it("still allows plain read-only commands", () => {
    const ok = evaluateOperatorExecutionAction({ action: action("ls -la | grep src 2>&1"), config });
    expect(ok.outcome).toBe("allow");
    expect(ok.dangerousReasons).toEqual([]);
  });
});

describe("evaluateOperatorExecutionAction plan mode (read-only investigation)", () => {
  const config = resolveOperatorCliExecutionConfig({ permissionMode: "plan" });
  const action = (command: string) => ({ kind: "background.start" as const, cwd: "/w", command, source: "cli" as const });
  const outcome = (command: string) => evaluateOperatorExecutionAction({ action: action(command), config });

  it("allows read-only investigation commands", () => {
    for (const cmd of ["git log --oneline -5", "ls -la", "cat README.md | grep bee", "git status && git diff", "ls 2>&1"]) {
      const d = outcome(cmd);
      expect(d.outcome, cmd).toBe("allow");
      expect(d.reason).toBe("Allowed in plan mode: command is read-only.");
    }
  });

  it("denies writes, redirections, hidden mutations, network and unknown commands with a reason", () => {
    const cases: Array<[string, string]> = [
      ["touch a.txt", "touch"],
      ["echo hi > out.txt", "redirection"],
      ["echo $(rm -rf build)", "rm"],
      ["bash -c 'touch x'", "touch"],
      ["find . -name '*.log' -exec rm {} \;", "rm"],
      ["ls | xargs rm", "rm"],
      ["curl https://example.com", "network"],
      ["some-unknown-tool --go", "not read-only"],
      ["sudo ls /root", "elevated"],
      ["   ", "empty"],
    ];
    for (const [cmd, why] of cases) {
      const d = outcome(cmd);
      expect(d.outcome, cmd).toBe("deny");
      expect(d.reason, cmd).toContain("Execution is disabled while permissionMode=plan.");
      expect(d.reason, cmd).toContain(why);
    }
  });

  it("assessPlanModeReadOnly is exported for UI previews", () => {
    expect(assessPlanModeReadOnly("rg TODO src").allowed).toBe(true);
    expect(assessPlanModeReadOnly("git push").allowed).toBe(false);
  });
});

describe("evaluateOperatorExecutionAction workspace scope", () => {
  const action = (command: string) => ({ kind: "background.start" as const, cwd: "/w/project", command, source: "cli" as const });

  it("routes writes outside the cwd or into system paths to approval in acceptEdits/default", () => {
    for (const permissionMode of ["acceptEdits", "default"] as const) {
      const config = resolveOperatorCliExecutionConfig({ permissionMode });
      const out = evaluateOperatorExecutionAction({ action: action("cp build.txt ../../other/"), config });
      expect(out.outcome, permissionMode).toBe("request-approval");
      expect(out.reason).toContain("outside the workspace");

      const sys = evaluateOperatorExecutionAction({ action: action("cp hosts /etc/hosts"), config });
      expect(sys.outcome, permissionMode).toBe("request-approval");
      expect(sys.reason).toContain("system path");
    }
  });

  it("keeps in-workspace writes allowed and bypassPermissions untouched", () => {
    const accept = resolveOperatorCliExecutionConfig({ permissionMode: "acceptEdits" });
    expect(evaluateOperatorExecutionAction({ action: action("cp a.txt dist/b.txt"), config: accept }).outcome).toBe("allow");
    expect(describeWorkspaceScopeRisks("mkdir -p ./out", "/w/project")).toEqual([]);
    const bypass = resolveOperatorCliExecutionConfig({ permissionMode: "bypassPermissions" });
    expect(evaluateOperatorExecutionAction({ action: action("cp hosts /etc/hosts"), config: bypass }).outcome).toBe("allow");
  });
});
