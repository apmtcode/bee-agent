import { describe, expect, it } from "vitest";
import {
  analyzeBashCommand,
  classifyCommand,
  describeBashRisks,
  tokenizeShellWords,
  validateBashCommand,
} from "./bash-validation.js";

describe("classifyCommand", () => {
  it("classifies single commands by intent (claw parity)", () => {
    expect(classifyCommand("ls -la")).toBe("read_only");
    expect(classifyCommand("cp a b")).toBe("write");
    expect(classifyCommand("rm file")).toBe("destructive");
    expect(classifyCommand("curl https://x")).toBe("network");
    expect(classifyCommand("pkill node")).toBe("process_management");
    expect(classifyCommand("npm install")).toBe("package_management");
    expect(classifyCommand("systemctl restart nginx")).toBe("system_admin");
    expect(classifyCommand("frobnicate")).toBe("unknown");
    expect(classifyCommand("sed -i s/a/b/ f")).toBe("write");
    expect(classifyCommand("sed s/a/b/ f")).toBe("read_only");
  });

  it("takes the most severe intent across chained segments", () => {
    expect(classifyCommand("ls && rm -rf build")).toBe("destructive");
    expect(classifyCommand("cat f | grep x | wc -l")).toBe("read_only");
    expect(classifyCommand("true; shutdown -h now")).toBe("system_admin");
    expect(classifyCommand("echo hi > out.txt")).toBe("write");
  });

  it("unwraps env assignments, wrappers and absolute paths", () => {
    expect(classifyCommand("FOO=1 BAR='a b' /bin/rm x")).toBe("destructive");
    expect(classifyCommand("sudo -u root rm x")).toBe("destructive");
    expect(classifyCommand("env -u X nice -n 5 timeout -s KILL 10 mv a b")).toBe("write");
    expect(analyzeBashCommand("sudo -u bob ls").segments[0]).toMatchObject({ name: "ls", elevated: true });
  });

  it("recognises read-only package-manager queries", () => {
    expect(classifyCommand("npm ls")).toBe("read_only");
    expect(classifyCommand("pip list")).toBe("read_only");
    expect(classifyCommand("go version")).toBe("read_only");
    expect(classifyCommand("brew install jq")).toBe("package_management");
  });

  it("classifies git subcommands, skipping flag values", () => {
    expect(classifyCommand("git -C /some/path status")).toBe("read_only");
    expect(classifyCommand("git -c core.pager=cat log")).toBe("read_only");
    expect(classifyCommand("git commit -m x")).toBe("write");
    expect(classifyCommand("git branch -D feature")).toBe("write");
    expect(classifyCommand("git stash drop")).toBe("write");
    expect(classifyCommand("git stash list")).toBe("read_only");
    expect(classifyCommand("git reset --hard HEAD~1")).toBe("destructive");
    expect(classifyCommand("git clean -fd")).toBe("destructive");
    expect(classifyCommand("git push --force origin main")).toBe("destructive");
    expect(classifyCommand("git push origin +main")).toBe("destructive");
    expect(classifyCommand("git config user.name")).toBe("read_only");
    expect(classifyCommand("git config user.name bob")).toBe("write");
  });

  it("handles curl/wget output and find side effects", () => {
    expect(classifyCommand("curl -sSL https://x")).toBe("network");
    expect(classifyCommand("curl -o out https://x")).toBe("write");
    expect(classifyCommand("wget https://x")).toBe("write");
    expect(classifyCommand("wget -qO- https://x")).toBe("network");
    expect(classifyCommand("find . -name '*.tmp' -delete")).toBe("destructive");
    expect(classifyCommand("find . -name '*.ts'")).toBe("read_only");
  });
});

describe("hidden command detection", () => {
  it("analyses $(…), backticks and process substitution bodies", () => {
    expect(classifyCommand("echo $(rm -rf x)")).toBe("destructive");
    expect(classifyCommand('echo "result: $(rm x)"')).toBe("destructive");
    expect(classifyCommand("echo `kill 1`")).toBe("process_management");
    expect(classifyCommand("diff <(ls a) <(ls b)")).toBe("read_only");
    expect(classifyCommand("echo $((1 + 2))")).toBe("read_only");
  });

  it("ignores substitution syntax inside single quotes", () => {
    expect(classifyCommand("echo '$(rm -rf /)'")).toBe("read_only");
    expect(analyzeBashCommand("echo '$(rm -rf /)'").destructive).toEqual([]);
  });

  it("descends into sh -c, eval, find -exec and xargs", () => {
    const shc = analyzeBashCommand('bash -lc "cd /tmp && rm -rf cache"');
    expect(shc.intent).toBe("destructive");
    expect(shc.segments.some((s) => s.name === "rm" && s.context === "shell_c")).toBe(true);
    expect(classifyCommand("eval 'chmod 777 f'")).toBe("write");
    expect(analyzeBashCommand("find . -name x -exec rm {} ;").segments.some((s) => s.context === "find_exec" && s.name === "rm")).toBe(true);
    expect(classifyCommand("ls | xargs -n 1 rm")).toBe("destructive");
    expect(analyzeBashCommand("sudo sh -c 'ls'").segments.find((s) => s.context === "shell_c")?.elevated).toBe(true);
  });

  it("describeBashRisks names hidden and destructive operations", () => {
    expect(describeBashRisks("echo $(rm -rf /)")).toEqual(
      expect.arrayContaining([
        expect.stringContaining("destructive: Recursive deletion of '/'"),
        "hidden destructive command 'rm' in substitution",
      ]),
    );
    expect(describeBashRisks("ls -la | grep x")).toEqual([]);
  });
});

describe("redirections", () => {
  it("is quote-aware and ignores fd dups and /dev/null", () => {
    expect(analyzeBashCommand('echo "a > b"').redirections).toEqual([]);
    expect(analyzeBashCommand("ls 2>&1").redirections).toEqual([]);
    expect(analyzeBashCommand("ls >/dev/null 2>&1").redirections).toEqual([]);
    expect(analyzeBashCommand("ls &>/dev/null").redirections).toEqual([]);
    expect(analyzeBashCommand("ls >> log.txt").redirections).toEqual([{ operator: ">>", target: "log.txt" }]);
    expect(analyzeBashCommand("cmd &> all.log").redirections).toEqual([{ operator: "&>", target: "all.log" }]);
  });

  it("flags raw device writes as critical", () => {
    const a = analyzeBashCommand("cat img > /dev/sda");
    expect(a.destructive[0]).toMatchObject({ code: "raw_device_write", severity: "critical" });
  });
});

describe("tokenizeShellWords", () => {
  it("removes quotes and keeps quoted spaces", () => {
    expect(tokenizeShellWords(`git commit -m "hello world" 'x y' a\\ b`)).toEqual(["git", "commit", "-m", "hello world", "x y", "a b"]);
    expect(tokenizeShellWords(`echo ""`)).toEqual(["echo", ""]);
  });
});

describe("validateBashCommand", () => {
  it("read_only mode blocks writes anywhere in the line, allows pure reads", () => {
    expect(validateBashCommand("ls -la && cat f | grep x", { mode: "read_only" }).result).toEqual({ verdict: "allow" });
    expect(validateBashCommand("ls 2>&1 | head", { mode: "read_only" }).result).toEqual({ verdict: "allow" });
    const r = validateBashCommand("ls && rm x", { mode: "read_only" }).result;
    expect(r).toMatchObject({ verdict: "block", code: "read_only_destructive" });
    expect(validateBashCommand("echo $(touch f)", { mode: "read_only" }).result).toMatchObject({
      verdict: "block",
      reason: expect.stringContaining("hidden in substitution"),
    });
    expect(validateBashCommand("echo x > f", { mode: "read_only" }).result).toMatchObject({ code: "read_only_redirection" });
    expect(validateBashCommand("git push", { mode: "read_only" }).result).toMatchObject({ verdict: "block" });
    expect(validateBashCommand("git log --oneline", { mode: "read_only" }).result).toEqual({ verdict: "allow" });
    expect(validateBashCommand("curl https://x", { mode: "read_only" }).result).toEqual({ verdict: "allow" });
  });

  it("workspace_write warns on system paths and writes outside the workspace", () => {
    expect(validateBashCommand("cp a /etc/hosts", { mode: "workspace_write" }).result).toMatchObject({ code: "system_path_write" });
    expect(validateBashCommand("echo x > /etc/motd", { mode: "workspace_write" }).result).toMatchObject({ code: "system_path_write" });
    expect(validateBashCommand("cat /etc/hosts", { mode: "workspace_write" }).result).toEqual({ verdict: "allow" });
    expect(
      validateBashCommand("cp a /home/u/other/b", { mode: "workspace_write", workspace: "/home/u/proj" }).result,
    ).toMatchObject({ code: "outside_workspace_write" });
    expect(
      validateBashCommand("cp a /home/u/proj/sub/b", { mode: "workspace_write", workspace: "/home/u/proj" }).result,
    ).toEqual({ verdict: "allow" });
    expect(
      validateBashCommand("mv a ../../escape", { mode: "workspace_write", workspace: "/home/u/proj" }).result,
    ).toMatchObject({ verdict: "warn", code: "outside_workspace_write" });
  });

  it("destructive warnings apply in every mode, critical first", () => {
    const r = validateBashCommand("rm -rf build && rm -rf /", { mode: "full_access" });
    expect(r.result).toMatchObject({ verdict: "warn", code: "destructive_rm_recursive_broad" });
    expect(validateBashCommand("rm -rf ./dist", { mode: "full_access" }).result).toMatchObject({ code: "destructive_rm_recursive_force" });
    expect(validateBashCommand("rm file.txt", { mode: "full_access" }).result).toEqual({ verdict: "allow" });
    expect(validateBashCommand(":(){ :|:& };:", { mode: "full_access" }).result).toMatchObject({ code: "destructive_fork_bomb" });
    expect(validateBashCommand("mkfs.ext4 /dev/sdb1", { mode: "full_access" }).result).toMatchObject({ code: "destructive_filesystem_format" });
    expect(validateBashCommand("chmod -R 777 .", { mode: "full_access" }).result).toMatchObject({ code: "destructive_chmod_recursive_extreme" });
  });

  it("path validation resolves .. against the workspace and ignores read-only commands", () => {
    const ws = { mode: "full_access" as const, workspace: "/w/proj" };
    expect(validateBashCommand("cp a ../proj/b", ws).result).toEqual({ verdict: "allow" });
    expect(validateBashCommand("cp a ../other/b", ws).result).toMatchObject({ code: "path_traversal" });
    expect(validateBashCommand("cat ../other/b", ws).result).toEqual({ verdict: "allow" });
    expect(validateBashCommand("cp a ~/b", ws).result).toMatchObject({ code: "home_reference" });
    expect(validateBashCommand("cat ~/.bashrc", ws).result).toEqual({ verdict: "allow" });
  });

  it("collects every finding for audit", () => {
    const r = validateBashCommand("rm -rf / > /etc/x", { mode: "workspace_write" });
    expect(r.findings.map((f) => f.code)).toEqual(["system_path_write", "destructive_rm_recursive_broad"]);
  });
});
