import { describe, expect, it, vi } from "vitest";
import {
  autoTitleSession,
  buildTitleMessages,
  buildTitlePrompt,
  cleanGeneratedTitle,
  generateSessionTitle,
  heuristicTitle,
  shouldAutoTitle,
  truncateTitle,
  type SessionTitleStore,
  type TitleCompletion,
} from "./title-generator.js";

function memoryStore(initial: Record<string, string> = {}): SessionTitleStore & { titles: Record<string, string> } {
  const titles = { ...initial };
  return {
    titles,
    getTitle: (id) => titles[id] ?? null,
    setTitle: (id, title) => {
      titles[id] = title;
    },
  };
}

describe("buildTitlePrompt / buildTitleMessages", () => {
  it("matches the user's language by default and pins when configured", () => {
    expect(buildTitlePrompt()).toContain("same language the user is writing in");
    expect(buildTitlePrompt("  French ")).toContain("Write the title in French.");
  });

  it("clips snippets to 500 chars and redacts secrets", () => {
    const secret = "sk-ant-api03-" + "A".repeat(40);
    const msgs = buildTitleMessages(`deploy with key ${secret} ` + "x".repeat(1000), "ok");
    expect(msgs[0]!.role).toBe("system");
    expect(msgs[1]!.content).not.toContain(secret);
    expect(msgs[1]!.content.length).toBeLessThan(600);
    expect(buildTitleMessages("😀".repeat(600), "", { redact: false })[1]!.content).toBe(
      `User: ${"😀".repeat(500)}\n\nAssistant: `,
    );
  });
});

describe("cleanGeneratedTitle", () => {
  it.each([
    ['"Fix Login Bug"', "Fix Login Bug"],
    ["Title: Refactor Auth Flow", "Refactor Auth Flow"],
    ['"Title: Refactor Auth Flow."', "Refactor Auth Flow"],
    ["**Title:** “Debugging Kafka Lag”", "Debugging Kafka Lag"],
    ["# Set Up CI Pipeline!\nextra line", "Set Up CI Pipeline"],
    ["<think>user wants a title</think>\n\nPlan Tokyo Trip", "Plan Tokyo Trip"],
    ["\n\n  Rust   borrow   checker  \n", "Rust borrow checker"],
    ["数据库迁移方案。", "数据库迁移方案"],
  ])("%j → %j", (raw, expected) => {
    expect(cleanGeneratedTitle(raw)).toBe(expected);
  });

  it("returns null for empty / whitespace / quotes-only output", () => {
    expect(cleanGeneratedTitle(null)).toBeNull();
    expect(cleanGeneratedTitle("   ")).toBeNull();
    expect(cleanGeneratedTitle('""')).toBeNull();
    expect(cleanGeneratedTitle("<think>only thoughts</think>")).toBeNull();
  });

  it("caps length at 80 with ellipsis without splitting emoji", () => {
    const long = cleanGeneratedTitle("word ".repeat(40))!;
    expect(long.length).toBeLessThanOrEqual(80);
    expect(long.endsWith("...")).toBe(true);
    const emoji = truncateTitle("👨‍👩‍👧".repeat(10), 5);
    expect(emoji).toBe("👨‍👩‍👧👨‍👩‍👧...");
  });
});

describe("heuristicTitle", () => {
  it("drops greetings, code, references and URLs, keeps first sentence words", () => {
    expect(
      heuristicTitle("Hi, can you fix the flaky reconnect test in @file:src/x.ts? It fails ~1/20 runs."),
    ).toBe("Fix the flaky reconnect test in x.ts");
    expect(heuristicTitle(`review @folder:"src/my dir/" and @file:a/b.ts:3-9 please`)).toBe("Review my dir and b.ts please");
    expect(heuristicTitle("what changed in @diff? summarize")).toBe("What changed in");
    expect(heuristicTitle("```ts\nconst a = 1\n```\nwhy does this crash")).toBe("Why does this crash");
    expect(heuristicTitle("see https://example.com/a/b")).toBe("See");
  });

  it("returns null when nothing usable remains", () => {
    expect(heuristicTitle("")).toBeNull();
    expect(heuristicTitle("hello!")).toBeNull();
  });

  it("does not leak secrets", () => {
    const secret = "ghp_" + "a1B2".repeat(9);
    expect(heuristicTitle(`rotate ${secret} today`)).not.toContain(secret);
  });
});

describe("generateSessionTitle", () => {
  it("uses the model output when usable", async () => {
    const complete = vi.fn<TitleCompletion>(async () => 'Title: "Port Title Generator"');
    const result = await generateSessionTitle("port the title gen", "done", { complete });
    expect(result).toEqual({ title: "Port Title Generator", source: "llm" });
    const req = complete.mock.calls[0]![0];
    expect(req.task).toBe("title_generation");
    expect(req.maxTokens).toBe(500);
    expect(req.temperature).toBe(0.3);
  });

  it("falls back to the heuristic and reports failures", async () => {
    const onFailure = vi.fn();
    const result = await generateSessionTitle("migrate the database to postgres", "sure", {
      complete: async () => {
        throw new Error("402 payment required");
      },
      onFailure: (task, err) => {
        onFailure(task, err);
        throw new Error("callback broke");
      },
    });
    expect(result).toEqual({ title: "Migrate the database to postgres", source: "heuristic" });
    expect(onFailure).toHaveBeenCalledWith("title generation", expect.any(Error));
  });

  it("returns null without fallback when the model yields nothing", async () => {
    expect(
      await generateSessionTitle("x y z", "a", { complete: async () => "  ", heuristicFallback: false }),
    ).toBeNull();
    expect(await generateSessionTitle("x y z", "a", { complete: async () => "" })).toEqual({
      title: "X y z",
      source: "heuristic",
    });
  });

  it("times out and aborts the in-flight completion", async () => {
    vi.useFakeTimers();
    try {
      let signal: AbortSignal | undefined;
      const onFailure = vi.fn();
      const pending = generateSessionTitle("slow model please", "ok", {
        complete: (req) => {
          signal = req.signal;
          return new Promise(() => {});
        },
        timeoutMs: 1000,
        onFailure,
      });
      await vi.advanceTimersByTimeAsync(1000);
      expect(await pending).toEqual({ title: "Slow model please", source: "heuristic" });
      expect(signal?.aborted).toBe(true);
      expect(String(onFailure.mock.calls[0]![1])).toContain("timed out after 1000ms");
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("autoTitleSession", () => {
  const complete: TitleCompletion = async () => "Kafka Consumer Lag";

  it("titles an untitled session and notifies", async () => {
    const store = memoryStore();
    const onTitle = vi.fn();
    const out = await autoTitleSession({
      store,
      sessionId: "s1",
      userMessage: "why is my consumer lagging",
      assistantResponse: "Let's look",
      history: [{ role: "system" }, { role: "user" }, { role: "assistant" }],
      complete,
      onTitle,
    });
    expect(out).toEqual({ status: "titled", title: "Kafka Consumer Lag", source: "llm" });
    expect(store.titles.s1).toBe("Kafka Consumer Lag");
    expect(onTitle).toHaveBeenCalledWith("Kafka Consumer Lag", "llm");
  });

  it("never overwrites an existing title and skips late turns / missing input", async () => {
    const store = memoryStore({ s1: "Mine" });
    const spy = vi.fn(complete);
    expect(
      await autoTitleSession({ store, sessionId: "s1", userMessage: "a", assistantResponse: "b", complete: spy }),
    ).toEqual({ status: "skipped", reason: "already-titled" });
    expect(spy).not.toHaveBeenCalled();
    expect(
      await autoTitleSession({
        store: memoryStore(),
        sessionId: "s2",
        userMessage: "a",
        assistantResponse: "b",
        history: [{ role: "user" }, { role: "user" }, { role: "user" }],
        complete,
      }),
    ).toEqual({ status: "skipped", reason: "not-first-exchange" });
    expect(
      await autoTitleSession({ store: null, sessionId: "s", userMessage: "a", assistantResponse: "b" }),
    ).toEqual({ status: "skipped", reason: "missing-input" });
  });

  it("lets a title set by the user mid-generation win (compare-and-set)", async () => {
    const store = memoryStore();
    const out = await autoTitleSession({
      store,
      sessionId: "s1",
      userMessage: "a question",
      assistantResponse: "an answer",
      complete: async () => {
        store.titles.s1 = "User Picked";
        return "Model Picked";
      },
    });
    expect(out).toEqual({ status: "raced", existing: "User Picked" });
    expect(store.titles.s1).toBe("User Picked");
  });

  it("survives store errors", async () => {
    const out = await autoTitleSession({
      store: {
        getTitle: () => {
          throw new Error("db locked");
        },
        setTitle: () => {},
      },
      sessionId: "s1",
      userMessage: "a",
      assistantResponse: "b",
      complete,
    });
    expect(out).toEqual({ status: "skipped", reason: "store-error" });
  });

  it("shouldAutoTitle allows up to two user turns", () => {
    expect(shouldAutoTitle([])).toBe(true);
    expect(shouldAutoTitle([{ role: "user" }, { role: "assistant" }, { role: "user" }])).toBe(true);
    expect(shouldAutoTitle([{ role: "user" }, { role: "user" }, { role: "user" }])).toBe(false);
  });
});
