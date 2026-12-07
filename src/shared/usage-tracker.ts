/**
 * Token usage + cost accounting.
 *
 * Port of claw-code `rust/crates/runtime/src/usage.rs` (TokenUsage,
 * ModelPricing, UsageTracker, summary lines), extended with:
 *
 * - a current Claude pricing table (first-party API rates, as of
 *   {@link PRICING_AS_OF}) with exact-id, provider-prefix and date-suffix
 *   tolerant matching, plus long-prompt tiers and fast-mode rates;
 * - `normalizeUsage`, which accepts Anthropic (snake_case), OpenAI-compatible
 *   (`prompt_tokens` + `prompt_tokens_details.cached_tokens`) and camelCase
 *   usage objects;
 * - per-model buckets, a cache-efficiency report (hit ratio, net savings
 *   against an uncached baseline), and a cache-break detector that flags a
 *   turn whose cache reads fell to zero after earlier turns of the same model
 *   read from the cache (the signature of a silent prefix invalidator);
 * - an optional cost budget with threshold crossings and a preflight check.
 *
 * Pure and deterministic: no I/O, no clock.
 */

export interface TokenUsage {
  inputTokens: number;
  outputTokens: number;
  cacheCreationInputTokens: number;
  cacheReadInputTokens: number;
}

export const ZERO_USAGE: Readonly<TokenUsage> = Object.freeze({
  inputTokens: 0,
  outputTokens: 0,
  cacheCreationInputTokens: 0,
  cacheReadInputTokens: 0,
});

/** USD per million tokens. */
export interface ModelPricing {
  input: number;
  output: number;
  cacheWrite: number;
  cacheRead: number;
}

export interface PricingEntry {
  /** Canonical model id (or family prefix) this entry prices. */
  id: string;
  pricing: ModelPricing;
  /**
   * Higher rates applied to the whole request when its prompt
   * (input + cache write + cache read) exceeds `thresholdTokens`.
   */
  longPrompt?: { thresholdTokens: number; pricing: ModelPricing };
  /** Rates when the response reports `speed: "fast"`. */
  fast?: ModelPricing;
}

export const PRICING_AS_OF = "2026-11-03";

/** Cache writes (5-minute TTL) cost 1.25× input; reads default to 0.1× input. */
export const CACHE_WRITE_MULTIPLIER = 1.25;
export const CACHE_READ_MULTIPLIER = 0.1;

function rates(input: number, output: number, cacheRead?: number): ModelPricing {
  return {
    input,
    output,
    cacheWrite: round6(input * CACHE_WRITE_MULTIPLIER),
    cacheRead: cacheRead ?? round6(input * CACHE_READ_MULTIPLIER),
  };
}

/**
 * First-party Anthropic API rates. Bedrock / Vertex bill separately; pass
 * overrides to {@link resolveModelPricing} for those.
 */
export const CLAUDE_PRICING: readonly PricingEntry[] = [
  { id: "claude-fable-5-2", pricing: rates(8, 40, 0.2), fast: rates(16, 80, 0.4) },
  { id: "claude-mythos-5-2", pricing: rates(8, 40, 0.2), fast: rates(16, 80, 0.4) },
  { id: "claude-fable-5-1", pricing: rates(10, 50) },
  { id: "claude-mythos-5-1", pricing: rates(10, 50) },
  { id: "claude-fable-5", pricing: rates(10, 50) },
  { id: "claude-opus-5-5", pricing: rates(4, 20, 0.2), fast: rates(8, 40, 0.4) },
  { id: "claude-opus-5", pricing: rates(5, 25), fast: rates(10, 50) },
  { id: "claude-opus-4-8", pricing: rates(5, 25) },
  { id: "claude-opus-4-7", pricing: rates(5, 25) },
  { id: "claude-opus-4-6", pricing: rates(5, 25) },
  { id: "claude-opus-4-5", pricing: rates(5, 25) },
  { id: "claude-opus-4-1", pricing: rates(15, 75) },
  { id: "claude-opus-4", pricing: rates(15, 75) },
  { id: "claude-sonnet-5-5", pricing: rates(2, 10, 0.1) },
  { id: "claude-sonnet-5", pricing: rates(2, 10) },
  { id: "claude-sonnet-4-6", pricing: rates(3, 15) },
  { id: "claude-sonnet-4-5", pricing: rates(3, 15) },
  { id: "claude-sonnet-4", pricing: rates(3, 15) },
  {
    id: "claude-haiku-5-5",
    pricing: rates(0.1, 0.5),
    longPrompt: { thresholdTokens: 100_000, pricing: rates(0.5, 2.5) },
  },
  { id: "claude-haiku-4-5", pricing: rates(1, 5) },
];

/** Used for unknown models (flagged `estimated`). Current Opus rates. */
export const DEFAULT_PRICING: ModelPricing = rates(4, 20, 0.2);

export interface ResolvedPricing {
  entry: PricingEntry;
  /** Table id that matched, or null when the default was used. */
  matched: string | null;
  estimated: boolean;
}

/**
 * Normalize a model id: lowercase, drop provider prefixes
 * (`anthropic.`, `us.anthropic.`, `global.anthropic.`, `anthropic/`),
 * `@date` / `-YYYYMMDD` snapshot suffixes, `-v1:0` and `-fast` suffixes.
 */
export function normalizeModelId(model: string): string {
  let id = model.trim().toLowerCase();
  id = id.replace(/^(?:[a-z]{2,6}\.)?anthropic[./]/, "");
  id = id.replace(/@\d{8}$/, "");
  id = id.replace(/-v\d+(?::\d+)?$/, "");
  id = id.replace(/-\d{8}$/, "");
  id = id.replace(/-fast$/, "");
  return id;
}

/**
 * Exact match first, then the longest table id that is a `-`-delimited prefix
 * of the normalized model (so `claude-opus-4-1-20250805` → `claude-opus-4-1`,
 * never `claude-opus-4`). Overrides are consulted before the built-in table.
 */
export function resolveModelPricing(
  model: string | null | undefined,
  overrides: readonly PricingEntry[] = [],
): ResolvedPricing {
  if (model) {
    const id = normalizeModelId(model);
    for (const table of [overrides, CLAUDE_PRICING]) {
      const exact = table.find((e) => normalizeModelId(e.id) === id);
      if (exact) return { entry: exact, matched: exact.id, estimated: false };
      let best: PricingEntry | null = null;
      for (const e of table) {
        const eid = normalizeModelId(e.id);
        if (id.startsWith(`${eid}-`) && (!best || eid.length > normalizeModelId(best.id).length)) {
          best = e;
        }
      }
      if (best) return { entry: best, matched: best.id, estimated: false };
    }
  }
  return { entry: { id: "default", pricing: DEFAULT_PRICING }, matched: null, estimated: true };
}

export interface CostBreakdown {
  inputUsd: number;
  outputUsd: number;
  cacheWriteUsd: number;
  cacheReadUsd: number;
  totalUsd: number;
}

export function totalTokens(u: TokenUsage): number {
  return u.inputTokens + u.outputTokens + u.cacheCreationInputTokens + u.cacheReadInputTokens;
}

export function promptTokens(u: TokenUsage): number {
  return u.inputTokens + u.cacheCreationInputTokens + u.cacheReadInputTokens;
}

/** Pick the rates for one request: fast > long-prompt tier > base. */
export function ratesFor(entry: PricingEntry, usage: TokenUsage, speed?: string | null): ModelPricing {
  if (speed === "fast" && entry.fast) return entry.fast;
  if (entry.longPrompt && promptTokens(usage) > entry.longPrompt.thresholdTokens) {
    return entry.longPrompt.pricing;
  }
  return entry.pricing;
}

export function estimateCost(usage: TokenUsage, pricing: ModelPricing): CostBreakdown {
  const per = (tokens: number, usdPerMillion: number) => (tokens / 1_000_000) * usdPerMillion;
  const inputUsd = per(usage.inputTokens, pricing.input);
  const outputUsd = per(usage.outputTokens, pricing.output);
  const cacheWriteUsd = per(usage.cacheCreationInputTokens, pricing.cacheWrite);
  const cacheReadUsd = per(usage.cacheReadInputTokens, pricing.cacheRead);
  return {
    inputUsd,
    outputUsd,
    cacheWriteUsd,
    cacheReadUsd,
    totalUsd: inputUsd + outputUsd + cacheWriteUsd + cacheReadUsd,
  };
}

export function formatUsd(amount: number): string {
  return `$${amount.toFixed(4)}`;
}

function num(v: unknown): number {
  return typeof v === "number" && Number.isFinite(v) && v > 0 ? Math.floor(v) : 0;
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

/**
 * Accepts Anthropic (`input_tokens`, `cache_read_input_tokens`, …),
 * OpenAI-compatible (`prompt_tokens` includes cached tokens, reported in
 * `prompt_tokens_details.cached_tokens`) and camelCase shapes. Returns null
 * when nothing recognizable is present. Negative / non-finite values → 0.
 */
export function normalizeUsage(raw: unknown): TokenUsage | null {
  if (!isRecord(raw)) return null;
  if ("inputTokens" in raw || "outputTokens" in raw) {
    return {
      inputTokens: num(raw.inputTokens),
      outputTokens: num(raw.outputTokens),
      cacheCreationInputTokens: num(raw.cacheCreationInputTokens),
      cacheReadInputTokens: num(raw.cacheReadInputTokens),
    };
  }
  if ("input_tokens" in raw || "output_tokens" in raw) {
    return {
      inputTokens: num(raw.input_tokens),
      outputTokens: num(raw.output_tokens),
      cacheCreationInputTokens: num(raw.cache_creation_input_tokens),
      cacheReadInputTokens: num(raw.cache_read_input_tokens),
    };
  }
  if ("prompt_tokens" in raw || "completion_tokens" in raw) {
    const details = isRecord(raw.prompt_tokens_details) ? raw.prompt_tokens_details : {};
    const prompt = num(raw.prompt_tokens);
    const cached = Math.min(num(details.cached_tokens), prompt);
    return {
      inputTokens: prompt - cached,
      outputTokens: num(raw.completion_tokens),
      cacheCreationInputTokens: 0,
      cacheReadInputTokens: cached,
    };
  }
  return null;
}

export function addUsage(a: TokenUsage, b: TokenUsage): TokenUsage {
  return {
    inputTokens: a.inputTokens + b.inputTokens,
    outputTokens: a.outputTokens + b.outputTokens,
    cacheCreationInputTokens: a.cacheCreationInputTokens + b.cacheCreationInputTokens,
    cacheReadInputTokens: a.cacheReadInputTokens + b.cacheReadInputTokens,
  };
}

export interface CacheReport {
  /** cacheRead / prompt tokens (0 when no prompt tokens). */
  hitRatio: number;
  /** What the cached + cache-written tokens would have cost as plain input. */
  uncachedBaselineUsd: number;
  /** Actual spend on cache reads + writes. */
  cachedSpendUsd: number;
  /** baseline − actual; negative when writes were never repaid by reads. */
  netSavingsUsd: number;
}

export interface CacheBreak {
  turn: number;
  model: string;
  /** Cache-read tokens on the most recent earlier turn of this model that read the cache. */
  previousCacheRead: number;
  /** Prompt tokens of the breaking turn (all re-billed as input or writes). */
  promptTokens: number;
}

export interface BudgetOptions {
  limitUsd: number;
  /** Fractions of the limit that emit a warning once crossed (default 0.5, 0.8). */
  warnAt?: readonly number[];
}

export type BudgetEvent =
  | { kind: "warn"; fraction: number; spentUsd: number; limitUsd: number }
  | { kind: "exceeded"; spentUsd: number; limitUsd: number };

export interface RecordOptions {
  model?: string | null;
  /** `usage.speed` from the response; "fast" selects fast-mode rates. */
  speed?: string | null;
}

export interface TurnRecord {
  turn: number;
  model: string | null;
  usage: TokenUsage;
  cost: CostBreakdown;
  estimatedPricing: boolean;
  cacheBreak: CacheBreak | null;
  budgetEvents: BudgetEvent[];
}

export interface ModelBucket {
  model: string;
  turns: number;
  usage: TokenUsage;
  costUsd: number;
  cache: CacheReport;
  estimatedPricing: boolean;
}

export interface UsageTrackerOptions {
  pricingOverrides?: readonly PricingEntry[];
  budget?: BudgetOptions;
  /**
   * A cache break is reported only when the breaking turn's prompt is at
   * least this large (default 1024) — tiny prompts never cache anyway.
   */
  minCacheBreakPromptTokens?: number;
}

interface BucketState {
  turns: number;
  usage: TokenUsage;
  costUsd: number;
  cachedSpendUsd: number;
  uncachedBaselineUsd: number;
  estimated: boolean;
  lastCacheRead: number;
}

const UNKNOWN_MODEL = "(unknown)";

/** Aggregates usage across a session. Mirrors claw-code's `UsageTracker`. */
export class UsageTracker {
  private latest: TokenUsage = { ...ZERO_USAGE };
  private cumulative: TokenUsage = { ...ZERO_USAGE };
  private turnCount = 0;
  private spentUsd = 0;
  private readonly buckets = new Map<string, BucketState>();
  private readonly breaks: CacheBreak[] = [];
  private readonly firedWarnings = new Set<number>();
  private exceededFired = false;
  private readonly overrides: readonly PricingEntry[];
  private readonly budget: BudgetOptions | null;
  private readonly minBreakPrompt: number;

  constructor(options: UsageTrackerOptions = {}) {
    this.overrides = options.pricingOverrides ?? [];
    if (options.budget) {
      if (!(options.budget.limitUsd > 0)) throw new RangeError("budget.limitUsd must be > 0");
      this.budget = options.budget;
    } else {
      this.budget = null;
    }
    this.minBreakPrompt = options.minCacheBreakPromptTokens ?? 1024;
  }

  /** Rebuild from transcript entries (claw-code `from_session`). Entries without usage are skipped. */
  static fromEntries(
    entries: Iterable<{ usage?: unknown; model?: string | null; speed?: string | null }>,
    options?: UsageTrackerOptions,
  ): UsageTracker {
    const tracker = new UsageTracker(options);
    for (const entry of entries) {
      const usage = normalizeUsage(entry.usage);
      if (usage) tracker.record(usage, { model: entry.model, speed: entry.speed });
    }
    return tracker;
  }

  record(rawUsage: TokenUsage | unknown, options: RecordOptions = {}): TurnRecord {
    const usage = normalizeUsage(rawUsage) ?? { ...ZERO_USAGE };
    const model = options.model ?? null;
    const resolved = resolveModelPricing(model, this.overrides);
    const pricing = ratesFor(resolved.entry, usage, options.speed);
    const cost = estimateCost(usage, pricing);

    this.turnCount += 1;
    this.latest = usage;
    this.cumulative = addUsage(this.cumulative, usage);
    this.spentUsd += cost.totalUsd;

    const key = model ?? UNKNOWN_MODEL;
    const bucket = this.buckets.get(key) ?? {
      turns: 0,
      usage: { ...ZERO_USAGE },
      costUsd: 0,
      cachedSpendUsd: 0,
      uncachedBaselineUsd: 0,
      estimated: resolved.estimated,
      lastCacheRead: 0,
    };

    let cacheBreak: CacheBreak | null = null;
    const prompt = promptTokens(usage);
    if (
      bucket.lastCacheRead > 0 &&
      usage.cacheReadInputTokens === 0 &&
      prompt >= this.minBreakPrompt
    ) {
      cacheBreak = {
        turn: this.turnCount,
        model: key,
        previousCacheRead: bucket.lastCacheRead,
        promptTokens: prompt,
      };
      this.breaks.push(cacheBreak);
    }
    if (usage.cacheReadInputTokens > 0) bucket.lastCacheRead = usage.cacheReadInputTokens;

    bucket.turns += 1;
    bucket.usage = addUsage(bucket.usage, usage);
    bucket.costUsd += cost.totalUsd;
    bucket.cachedSpendUsd += cost.cacheReadUsd + cost.cacheWriteUsd;
    bucket.uncachedBaselineUsd +=
      ((usage.cacheReadInputTokens + usage.cacheCreationInputTokens) / 1_000_000) * pricing.input;
    this.buckets.set(key, bucket);

    return {
      turn: this.turnCount,
      model,
      usage,
      cost,
      estimatedPricing: resolved.estimated,
      cacheBreak,
      budgetEvents: this.checkBudget(),
    };
  }

  private checkBudget(): BudgetEvent[] {
    if (!this.budget) return [];
    const { limitUsd } = this.budget;
    const events: BudgetEvent[] = [];
    const fractions = [...(this.budget.warnAt ?? [0.5, 0.8])].sort((a, b) => a - b);
    for (const fraction of fractions) {
      if (fraction >= 1 || this.firedWarnings.has(fraction)) continue;
      if (this.spentUsd >= limitUsd * fraction) {
        this.firedWarnings.add(fraction);
        events.push({ kind: "warn", fraction, spentUsd: this.spentUsd, limitUsd });
      }
    }
    if (!this.exceededFired && this.spentUsd > limitUsd) {
      this.exceededFired = true;
      events.push({ kind: "exceeded", spentUsd: this.spentUsd, limitUsd });
    }
    return events;
  }

  /**
   * Preflight: would a request expected to cost `estimatedUsd` push spend past
   * the budget? Always false without a budget.
   */
  wouldExceed(estimatedUsd: number): boolean {
    return this.budget !== null && this.spentUsd + Math.max(0, estimatedUsd) > this.budget.limitUsd;
  }

  remainingUsd(): number | null {
    return this.budget ? Math.max(0, this.budget.limitUsd - this.spentUsd) : null;
  }

  currentTurnUsage(): TokenUsage {
    return { ...this.latest };
  }

  cumulativeUsage(): TokenUsage {
    return { ...this.cumulative };
  }

  turns(): number {
    return this.turnCount;
  }

  totalCostUsd(): number {
    return this.spentUsd;
  }

  cacheBreaks(): CacheBreak[] {
    return this.breaks.map((b) => ({ ...b }));
  }

  byModel(): ModelBucket[] {
    return [...this.buckets.entries()]
      .map(([model, b]) => ({
        model,
        turns: b.turns,
        usage: { ...b.usage },
        costUsd: b.costUsd,
        cache: cacheReport(b),
        estimatedPricing: b.estimated,
      }))
      .sort((a, b) => b.costUsd - a.costUsd || a.model.localeCompare(b.model));
  }

  cacheReport(): CacheReport {
    let cachedSpendUsd = 0;
    let uncachedBaselineUsd = 0;
    for (const b of this.buckets.values()) {
      cachedSpendUsd += b.cachedSpendUsd;
      uncachedBaselineUsd += b.uncachedBaselineUsd;
    }
    return {
      hitRatio: ratio(this.cumulative.cacheReadInputTokens, promptTokens(this.cumulative)),
      uncachedBaselineUsd,
      cachedSpendUsd,
      netSavingsUsd: uncachedBaselineUsd - cachedSpendUsd,
    };
  }

  /** claw-code style summary lines, one per model plus a total line. */
  summaryLines(label = "usage"): string[] {
    const c = this.cumulative;
    const cache = this.cacheReport();
    const lines = [
      `${label}: turns=${this.turnCount} total_tokens=${totalTokens(c)} input=${c.inputTokens} output=${c.outputTokens} cache_write=${c.cacheCreationInputTokens} cache_read=${c.cacheReadInputTokens} estimated_cost=${formatUsd(this.spentUsd)}`,
      `  cache: hit_ratio=${(cache.hitRatio * 100).toFixed(1)}% net_savings=${formatUsd(cache.netSavingsUsd)}${this.breaks.length ? ` breaks=${this.breaks.length}` : ""}`,
    ];
    for (const b of this.byModel()) {
      lines.push(
        `  model=${b.model} turns=${b.turns} cost=${formatUsd(b.costUsd)}${b.estimatedPricing ? " pricing=estimated-default" : ""}`,
      );
    }
    if (this.budget) {
      lines.push(`  budget: spent=${formatUsd(this.spentUsd)} limit=${formatUsd(this.budget.limitUsd)}`);
    }
    return lines;
  }
}

function cacheReport(b: BucketState): CacheReport {
  return {
    hitRatio: ratio(b.usage.cacheReadInputTokens, promptTokens(b.usage)),
    uncachedBaselineUsd: b.uncachedBaselineUsd,
    cachedSpendUsd: b.cachedSpendUsd,
    netSavingsUsd: b.uncachedBaselineUsd - b.cachedSpendUsd,
  };
}

function ratio(a: number, b: number): number {
  return b > 0 ? a / b : 0;
}

function round6(n: number): number {
  return Math.round(n * 1e6) / 1e6;
}
