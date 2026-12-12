# bee-agent roadmap

Prioritized backlog for the self-evolution engine. Checked items are done;
unchecked items are queued. Keep this richer than you found it each run.

## Foundations / DX
- [x] Declare build + test tooling in `package.json` and add a `test` script
      (2026-06-22) — nothing could build/test before this.
- [x] Make config loading hermetic in tests via an injectable `configHome`
      (2026-06-22).
- [x] **Eliminate background-task test flakiness** (2026-07-25, run 9) — the
      suite was non-deterministic (1–4/174 random failures) because
      `startBackgroundTask` spawned real subprocesses whose async state/output
      writes raced assertions. Threaded `backgroundTaskSpawnProcess` /
      `backgroundTaskIsProcessRunning` through `OperatorCliAppOptions` and
      injected no-op spawn stubs into all background-task tests. Now 10/10
      consecutive green. Restores the engine's verification gate.
- [ ] **Flake sentinel in the pre-push self-check**: run `vitest run` twice each
      cycle and only treat the suite as green if *both* pass — a single lucky run
      must not gate a push (the exact failure mode run 9 fixed).
- [ ] **Fix `gateway-transport.test.ts` reconnect-replay flake** (~1/20 runs):
      "replays only missed events after reconnect cursor and reports healthy
      status after pong" fails with `expected first event timestamp` —
      likely wall-clock/ordering race; inject a clock. Seen run 28.
- [ ] **Test-spawn lint**: flag `startBackgroundTask` / real `spawn` in `*.test.ts`
      that don't inject a spawn stub, so subprocess-race flakiness can't return.
- [ ] **Pay down typecheck debt** (surfaced by the `typecheck` script). Full
      `tsc --noEmit` count was **397** on 2026-06-22; now **69**. 🎯 ALL source
      (`src/**` non-test) files typecheck clean since run 7; remaining 69 errors
      are entirely in test files (runs 8–9 cleared 160 by extending the result
      map to ~54 RPC methods). Fix per file, no mass-rewrite:
  - [x] `src/capture/` (trajectory-store.ts, replay-service.ts) — DONE run 2.
  - [x] `src/index.ts` (6) — DONE run 3 (barrel alias for cross-module dupes).
  - [x] `src/cli/config.ts` (6) — DONE run 3 (`resolveMergedConfig` helper).
  - [x] `src/control-plane/server.ts` (4) — DONE run 4.
  - [x] `src/orchestrator/operator-runtime.ts` (4 + cascade) — DONE run 4.
  - [x] `src/cli/app.ts` (63 → 0) — DONE run 7. Runs 5–6 built the typed
    `handle()` result map (cron, pairing, monitors, tasks.stop, direct-builder
    sessions); run 7 mapped the composed `sessions.platformControl`
    (`SessionPlatformControlResult`) + `sessions.remoteControl` (refreshed
    status), fixed a real delivery-target bug (`formatDeliveryTargetLabel` covers
    `browser-push`, not just local/webhook), and loosened the status-line
    controller's `stdout` to `NodeJS.WritableStream`.
  - [ ] Map-coverage test: assert every `case "x.y":` in `handle`'s switch has a
    `ControlPlaneResultMap` entry or is explicitly allow-listed as `unknown`, so
    new untyped RPC methods are caught instead of silently `unknown`.
- [ ] Typed client facade `createControlPlaneClient(server)`: one method per
    mapped RPC with inferred params/results, so call sites read
    `client.cronList()` and unmapped methods are a compile error, not `unknown`.
  - [~] Test files: `server.test.ts` (234→62), `app.test.ts` (41→1),
    `gateway-transport.test.ts` (4), `session-stream.test.ts` (1),
    `status-line.test.ts` (1). Most cleared by extending the result map (runs
    5–9; ~54 methods mapped). Remaining ~69:
    - [ ] Composed-return methods still `unknown`: `notifications.send`,
      `push.subscriptions.delete`, `push.test`. Extract their inline `ok({...})`
      shapes into exported named types and map them.
    - [ ] Test-only: `.result` accessed on `ControlPlaneResponse<T>` unions
      without an `if (response.ok)` guard — add the guard (or an `expectOk`
      helper) before access.
    - [ ] Stray test typings: `gateway-transport.test.ts` (4),
      `session-stream.test.ts` (1), `status-line.test.ts` (1), `app.test.ts` (1).
- [ ] Add a `verify` npm script (`typecheck && build && test`) and have the
      engine run it as a pre-push self-check each cycle.
- [x] Interim **source-only typecheck gate** — DONE run 7. `tsconfig.src.json`
      (excludes `**/*.test.ts`) + `typecheck:src` script; passes (exit 0). Next:
      have the engine run it as a per-run pre-push self-check.
- [ ] Add a minimal CI workflow mirroring `verify` for human-opened PRs.

## Capability parity (audit reference agents → port gaps)
- [x] **OSV package-malware pre-flight** (run 74) — `OsvMalwareChecker` +
      `extractPackagesFromShell`.
- [x] **Wire the malware pre-flight into execution** (run 76) —
      `runOperatorPreToolUseHooks({ malwareScanner })` scans the hook-rewritten
      command after hooks run; `security.osvCheck: off | fail-open |
      fail-closed` (default fail-open, booleans accepted) via
      `applyOsvCheckMode`; one lazily created shared `OsvMalwareChecker` per
      runtime (`getMalwareScanner`, injectable `malwareScanner` option);
      blocks publish `security.malware-blocked`. Scanner crashes follow the
      mode instead of throwing.
- [ ] Run the OSV pre-flight on MCP/plugin server launch specs
      (`checker.checkCommand(command, args)`) once bee-agent spawns MCP servers.
- [x] **Malware-block approval escape hatch** (run 78) — `security.osvCheck:
      fail-ask`: unverifiable packages → `request-approval` (metadata
      `uncheckedPackages`), `MAL-*` stays a hard deny; approved reruns write
      `OsvOverrideLedger` (`ecosystem:name@version`, 24h TTL) so the package
      is not re-asked; `security.malware-override` event.
- [x] **Override provenance in OSV re-checks** (run 84) — ledger entries carry
      `grantedAt` + bounded `uses[] {sessionId, command, at}`; a `MAL-*`
      verdict revokes the matching pinned/unpinned override
      (`gate.revokedOverrides`) and the runtime publishes
      `security.malware-override-revoked { reason: "confirmed-malware", overrides }`.
- [ ] **Transcript audit flags for revoked overrides** (follow-up, run 84):
      append a system note to each session in `revokedOverrides[].uses`
      ("command X ran under an override for a package now confirmed malware")
      and surface it in `sessions.get`.
- [x] Persist `OsvOverrideLedger` (run 84) — `<rootDir>/osv-overrides.json`
      (atomic, 0600; expired/malformed entries dropped on load, corrupt file →
      empty) + `security.osv.overrides.list` / `.revoke { key | all, revokedBy }`
      RPCs (operator revokes publish `reason: "operator"`).
- [ ] **Override re-verification sweep** (new idea, run 84): a cron-style job
      that re-queries OSV for every live override once the network is back
      (`checkPackagesBatched`), auto-revoking confirmed malware and *retiring*
      overrides whose package now verifies clean (the override is no longer
      needed), so the ledger trends to empty instead of waiting for TTL.
- [x] **Lockfile-diff malware scan** (run 80) — `shared/lockfile-scan.ts`:
      dependency-free parsers for package-lock v1/v2/v3 + npm-shrinkwrap,
      pnpm-lock v5/v6/v9, yarn.lock classic/berry, uv.lock, poetry.lock and
      pinned requirements.txt; `snapshotLockfiles` → `diffLockfiles` (newly
      locked exact versions only) → `OsvMalwareChecker.checkPackagesBatched`
      (`/v1/querybatch` ≤1000/chunk, per-package refine only on hits, so a
      GHSA aliasing `MAL-*` is still caught; failed chunk → per-package
      fallback). Runtime: `authorizeCommandExecution` baselines the cwd for
      lockfile-mutating commands; `runPostCommandHooks` scans the delta and
      reports malware as a `<osv-lockfile-scan>` PostCommand result plus a
      `security.lockfile-malware` event.
- [ ] **Lockfile scan follow-ups**: follow `cd dir && npm i` (baseline the
      target dir, not just cwd); walk up to the workspace root for monorepo
      lockfiles; `security.lockfile.scan { cwd, full }` RPC for an on-demand
      full audit; optional `security.lockfileCheck: quarantine` mode that
      `git checkout`s the lockfile + removes `node_modules/<pkg>` for a
      malware hit (needs approval).
- [ ] **Install-time sandbox** (new idea, run 80): run lockfile-mutating
      commands with `--ignore-scripts` / `PIP_NO_BUILD_ISOLATION`-style
      hardening first, OSV-scan the resulting lockfile delta, and only then
      re-run lifecycle scripts for the clean set — so a malicious
      `postinstall` never executes even once. The post-install scan alone
      reports malware *after* its install script already ran.
- [x] **Subprocess credential scrub** (run 82, hermes `_sanitize_subprocess_env`
      + `env_passthrough` port) — `shared/subprocess-env.ts`; background tasks
      and training jobs no longer inherit provider keys; `security.subprocessEnv:
      inherit | providers | strict` + passthrough; `BEE_FORCE_` explicit bypass;
      `security.subprocess-env-scrubbed` event.
- [ ] **Subprocess scrub follow-ups**: wire `EnvPassthroughRegistry` to skill
      manifests (`requiredEnv` frontmatter registers on skill load, cleared on
      session reset); apply the scrub to MCP/plugin server launches once they
      exist; a `security.subprocessEnv.preview` RPC listing which names a launch
      would remove.
- [ ] **Canary credentials** (new idea, run 82): in `strict` mode, substitute
      per-task canary values for scrubbed provider keys and alert
      (`security.canary-tripped`) when a canary shows up in outbound requests
      (url-safety / egress) or tool output — shows which task tried to exfiltrate.
- [ ] Build a "capability inventory" generator: enumerate bee-agent's exported
      RPC/tool surface (`src/index.ts`) and diff it against `openclaw`,
      `hermes-agent`, `claw-code`, `claude-code` to make parity gaps explicit and
      trackable instead of rediscovered each run.
- [ ] Audit `openclaw` for control-plane/transport features bee-agent lacks.
- [~] Audit `hermes-agent` (largest reference tree) for orchestration/tooling
      gaps. Run 18 ported `agent/redact.py` → `src/shared/redact.ts`. Run 19
      ported `error_classifier.py` + `retry_utils.py`. Next candidates in
      `hermes-agent/agent/`: `context_compressor.py`. Run 20 ported
      `tool_guardrails.py` + `iteration_budget.py`. Run 22 ported `file_safety.py`.
      Run 25 ported `rate_limit_tracker.py`. Run 28 ported `think_scrubber.py`. Run 29 ported `prompt_caching.py`.
      Run 74 ported `tools/osv_check.py` → `src/shared/package-malware.ts`
      (OSV `MAL-*` pre-flight for every npx/uvx/pip/npm-install launch in a
      shell command).
      Run 32 ported `subdirectory_hints.py` + `tools/threat_patterns.py`.
      Run 34 ported `message_sanitization.py`. Run 40 ported `markdown_tables.py`.
      Run 43 ported `context_references.py`.
      Run 45 ported `title_generator.py` (`tool_result_classification.py`
      was already covered by `fileMutationResultLanded` in tool-guardrails).
      Run 57 ported `context_compressor.py` (see below).
      Next candidates: `insights.py`,
      `manual_compression_feedback.py`. Run 47 ported `tools/fuzzy_match.py`;
      further `tools/` candidates: `patch_parser.py` (V4A patches, DONE run 52),
      `url_safety.py` (SSRF guard, DONE run 50), `ansi_strip.py`,
      `tool_result_storage.py` (DONE run 61), `schema_sanitizer.py` (DONE run 64).
      Run 72 ported `tools/file_state.py` → `shared/file-state.ts`.
- [x] **Context compaction** (`shared/context-compressor.ts`) — run 57.
      Port of hermes `context_compressor.py`: tool-output pruning pre-pass
      (dedupe, one-liners, JSON-safe arg shrinking, screenshot strip),
      decaying head + token-budget tail that never splits tool groups and
      keeps the last user ask / visible reply, structured historical-handoff
      prompt with iterative updates + rehydration, alternation-safe
      placement (or merge), deterministic fallback, auth-abort, cooldown,
      anti-thrashing. Added: injected summarizer, typed `CompressionResult`,
      re-redaction of summarizer output, `## Preserved Anchors` coverage
      check for tool-touched files the summary forgot.
- [x] **Tool-result persistence** (`shared/tool-result-storage.ts`) — run 61.
      Port of hermes `tool_result_storage.py` + `budget_config.py`: per-result
      persist-with-preview, per-turn aggregate budget, context-scaled budget,
      pinned read tools; head+tail preview, safe ids, dedupe sink, retention.
- [ ] Wire tool-result persistence into the tool loop (when one exists) and
      `file.*`/background-task output: `FileToolResultSink` under
      `<stateDir>/<session>/tool-results`, `budgetForContextWindow(model
      window)`, `enforceTurnBudget` after each assistant turn's tool results,
      `pruneToolResultDir` on session close / daily cron; let `file.read`
      read the sink dir even when it sits outside the workspace root.
- [x] **Tool-schema sanitizer** (`shared/schema-sanitizer.ts`) — run 64.
      Port of hermes `schema_sanitizer.py` with a schema-aware walker (no
      more mangled `default`/`const` literals), OpenAI/Responses/Anthropic
      formats, typed `SchemaFix` reports, and `classifySchemaRejection` +
      `recoverToolSchemas` for one-shot reactive retries.
- [x] **Cross-session file state guard** (`shared/file-state.ts`) — run 72.
      Port of hermes `tools/file_state.py`: sibling-write attribution on
      stale refusals, per-path async locks around edit/patch (fixes a
      cross-session lost-update race), `file.conflicts` RPC.
- [ ] **Subagent change digest**: on delegation completion, use
      `FileStateRegistry.writesSince(parent, start, knownReads(parent))` to
      append "files you read that the subagent changed" (+ diff stats from
      `file.history`) to the delegation result, so the parent re-reads
      exactly those.
- [ ] Lock `file.undo`/`file.redo` paths too (resolve the target entries
      first, then `withPathLocks`); today undo only notes its writes.
- [ ] Wire `sanitizeToolSchemas` into every outbound tool list (MCP
      ingestion, plugin tools, the Anthropic proxy) and `recoverToolSchemas`
      into the provider retry path: on a 400 classified as a schema
      rejection, retry once with the recovered tools, never twice.
- [x] **Token usage + cost accounting** (`shared/usage-tracker.ts`) — run 66.
      Port of claw-code `runtime/src/usage.rs` with a current Claude pricing
      table (as of 2026-11-03; fast-mode and Haiku 5.5 long-prompt tiers,
      Bedrock/Vertex id normalization), Anthropic/OpenAI/camelCase usage
      normalization, per-model buckets, cache hit ratio + net savings, a
      cache-break detector, and a USD budget with warn/exceeded events.
- [ ] Wire `UsageTracker` into `forwardAnthropicMessagesRequest` / the
      orchestrator turn loop (one tracker per session, persisted next to the
      transcript), expose `usage.summary` RPC and a status-line segment
      (`$0.42 · cache 81%`), and surface `cacheBreak` events as warnings.
- [x] **Credential pool** (`shared/credential-pool.ts`) — run 68. Port of
      hermes `credential_pool.py` core: multi-key rotation, 401/429 cooldowns,
      provider reset parsing, terminal-OAuth DEAD state, four strategies, soft
      leases, 0600 file store, `runWithCredential`, `nextRecoveryAt`, redacted
      `describe()`, numbered env seeding.
- [ ] Wire `CredentialPool` into `forwardAnthropicMessagesRequest` and the
      anthropic client (`runWithCredential` around each request, pool seeded
      from `ANTHROPIC_API_KEY[_N]`), plus `credentials.list/add/remove/reset`
      RPCs that return `describe()` only.
- [x] **Recovery recipes** (`shared/recovery-recipes.ts`) — run 70. Port
      of claw-code `recovery_recipes.rs`: per-scenario recipes, bounded
      attempts then escalation, ledger + events, injected executors,
      decaying budget, concurrent-attempt coalescing, classifier bridge.
- [ ] Wire `RecoveryEngine.attemptForError` into the provider retry path
      (executors: `rotate_credential` → `CredentialPool`, `compress_context`
      → `ContextCompressor`, `sanitize_tool_schemas` → `recoverToolSchemas`,
      `retry_after` → pacing sleep) and expose `recovery.status` RPC
      returning `ledgerEntries()`; publish `escalated` events on the session
      stream.
- [ ] **Recovery effectiveness scoring**: persist ledger outcomes per
      (scenario, step, provider/model), keep a rolling success rate per step,
      auto-demote steps below a floor and alert "recipe no longer works".
- [ ] **Recovery-aware scheduling**: on `CredentialPoolExhaustedError`, park
      cron/orchestrator jobs until `retryAt` + jitter and announce it on the
      session stream, rather than failing them. Feed `RateLimitTracker`
      headers so a key whose remaining requests hit 0 is marked exhausted
      (with the header's reset time) *before* it returns 429.
- [ ] **Cache-break root-causing**: when `UsageTracker` reports a
      `cacheBreak`, diff the request prefix (tools → system → messages) the
      break turn sent against the previous turn's, using stored sha256 per
      block, and name the first changed block ("system[0] changed: contains a
      timestamp", "tool list order changed"). Turns a cost alarm into a fix.
- [ ] **Budget-aware model downshift**: when `wouldExceed(estimate)` is
      true for the next request, let policy pick a cheaper model or lower
      effort for subagent work instead of failing, logged as a decision.
- [ ] **Schema capability probes**: on first contact with a
      (provider, model) endpoint, send a 1-token canary request whose tool
      uses each risky construct (nullable union, `$ref`+`default`,
      `pattern`, slash enum, top-level `allOf`). Store the rejected
      constructs in a per-endpoint profile and sanitize only those, so
      cloud models keep rich schemas and local backends never fail the
      first real request.
- [x] **Persisted-output aware compaction** — run 62. Pre-pass collapses
      `<persisted-output>` blocks to `[tool] full output persisted (N chars)
      at: <path>`; unnamed paths go to `## Preserved Anchors` (verbatim-only)
      and the fallback summary; reported in `anchorsAdded`.
- [ ] **Pointer liveness check on rehydration**: before resuming a compacted
      transcript, stat each persisted pointer (`collectPersistedOutputPaths`);
      rewrite pointers whose file `pruneToolResultDir` removed to
      `[tool] full output expired (N chars) — re-run to regenerate`, and add
      `expiredPointers` to `CompressionResult`. Optionally have
      `pruneToolResultDir` skip files still referenced by a live session.
- [ ] Wire `ContextCompressor` into the orchestrator turn loop: feed
      provider usage via `updateFromUsage`, compact when `shouldCompress`,
      use `classifyApiError(...).shouldCompress` (context_overflow) as an
      emergency trigger, back the summarizer with the anthropic client on a
      cheap model, and add a `/compact [focus]` CLI command (`force: true`).
- [ ] **Compaction replay audit**: persist each compaction's window,
      summary and `anchorsAdded`; expose `sessions.compactions`; measure
      "re-read of a Preserved-Anchor file within 3 turns" as a summary-loss
      signal and tune `summaryTargetRatio` per model from it.
- [ ] Port hermes `manual_compression_feedback.py` (49 lines) for
      `/compact` result messaging once the command exists.
- [x] **Session auto-titling** (`shared/title-generator.ts`) — run 45.
      Injected completion, redacted snippets, aborting timeout, heuristic
      fallback, compare-and-set so user titles always win.
- [ ] Wire `autoTitleSession` into the CLI/control-plane session flow:
      fire-and-forget after the first assistant reply, store adapter over the
      run store, `onTitle` → status line + `sessions.list`, `onFailure` →
      operator warning. Add `/title <text>` to set a user title.
- [ ] **Title drift re-titling**: persist `titleSource` (user/llm/heuristic);
      after compaction or every N turns, re-title from the summary and replace
      only non-user titles when word overlap with the old title falls below a
      threshold; upgrade heuristic titles once the aux model recovers.
- [x] **Fuzzy edit matching** (`shared/fuzzy-match.ts`) — run 47. Port of
      hermes `tools/fuzzy_match.py`: 9-strategy chain (exact → line-trimmed →
      whitespace → indentation → escapes → trimmed boundary → unicode →
      block anchor → context-aware), ambiguity refusal, escape-drift guard,
      conditional `\t`/`\r` unescape, re-indent onto the file's base indent,
      "did you mean?" hints; `similarityRatio` = difflib ratio. Added:
      `maxStrategy` cap, per-match line ranges, whitespace spans that don't
      swallow trailing whitespace, atomic `applyFuzzyEdits` (MultiEdit).
- [x] **`file.edit` / `file.multiEdit` tool** (`shared/file-edit.ts`) — run 49.
      Port of claude-code `FileEditTool` on the fuzzy chain: `FileReadTracker`
      read-before-edit (partial reads refused), content-hash staleness
      (re-checked right before the rename), `FileSafetyPolicy` read+write,
      notebook / binary / size / directory guards, empty-`oldString` create
      (refuses to clobber), sibling "did you mean" for missing files,
      all-or-nothing ordered edits with not-found hints, atomic same-dir
      write preserving mode, BOM, UTF-16LE and CRLF; `dryRun`; default
      `maxStrategy: "unicode_normalized"`. New `shared/unified-diff.ts`
      (Myers O(ND), git-style hunks) returns the diff.
- [x] **SSRF guard** (`shared/url-safety.ts`) — run 50. Port of hermes
      `tools/url_safety.py`: http(s)-only, fail-closed DNS, every answer
      checked, metadata/link-local floor that `allowPrivate`
      (`BEE_ALLOW_PRIVATE_URLS`) cannot lift, exact-match https trusted hosts,
      scope-id stripping, IPv4-mapped judged by embedded v4. Added: structured
      verdicts, injectable resolver, NAT64/6to4 embedded-v4 checks (a Python
      `ipaddress` bypass), IPv6 outside 2000::/3 blocked wholesale, and
      `createSafeFetch`, which re-validates every redirect hop, strips
      credentials cross-origin, refuses https→http downgrades and caps hops.
      `createSafeUrlFetcher` caps the body size.
- [x] **V4A multi-file patches** (`shared/v4a-patch.ts`) — run 52. Port of
      hermes `tools/patch_parser.py` on the fuzzy chain. One pure hunk engine
      for validation and apply (in-memory overlay so ops see earlier ops),
      net per-path changes, commit with rollback, codex `*** Move to:` /
      `*** End of File`, blank-context preservation, path confinement,
      no-clobber Add, `checkWrite`/FileSafetyPolicy pre-check, hint windows
      that disambiguate only when exactly one occurrence resolves, Node
      adapter keeping CRLF + mode with atomic writes.
- [x] Expose `file.applyPatch` (V4A) as a control-plane RPC next to
      `file.edit`, sharing the `FileReadTracker` read-before-edit gate —
      run 55 (`control-plane/file-tools.ts`, `phase: "read-gate"`).
- [ ] Advertise the V4A format in the system prompt for codex-style models
      and register `file.*` as orchestrator tools.
- [ ] **Base-version rescue for stale hunks**: when a hunk fails against the
      current file, retry it against `git show HEAD:<path>` (the version the
      model most likely read); if it applies there, 3-way merge the result
      onto the working copy (diff3 on lines) and report `rescued: "git-base"`
      with any conflicts listed instead of failing the whole patch.
- [ ] Wire `createSafeUrlFetcher` as the default `urlFetcher` for
      `expandContextReferences` (`@url:`) and any future `web.fetch` tool, with
      `onHop` → the audit log; surface `verdict.message` as the tool error.
- [ ] **Connection-pinned fetch (closes DNS rebinding)**: resolve once in
      `checkUrlSafety`, then connect to the *verified* address using an undici
      `Agent` with a custom `connect.lookup` that returns only the
      pre-validated IPs (SNI/Host stay the original hostname). This removes the
      TOCTOU window the reference documents as unfixable at pre-flight level.
- [x] Expose `file.read` / `file.edit` / `file.multiEdit` as control-plane
      RPCs (one `FileReadTracker` per session, root + symlink confinement,
      strategy ceiling) — run 55.
- [ ] Render `diff` in the CLI and gate fuzzy (`fuzzy: true`) edits behind
      approval in plan mode.
- [ ] **Read-receipt leases**: tracker records expire after N turns / M
      minutes; edits report `lease_expired`, and `file.read { verifyOnly:
      true }` (sha + line count only) renews the lease when the bytes are
      unchanged. This keeps long sessions from editing on a stale view of a
      file without paying for full re-reads.
- [x] **Edit journal + `file.undo`** (`shared/edit-journal.ts`) — run 53.
      Verifiable reverse line patches (no full-file backups), sha-gated
      undo/redo that refuses on drift and names the mismatched hunks,
      re-hashing before any write, undo-as-entry with revert-depth parity
      (redo for free, long chains correct), V4A batches that are verified
      before any write and roll back on failure, create/delete journaling,
      JSONL store that tolerates torn lines, `FileEditor.journal` →
      `journalId`.
- [x] Expose `file.undo` / `file.redo` / `file.history` as control-plane
      RPCs (one `EditJournal` per session at
      `<stateDir>/<session>/edit-journal.jsonl`), patches journaled as one
      batch with format + mode captured — run 55.
- [ ] CLI `/undo` rendering the diff and the conflict hunks.
- [ ] **Checkpoint tags + `file.rewind`**: zero-change `checkpoint` marker
      entries at each user turn / tool batch; `file.rewind { toCheckpoint }`
      undoes every live entry after the marker as one verified batch. Paired
      with transcript truncation this gives an atomic "rewind conversation +
      working tree" (claude-code rewind parity).
- [ ] **Drift-tolerant undo**: when the sha check fails but
      `checkLinePatch` reports zero mismatched hunks (the intervening edit
      touched other lines), offer `force: "hunks-intact"`. It applies the
      reverse patch, rebasing hunk offsets by searching for the `removed`
      block near `at`, and reports the rebased offsets.
- [ ] **Edit-strategy ledger**: record (model, strategy, file) for every
      fuzzy edit and whether the next test/typecheck run passed. If a
      model's similarity-strategy edits (`block_anchor`/`context_aware`)
      correlate with failures, auto-tighten its `maxStrategy`; surface the
      per-model fuzziness profile in `sessions.status` — turns a silent
      safety net into a measurable model-quality signal.
- [x] **`@` context references** (`shared/context-references.ts`) — run 43.
      Port of hermes `context_references.py`: `@file:path[:a-b]` (quoted
      paths), `@folder:`, `@diff`, `@staged`, `@git:n`, `@url:`; workspace
      confinement (symlink-aware), credential denylist + `FileSafetyPolicy`
      read check, 25%/50% context soft/hard limits. Added: secret redaction
      of attached content, injection scan with an `<untrusted-content>` fence,
      dedupe, adaptive code fences, injectable git runner / URL fetcher.
- [ ] Wire `expandContextReferences` into the CLI prompt path (and
      `sessions.send` on the control plane): expand before the turn is
      recorded, keep `originalMessage` in the transcript, show `warnings` to
      the operator, and pass the model's context window as `contextLength`.
- [ ] **`@` completion**: CLI tab-completion for `@file:` / `@folder:` from a
      cached workspace file index (respecting .gitignore), so references are
      typed correctly the first time.
- [ ] **Reference freshness pins**: record sha256 + mtime of every attached
      file in the run store; on later turns, if the file changed, tell the
      model "`@file:x` changed since you saw it (lines a-b)" with a compact
      diff, instead of letting it reason over a stale copy.
- [x] **Markdown table realigner** (`shared/markdown-tables.ts`) — run 40.
      Port of hermes `markdown_tables.py`, plus a grapheme-aware
      `displayWidth` (no wcwidth dependency), fence awareness, escaped pipes,
      alignment-marker padding, and a new `StreamingTableRealigner`.
- [ ] **Terminal render pipeline**: `composeStreamTransforms(...)` chains
      `{push(delta): string; flush(): string}` transforms. Wire
      `StreamingThinkScrubber` → `StreamingTableRealigner({availableWidth:
      stdout.columns})` into the CLI's assistant-output path, and resize on
      SIGWINCH. Test: a chunk-invariance property over the whole chain.
- [ ] Use `displayWidth` in `cli/status-line.ts` truncation so CJK and emoji
      session titles don't overflow the status line.
- [x] **Message sanitization** (`shared/message-sanitization.ts`) — run 34.
      Port of hermes `message_sanitization.py`: lone-surrogate scrub (keeps
      emoji pairs), tool-argument JSON repair with nesting-aware truncation
      closing, non-ASCII fallback, image stripping. Plus
      `repairToolCallPairing` (placeholder results for unanswered calls, drops
      orphan/duplicate tool results) and `preflightSanitizeMessages`.
- [ ] Wire `preflightSanitizeMessages` into the orchestrator's OpenAI-format
      request path (always on for surrogates/args/pairing). Persist the
      `PreflightReport` in the run store when `changed`.
- [ ] **Self-healing 400 replay**: when `classifyProviderError` returns an
      invalid-request 400, choose an escalation from the error text
      ("image"/"content type" → `stripImages`, encoding errors → `asciiOnly`,
      "tool_call_id"/"tool_use" → pairing) and retry exactly once with that
      preflight. Record which escalation fixed it so the next request starts
      with the right one (per-provider capability memory).
- [x] Anthropic-native variant of `repairToolCallPairing` — run 35.
      `shared/anthropic-pairing.ts`: `repairAnthropicToolPairing` (placeholder
      `is_error` results prepended or in a synthesized user turn, drops
      orphan/duplicate/late results and emptied user turns, moves results
      ahead of other blocks) + `findAnthropicPairingViolations` validator.
- [x] Wire `repairAnthropicToolPairing` into `anthropic-client.ts` — run 37.
      `normalizeAnthropicMessagesPayload` now runs the adjacency-aware pass
      after its global id-set filters (which let late, non-adjacent results
      through and could leave text ahead of results after merging), re-merges
      same-role turns, and reports via `onPairingRepair`. The `/v1/messages`
      proxy counts repairs in `getAnthropicProxyStats()`. Rule for when cache
      marking is added to this path: repair first, cache-mark second.
- [ ] Expose `getAnthropicProxyStats()` as an RPC (`proxy.stats`) and in the
      CLI `/usage` view so the pairing-repair rate is visible without code.
- [ ] **Lossless orphan-call policy**: the proxy's global filter still
      *deletes* an assistant `tool_use` whose result never appears anywhere
      (losing what the model did). Switch to answering it with an `is_error`
      placeholder (repair already does this) behind an option, compare 400 rate
      and model confusion, then make it the default.
- [~] **Pairing-violation telemetry as a bug detector** (run 37: proxy-level
      repair counters exist; per-cause attribution still open): run
      `findAnthropicPairingViolations` on every transcript *before* repair and
      count violations by cause (interrupt, compaction, truncation). A non-zero
      rate after compaction means the compactor is splitting tool_use/result
      pairs — make the compactor cut only at pair boundaries instead of
      relying on repair to patch it after the fact.
- [x] **Subdirectory hint discovery + threat scanner** — run 32.
      `shared/subdirectory-hints.ts` (`SubdirectoryHintTracker`) and
      `shared/threat-patterns.ts` (`scanForThreats`, `scanContextContent`).
- [ ] Wire `SubdirectoryHintTracker.checkToolCall` into the orchestrator/CLI
      tool-result path (one tracker per session, `reset()` on compaction), and
      run `scanContextContent` on startup instruction files that come from
      inside the workspace (`discoverInstructionFiles` in `cli/prompt.ts`).
- [ ] Scan tool results (web fetch, MCP) with `scanForThreats(…, "context")`.
      Warn, don't block: wrap flagged results in an "untrusted content" fence
      and record the findings in the run store.
- [ ] **Hint provenance pinning**: store the sha256 of each hint file when it
      is first loaded. If a later tool call shows the file changed mid-session,
      re-scan it and tell the model "context file changed: <path>" rather than
      keep stale or poisoned instructions.
- [x] **Anthropic prompt caching** (`shared/prompt-caching.ts`) — run 29.
      Port of hermes `prompt_caching.py` (system_and_3) for native Anthropic
      payloads and role lists. Counts the caller's existing breakpoints so the
      request stays at 4 or fewer, skips thinking blocks, and adds
      `summarizeCacheUsage` (hit rate / relative cost).
- [ ] Wire `applyAnthropicCacheControl` into orchestrator-originated Anthropic
      calls (opt-in config `promptCache: { enabled, ttl }`; leave pure proxy
      passthrough alone unless the client opts in via header). Record
      `summarizeCacheUsage` per turn in the run store and show the session
      hit rate in the status line.
- [ ] **Cache-aware context compaction**: when compressing history, cut only
      after the oldest live cache breakpoint so the cached prefix stays
      byte-identical (no 1.25× rewrite). Use usage feedback to check whether
      each compaction saved more than it cost.
- [x] **Streaming think-block scrubber** (`shared/think-scrubber.ts`) — run 28.
      Port of hermes `think_scrubber.py` + bee-agent `onReasoning` sidecar,
      `splitThinkBlocks`, `scrubThinkStream`, `extraTagNames`.
- [ ] Wire `StreamingThinkScrubber` into every non-Anthropic text stream path
      (session-stream deltas, webhook chat replies, TTS/ACP-style consumers),
      `reset()` per turn; persist `reasoning` to the transcript as a separate
      `reasoning` entry (redacted) and never to delivery channels.
- [ ] **Reasoning budget tripwire**: if the sidecar counts > N reasoning tokens
      with zero visible output in a turn, abort the stream and retry with a
      non-reasoning fallback / lower temperature instead of burning to
      max_tokens; surface as a `ClassifiedError` reason.
- [x] **Provider rate-limit tracker** (`shared/rate-limit-tracker.ts`) — run 25.
      Port of hermes `rate_limit_tracker.py` (x-ratelimit-* incl. `-1h`
      buckets, `/usage` bar display, compact status line) extended with
      Anthropic `anthropic-ratelimit-*` (RFC 3339 resets, input/output token
      buckets), Go-duration resets (`6m0s`), and `RateLimitTracker` +
      `recommendDelay` pre-flight pacing (reserve fraction, stale-window aware).
      `copyAnthropicResponseHeaders` now forwards token rate-limit headers.
- [ ] Feed `RateLimitTracker.observe("anthropic", headers)` from
      `forwardAnthropicMessagesRequest`/stream responses; `providers.rateLimits`
      RPC + CLI `usage` command rendering `formatRateLimitDisplay`; show
      `formatRateLimitCompact` in the status line.
- [x] **Pacing-aware retry** — run 27. `RetryOptions.pacing` feeds failed
      attempts' headers (`extractErrorHeaders`) into a `RateLimitTracker`; a
      rate-limited retry sleeps until the blocking window resets (+≤1s jitter,
      Retry-After still wins when longer), the first attempt waits pre-flight
      when the tracker predicts a 429, and other retryable errors never wait
      less than a known-exhausted window.
- [ ] **Shared tracker per process**: one `RateLimitTracker` owned by the
      control-plane server, passed as `pacing.tracker` from every provider call
      site, so concurrent sessions pace against the same observed windows
      instead of each discovering the 429 independently.
- [ ] **Rate-limit forecasting**: keep the last N states per provider and fit
      tokens/min burn rate; warn ("TPM exhausted in ~40s at current pace") and
      let the orchestrator downshift to a cheaper/fallback model *before* a 429.
- [x] **Tool-call loop guardrails + iteration budget**
      (`shared/tool-guardrails.ts`) — run 20. Exact-failure / same-tool-failure /
      idempotent-no-progress detection, hashed signatures, synthetic block
      results, `IterationBudget`.
- [ ] Wire `ToolCallGuardrailController` into the orchestrator session loop
      (reset per turn, append guidance on warn, synthetic result on block) and
      expose `toolLoopGuardrails` in CLI config via `toolGuardrailConfigFrom`.
- [ ] **Loop tax**: each guardrail warning consumes an extra `IterationBudget`
      unit so looping agents hit their cap sooner; show the tax in the status line.
- [x] **Provider error classifier + jittered retry** (`shared/error-classifier.ts`)
      — run 19. Port of hermes `error_classifier.py` + `retry_utils.py`:
      22-reason taxonomy with recovery hints, `classifyHttpResponse`,
      `jitteredBackoff`, `retryWithClassification` (Retry-After aware, abortable).
- [ ] Wire `retryWithClassification` into `forwardAnthropicMessagesRequest`
      (non-stream path only; opt-in `retry` option) and surface
      `ClassifiedError` in control-plane error responses instead of raw status.
- [ ] **Provider health ledger**: per-(provider, model) rolling ledger of
      `ClassifiedError` reasons feeding `platform-breaker-store` (open breaker on
      repeated overloaded/rate_limit; skip fallbacks known billing/auth) +
      `providers.health` RPC.
- [x] **Secret redaction** (`shared/redact.ts`) — run 18. Prefix/env/JSON/
      header/PEM/connstr/userinfo/JWT patterns, `redactSecretsDeep`, wired into
      `LocalTrainingExporter` (default on).
- [x] **Transcript-write redaction** (run 86) — `JsonlTranscriptStore`
      masks content + metadata before append (default on,
      `security.redactTranscripts: false` opts out), stamps
      `message.redacted { kinds, metadata? }`, publishes
      `security.transcript-redacted` (counts only); `scrub()` +
      `security.transcripts.scrub { sessionId? }` RPC retroactively rewrites
      legacy transcripts atomically (0600, bad lines kept, idempotent).
- [x] **Background-output + turn-data redaction** (run 88) — task output is
      masked on every read (`getOutput` / `background.tasks.output`, before
      line slicing, even while running), on `writeOutput` (0600), and at rest
      when sync/recover first sees a task completed/failed with its process
      gone. Running tasks are never rewritten because the shell's `>>` fd would
      lose later output. `security.redactBackgroundOutput: false` opts out.
      `security.background.scrub { taskId? }` does a retroactive atomic scrub,
      and `security.background-output-redacted` reports counts only.
      `recordTurn` masks the trajectory observation/action/outcome summaries,
      the memory session-summary and the skill-candidate summary under
      `security.redactTranscripts`.
- [ ] Apply `redactSecrets` to CLI log output (status line / verbose logs) and
      to cancelled tasks once their pid is confirmed gone (currently left to
      the explicit scrub).
- [ ] **Streaming output redaction filter** (new idea, run 88): the launch
      script still writes raw bytes to `output.log` until the task finishes.
      Pipe the command through a tiny line-buffered masking filter, a
      `node --eval` stub that reuses the `PREFIX_SUBSTRINGS` pre-check, so
      secrets never hit disk at all. Multi-line PEM blocks need a small state
      machine. Fall back to the at-rest scrub if node is unavailable.
- [x] **Transcript integrity + repair** (run 90): reads salvage or skip damaged
      lines instead of throwing (`session.transcript-corrupt`, counts only);
      appends after a torn tail start a new line; `transcript.repair
      { sessionId?, dryRun? }` splits merged lines, rebuilds a missing header
      and quarantines lost fragments to `<file>.corrupt.jsonl` (masked, 0600).
- [ ] **Transcript integrity follow-ups**: `LocalTrainingExporter` and the
      replay service skip damaged lines silently, so put the corruption report
      in the manifest or refuse gappy sessions; port openclaw's blank-user-turn
      rewrite and missing-tool-result insertion; take a cross-process lock
      around scrub and repair (today's lock is in-process only).
- [ ] **Turn journal** (new idea, run 90): `recordTurn` appends the user and
      assistant messages separately, so a crash between them leaves a
      half-recorded turn. Write both with one append sharing a `turnId` and
      have repair flag turns with a missing half.
- [ ] **Secret handle vault** (new idea, run 86): instead of losing a secret
      the user pastes on purpose, move it into a 0600/keychain-backed vault and
      replace it in the transcript and LLM context with `{{secret:<id>}}`; tool
      and subprocess launches resolve handles only at exec time (never back
      into model context), so the model can *use* a credential without ever
      re-reading it, and `security.secrets.list/forget` manage the vault.
- [ ] **Secret-leak tripwire on outbound channels**: `findSecrets` on every
      control-plane delivery (webhook chat, push, delivery targets) and tool
      result entering LLM context; redact + emit `security.secret_leak` on the
      kernel event bus (kind + offset only, never the value).
- [x] **File-access safety policy** (`shared/file-safety.ts`) — run 22. Port of
      hermes `file_safety.py`: write/read denylists, agent secret stores, safe
      write root, sandbox/container-mirror soft guards, symlink-aware lenient
      realpath, structured verdicts.
- [ ] Enforce `FileSafetyPolicy` in every file-writing/reading tool path (and
      the training exporter's output dir); surface denials as tool-result errors
      with the verdict `code`; config key `fileSafety.safeWriteRoot`.
- [ ] **Denial-driven trust decay**: count hard file-safety denials as strikes in
      `ToolCallGuardrailController`; N strikes per turn halts the turn and emits
      `security.probe_detected` (codes only) on the kernel event bus.
- [x] **Bash command validation + intent classification**
      (`shared/bash-validation.ts`) — run 30. Port of claw-code
      `bash_validation.rs` (read-only / destructive / mode / sed / path
      validators, `CommandIntent`). Analyses every chained segment and hidden
      bodies (`$(…)`, backticks, `sh -c`, eval, `find -exec`, xargs), unwraps
      sudo/env/nice/timeout, and detects redirections with quotes in mind. The
      CLI execution policy now appends `describeBashRisks` reasons, so a command
      like `echo $(rm -rf /)` asks for approval.
- [x] **Read-only plan mode** — run 31. `permissionMode=plan` now allows a
      command when `assessPlanModeReadOnly` finds that every segment, including
      hidden ones, is read-only, with no redirections, no destructive findings
      and no sudo. Denials give the specific reason. `default`/`acceptEdits`
      now route `system_path_write` / `outside_workspace_write`
      (workspace=cwd) to approval via `describeWorkspaceScopeRisks`.
- [ ] **Plan-mode exploration ledger**: record every command allowed in plan
      mode (command, intent, cwd) on the session. On `/plan-exit`, show a
      one-screen "what I looked at" summary so the user can review what the
      agent investigated before approving its plan. This feeds the plan
      approval prompt.
- [ ] **Intent-aware approval memory**: fingerprint approvals by
      (intent, command name, normalised target dir) instead of the exact
      command string. Approving `rm -rf ./dist` once then also covers
      `rm -rf ./dist/` but never `rm -rf /`. `rm_recursive_broad` and other
      critical findings are never remembered.
- [ ] Audit `claude-code` reference for slash-command / hook coverage gaps.

## Local-movement learning subsystem
Existing scaffolding lives in `src/capture/` (recorder, replay, trajectory,
device/os/browser adapters, consent store, ingestion) and `src/training/`
(exporter, job store/manifest, runner, execution service). Next increments:
- [x] Inventory (run 11): capture = summaries only; training = LLM fine-tune
      plans only. Gap was the whole raw-movement pipeline → built `src/movement/`.
- [x] Raw event schema + JSONL dataset format (`movement/events.ts`) — run 11.
- [x] `InputEventSource` interface + simulated source + privacy-aware
      `recordEpisode` (`movement/source.ts`) — run 11.
- [x] Pluggable `MovementModel` + `TemplateMovementModel` (medoid template,
      similarity-transform generalization, JSON artifact) — run 11.
- [x] Synthetic event generator `synthesizeDrag` (seeded minimum-jerk) — run 11.
- [x] Generalization eval harness `evaluateMovementModel` — run 11.
- [x] Replay engine + `InputActuator`/`RecordingActuator` mock — run 11.
- [x] Persist datasets/models: `FileMovementDatasetStore` (`movement/store.ts`)
      — run 12. Per-label JSONL (`<root>/datasets/<slug>-<hash>.jsonl`, single
      header, serialized appends), model artifacts in `<root>/models/`. Writes
      need an active grant at tier `app`/`full`; training reads need
      `allowTrainingExport`; `prune()` enforces `retainRawDays` and never deletes
      unparseable files.
- [x] **Consent-provenance purge** — run 21. Episodes carry `consentGrantId`
      (stamped on append, propagated by `segmentEpisode`); `purgeByGrant`,
      `purgeInactiveGrants`, `provenance()`, `revokeConsentAndPurgeMovement`.
      Derived episodes from a no-longer-active grant are rejected on append.
- [x] Purge on `capture.consents.revoke` (run 41): when a `movement` service
      is configured, the server discards that grant's in-flight recordings and
      returns `movement: { discardedRecordings, purge }` with the grant.
- [ ] **Consent receipts**: each purge writes an HMAC-signed JSON receipt to
      `<movementRoot>/receipts/` (grantId, per-label erased counts, dataset
      sha256 before/after, timestamp) — verifiable proof of erasure that contains
      no input events; `movement.receipts.list` RPC.
- [x] Control-plane RPCs (run 41, `movement/control.ts`):
      `movement.sources.list`, `datasets.list`, `record.start/status/stop`,
      `train`, `models.get`, `generate` (dry-run episode only).
- [x] `movement.replay` RPC through the safe actuation stack (run 42):
      dry-run `RecordingActuator` on a virtual clock by default; live
      replay needs a registered actuator + `allowLiveActuation` + audit sink
      + `live: true`. `movement.train` now saves the plausibility profile.
- [ ] CLI `movement` command mapping onto the `movement.*` RPCs (record /
      train / replay --dry-run with `describeTraining`/`describeReplay`).
- [ ] **Replay rehearsal diff**: every live replay is preceded by a dry-run
      of the same episode; compare the live audit trail to the dry-run
      `performed` list event by event, and trip a per-actuator breaker on
      divergence (dropped/reordered events) until an operator re-arms it.
- [x] `movement.replay` from a stored demonstration (run 44): `dataset` +
      `episode` (index / negative / id), verbatim; active-grant provenance
      required; gated by `model`'s profile or a leave-one-out profile;
      `skipPlausibility` honoured only for stored demonstrations.
- [x] **Demonstration-vs-model diff** (`movement.compare`, run 46,
      `movement/compare.ts`): leave-one-out z-scores + kinematic vetoes rank
      outlier recordings (default 4σ); with `model`, each demo is diffed
      against a generation for its endpoints (DTW path distance + the
      generation's own z-scores vs the model profile). Read-only; `top` cap.
- [x] **Outlier quarantine loop** (run 54): `movement.compare { quarantine: true }`
      moves flagged episodes to `<root>/quarantine/<stem>.jsonl` (provenance
      kept; purge-on-revoke, `prune` retention and `provenance` cover it);
      training ignores them; the promotion record and `movement.train` report
      `quarantined` per label; `movement.quarantine.list/restore` undo it
      (restore refused for inactive grants). A `maxQuarantineFraction` cap
      (default 0.3) refuses to act on a dataset that looks wholesale abnormal.
- [x] **Hygiene on record stop** (run 56, `assessNewDemonstrations` in
      `movement/compare.ts`): `movement.record.stop { hygiene: "report" |
      "quarantine", maxScore?, maxQuarantineFraction? }` scores only the
      session's *new* episodes per dataset against a profile fitted on the
      pre-existing ones (gate `"baseline"`), falling back to leave-one-out
      when no baseline can profile the label. The fraction cap is over the
      new episodes (one may always go), so a session that is mostly
      "abnormal" (likely a different movement) is reported, not quarantined.
- [x] **Session drift alarm** — run 65 (`movement/drift.ts`).
      `detectSessionDrift` per label: a feature drifts when the new demos'
      robust median is ≥ maxScore baseline spreads away, ≥80% sit on the same
      side and their own spread is ≤ 0.5× the gap; ≥20% kinematic vetoes
      rule drift out. Verdicts drift / glitches / stable / insufficient.
      `movement.record.stop { hygiene }` attaches `drift` when most of the
      session was flagged; the quarantine-skip message and hygiene summary
      name `suggestedLabel` (e.g. `desk/drag-fast`). Sample rate never names
      a label when a kinematic feature also drifted (it co-moves with speed).
- [ ] **One-step relabel on drift**: `movement.relabel { dataset, ids,
      to }` moves a drifted session's episodes into the suggested dataset
      (provenance and grant kept, copy-before-shrink like quarantine) so
      the operator can accept the drift suggestion without re-recording.
- [ ] **Device-normalized features**: resample every episode to a fixed
      rate before computing plausibility features, so a new mouse or
      polling rate does not register as drift or outliers. Report raw
      `sampleRateHz` separately as a capture-device fingerprint.
- [ ] **Quarantine expiry**: quarantined episodes older than N days
      (`quarantineRetainDays`, shorter than `retainRawDays`) are purged by
      `prune`, so set-aside data doesn't linger just because nobody reviewed it.
- [x] **Demonstration quota planner** (`movement.plan`, run 51,
      `movement/plan.ts`): per-label coverage target (folds × minPerFold,
      ≥3 for plausibility). Uncertain winners (best two kinds within CV
      noise) ask for `n·(noise/gap)²`, capped. `newSinceTraining` and
      `retrainSuggested` handle staleness. Emits grouped `movement.record.start`
      calls with `until` quotas.
- [x] **Learning-curve extrapolation** — run 63 (`movement/learning-curve.ts`).
      Nested-subsample CV per label, power-law fit `a·n^-b + c`, verdicts
      (record-more / plateau / unreachable / target-met), `movement.learningCurve`
      RPC, `movement.plan { learningCurve: true }` raises targets or advises
      `try-another-kind`.
- [ ] **Curve-guided candidate search**: on a plateau/unreachable verdict,
      run the curve for every other registry candidate on that label and
      recommend the kind with the lowest *asymptote* (not current error);
      use it as a per-label promotion tie-breaker.
- [ ] **Curve bootstrap intervals**: resample held-out episodes to put a
      confidence band on `demonstrationsForTarget`, and plan to the upper
      bound so the operator isn't asked twice.
- [ ] CLI `movement plan` rendering `describePlan` plus a one-keystroke
      "start the suggested recording" action.
- [ ] Real OS adapters behind the interfaces: macOS `CGEventTap` source /
      `CGEventPost` actuator via a small helper binary; keep out of tests.
- [x] Segmentation: `segmentEpisode` (`movement/segment.ts`) — run 13. Splits a
      long recording into `drag`/`click`/`move-to`/`move`/`scroll`/`typing`/
      `chord` sub-episodes (idle-gap + drag-threshold + jitter filter), carries
      the active `window.focus` as context, drops unreleased presses, keeps
      modifier+pointer chords balanced; output trains `TemplateMovementModel`.
- [x] **Segment-aware recording sessions** — run 39
      (`movement/recording-session.ts`). `MovementRecordingManager.start`
      checks consent before touching the source, then drains it through
      `abortableInputSource` (a hung OS hook cannot block stop; its iterator
      is closed). `stop` segments the recording, drops fragments below
      `minSegmentEvents`, and appends one dataset per gesture
      (`<label>/drag`, `<label>/click`, ...). The raw recording is kept only
      with `keepRaw`. If consent is revoked mid-session, nothing is saved.
      `stop` is idempotent, `stopAll` exists, and only one active session is
      allowed per label.
- [x] `MovementRecordingManager` wired into the control plane (run 41). Revoke
      uses the new `discard(id)`, not `stopAll()`, so a recording under a
      revoked grant is never re-stamped under another grant that is still active.
- [x] **Live gesture-count heartbeat** (run 48, `movement/gesture-counter.ts`):
      `IncrementalGestureCounter` feeds the stop-time `segmentEpisode`, but
      buffers events only since the last *safe cut*: an idle gap with no
      button pressed and no key held. It is linear, and its final counts
      equal the batch path's (property test over 40 random seeds).
      `status()` returns `gestures`, `pendingGesture` and
      `quota { target, remaining, met }`. `until: { drag: 20 }` auto-stops
      (`stopReason: "quota"`). It is validated in `movement.record.start`.
- [ ] **Quota-aware recording prompts**: a CLI/notification heartbeat
      (`describeGestureCounts`) every N seconds while recording ("7/20 drags,
      13 to go"). When a quota kind stalls (no new gesture of that kind for
      60 s while other kinds keep arriving), it nudges the operator ("you're
      clicking, not dragging"). This catches mislabeled sessions early.
- [x] **Quota from the promotion record** (run 51): `movement.record.start { until: "auto" }`
      derives the quota from the label's last promotion record (folds ×
      min-per-fold − current episodes). It pairs with the demonstration quota planner.
- [ ] **Segment boundary confidence**: score each segment (e.g. velocity
      profile vs minimum-jerk fit, pause sharpness) and let training skip
      low-confidence fragments; expose `minConfidence` in `SegmentEpisodeOptions`.
- [x] Learned model #2 — run 33: `RegressionMovementModel`
      (`movement/regression-model.ts`). Per-label closed-form ridge regression
      from φ(d) = [1, ln(|d|/refChord), cos θ, sin θ, cos 2θ, sin 2θ] to the
      32-point canonical path + ln(duration). Pure TS, deterministic, JSON
      artifact. On a direction-dependent-bow + Fitts-duration user it scores
      0.67 px held-out error vs the template's 30.2 px. `benchmarkMovementModels`
      ranks candidates on a shared split.
- [x] **Model promotion gate** — run 36 (`movement/promotion.ts`).
      `crossValidateMovementModels` scores candidates with label-stratified
      k-fold CV (deterministic round-robin by id; folds capped by the largest
      label). `selectMovementModel` keeps the incumbent kind unless a
      challenger cuts error by ≥ `minRelativeImprovement` (5%), so the model
      does not flip between kinds on noise. `trainAndPromoteMovementModel`
      (requires `allowTrainingExport`) fits the winner on all data, persists it,
      and writes `<name>.promotion.json` with fold scores, the previous winner,
      and a `regressed` flag. `FileMovementDatasetStore.loadAnyModel` +
      `deserializeMovementModel` pick the loader from the artifact `kind`.
- [x] `movement.train` RPC (run 41) returns winner/reason/routes/regressed and
      a one-line `message`. CLI surface is still open (see `movement.replay` item).
- [x] **Per-label promotion (mixture artifact)** — run 38.
      `movement/mixture-model.ts` (`MixtureMovementModel`, `kind: "mixture"`,
      label → serialized sub-model, nested mixtures rejected). CV scores now
      carry `perLabel`. `selectPerLabelMovementModels` runs the gate for each
      label with per-label incumbents. `trainAndPromoteMovementModel({ strategy:
      "per-label" })` saves a mixture only when labels disagree, records
      `routes`, and scores the combination as a pooled `mixture` CV entry.
- [ ] Make `strategy: "per-label"` the default once `movement.train` surfaces
      routes to the operator; show the route table in CLI `movement models`.
- [ ] **Route-confidence gating**: a label whose winner beat the runner-up by
      less than one fold standard deviation is marked `uncertain` in the record.
      `guardedReplay` then requires plausibility resampling for uncertain
      labels, so actuation is strictest exactly where the model choice was
      a coin flip.
- [x] **Nonlinear model #3: residual MLP** — run 59 (`movement/mlp-model.ts`).
      Ridge baseline + per-label tanh MLP on the residuals (deterministic
      full-batch Adam, weight decay, ridge-only fallback under 6 demos).
      Opt-in via `movement.train { candidates: [..., "mlp"] }`; wins only
      through the CV gate. Distance-bump user: 14.3 px → 5.7 px held-out.
- [ ] Add `"mlp"` to `DEFAULT_MOVEMENT_CANDIDATES` once CV training time is
      measured on a realistic dataset (budget: < 2 s for 200 demos); until then
      it is opt-in.
- [x] **Ensemble disagreement as uncertainty** — run 60
      (`movement/confidence.ts`). Bagged K-member residual ensemble (member 0
      alone generates, so output is unchanged), in-sample spread calibration +
      input-range extrapolation, `assessMovementConfidence` (mixture-aware),
      `movement.replay` refuses low-confidence model requests unless
      `allowUncertain: true`; `"mlp-ensemble"` candidate.
- [ ] **Out-of-bag calibration**: calibrate `spreadCalibration` on each
      demonstration's out-of-bag members only (or on CV folds) instead of
      in-sample, so the threshold reflects true held-out disagreement; then
      tune `DEFAULT_MAX_SPREAD_RATIO` (1.25 today) from a refusal-rate target.
- [x] **Coverage novelty (k-NN corner-gap check)** — run 67. Each residual
      head stores its demonstrations' raw input features (≤400, strided,
      rounded) plus leave-one-out nearest-neighbour spacing (p95). The
      uncertainty report adds `novelty` = distance to nearest demo ÷ spacing,
      and the gate refuses above `maxNovelty` (default 3; per-call on
      `movement.replay`/`generate`). Catches long + downward when only
      long-rightward and short-downward drags were recorded (the box saw 0σ).
      Raw features, not z-scores: z-space flagged a 5° in-between request at 4×.
- [ ] **Novelty-weighted feature metric**: learn per-feature weights for the
      coverage distance from CV error (features whose gaps hurt held-out error
      count more), so novelty tracks *error risk*, not just geometric distance.
      Fit by regressing LOO error on per-feature LOO gaps.
- [x] **Coverage map RPC** (run 69, `movement/coverage-map.ts`):
      `movement.coverage { model, label }` sweeps the confidence gate over a
      polar direction × log-distance grid, groups refused cells into ranked
      gaps split into ≤90° sectors, and turns each into a targeted request
      ("9 drags toward ~210° (±45°), 18–2263 px") with an ASCII rendering.
- [x] **Coverage gaps → planner** (run 71): `planDemonstrations({ coverage,
      maxCoverageGaps })` adds each label's top gaps on top of stored episodes
      (reason `"coverage-gap"`, bypasses `maxTarget`), and emits one targeted
      `PlannedRecordCall` per gap (`reason`, `prompt`, `vector`; segmented
      labels → base + per-kind `until`). Count-quota calls get only the
      remainder, so calls sum to `totalNeeded`. RPC: `movement.plan { model,
      coverage: true, maxCoverageGaps?, maxSpreadRatio?… }`.
- [x] **Gap-closure verification** (run 73): `verifyGapClosure` re-reads the
      new coverage map inside each previously planned gap's region and marks
      it closed / shrunk / open / unknown; `movement.plan { coverage: true,
      previous }` attaches `gapClosure` per label, escalates gaps still open
      after their demonstrations were recorded to `advice:
      "try-another-kind"`, and stops re-requesting overlapping drags.
- [x] **Persisted plan history** (run 75): `<model>.plans.json` keeps the
      first coverage plan per model version (promotion `createdAt`, last 20);
      `movement.plan { coverage: true }` defaults `previous` to the newest
      entry from an *earlier* version (`history: false` opts out,
      `historyKeep`), reports `history { previousFrom, saved, entries }`;
      `movement.plan.history { model }` returns per-label covered-fraction
      trends (improving / regressing / flat).
- [ ] **Auto-plan after promotion** (new idea, run 75): have `movement.train`
      run the coverage plan right after a promotion (opt-in `plan: true`) and
      return its `gapClosure` + history trend in the train summary, so every
      retrain immediately says which gaps it closed and the trend can never
      skip a model version. A *regressing* trend should be a promotion
      warning next to `regressed`.
- [ ] **Kind-aware escalation**: when a gap escalates, run
      `mapMovementCoverage` for each other registered candidate kind trained
      on the same data and name the kind (if any) that covers the stuck
      region in the advice (`advice: "try-another-kind", suggestedKind`).
- [x] **Coverage-delta promotion check** (run 77, `movement/coverage-delta.ts`):
      `movement.train { coverageCheck: true, maxCoverageLoss?, acceptCoverageLoss? }`
      maps incumbent vs candidate per shared label before persisting; a label
      losing > `maxCoverageLoss` (default 0.2) of its covered cells blocks the
      promotion (nothing written) unless accepted. Per-label lost/gained/
      unverifiable + per-sector deltas land in `record.coverage`.
- [ ] **Coverage-preserving distillation** (new idea, run 77): when the
      coverage check blocks, generate pseudo-demonstrations from the incumbent
      at the lost direction × distance cells (plausibility-gated, `provenance:
      "distilled"`, down-weighted), retrain once, and re-check — so losing
      real data in one region doesn't force "keep old vs accept loss".
- [ ] **Coverage check on by default for gated kinds**: once timing is
      measured, default `coverageCheck` on whenever the incumbent is an
      `mlp-ensemble` (the only kind with a confidence gate today), and surface
      `unverifiable` > 0 as a warning when a gated incumbent would be replaced
      by an ungated kind.
- [ ] **Uncertainty-driven demonstration requests**: log every confidence
      refusal (label, direction bin, distance bin) and have
      `planDemonstrations` emit targeted quotas ("3 drags toward ~240°,
      250–400 px"). Retraining then closes exactly the hole that caused the
      refusal (active learning from the safety gate).
- [x] **Bootstrap ridge uncertainty** (run 79): `RegressionMovementModel({
      bootstrap: K })` fits K−1 bootstrap ridge heads per directed label (head 0
      = full fit, so generation is byte-identical) plus input-range and k-NN
      coverage state; `uncertainty()` returns `source: "ridge-bootstrap"` so
      `assessMovementConfidence`, `movement.replay` refusals, coverage maps and
      the coverage-delta check now work for the default kind. Registered as
      candidate `regression-bootstrap` (K=8, kind stays `regression`). Shared
      helpers moved to `movement/uncertainty-utils.ts` (no import cycle).
- [ ] **Make `regression-bootstrap` the default `regression` candidate** once
      a run confirms CV timing parity (it should be ~K× a 6×6 solve) — then
      every promoted default model is gated and `coverageCheck` stops seeing
      `unverifiable` cells for ridge incumbents.
- [x] **Gate-strength metric** (run 81, `movement/gate-strength.ts`):
      `measureGateStrength(candidate, episodes)` k-fold CVs the candidate and,
      per held-out demonstration, records path error + whether the gate would
      refuse (spread / extrapolation / novelty). Overall + per-label
      `refusalRate`, `lift` (refused ÷ accepted mean normalized error) and a
      verdict (`useful` / `silent` / `over-refusing` / `uninformative` /
      `unsupported` / `insufficient-data`); `suggested` thresholds = per-metric
      held-out quantiles aimed at `targetRefusalRate` (default 10%) with their
      projected stats. RPC `movement.gate.strength { candidate?, model?,
      labels?, folds?, thresholds…, targetRefusalRate?, samples? }`.
- [ ] **Gate auto-tune at promotion** (new idea, run 81): `movement.train {
      tuneGate: true }` runs `measureGateStrength` on the winner and, only when
      the projected verdict is `useful` and its lift ≥ the constants' lift,
      persists `gate: { thresholds, lift, refusalRate }` in the promotion
      record; `movement.replay` / `generate` / `coverage` then default to the
      record's thresholds instead of the global constants (explicit params
      still win). Per-label thresholds once labels have ≥ 20 demonstrations.
- [x] **Gate strength in the promotion record** (run 83) —
      `trainAndPromoteMovementModel({ gateStrength: true | GateStrengthOptions })`
      cross-validates the winner (incl. per-label `mixture` winners via a
      synthetic candidate) and persists `record.gate` (`PromotionGateSummary`:
      thresholds, overall stats sans samples, per-label verdict/lift/refusal
      rate, suggested thresholds + projected verdict, `previousVerdict`,
      `weakened`). `gateWeakened(prev, next)` = previous `useful` → unsupported /
      silent / over-refusing / uninformative; message carries a `WARNING`.
      Measurement failure → `gateError`, never blocks promotion. RPC
      `movement.train` measures by default (`gateStrength: false` skips);
      `movement.models.get` shows it.
- [ ] **Gate-loss promotion guard** (follow-up, run 83): `movement.train
      { protectGate: true }` refuses (nothing persisted, like `coverageCheck`)
      a promotion whose `gate.weakened` is true unless `acceptGateLoss`.
- [x] **Live-vs-CV refusal drift** — run 85 (`movement/gate-drift.ts`).
      Every gate-supported model `generate`/`replay` appends a live outcome
      (re-classified at the promotion record's `gate.thresholds`, so request
      overrides don't skew it) to a per-label rolling window
      (`<root>/models/<name>.gate-drift.json`, default 50, bound to the
      record's `createdAt` so a retrain starts over). Exact one-sided binomial
      test vs `gate.perLabel[label].refusalRate` (floored at 2%; α 0.01, ≥ 10
      samples, ≥ +10 pts excess) → `drift` report with `suggestedPlan`
      (`movement.plan { coverage, labels }`), attached to generate/replay
      summaries and refusal messages; `onGateDrift` fires once per drift
      episode. RPC `movement.gate.drift { model, label?, reset? }`.
- [ ] **Publish `movement.gate.drift` on the runtime event bus**: wire the
      service's `onGateDrift` in the server/runtime so drift reaches
      notifications and the transcript (follow-up, run 85).
- [x] **Drift-region capture** (run 87): refused live outcomes store their
      drag vector (`request: {dx, dy}`) in the gate-drift window;
      `movement.plan { coverage: true }` loads them (`liveRefusalVectors`),
      plans gaps containing refusals first (`gap.liveRefusals`, prompt
      suffix), and reports `label.liveRefusals { total, inPlannedGaps,
      inUnplannedGaps, outsideGaps }`; `liveRefusals: false` opts out.
- [x] **Refusal-seeded gaps** (run 89, `movement/live-gaps.ts`): refusals in
      no mapped gap are clustered (direction × log-distance, ≥ 2 refusals,
      `minLiveGapRefusals`) into `source: "live"` gaps that compete for the
      `maxCoverageGaps` slots. Closure re-assesses their stored `probes`
      against the retrained model; later live gaps are merged into the model
      version's plan-history entry with their own `episodesAtPlan` baseline.
- [ ] **Demand-weighted coverage** (new idea, run 89): the gate-drift window
      stores vectors for refused requests only. Also keep a coarse
      direction × distance histogram of *all* live requests, and report
      `demandCoveredFraction` next to `coveredFraction` in
      `movement.coverage`, plan history, and the coverage-delta promotion
      check, so losing a region nobody uses costs less than losing a busy one.
- [ ] **Refusal-vector retention policy**: the gate-drift window now holds
      request geometry (not raw events); include it in consent purges and
      `prune` so a revoked grant also clears the refused-request vectors.
      Since run 89 plan history (`<name>.plans.json`) also holds up to 8 per
      live gap (`probes`); purge those too.
- [ ] GRU/sequence model over raw event streams (MLX export via
      `src/training`) for labels whose timing, not just path, is non-linear.
- [ ] **Per-sample uncertainty**: keep the ridge residual covariance per head
      and sample plausible variations as mean + Σ^½·z. That gives humanlike
      variety without the hand-tuned perturbation ranges in `plausible-sampling`,
      and lets `generatePlausible` draw from the learned distribution.
- [ ] Context-conditioned generalization: condition generation on target
      `window.focus` bounds so "click Save" retargets when the window moves.

## Innovation backlog
- [x] **`SafeActuator` stuck-input watchdog** (`movement/safe-actuator.ts`) —
      run 14. Wraps any `InputActuator`, tracks held buttons/keys across all
      callers, auto-releases on abort, idle timeout, SIGINT/SIGTERM
      (`installSignalGuard`, injectable target), errors in `guard()`, or
      `dispose()`; refuses input after dispose and new presses after abort.
      Tracks presses *before* forwarding so an inner throw still gets released.
- [x] **Actuation rate governor** (`movement/governor.ts`) — run 15.
      `GovernedActuator` decorator: rolling-window `maxEventsPerSecond`,
      wall-clock `maxPointerSpeedPxPerMs`, screen-region allow-list
      (`followFocus` retargets it to `window.focus` bounds). `reject` mode throws
      `GovernorViolationError`; `clamp` mode rewrites coordinates / delays.
      Releases are never rejected or delayed. Stack: `Governor(SafeActuator(os))`.
- [x] **Default actuation stack factory** (`movement/actuation-stack.ts`) —
      run 17. `createActuationStack(os, { profile, window, overrides })` builds
      `Governor(SafeActuator(os))` + signal guard; `strict` (120 ev/s, 8 px/ms,
      idle 2s, reject) / `assisted` (240, 15, 5s, clamp). Overrides may only
      tighten unless `allowLoosen`. `guardedReplay()` = plausibility gate (required
      unless `skipPlausibility: true`) → replay inside `SafeActuator.guard`, so a
      governor rejection mid-drag still releases held input.
- [x] **Actuation audit log** (`movement/audit.ts`) — run 23. `audit: { sink }`
      on `createActuationStack` wraps the OS actuator in `AuditingActuator`
      (innermost, so it logs exactly what reached the machine incl. synthetic
      releases) and chains governor/watchdog callbacks: `forwarded` / `rejected`
      / `clamped` / `delayed` / `release` / `error` records with seq, profile,
      episode id (set by `guardedReplay`), rounded coords, `<key>`/`<title>`
      redaction. `FileAuditSink` → `<root>/audit/<UTC day>.jsonl` (0600),
      latches I/O failure; **fail-closed**: a failed sink refuses new input but
      always lets releases through.
- [x] `movement.replay` returns `audit: { path, head, anchor, preflight }`;
      `movement.audit.tail { limit, kind, episode }` RPC (run 58,
      `movement/audit-guard.ts`). CLI `movement audit` still open.
- [x] **Tamper-evident audit chain** (`movement/audit-chain.ts`) — run 24.
      `FileAuditSink` (chain on by default) stamps `prev = sha256(previous
      line)`, re-reading the tail on restart / day rollover so the first line of
      each day links to the prior day's head (genesis = 64 zeros).
      `verifyAuditChain(file, { anchor, expectedHead })` reports the first
      broken link (`unparseable` / `missing-prev` / `prev-mismatch` /
      `anchor-mismatch` / `head-mismatch`); `verifyAuditDir` checks cross-day
      links (`firstAnchor: "any"` tolerates retention pruning).
      `FileAuditSink.head()` exposes the head for external anchoring.
- [x] **Chain-verified actuation start** (run 58): live `movement.replay` with
      a `FileAuditSink` runs `verifyAuditTrail` before the OS actuator is
      even built and refuses (`AUDIT_TAMPERED`, fail-closed) on any chain
      break; `verifyAuditBeforeLive: false` opts out; `movement.audit.verify`
      RPC. The live slot is now claimed before the first await (fixes a race
      where two concurrent live replays could both pass the busy check).
- [x] **External head anchoring** (run 58): `AuditHeadAnchor` /
      `FileAuditHeadAnchor` (atomic tmp+rename, 0600) saved after every live
      replay, even refused/stopped ones. Rule: the anchored line must be
      *reachable* in the chain (unanchored trailing lines from a crash are
      reported, not fatal), so tail truncation and whole-dir deletion are
      caught. A corrupt anchor is a break; anchor save failure is reported
      as `anchorError` without masking the replay result.
- [ ] Wire `FileAuditHeadAnchor(<configHome>/anchors/movement-audit-head.json)`
      in the production control-plane bootstrap and a CLI `movement audit
      [verify|tail]`.
- [ ] **Anchor witnesses**: also embed the current audit head in each consent
      receipt and `movement.train` promotion record, so a forger must rewrite
      three independently stored artefacts; `verifyAuditTrail` accepts a list of
      anchors and reports which witnesses still agree.
- [x] **Human-plausibility check on generated episodes**
      (`movement/plausibility.ts`) — run 16. Per-label robust (median+MAD)
      profile over peak speed, peak/mean speed, path efficiency, time-to-peak,
      sample rate; hard vetoes for zero-time teleports, off-screen input,
      reversed time. `assertPlausible` throws `ImplausibleEpisodeError`.
- [x] **Plausibility-guided rejection sampling**
      (`movement/plausible-sampling.ts`) — run 26. `generatePlausible` tries
      the raw model output, then seeded perturbations (monotone time warp
      `p + skew·sin(πp)/π + peak·sin(2πp)/2π`, perpendicular bow, duration
      jitter; endpoints fixed, on-screen clamp) until one passes; stops early on
      hard vetoes / unknown label; `NoPlausibleCandidateError` keeps every
      assessment. `measurePlausibilityRejection` reports raw rejection rate +
      mean attempts as a model-quality metric.
- [x] **Persist plausibility profiles beside models** — run 26.
      `FileMovementDatasetStore.save/loadPlausibilityProfile(name)` →
      `<root>/models/<name>.plausibility.json`, validated on save and load.
- [ ] `guardedReplay({ resample: { model, request } })`: on plausibility
      failure, call `generatePlausible` instead of refusing, and record the
      accepted perturbation in the audit log's episode record.
- [ ] **Learn the perturbation distribution**: fit `skew`/`peak`/`bow` ranges
      from the demonstrations' own deviation from the medoid template (instead of
      fixed defaults), so sampling explores human variance per label — a cheap
      step toward the stochastic generative model #2.
- [ ] Self-check telemetry: each engine run records build/test timing + pass
      counts to a small append-only metrics file to detect regressions in
      project health over time.
- [ ] Coordination guard between the parallel cloud + local self-evolve runs
      (e.g. a lightweight lock/heartbeat file) to avoid duplicated work and
      merge churn.
- [ ] Barrel-collision lint: scan `src/index.ts` re-exports for names exported
      from more than one module and flag them, so duplicate-identifier debt is
      caught at authoring time instead of accumulating silently.
- [ ] Per-module typecheck ratchet: record each module's current `tsc` error
      count to a baseline file and fail if a module regresses above it. Lets the
      engine pay debt down module-by-module without one green-gate blocking
      progress, and prevents backsliding while the total is still > 0.
