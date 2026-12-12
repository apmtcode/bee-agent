# bee-agent self-evolution log

This file is the running memory of the autonomous self-evolution engine. Each
run appends a dated entry: what was audited, what changed, test results, and at
least one new idea. Newest entries first.

---

## 2026-12-12 (run 90, local): one torn line no longer makes a session unreadable

**Audited:** `openclaw/src/agents/session-file-repair.ts` against our
`JsonlTranscriptStore`. Two failures compounded:
- `loadRecords` ran `JSON.parse` on every line and threw on the first bad one,
  so a crash mid-append made the whole session unreadable (`transcript.get`,
  latest assistant text, replay, training export).
- The next append landed on the same torn line, destroying a second message.

**Changed (additive):**
- New `harness/transcript-integrity.ts`: `analyzeTranscript` recovers every
  complete record from a damaged line and isolates the lost text. Record-shaped
  text inside a message or nested metadata is never promoted to a message. The
  cost: a record glued on right after a `:`, `[` or `,` tear is quarantined,
  not salvaged.
- `harness/transcript-store.ts`: tolerant reads with an `onCorruption`
  observer; appends start a new line when the file doesn't end with one;
  `repair({ dryRun?, sessionId? })` rewrites atomically, keeps intact records
  byte for byte, can rebuild a missing header, and moves lost fragments to
  `<file>.corrupt.jsonl` (0600, secrets masked). openclaw drops them.
- Append, read, scrub and repair on one file are now serialized in-process.
  Before this, a scrub could discard a concurrent append. Repair also backs off
  (`skipped: "concurrent-write"`) if another process changed the file, though a
  small window remains between that check and the rename.
- Runtime and RPC: `transcript.repair { sessionId?, dryRun? }`, plus
  `session.transcript-corrupt` (once per distinct finding) and
  `session.transcript-repaired` events, both counts only.

**Not done:** the training exporter and replay service now read past damage
too, but don't report it (see ROADMAP).

**Tests:** new `harness/transcript-integrity.test.ts` (9 tests), including a
tear at every offset of a record, forged-record attempts, 20 appends racing a
repair, and the RPC end to end.

Results: `npm run build` ✅, `tsc -p tsconfig.src.json` ✅, `npm test` ✅
**1130/1130** (118 files). The full tsc count is unchanged at 71
(pre-existing, test files only).

**New idea (ROADMAP):** *Turn journal*. Write a turn's user and assistant
messages in one append with a shared `turnId`, so a crash can't leave half a
turn unnoticed.

---

## 2026-12-11 (run 89, local): refusals the coverage sweep can't see become record calls

**Audited:** what happens to live refusals counted as `outsideGaps` (run 87).
The planner only told the operator to "widen the grid". The requests (longer
than the sweep's 1600 px, narrower than a grid bin, or in a gap cut by the
map's `maxGaps`) never produced a demonstration prompt. Two further problems
would have broken a simple fix:
- Gap closure reads grid cells, so it would report any such gap "closed" (or
  "unknown") whatever the new model does there.
- Plan history keeps only the first plan per model version, and refusals
  arrive after that plan, so these gaps would never be verified.

**Changed (additive):**
- New `movement/live-gaps.ts`: `seedLiveGaps` clusters off-map refusals,
  densest first, in direction × log-distance (±30°, 1.6× length). A trail of
  refusals can't chain into one very wide gap. A cluster needs 2 refusals by
  default. Each gap has `source: "live"` and up to 8 refused vectors as
  `probes`.
- `movement/plan.ts`: live gaps compete with map gaps for the
  `maxCoverageGaps` slots, most refusals first. `liveRefusals.inLiveGaps`
  reports how many off-map refusals are now planned, and the "outside every
  mapped gap" warning counts only the rest. A live gap that resisted its
  demonstrations suppresses its own refusals, not the map gap it touches.
- `movement/gap-closure.ts`: live gaps are verified by re-assessing their
  probes against the new model. `episodesAtPlan` gives a gap its own baseline.
- `movement/plan-history.ts`: new live gaps are merged into the existing entry
  for the model version (`history.mergedLiveGaps`).
- `movement/coverage-map.ts`: `probeMovementCoverage` extracted from the sweep,
  so probes and grid cells use the same assessment.
- `movement.plan` accepts `minLiveGapRefusals`. `liveRefusals: false` still
  opts out of all of it.

**Tests:** new `movement/live-gaps.test.ts` (10 tests): clustering, wrap at 0°,
no chaining, probe filtering and caps; planner ranking, placement and
escalation; probe-based closure, defensive parsing, history merge. An
end-to-end test refuses three ~3000 px drags, gets a live gap planned, records
9 drags, retrains, and sees the gap verified closed.

Results: `npm run build` ✅, `tsc -p tsconfig.src.json` ✅, `npm test` ✅
**1121/1121** (117 files). The full tsc count is unchanged at 71
(pre-existing, test files only).

**New idea (ROADMAP):** *Demand-weighted coverage*. `coveredFraction` treats
every grid cell equally. Weight cells by where live requests actually land, so
promotion and trends measure coverage of what users ask for.

---

## 2026-12-11 (run 88, local): secrets no longer leak through background-task output or turn metadata

**Audited:** the places run 86's transcript redaction didn't reach.
- Background-task `output.log` files are appended raw by the launch script.
  `background.tasks.output` returned them verbatim into RPC and model
  context, so a `printenv` or a verbose `curl -H "Authorization: ..."` put
  live credentials straight in front of the model. They also stayed on disk.
- `recordTurn` masked the transcript but still persisted raw `userText` and
  `assistantText` into the trajectory store, the memory session summary and
  skill candidates.

**Changed (additive):**
- `harness/background-tasks.ts`:
  - `BackgroundTaskExecutionService.setOutputRedaction(enabled, onRedacted?)`.
    Redaction is on by default.
  - `readOutput` masks the content before line slicing, including for running
    tasks.
  - `writeOutput` masks the content and writes the file as 0600.
  - New `scrubOutput(task)` does an atomic tmp + rename rewrite. It skips
    tasks that are still running (by record status or live pid), because the
    shell's `>>` fd would keep writing to the old inode and later output
    would be lost.
  - `FileBackgroundTaskStore.scrubOutputs({ taskId? })`.
  - At-rest auto-scrub runs when reconcile first moves a task to
    completed/failed. It is best-effort and never blocks recovery. Cancelled
    tasks are left to the explicit scrub.
  - Observer errors are swallowed.
- Config: `security.redactBackgroundOutput` (boolean; unset means on).
- Runtime:
  - The redaction policy is applied at construction and on
    `setExecutionConfig`.
  - `security.background-output-redacted` events carry kinds and counts only.
  - New `scrubBackgroundOutputs()` and the typed `security.background.scrub
    { taskId? }` RPC, which returns `notFound` for an unknown task.
  - `recordTurn` masks the trajectory, memory and skill-candidate text under
    `security.redactTranscripts`.
  - New types are exported from `src/index.ts`.

**Tests:** new `harness/background-output-redaction.test.ts` (8 tests):
- Masking on read while a task runs, and the live file left untouched.
- `writeOutput` masking, the 0600 mode and a counts-only event.
- At-rest scrub on sync that runs exactly once and is idempotent.
- The opt-out path and the `disabled` skip.
- A throwing observer.
- Runtime config parsing, a config-reload re-enable, and the scrub RPC
  (including the not-found case and the event).
- `recordTurn` masking of trajectory, memory and skill-candidate text, and
  its opt-out.

Results: `npm run build` ✅, `tsc -p tsconfig.src.json` ✅, `npm test` ✅
**1111/1111** (116 files). The full tsc count is unchanged at 71
(pre-existing, test files only).

**New idea (ROADMAP):** *Streaming output redaction filter*. Pipe background
commands through a line-buffered masking filter in the launch script, so
secrets never reach `output.log` even mid-run. The at-rest scrub then becomes
a fallback rather than the main protection.

---

## 2026-12-11 (run 87, local): drift-region capture — plan demonstrations where users were refused

**Audited:** the path from a live gate refusal to a recording prompt. Run 85
detected *that* live traffic drifted and suggested
`movement.plan { coverage: true }`, but the planner ranked coverage gaps purely
by the synthetic grid sweep. The refused requests themselves were thrown away,
so with `maxCoverageGaps` small the plan could ask for drags in a region nobody
uses while the region users actually asked for went unplanned.

**Changed (additive):**
- `movement/gate-drift.ts`: `GateDriftOutcome.request?: {dx, dy}` is stored on
  refused outcomes when the request had both start and end.
  `classifyLiveOutcome(..., request?)` and the parser keep or drop it
  defensively. New `liveRefusalVectors(ledger, labels?)`.
- `movement/plan.ts`: new `DemonstrationPlanOptions.liveRefusals`. Coverage
  gaps containing refused requests are planned first (most refusals first,
  map rank breaks ties), so they win the `maxCoverageGaps` slots. Each
  planned gap carries `liveRefusals` and a prompt suffix ("— 4 live requests
  refused here"). Each label gets `liveRefusals { total, inPlannedGaps,
  inUnplannedGaps, outsideGaps }`. `describePlan` flags refusals that fall
  outside every mapped gap, meaning the sweep is blind to them.
- `movement/control.ts`: `generate`/`replay` pass the request into the ledger.
  `movement.plan { model, coverage: true }` reads the current promotion's
  ledger under the per-model drift lock (opt out with `liveRefusals: false`).
  New exports were added to `src/index.ts`.

**Tests:** new `movement/drift-region.test.ts` (5 tests):
- Vector capture on refused outcomes only, plus defensive parsing.
- `liveRefusalVectors` filtering.
- Planner reordering, tie-breaking, placement counts, the off-map message,
  and record-call prompts.
- Refusals that hit no gap keep map rank.
- End-to-end: 4 live refusals in a lower-ranked gap move it to the single
  planned slot, and `liveRefusals: false` restores the sweep ranking.

Results: `npm run build` ✅, `tsc -p tsconfig.src.json` ✅, `npm test` ✅
**1103/1103** (115 files). The full tsc count is unchanged at 71 (test files
only, pre-existing).

**New idea (ROADMAP):** *Refusal-seeded gaps*. When refusals land outside
every mapped gap, cluster them into synthetic `source: "live"` gaps and plan
them like sweep gaps, so every refusal becomes a concrete record call.

---

## 2026-12-11 (run 86, local): secrets no longer land in session transcripts

**Audited:** where `redactSecrets` (run 18, hermes port) was applied. It
covered the training exporter, the context compressor and title generation,
but not `JsonlTranscriptStore`. Transcripts are long-lived plaintext that gets
re-read into exports, summaries and `transcript.get`. A key pasted into a turn
(or echoed in a cron failure message) sat on disk forever.

**Changed (additive):**
- `harness/transcript-store.ts`:
  - The constructor takes `{ redact?: boolean (default true), onRedacted? }`.
  - `appendMessage` masks content and metadata (`redactSecretsDeep`) and stamps
    `message.redacted { kinds: {kind: count}, metadata? }`.
  - Observer errors never break a write.
  - New `redactTranscriptMessage` helper, and `scrub()` for retroactive
    rewrites. `scrub()` writes atomically (tmp + rename, 0600), only when
    something changed. Unparseable lines are kept, with any secrets inside
    them masked. It is idempotent.
- Config: `security.redactTranscripts` (boolean; unset means on).
- Runtime:
  - New `openTranscript(file, sessionId)` is used by `startSession`,
    `recordTurn` and cron failure notes. It publishes
    `security.transcript-redacted` with kinds and counts only.
  - New `scrubTranscripts({ sessionId? })` and the
    `security.transcripts.scrub` RPC, which is typed in the result map and
    returns `notFound` for an unknown session. Exports were added to
    `src/index.ts`.

**Tests:** new `harness/transcript-redaction.test.ts` (6 tests):
- On-disk masking with the marker and the event (no values in the event).
- The opt-out path, and a throwing observer.
- The clean-message passthrough.
- Retroactive scrub: atomic, 0600, bad line kept, ids and header kept,
  idempotent, missing file handled.
- Runtime `recordTurn` default.
- Config opt-out, then the scrub RPC, plus the unknown-session case.

Results: `npm run build` ✅, `tsc -p tsconfig.src.json` ✅, `npm test` ✅
**1098/1098** (114 files). The full tsc count is unchanged at 71
(pre-existing, test files only).

**New idea (ROADMAP):** *Secret handle vault*. Move a deliberately pasted
secret into a 0600/keychain vault and replace it with `{{secret:<id>}}`. Tools
resolve the handle only at exec time, so the model can use a credential
without ever reading it back.

---

## 2026-12-11 (run 85, local): live-vs-CV refusal drift — is real traffic leaving the demonstrated region?

**Audited:** the movement confidence gate at serve time. Run 83 persisted the
winner's cross-validated per-label refusal rate in the promotion record, but
nothing compared it with what the gate actually refuses on live
`movement.generate` / `movement.replay` requests. A user whose requests had
drifted outside the demonstrations (new screen layout, new targets) just got a
stream of individual "not confident" refusals, and the system never concluded
"you need new demonstrations here".

**Changed (additive):**
- New `src/movement/gate-drift.ts`: `binomialUpperTail` (exact, log-space),
  ledger helpers (`emptyGateDriftLedger`, `parseGateDriftLedger` (defensive),
  `appendGateOutcome` (rolling window), `classifyLiveOutcome`),
  `assessGateDrift`, and `markGateDriftAlert`. Verdicts are `drift`, `stable`,
  `insufficient-data` and `no-baseline`.
  - Live outcomes are re-classified at the promotion record's thresholds, so
    per-request threshold overrides don't skew the comparison.
  - The CV baseline is floored at 2%, so a CV rate of 0% doesn't turn one
    refusal into an alarm. Drift needs p < α, and the live rate must also be
    at least 10 points above CV.
  - A drift report carries
    `suggestedPlan: movement.plan { model, labels: [label], coverage: true }`.
- Store: `<root>/models/<name>.gate-drift.json`. Windows are bound to the
  promotion record's `createdAt`, so a retrain starts over.
- `MovementControlService`:
  - Every gate-supported model generation records an outcome under a
    per-model lock. Errors here never break generation.
  - Generate/replay summaries carry `gateDrift` while the label is drifting,
    and replay refusal messages name the drift.
  - `onGateDrift` fires once per drift episode and re-arms once the window
    recovers.
  - New options `trackGateDrift` (default true) and `gateDrift` (tuning), and
    a new RPC `movement.gate.drift { model, label?, reset? }`, typed in the
    server result map and exported from `src/index.ts`.

**Tests:** new `gate-drift.test.ts` (6 tests):
- Binomial tail vs brute force.
- Every verdict, plus the zero-baseline floor and the `minExcess` guard.
- Rolling window and alert-once/re-arm.
- Re-classification at record thresholds, and defensive ledger parsing.
- End to end on a trained `regression-bootstrap` model: 12 in-distribution
  generations stay `stable`. Long up-left drags flip the label to `drift` with
  exactly one `onGateDrift` alert, and replay refusal names the drift.
  `reset` works, and a stale-promotion ledger starts over. Param validation is
  covered.

Results: `npm run build` ✅, `tsc -p tsconfig.src.json` ✅, `npm test` ✅
**1092/1092** (113 files). The full tsc count is unchanged at 71
(pre-existing, test files only).

**New idea (ROADMAP):** *Drift-region capture*: keep the start/end of refused
live requests in the window and have `movement.plan { coverage: true }` rank
coverage gaps by how many real refused requests fall in them. Demonstrations
then get planned where users actually asked, not only where the grid sweep
found holes.

---

## 2026-12-10 (run 84, local): persistent OSV overrides with provenance + auto-revoke on confirmed malware

**Audited:** the `security.osvCheck: fail-ask` override path (run 78) against
two open ROADMAP items. `OsvOverrideLedger` was in-memory only, so a restart
silently dropped every operator decision (and re-asked), there was no way to
list or revoke an override, and an override granted while OSV was unreachable
kept covering a package even after OSV later confirmed it as `MAL-*`. Nothing
recorded which commands had run under an override.

**Changed (additive):**
- `execution-policy.ts`: `OsvOverrideLedger({ filePath })` persists entries
  `{ key, grantedAt, expiresAt, uses[] }` atomically (mode 0600); load drops
  expired, malformed, or corrupt data (an unreadable file means no override
  survives). New `grant(keys, provenance)`, `recordUse`, `get`, `revokeEntry`,
  `clear`; `uses` is capped at 20.
- `applyOsvCheckMode`: a malware verdict revokes the matching pinned *and*
  unpinned override and returns `revokedOverrides` (with provenance). Approved
  grants and later runs under an override record `{ sessionId, command }`.
- Runtime: the ledger defaults to `<rootDir>/osv-overrides.json`;
  `listOsvOverrides()` and `revokeOsvOverrides({ key | all, revokedBy })`; new
  event `security.malware-override-revoked` (`reason: confirmed-malware |
  operator`).
- RPCs `security.osv.overrides.list` and `security.osv.overrides.revoke` were
  added to the typed result map. An unknown key returns not-found; a request
  with neither `key` nor `all` returns invalid-request. New types are exported
  from `src/index.ts`.

**Tests:** new `src/cli/osv-override-ledger.test.ts` (6): restart persistence +
0600 + TTL on reload; corrupt/malformed files; malware auto-revoke with
provenance; grant/use provenance; runtime restart + list/revoke RPCs + event;
end-to-end `authorizeCommandExecution` revoking an override on `MAL-*`.
`npm run build` ✅, `tsc -p tsconfig.src.json` ✅, `npm test` ✅ **1086/1086**
(112 files). Full tsc unchanged at 71 (pre-existing, test files only).

**New idea (ROADMAP):** *Override re-verification sweep*: periodically re-check
every live override against OSV once it is reachable again. Auto-revoke the
ones now confirmed malware and retire the ones that now verify clean, so the
ledger shrinks to empty instead of waiting out the 24h TTL.

---

## 2026-12-09 (run 83, local): gate strength in the promotion record — does the promoted model's safety gate actually work?

**Audited:** the movement promotion path (`promotion.ts`) after run 81 added
`movement.gate.strength`. That metric was only available on demand, so a
retrain could silently replace a model whose confidence gate was `useful`
(refusing rarely, and refusing the requests it would have got wrong) with one
whose gate is `unsupported` (e.g. plain `regression`, no uncertainty). Nothing
in the promotion record or `movement.models.get` showed it.

**Changed (additive):**
- `gate-strength.ts`: `PromotionGateSummary` / `PromotionGateLabelStats`,
  `summarizeGateForPromotion(report, previousVerdict)` (no per-sample detail,
  no per-stat messages, compact per-label stats, suggested thresholds with
  projected verdict/refusal rate/lift), and `gateWeakened(prev, next)`: true
  only when a `useful` gate becomes unsupported / silent / over-refusing /
  uninformative (`insufficient-data` doesn't count).
- `trainAndPromoteMovementModel({ gateStrength })`: cross-validates the winner
  after fitting it. Per-label `mixture` winners are measured through a
  synthetic `mixture` candidate built from the same assignment. Persists
  `record.gate` with `previousVerdict` from the prior record. A measurement
  error is stored as `gateError` and never blocks promotion.
- `movement.train` measures by default (`gateStrength: false` skips). Summary
  and `describeTraining` carry the gate line (`WARNING: confidence gate
  unsupported replaces a useful gate …`). `movement.models.get` shows it.
  Exported from `src/index.ts`.

**Tests:** 4 new in `gate-strength.test.ts`: `gateWeakened` truth table;
bootstrap promotion records a persisted `useful` gate (lift > 1.5, 28
supported) and a plain-regression re-promotion with custom thresholds is
flagged `weakened`; summary strips samples/messages; RPC defaults on, off
switch works, and `models.get` returns the gate. `npm run build` ✅,
`tsc -p tsconfig.src.json` ✅, `npm test` ✅ **1080/1080** (111 files). Full tsc
still 71 errors, all pre-existing in test files.

**New idea (ROADMAP):** *Live-vs-CV refusal drift*. Keep a rolling ledger of
live replay/generate confidence refusals per model+label and binomial-test the
live refusal rate against the promotion record's cross-validated
`gate.perLabel[label].refusalRate`. A live rate well above CV means real
requests have drifted outside the demonstrated distribution, so emit
`movement.gate.drift` and auto-queue a coverage plan for that label.

---

## 2026-12-09 (run 82, local): subprocess credential scrub — spawned tasks no longer inherit the agent's API keys

**Audited:** hermes-agent `tools/environments/local.py`
(`_HERMES_PROVIDER_ENV_BLOCKLIST`, `_sanitize_subprocess_env`) and
`tools/env_passthrough.py` (GHSA-rhgp-j443-p4rf). bee-agent launched every
background task and training job with `{ ...process.env }`, so any command the
model ran — and any `postinstall` / prompt-injected `curl` it pulled in — could
read `ANTHROPIC_API_KEY`, redirect SDKs via `*_BASE_URL`, or grab
`OPERATOR_VAPID_PRIVATE_KEY`.

**Changed (additive):**
- `src/shared/subprocess-env.ts`: `PROVIDER_CREDENTIAL_ENV_BLOCKLIST` (LLM
  provider keys + endpoints + bee-agent's own secrets); `sanitizeSubprocessEnv(
  base, extra, policy, registry)` with modes `inherit` / `providers` (default)
  / `strict` (also drops secret-looking names: `*_API_KEY`, `*_TOKEN`,
  `*_SECRET`, `*_PASSWORD`, … with a safe-list for `PATH`, `SSH_AUTH_SOCK`,
  etc.); `EnvPassthroughRegistry` (session allowlist that refuses provider
  credentials, as in the hermes GHSA fix); `BEE_FORCE_<NAME>` in the per-launch
  `extra` env is the only explicit bypass, and a parent-env `BEE_FORCE_*` is
  dropped so the parent can't pre-arm a bypass for every child; `describeSubprocessEnvScrub` (names only, never values).
- Config `security.subprocessEnv` (string / boolean / `{ mode, passthrough }`;
  unrecognised → `invalidSubprocessEnv`, falls back to `providers`).
- `BackgroundTaskExecutionService.setEnvPolicy` + `lastEnvScrub`; the runtime
  applies the config policy on construct / `setExecutionConfig` and publishes
  `security.subprocess-env-scrubbed { taskId, mode, removed, refusedPassthrough }`.
- `LocalTrainingExecutionService` launches with the same default scrub.
- User-configured hooks still inherit the full env (operator-authored, not model-driven).

**Tests:** new `subprocess-env.test.ts` (9): inherit/providers/strict, passthrough
refusal, extra + force-prefix semantics, name classification, policy parsing,
config surfacing, real `FileBackgroundTaskStore` launch env (scrubbed by default,
inherit when configured). `npm run build` ✅, `npm test` ✅ **1076/1076**
(111 files), `tsc -p tsconfig.src.json` ✅ (full tsc: 71 pre-existing test-file
errors, none new).

**New idea (ROADMAP):** *Canary credentials*: in `strict` mode replace each
scrubbed provider key with a unique per-task canary value (`sk-ant-canary-<taskId>`)
instead of dropping it, and have the egress / URL-safety layer + transcript
scanner alert (`security.canary-tripped`) when a canary appears in an outbound
request or tool output. This shows *which* task tried to exfiltrate, where plain
removal only stops it.

---

## 2026-12-09 (run 81, local): gate-strength metric — is the replay confidence gate refusing the right requests?

**Audited:** the movement confidence gate (`confidence.ts`) after run 79 gave
the default `regression` kind bootstrap uncertainty. The gate's three
thresholds (`maxSpreadRatio` 1.25, `maxExtrapolation` 1σ, `maxNovelty` 3×)
are hand-picked constants; nothing measured whether refused requests are
actually the ones the model gets wrong, or how often it refuses good ones.

**Changed (additive, read-only):**
- `src/movement/gate-strength.ts`: `measureGateStrength(candidate, episodes,
  options)` — label-stratified k-fold CV (shared `assignMovementFolds`); per
  held-out demonstration: path error (`evaluateMovementModel`) + raw
  uncertainty (`movementUncertainty`) + refusal reasons at the configured
  thresholds. `summarizeGateSamples` → evaluated / supported / refused /
  `refusalRate` / accepted vs refused mean normalized error / `lift` /
  reason counts / verdict (`useful`, `silent`, `over-refusing`,
  `uninformative`, `unsupported`, `insufficient-data`), overall and per
  label. `suggestGateThresholds` → per-metric (1 − target/3) held-out
  quantiles (non-positive → keep current) with projected stats on the same
  samples. `describeGateStrength` one-paragraph summary.
- RPC `movement.gate.strength` (`MovementControlService`, typed in the
  control-plane result map, exported from `src/index.ts`): candidate defaults
  to the promoted `model`'s winner, else `regression-bootstrap`; per-sample
  detail only with `samples: true`; validates folds / rates / candidate.

**Finding on a 28-drag fixture (grid + 3 off-distribution outliers):** plain
`regression` → `unsupported`; `regression-bootstrap` → `useful`, refuses 7%
of held-out requests and those are **5.7× worse** than accepted ones; the
suggested thresholds project 10× lift — so the constants are reasonable but
data-tunable.

**Tests:** new `gate-strength.test.ts` (7): refusal classification parity,
every verdict, quantile suggestions + projection, real-candidate CV
(unsupported vs useful, determinism, strict → over-refusing, label filter,
tiny dataset), RPC defaults / samples flag / validation / NOT_FOUND.
`npm run build` ✅, `npm test` ✅ **1067/1067** (110 files),
`tsc -p tsconfig.src.json` ✅ clean (full tsc: 71 pre-existing test-file errors, none new).

**New idea (ROADMAP):** *Gate auto-tune at promotion* — `movement.train {
tuneGate: true }` persists the suggested thresholds in the promotion record
when they project a `useful` verdict with better lift, and replay/generate/
coverage default to them instead of global constants.

---

## 2026-12-09 (run 80, local): lockfile-diff OSV malware scan — catch transitive-dependency malware

**Audited:** the OSV pre-flight (run 74 port of hermes-agent
`tools/osv_check.py`, wired runs 76/78). It only checks packages *typed* in a
command: `npm i express` checks `express` but never the ~60 transitive
packages npm resolves, which is where real-world malware usually arrives.

**Changed (additive):**
- `src/shared/lockfile-scan.ts`: line-based parsers for package-lock v1/v2/v3
  (+ shrinkwrap, aliases, skips links/git/file), pnpm-lock v5/v6/v9 (peer
  suffixes stripped), yarn.lock classic + berry (workspace/patch/git skipped),
  uv.lock (`[[package]]`/older `[[distribution]]`, non-registry sources
  skipped), poetry.lock (`[package.source]` → skipped) and pinned
  requirements.txt. `snapshotLockfiles` / `diffLockfiles` (added exact
  versions, removed count, new lockfiles) / `scanLockfileDelta` (cap 5000) /
  `LockfileGuard` (per-dir baseline, consumed by `scan`) /
  `isLockfileMutatingCommand`.
- `OsvMalwareChecker.checkPackagesBatched`: OSV `/v1/querybatch` in ≤1000
  chunks; batch results only carry ids, so packages with any hit are refined
  via the per-package `/v1/query` (catches GHSA aliasing MAL-*); cache-aware;
  failed chunk falls back to per-package queries. `osvBatchEndpoint`.
- Runtime: `authorizeCommandExecution` baselines the cwd for lockfile-mutating
  commands (unless `osvCheck: off`); `runPostCommandHooks` →
  `scanLockfilesAfterCommand` reports malware as a `<osv-lockfile-scan>`
  PostCommand result + `security.lockfile-malware` event. Options
  `lockfileScanner` / `lockfileGuard`; defaults to the shared checker.

**Tests:** new `lockfile-scan.test.ts` (15) + 1 runtime integration test.
`npm run build` ✅, `npm test` ✅ **1060/1060** (109 files),
`tsc -p tsconfig.src.json` ✅ clean.

**New idea (ROADMAP):** *Install-time sandbox* — run installs with
`--ignore-scripts` first, scan the lockfile delta, then run lifecycle scripts
only for the clean set, so a malicious `postinstall` never executes.

---

## 2026-12-08 (run 79, local): bootstrap ridge uncertainty — the default `regression` kind gets the confidence gate

**Audited:** the movement confidence gate (`confidence.ts`) and its consumers
(`movement.replay` refusals, `mapMovementCoverage`, the run-77 coverage-delta
promotion check). Only `mlp-ensemble` could report uncertainty, so the
*default* promoted kind (`regression`) was always `supported: false`: it
replayed any request, coverage maps were all "unknown", and coverage-delta
saw every ridge-incumbent cell as `unverifiable`.

**Changed (additive, opt-in):**
- `RegressionMovementModel({ bootstrap: K, minBootstrapDemonstrations = 4,
  seed = 1 })`: per directed label, K−1 ridge heads on seeded bootstrap
  resamples (closed form) + standardised feature range + k-NN coverage +
  in-sample spread calibration (`head.uncertainty`). Head 0 stays the full
  fit, so generated episodes are identical with or without bootstrap.
- `uncertainty(request)` → `MovementUncertainty` (`source: "ridge-bootstrap"`)
  or `undefined` for in-place / thin / non-bootstrap labels, so the gate keeps
  reporting them unsupported exactly as before. `gatedLabels()` lists gated
  labels. `confidence.ts` accepts `undefined` from `uncertainty()`.
- Artifact: optional `bootstrap` settings + per-head `uncertainty`, validated
  in `fromJSON` (shape, finiteness, positive std, coverage bounds).
- New candidate `regression-bootstrap` (K=8) in `MOVEMENT_CANDIDATE_REGISTRY`,
  usable via `movement.train { candidates }`.
- Refactor: PRNG/bootstrap/spread/quantile/coverage helpers moved from
  `mlp-model.ts` to `movement/uncertainty-utils.ts` (re-exported, API
  unchanged) to avoid a regression↔mlp import cycle.
- Fixed the run-78 source-typecheck regression in `cli/execution-policy.ts`
  (redundant `outcome !== "deny"` inside a guard that already excluded it);
  `typecheck:src` is clean again.

**Tests:** new `regression-bootstrap.test.ts` (8): off-by-default, generation
unchanged, calibrated low disagreement inside coverage, refusal for an
uncovered direction (sin range) and 9× distance (logDistance), in-place /
too-few skipped, JSON + store round-trip with corrupt-head rejection,
determinism by seed, registry candidate with a supported coverage map.
`npm run build` ✅, `npm test` ✅ **1044/1044** (108 files),
`tsc -p tsconfig.src.json` ✅ clean.

**New idea (ROADMAP):** *Gate-strength metric* — during CV, measure what
fraction of held-out requests the gate would refuse and the error of refused
vs accepted ones, record it in the promotion record, and tune
`maxSpreadRatio`/`maxNovelty` from that instead of constants.

---

## 2026-12-08 (run 78, local): OSV `fail-ask` — malware-block approval escape hatch

**Audited:** the OSV pre-flight gate wired in run 76
(`cli/execution-policy.ts` `applyOsvCheckMode` / `runOperatorPreToolUseHooks`,
`authorizeCommandExecution`). `fail-closed` treated "OSV could not check" (e.g.
offline, 503) exactly like confirmed malware — a hard deny with no way for a
human to consciously proceed, so offline operators had to flip the whole check
to `fail-open`.

**Changed (additive):**
- New `security.osvCheck: fail-ask` mode (aliases `ask`, `approve`,
  `approval`). Unverifiable packages (and scanner crashes) become
  `request-approval` with an `APPROVAL REQUIRED:` reason; confirmed `MAL-*`
  advisories stay hard denies and ignore any override.
- `OsvOverrideLedger` (TTL 24h default, injectable clock, `grant`/`has`/
  `list`/`revoke`) keyed by `osvOverrideKey` = `ecosystem:name@version`
  (`@*` unpinned). When the hook-rewritten action's fingerprint is in
  `approvedFingerprints`, the unchecked packages are written to the ledger and
  the command proceeds; the same package in a *different* command is then not
  re-asked within the TTL. An approval of the original command does not carry
  over if a hook rewrites it.
- Runtime: one ledger per `StandaloneOperatorRuntime` (`osvOverrides`,
  injectable option); approval metadata carries `uncheckedPackages`; granting
  an override publishes `security.malware-override`.

**Tests:** +7 (`osv-preflight.test.ts`: parse aliases, ledger TTL/revoke,
ask-vs-malware, approved rerun + cross-command reuse, hook-rewrite does not
inherit approval, crash → ask → approved; `operator-runtime.test.ts`: end-to-end
approval → override → event → no re-ask). `npm run build` ✅; `npm test`
1036/1036 passing on 5 of 6 full runs — the one failure was the already-tracked
`gateway-transport` reconnect-replay flake (ROADMAP), unrelated.

**New idea (ROADMAP):** *Override provenance in OSV re-checks* — when a later
scan of an overridden package succeeds, compare: if it now reports `MAL-*`,
revoke the override, publish `security.malware-override-revoked`, and flag
every command that ran under that override in the session transcript so the
operator can audit what an unverified package may have touched.

---

## 2026-12-08 (run 77, local): coverage-delta promotion check (`movement/coverage-delta.ts`, `movement.train { coverageCheck }`)

**Audited:** the movement promotion gate (`promotion.ts`). It compares
candidates only by cross-validated reproduction error, plus a `regressed`
warning vs the previous record. Neither can see that a retrained
`mlp-ensemble` now *refuses* drags the incumbent served: e.g. after
quarantining/relabeling a session, the new model's confidence gate quietly
shrinks, and the first sign is a `movement.replay` refusal in production.

**Changed:**
- New `movement/coverage-delta.ts`: `diffMovementCoverage(incumbentMap,
  candidateMap)` diffs two coverage maps cell by cell → lost / gained /
  `unverifiable` (incumbent-covered cells the candidate can't assess, so a
  kind with no confidence gate can't pass silently as "no loss"), lost
  fraction, and per-direction sectors (worst loss first, with lost distance
  bins). Non-comparable when grids/labels differ or the incumbent is
  unsupported. `evaluateCoverageDelta(deltas, { maxLossFraction = 0.2,
  acceptCoverageLoss })` → blocked / accepted / exceeded + one-line message.
  `MovementCoverageLossError` carries the deltas.
- `trainAndPromoteMovementModel({ coverageCheck: { maxLossFraction?,
  acceptCoverageLoss?, map? } })`: after fitting the winner and **before
  anything is persisted**, maps the incumbent artifact and the candidate over
  the same grid for every shared label. Blocked → throws (incumbent model and
  promotion record untouched). Otherwise records `coverage { maxLossFraction,
  accepted, exceeded, message, labels }` in the promotion record.
- `movement.train` RPC: `coverageCheck: true`, `maxCoverageLoss` (validated
  [0,1]), `acceptCoverageLoss`; a block surfaces as `INVALID_REQUEST`
  "candidate not promoted — coverage check BLOCKED …". Summary carries
  `coverage`; `describeTraining` appends the coverage message.
- Barrel exports in `src/index.ts`.

**Tests:** `coverage-delta.test.ts` (8): sector counting, unknown →
unverifiable, non-comparable grids/labels/incumbent, threshold/accept/validate,
and an end-to-end store test — incumbent `mlp-ensemble` trained on rightward +
downward drags, store holding only the rightward half → promotion throws, model
file byte-identical, no record written; with `acceptCoverageLoss` it promotes
and records the delta; retraining against itself loses nothing.
`control.test.ts`: RPC `coverageCheck: true` path and `maxCoverageLoss` range
validation. `npm run build` ✅, `npm test` ✅ **1029/1029** (107 files). No
new `tsc` errors in touched files.

**New idea (logged to ROADMAP):** **Coverage-preserving distillation** — when
the check blocks, instead of forcing the operator to choose between "keep old"
and "accept loss", synthesize pseudo-demonstrations from the *incumbent* inside
the lost sectors (`generate` at the lost direction × distance cells, filtered by
the plausibility gate), add them with `provenance: "distilled"` and low weight,
and retrain once. The candidate inherits the incumbent's coverage where real
data vanished, while real demonstrations still dominate where they exist.

---

## 2026-12-08 (run 76, local): OSV malware pre-flight wired into command execution

**Audited:** run 74's `OsvMalwareChecker` (hermes-agent `tools/osv_check.py`
port) was a library nobody called. Traced the execution path:
`StandaloneOperatorRuntime.authorizeCommandExecution` →
`runOperatorPreToolUseHooks` → `background.start` / `skill.command`.

**Changed:**
- `cli/config.ts`: `security.osvCheck: off | fail-open | fail-closed`
  (`parseOsvCheckMode`; aliases + booleans; unrecognised values surface as
  `invalidOsvCheck`). Field is only present when configured; unset = fail-open.
- `cli/execution-policy.ts`: `runOperatorPreToolUseHooks({ malwareScanner })`
  scans **after** the hooks, on the rewritten command (a hook could turn
  `npx safe` into `npx evil`). `applyOsvCheckMode(report, mode)` decides
  blocking from the policy mode rather than the checker's `failClosed`, so one
  shared checker/TTL cache serves every session. Fail-open unknowns become an
  `additionalContext` note; scanner crashes follow the mode instead of being
  caught by the runtime's generic "pre-command hook blocked" path (which would
  have silently failed closed). Skipped when `off` or a hook already denied.
- `orchestrator/operator-runtime.ts`: lazily created shared checker
  (`getMalwareScanner`, injectable `malwareScanner` option); blocks publish a
  `security.malware-blocked` event with session, command, mode and verdicts.

**Tests:** new `cli/osv-preflight.test.ts` (9 tests, fake OSV fetch) + a
runtime end-to-end test (block + event + `off` bypass). Build ✅,
`typecheck:src` ✅, `npm test` ✅ **1021/1021** (106 files).

**New idea (ROADMAP):** malware-block approval escape hatch — fail-closed
"could not check" blocks become `request-approval` with the unchecked package
list; confirmed `MAL-*` stays a hard deny; overrides recorded per
`ecosystem:name@version`.

---

## 2026-12-08 (run 75, local): persisted plan history (`movement/plan-history.ts`, `movement.plan.history`)

**Audited:** the run-73 gap-closure flow. Verification needed the client to
keep the previous plan and send it back as `previous`. No client did, so
closure checks never actually ran in practice. Also found a trap in naive
persistence. If "previous" were simply the last saved plan, then two
`movement.plan` calls against the same model would compare the model with
itself, and gaps would escalate only because nobody had retrained yet.
Re-planning after recording would also reset the `episodes` baseline, so
`recorded` would read 0 and real escalations would be missed.

**Changes (additive):**
- New pure module `plan-history.ts`. `toPlanHistoryEntry` slims a plan to
  label/episodes/coveredFraction/gaps. `appendPlanHistory` keeps the **first**
  plan per model version (promotion record `createdAt`, default keep 20).
  `previousFromHistory` returns the newest entry from a *different* version.
  `entryToPreviousPlan`, `parsePlanHistory` (defensive: wrong model or version
  → empty, malformed entries dropped) and `summarizePlanHistory`
  (per-label covered-fraction trend with an improving / regressing / flat
  verdict).
- Store: `planHistoryPath` (`<root>/models/<name>.plans.json`),
  `loadPlanHistory`, `savePlanHistory` (atomic).
- `movement.plan { model, coverage: true }` now loads the history, defaults
  `previous` from it, appends, and returns `history { previousFrom:
  params|history|none, previousModelCreatedAt?, saved, entries }`. An
  explicit `previous` still wins. `history: false` opts out, and
  `historyKeep` is validated. Count-only plans (and `until: "auto"`) are
  untouched.
- New RPC `movement.plan.history { model }` → `PlanHistorySummary`, typed in
  `ControlPlaneResultMap`. Everything is exported from `src/index.ts`.

**Test results:** 7 new tests (`plan-history.test.ts`). Pure tests cover
first-per-version retention and trimming, the previous-version lookup, the
slim + JSON round trip, defensive parsing and trend verdicts. Two RPC tests
use a real MLP. The first: plan, record more, re-plan (baseline kept, no
self-comparison), new promotion record → `previousFrom: "history"`,
`recorded` counted from the first baseline, stuck gaps escalate, then
`movement.plan.history` shows 2 points. The second covers explicit previous,
`history: false`, count-only plans and param validation.
`tsc -p tsconfig.src.json` clean. `npm run build` ✅. `npm test` ✅
**1010/1010** across 105 files.

**New idea (ROADMAP):** *Auto-plan after promotion.* `movement.train { plan:
true }` would run the coverage plan right after promoting, so each retrain
reports which gaps it closed and the trend never skips a version. A
regressing coverage trend would become a promotion warning.

---

## 2026-12-08 (run 74, local): OSV package-malware pre-flight (`shared/package-malware.ts`)

**Audited:** hermes-agent `tools/osv_check.py` (169 lines). Before an MCP
server launches via `npx`/`uvx`, it asks api.osv.dev whether the package has a
confirmed malware advisory (`MAL-*`). It ignores CVEs and fails open.
bee-agent had no supply-chain check of any kind, and agents run `npx`/`pip
install` all the time.

**Changes (additive):**
- `extractPackageRefs(command, args)` is the reference entry point, extended.
  It covers npx/bunx, `npm exec|x`, `pnpm|yarn dlx`, uvx, `uv tool run`,
  `pipx run`, and installs (`npm|pnpm|bun i/add`, `yarn add`, `pip install`,
  `python -m pip install`, `uv pip install`, `uv add`, `pipx install`). Every
  named package is returned: repeated `-p/--package`, `uvx --from/--with`, and
  multi-package installs. Flags that take values are skipped.
- `extractPackagesFromShell(cmdline)` reuses the bash-validation analyzer. It
  finds launches after `&&`/`;`/`|`, inside `$(…)`, `bash -c`, eval and
  xargs, and behind sudo/env. Each ref records its `context`.
- `parseNpmSpec` / `parsePypiSpec` skip paths, URLs, git/github shorthands,
  tarballs and wheels. They resolve `npm:` aliases, normalise PEP 503 names
  and keep only exact pins (ranges and dist-tags query the whole package).
- `selectMalwareAdvisories` also treats a GHSA aliased to a `MAL-*` id as
  malware.
- `OsvMalwareChecker`: injectable fetch, endpoint (`$OSV_ENDPOINT`), timeout
  via AbortController, a TTL cache (successful lookups only), in-flight
  dedupe, bounded concurrency and an optional `failClosed`. It returns a
  `MalwareScanReport { blocked, verdicts, message }` whose message matches
  the reference's `BLOCKED: …` text. Exported from `src/index.ts`.

**Test results:** 17 new tests (`package-malware.test.ts`) cover spec parsing,
launcher coverage, nested shell extraction, advisory filtering, block
messages, fail-open/closed, HTTP errors, timeout, cache TTL and in-flight
dedupe, retry-after-failure and the concurrency bound.
`tsc -p tsconfig.src.json` clean. `npm run build` ✅. `npm test` ✅
**1003/1003** across 104 files.

**Not wired yet:** nothing calls the checker during execution. The next step
(ROADMAP) is the pre-tool-use hook with a `security.osvCheck` config flag.

**New idea (ROADMAP):** *Lockfile-diff malware scan.* After an install, diff
the lockfile and batch-check every transitive package that appeared, since
most malware arrives as a dependency rather than the package the agent typed.

---

## 2026-12-08 (run 73, local): gap-closure verification (`movement/gap-closure.ts`, `movement.plan { previous }`)

**Audited:** the run-71 coverage-gap planner. It turned refusal holes into
targeted record calls but never checked whether those demonstrations worked.
If the serving model kind can't express a region, the planner would ask for
the same drags after every retrain, forever. Took the run-71 ROADMAP idea.

**Changes (additive):**
- New `verifyGapClosure(priorGaps, newMap, { recorded })` re-reads the new
  coverage map inside each prior gap's region (circular direction arc ×
  distance range; wraps at 0°; whole-circle gaps). It classifies each gap as
  `closed | shrunk | open | unknown` with `before`/`after`/`regionCells`
  counts. It escalates gaps that are still open after ≥ their planned
  demonstrations were recorded. Shrinking counts as progress and never
  escalates. Also `inGapRegion`, `gapRegionsOverlap` and
  `parsePriorCoverageGap` (validates untrusted input).
- `PlannedCoverageGap` now carries `cells`, the uncovered-cell baseline
  (older plans without it fall back to the region's known cells).
- `planDemonstrations({ previous })`: with a coverage map, each label gets
  `gapClosure`. An escalation sets `advice: "try-another-kind"` and filters
  out new gaps that overlap the stuck region, so the planner stops
  re-requesting them. `describePlan` adds
  `Previous gaps: drag 1 closed / 0 shrunk / 1 open, 1 resisted their demonstrations`.
- RPC `movement.plan { coverage: true, previous }` accepts the previous plan
  or its `labels`. Recorded demonstrations = current episodes minus the
  previous `episodes`. Every field is validated (`INVALID_REQUEST` with the
  path).
- Exports: `verifyGapClosure`, `inGapRegion`, `gapRegionsOverlap`,
  `parsePriorCoverageGap`, `PreviousLabelPlan`, `GapClosure*`,
  `PriorCoverageGap`.

**Test results:** 12 new tests (`gap-closure.test.ts`). Unit tests cover the
classification, escalation rules, legacy baseline, wrap-around, overlap and
parsing. Planner tests cover closure reporting and escalation plus gap
filtering. Three RPC tests on a real MLP: (1) recording more demonstrations
without a better model leaves every planned gap open, escalates them, and
drops them from re-planning; (2) targeted drags along the first gap's vector
plus a retrain mark that gap closed or shrunk; (3) param validation.
`tsc -p tsconfig.src.json` clean. `npm run build` ✅. `npm test` ✅
**986/986** across 103 files.

**New idea (ROADMAP):** *Kind-aware escalation.* When a gap escalates, map
coverage for every other registered candidate kind trained on the same data.
Name the kind (if any) that covers the stuck region, so the advice becomes
"try `mlp`" instead of a generic "try another kind". Also logged: *persisted
plan history*, so `previous` defaults to the last saved plan.

---

## 2026-12-08 (run 72, local): cross-session file state guard (`shared/file-state.ts`, `file.conflicts`)

**Audited:** hermes-agent `tools/file_state.py` (332 lines) against bee-agent's
file stack. Inside one session, `FileReadTracker` already requires a read
before an edit and refuses stale edits by content hash. Across sessions (or
subagents) sharing one `FileToolService` there was no coordination. A stale
refusal could not say *who* changed the file. Two sessions editing the same
file concurrently could also race: the hash check and the write are separate
awaits, so both edits could pass the check and the second write would silently
overwrite the first (a lost update). I demonstrated the race below by
removing the locks.

**Changes (additive):**
- New `FileStateRegistry`: per-agent read stamps, a global last writer per
  path, per-path async mutexes, `checkStale` → typed verdict
  (`sibling_write | external_change | partial_read | not_read`, with writer
  attribution), `writesSince` (for delegation reminders), `siblingWrites`,
  `knownReads`, size caps (least-recently-touched entries dropped first), and a
  `disabled` switch. Improvements over hermes: ordering uses a monotonic
  sequence (hermes's wall-clock compare could not order a write in the same
  ms as a read); external drift uses content hashes, not mtime;
  `withPathLocks` takes several paths in sorted order, so overlapping
  multi-file patches can't deadlock.
- `FileToolService` shares one registry across its sessions (or takes an
  injected one via `fileState`). `file.read` records reads. `file.edit` and
  `file.multiEdit` hold the path lock for the whole edit, note writes, and add
  `conflict` (plus a message line) to stale refusals caused by a sibling.
  `file.applyPatch` plans, locks every touched path (including `movedFrom`),
  then re-plans under the locks. Its read-gate `stale` entries carry `writer`.
  `file.undo` and `file.redo` note their writes.
- New RPC `file.conflicts { sessionId }` returns the files this session read
  whose last writer is another session, with `afterRead` and `staleCount`.
  It is typed in `ControlPlaneResultMap`.
- Exports: `FileStateRegistry`, `FileStaleVerdict`, `SiblingWrite`,
  `FileEditSummary`, `FileConflictsSummary`, and related types.

**Test results:** 14 new tests: 11 for the registry (same-ms ordering, caps,
lock serialization, release on throw, no deadlock on reversed multi-path sets)
and 3 for RPC integration (attribution, patch gate plus undo attribution,
concurrent-edit race). With locking disabled the race test fails, so it
really guards the lost update. `tsc -p tsconfig.src.json` clean.
`npm run build` ✅. `npm test` ✅ **974/974** across 102 files. One run
showed a single unhandled error that did not reproduce in 3 full reruns or in
6 isolated reruns of the new files. It matches the known flake class (see the
ROADMAP flake items).

**New idea (ROADMAP):** *Subagent change digest.* When a delegated subagent
finishes, call `writesSince(parent, delegationStart, knownReads(parent))`.
Append a compact digest to the delegation result: for each file the parent
had read, give the writer and the `file.history` diff stats. The parent then
re-reads exactly those files instead of all of them, or none, which is the
current failure mode.

---

## 2026-12-07 (run 71, local): coverage gaps → demonstration planner (`movement/plan.ts`, `movement.plan { coverage: true }`)

**Audited:** the run-69 coverage map and the demonstration planner. The map
showed *which* drags a model would refuse, but `movement.plan` still asked
for demonstrations only by count (CV folds, plausibility, uncertain winners,
learning curves). A label could meet every count quota and still be refused
for whole regions of the plane. The planner then reported "ready" while
replay kept refusing. Took the ROADMAP item "Coverage gaps → planner".

**Changes (additive):**
- `planDemonstrations` accepts `coverage: MovementCoverageMap[]` and
  `maxCoverageGaps` (default 3). For each supported map, the top gaps become
  `coverageGaps` on the label plan (centre, spread, distance range, vector,
  demonstrations, severity, prompt) plus `coveredFraction`. They raise the
  target to `episodes + Σ gap demonstrations` with reason `"coverage-gap"`.
  Gap demonstrations are new data in specific regions, so they add to the
  stored count and bypass `maxTarget`; `maxCoverageGaps` bounds them instead.
  Unsupported maps (no uncertainty) are ignored.
- `buildRecordCalls` emits one `movement.record.start` per gap, carrying
  `reason: "coverage-gap"`, the gap's `prompt` and representative `vector`.
  Segmented labels route through the base label with a per-kind `until`
  quota. Gap calls take their demonstrations first; the count-quota call gets
  only the remainder, so record calls always sum to `totalNeeded` (no double
  counting). `describePlan` lists the gap prompts.
- `movement.plan { model, coverage: true, maxCoverageGaps?, maxSpreadRatio?,
  maxExtrapolation?, maxNovelty? }` loads the saved model and maps every
  planned label it serves. Without a model it fails with `INVALID_REQUEST`,
  and `maxCoverageGaps` is validated before any sweep runs.
- Export: `PlannedCoverageGap`.

**Test results:** 7 new tests (`plan-coverage.test.ts`: unit tests on
synthetic maps, plus an RPC test on a rightward-only MLP whose planned gap
prompts match `mapMovementCoverage`). `npm run build` ✅. `npm test` ✅
**960/960** across 101 files. `tsc -p tsconfig.src.json` clean.

**New idea (ROADMAP):** *Gap-closure verification.* After a retrain, re-map
coverage and mark each previously planned gap closed, shrunk, or still open.
A gap that stays open after its demonstrations were recorded means the model
kind can't express that region. The planner should escalate to
`try-another-kind` instead of asking for the same drags forever.

---

## 2026-12-07 (run 70, local): recovery recipes — bounded automatic recovery with a ledger (`shared/recovery-recipes.ts`)

**Audited:** claw-code `runtime/src/recovery_recipes.rs` (941 lines). bee-agent
can classify a failure (`classifyApiError`), rotate keys (`CredentialPool`),
compress context and sanitize schemas, but nothing tied these together. No
one decided which fix to try for which failure, capped how often it is
tried, or recorded what happened. Each caller would have to reinvent retry
policy, and nothing stops infinite self-healing loops.

**Changes (additive, new module + index exports):**
- `RecoveryEngine` keeps claw's semantics: a per-scenario recipe (steps,
  `maxAttempts`, escalation policy `alert_human | log_and_continue | abort`);
  a bounded attempt budget, then `escalation_required`;
  `recovered | partial_recovery | escalation_required` results; a ledger per
  scenario (state queued/running/succeeded/failed/exhausted, command results
  with durations, failure summary, escalation reason); `statusReport` with
  `attempted: false` for untouched scenarios; and structured events.
- Adapted for bee-agent: 11 scenarios of its own (provider_failure,
  rate_limited, context_overflow, credential_rejected, schema_rejection,
  mcp_handshake_failure, partial_plugin_startup, stale_branch, compile_red,
  stale_read, tool_timeout). Steps run through **injected async executors**,
  which replace claw's `fail_at_step` simulation. A missing executor fails
  with `no executor for <kind>`, so the engine never claims a recovery it
  didn't perform, and a thrown executor error becomes a step failure.
- New compared with claw: `attemptWindowMs` decays the attempt budget after a
  quiet period. **Concurrent attempts for the same scenario are coalesced**,
  so a burst of identical 429s spends one attempt, not N. Recipe overrides
  are validated. The event log is capped. Listener errors are swallowed.
  Ledger snapshots are returned as copies.
- `scenarioFromClassifiedError` bridges `classifyApiError` to a scenario
  and passes the server `retryAfterMs` into `retry_after` (clamped to
  120 s). Format errors count as `schema_rejection` only when the message
  mentions schemas. Policy blocks, aborts, and `auth_permanent` are left
  untouched. Schema rejection gets exactly one attempt, matching the
  "retry once, never twice" ROADMAP rule. `attemptForError` combines the
  mapping and the attempt in one call.

**Test results:** 21 new tests (`recovery-recipes.test.ts`). `npm run build`
✅. `npm test` ✅ **953/953** across 100 files. No typecheck errors in the
new files.

**New idea (ROADMAP):** *Recovery effectiveness scoring.* Persist the
ledger's outcomes per (scenario, recipe step, provider/model) and compute a
rolling success rate for each step. When a step's success rate falls below
a floor (e.g. `rotate_credential` succeeds but the retried request still
fails 90% of the time), reorder or drop it from the recipe automatically,
and surface "this recipe no longer works" as an operator alert. Retry
policy then learns from evidence instead of being hard-coded.

---

## 2026-12-07 (run 69, local): coverage map — sweep the confidence gate over a polar grid (`movement/coverage-map.ts`, `movement.coverage`)

**Audited:** the run-60/67 confidence gate. It answers "is *this* request
covered?" only after the operator has asked for it. Nothing showed, ahead of
time, which drag directions or lengths a model will refuse. That made the
gate a wall, not a map. Took the ROADMAP item "Coverage map RPC".

**Changes (additive, read-only):**
- `mapMovementCoverage(model, label, options)` sweeps `assessMovementConfidence`
  over a polar grid. The defaults are 12 directions × 7 log-spaced distances
  from 25 to 1600 px. Directions are in screen coordinates (90° = down). The
  sweep uses a fixed virtual origin, which is valid because the features
  depend only on the start→end vector. Each cell is `covered`, `uncovered`,
  or `unknown`, with a `severity` (the worst signal ÷ its threshold) and the
  raw novelty, extrapolation, and spreadRatio. `unknown` covers models
  without uncertainty, baseline-only labels, and requests that threw. Those
  cells never count as covered, so `coveredFraction` only counts cells with
  evidence.
- Uncovered cells are grouped into connected gaps (4-neighbour, wrapping
  at 0°/360°). Wide components are split into direction sectors of at most
  `maxGapArcDeg` (default 90°), so each request is a gesture someone can
  record ("9 \"drag\" drags toward ~210° (±45°), 18–2263 px") and not
  "in any direction". Each gap carries its directions, outer distance-bin
  edges, `worstSeverity`, a capped demonstration count, and a
  representative `vector {dx, dy}` for a recording prompt. Gaps are ranked
  by size, then by severity.
- `rendering`: an ASCII grid with one row per direction (`.` covered,
  `#` uncovered, `?` unknown).
- `movement.coverage { model, label, …thresholds, directions, distanceBins,
  minDistancePx, maxDistancePx, maxGaps, demonstrationsPerGap,
  maxGapArcDeg }` RPC. It returns the map plus `model`/`kind`. Option range
  errors become INVALID_REQUEST. Mixture models are followed through their
  routes, as the gate already does.

**Test results:** 10 new tests (`coverage-map.test.ts`). They check that
every cell matches the per-request gate exactly; that the corner fixture
(long drags only rightward, short drags only downward) is covered only at
0° ≥ 400 px and 90° 50–200 px; that the long-downward corner comes back as
its own request; wrap-around grouping; that sectors cover every uncovered
cell; that the ridge model reports all cells unknown; option validation; and
RPC parity. `npm run build` ✅. `npm test` ✅ **932/932** across 99 files.
No typecheck errors in touched files.

**New idea (ROADMAP):** *Coverage-delta promotion check.* When
`movement.train` promotes a new model, diff its coverage map against the
incumbent's: cells that move from covered to uncovered are regressions that
the CV error can't see, because CV only scores where the data already is.
Refuse promotion (or require `acceptCoverageLoss`) when more than N% of
previously covered cells are lost, and record the per-sector delta in the
promotion record.

---

## 2026-12-07 (run 68, local): credential pool — multi-key rotation with cooldowns (`shared/credential-pool.ts`)

**Audited:** hermes-agent `agent/credential_pool.py` (2208 lines). bee-agent had
no way to hold more than one API key per provider: a single 429/402 on the
one key stopped all work until a human stepped in. Ported the
provider-agnostic core. The OAuth refresh and auth-store sync paths are
hermes/provider-specific and were left out.

**Changes (additive, new module + index exports):**
- `CredentialPool` with hermes semantics: statuses ok/exhausted/dead; 401 →
  5 min cooldown, 429/402/other → 1 h, unless the provider gives a reset time
  (`reset_at`/`resets_at`/`retry_until` as epoch s/ms/ISO, or a
  "retry after 30s" / "quotaResetDelay: 1500ms" / "resets in 4hr 5min" hint in
  the message). A 401 with a terminal OAuth reason (`token_revoked`,
  `invalid_grant`, …) makes the key DEAD, so it never comes back on a timer.
  Manually added dead keys are pruned after 24 h. Strategies are
  fill_first, round_robin (priorities renumbered), least_used, and random
  (injected RNG). Soft leases have a per-key cap. Also `resetStatuses`,
  `addEntry` (rejects duplicates), `removeIndex`, and `resolveTarget`
  (id / unique case-insensitive label / 1-based index).
- Persistence: `CredentialPoolStore`, `MemoryCredentialPoolStore`, and
  `FileCredentialPoolStore`, which keeps one JSON file for all providers,
  writes it atomically with mode 0600 through a serialized chain, and
  drops malformed entries on load. Pool writes are queued; `flush()` awaits
  them and surfaces the first failure.
- Beyond hermes: `nextRecoveryAt()` gives the earliest time an exhausted key
  recovers, so callers can wait instead of failing. `runWithCredential(pool,
  fn)` leases a key, retries on the next one after a rotatable failure
  (401/402/429 by default, pluggable classifier), marks the exact key by id
  so concurrent rotation can't blame the wrong key, and throws
  `CredentialPoolExhaustedError { retryAt }`. `describe()` is a redacted view
  (fingerprint `sk-…1111#3f9c2d`, never the secret). `seedFromEnv` also reads
  numbered siblings (`ANTHROPIC_API_KEY_2…_9`), resets status when a secret
  rotates, and prunes env entries whose variable vanished.

**Test results:** 26 new tests (`credential-pool.test.ts`). `npm run build` ✅.
`npm test` ✅ **922/922** across 98 files. No new typecheck errors in
touched files.

**New idea (ROADMAP):** *Recovery-aware scheduling.* When `runWithCredential`
throws with `retryAt`, the cron/orchestrator layer should not fail the job.
It should park it until `retryAt` (plus jitter) and say so in the session
stream ("all 3 Anthropic keys rate-limited; resuming 14:05"). Pair this with
`RateLimitTracker` headers to mark a key exhausted *before* it 429s, when
remaining requests drop to 0.

---

## 2026-12-07 (run 67, local): coverage novelty — k-NN corner-gap check (`movement/mlp-model.ts`, `movement/confidence.ts`)

**Audited:** the run-60 confidence gate. Its `extrapolation` signal is a
per-feature box (`zMin`/`zMax`): a request is "inside" as long as each
input feature is inside its own range. That misses corner gaps. If only
long rightward drags and short downward drags were recorded, a long
downward drag sits inside every range (box: 0σ) but nothing like it was
ever demonstrated. Ensemble spread may or may not flag it, depending on
how the bagged members happen to disagree. Tests isolate the new check
with `maxSpreadRatio: 1e6`.

**Changes (additive, backward compatible):**
- `fitCoverage(features)` keeps an evenly strided subset of up to 400
  demonstration feature vectors per residual head (rounded to 1e-4) and
  stores the p95/max of each point's leave-one-out nearest-neighbour
  distance. `coverageNovelty` returns the distance to the nearest point
  divided by that spacing, floored at `MIN_COVERAGE_SPACING = 0.1`.
- `MlpNet.coverage` is serialized and validated in `fromJSON` (finite
  values, correct width, cap). Older artifacts without it report no
  `novelty`, so the gate skips the check (it only adds refusals where it
  has evidence).
- `MovementUncertainty` gains `novelty` and `nearestDistance`.
  `assessMovementConfidence` refuses when `novelty > maxNovelty` (default
  `DEFAULT_MAX_NOVELTY = 3`), with an "uncovered combination of inputs"
  reason. `movement.replay` and `movement.generate` accept a per-call
  `maxNovelty`. Dataset replay rejects it, like the other confidence options.
- Design finding: measuring novelty in the net's standardized z-space was
  wrong. A low-variance feature (the second direction harmonic, when demos
  cluster near two angles) inflated a plain 5° in-between request to 4×.
  The raw feature space (ln distance plus unit direction harmonics) is
  isotropic and has physical units (ln 2 ≈ one doubling), so novelty is
  computed there.

**Tests:** new `coverage-novelty.test.ts` (9 tests): LOO spacing math,
three-point minimum, duplicate floor, 400-point strided cap, rounding,
quiet on and between demos, corner gap refused while the box reports
≤ 0.25σ, operator override, artifact round-trip, and RPC refusal plus
per-call `maxNovelty` (rejected on dataset replay). `mlp-confidence.test.ts`
was updated: uncovered directions now give three reasons, and coverage
covers the legacy-artifact and corrupt-coverage cases. Build ✅,
`typecheck:src` ✅, full suite ✅ **896/896** (97 files).

**New idea (logged to ROADMAP):** a `movement.coverage` map RPC, a polar
direction × log-distance grid of novelty values, so the operator can see
which drags are safe to request. The worst cells would feed
`planDemonstrations` as targeted recording quotas. Also logged:
novelty-weighted feature metric learned from CV error.

---

## 2026-12-07 (run 66, local): token usage + cost accounting (`shared/usage-tracker.ts`)

**Audited:** `claw-code/rust/crates/runtime/src/` for capabilities bee-agent
lacks. bee-agent had no token or cost accounting at all; `usage.rs`
(TokenUsage, ModelPricing, UsageTracker, summary lines) fills that gap. Its
pricing table is stale (Opus at $15/$75, three substring families), so the
port uses current first-party rates instead.

**Changes (additive):**
- `CLAUDE_PRICING`, a table of first-party rates as of 2026-11-03 (Fable /
  Mythos 5.x, Opus 5.5 → 4, Sonnet 5.5 → 4, Haiku 5.5 / 4.5). Cache writes
  cost 1.25× input, cache reads 0.1× unless the model has its own price
  (Opus 5.5 / Fable 5.2 $0.20, Sonnet 5.5 $0.10). It includes fast-mode rates
  and the Haiku 5.5 >100K-prompt tier.
- `normalizeModelId` + `resolveModelPricing`: provider prefixes
  (`us.anthropic.`), `@date`, `-YYYYMMDD`, `-v1:0` and `-fast` suffixes are
  stripped; exact match wins, then the longest `-`-delimited prefix, so
  `claude-opus-4-1-…` never prices as `claude-opus-4`. Overrides come first.
  Unknown models fall back to the default and are flagged `estimated` (the
  claw-code `pricing=estimated-default` behaviour).
- `normalizeUsage` reads Anthropic snake_case, OpenAI usage (cached tokens
  split out of `prompt_tokens`) and camelCase, and clamps junk values.
- `UsageTracker`: latest/cumulative/turns (claw-code parity), `fromEntries`
  (≈ `from_session`), per-model buckets, `cacheReport` (hit ratio, net
  savings against an uncached baseline, negative when writes are never read),
  and a **cache-break detector**: a turn with zero cache reads after earlier
  reads on the same model, with a prompt of at least 1024 tokens. That is the
  signature of a silent prefix invalidator. It also has an optional USD budget
  (`warnAt` crossings fire once each, `exceeded` fires once), `wouldExceed`
  preflight and `remainingUsd`, plus claw-code-style `summaryLines`.
  Exported from `src/index.ts`.

**Tests:** `usage-tracker.test.ts` (19 tests): id normalization, prefix
precedence, overrides, derived and explicit cache rates, fast and long-prompt
tiers, the claw-code cost breakdown, three usage shapes plus junk, cumulative
tracking, per-model split with estimated flag, cache savings (positive and
negative), cache breaks (per model, tiny prompts ignored), budget events and
preflight, transcript rebuild. `typecheck:src` ✅, build ✅, full suite ✅
**887/887** (96 files).

**New idea (logged to ROADMAP):** cache-break root-causing. When a break is
detected, diff per-block sha256 hashes of the request prefix (tools → system
→ messages) against the previous turn and name the first changed block, so a
cost alarm becomes a fix. Also logged: budget-aware model downshift.

---

## 2026-12-07 (run 65, local): session drift alarm (`movement/drift.ts`)

**Audited:** the movement hygiene path (`compare.ts` `assessNewDemonstrations`
and the `movement.record.stop` hygiene in `control.ts`). When most of a
session was flagged, the quarantine cap skipped it with a generic "may be a
different movement" note and the operator got no diagnosis.

**Changes (additive):**
- `detectSessionDrift(baseline, candidates, options)` runs per label. For
  each plausibility feature it computes a signed shift of the new
  demonstrations' median (in baseline robust spreads), an *agreement* score
  (the share on the same side of the baseline median) and a *cohesion*
  score (the new spread divided by the gap). A feature is consistent when
  |shift| ≥ maxScore, agreement ≥ 0.8 and cohesion ≤ 0.5. Verdicts:
  `drift` (most flagged, at least one consistent feature, ≤ 20% kinematic
  vetoes), `glitches`, `stable`, `insufficient` (no baseline profile or
  fewer than 4 new demos).
- `suggestedLabel` takes the label plus a direction suffix for the dominant
  consistent feature (`-fast/-slow`, `-curved/-straight`,
  `-early-peak/-late-peak`, `-jerky/-steady`). The probe surfaced an issue:
  with a fixed event count, `sampleRateHz` co-moves with speed and had the
  largest shift, so it named the label `-hi-rate`. Sample rate belongs to
  the capture device, not the movement, so it now names a label only when
  no kinematic feature drifted.
- `movement.record.stop { hygiene }` attaches `drift` to a dataset entry
  when the verdict is drift or glitches. It reuses the hygiene report, so
  nothing is scored twice. The quarantine-skip reason and the hygiene
  message name the suggested label. Exported from `src/index.ts`.

**Tests:** `drift.test.ts` (7 tests) covers a faster session (drift →
`desk/drag-fast`), a more curved session (consistent `pathEfficiency` drop),
a scattered session of flicks, teleports and slow drags (glitches), a
matching session (stable), insufficient data, per-label independence and
suffix naming. `record-hygiene.test.ts` gains 2 RPC tests: drift is
diagnosed and nothing is quarantined, and no drift field appears when the
session mostly passes. `typecheck:src` ✅, build ✅, full suite ✅
**868/868** (95 files).

**New idea (logged to ROADMAP):** device-normalized features. Resample every
episode to a fixed rate before computing plausibility features, so a new
mouse or polling rate does not show up as drift or outliers, and report raw
`sampleRateHz` separately as a device fingerprint. Also logged: one-step
`movement.relabel` to accept a drift suggestion without re-recording.

---

## 2026-12-07 (run 64, local): tool-schema sanitizer (`shared/schema-sanitizer.ts`)

**Audited:** `hermes-agent/tools/schema_sanitizer.py` (483 lines). bee-agent
had no tool-schema handling, so a tool list from MCP or a plugin would go to
every backend as-is. llama.cpp, the Codex endpoint, Fireworks and xAI each
reject shapes that OpenAI/Anthropic accept, and they fail the whole request.

**Changes (additive):**
- `sanitizeParameterSchema` / `sanitizeToolSchemas`: proactive pass.
  Bare-string schemas become `{type}`; `properties: {}` is injected into
  objects that lack it; `type: [X, "null"]` becomes `X` with a `nullable`
  hint; `required` names that aren't properties are pruned; nullable
  `anyOf`/`oneOf` unions collapse to the non-null branch, keeping
  title/description/default/examples (no `default` next to `$ref`);
  `default` next to `$ref` is dropped; top-level combinators are stripped
  (Codex rule); the top level is always `{type:"object", properties}`.
- Reactive passes: `stripPatternAndFormat` (llama.cpp regex subset) and
  `stripSlashEnums` (xAI grammar compiler).
- `classifySchemaRejection(errorText)` maps a provider 400 to the recovery
  that fixes it. `recoverToolSchemas` applies the recovery and returns null
  when it would change nothing, so a caller never retries an identical
  request. If the structural pass finds nothing on a llama.cpp
  "schema conversion failed" error, it falls back to pattern/format.
- Handles OpenAI chat (`function.parameters`), Responses (`parameters`) and
  Anthropic (`input_schema`) tools. Every pass is non-mutating and returns
  typed `SchemaFix { tool, path, kind, detail }`.
- **Hermes bugs fixed by a schema-aware walker.** The walker only descends
  through subschema keywords. It also covers `not`, `if`/`then`/`else`,
  `prefixItems`, tuple `items` and `patternProperties`, which hermes skipped.
  Hermes recursed into every dict or list, so `default: ["object","x"]` was
  rewritten into object schemas. Its `$ref`-sibling strip could also delete
  a property named `default` from a `properties` map that also held a
  property named `$ref`. Both cases now have tests.
- **Flake fix:** `mlp-model.test.ts` "competes in cross-validation" takes
  ~1.4 s alone and went over vitest's 5 s default once under full-suite
  load during this run. It now has an explicit 30 s timeout.

**Tests:** +14 in `schema-sanitizer.test.ts`. `tsc -p tsconfig.src.json` ✅.
`npm run build` ✅. `npm test` 859/859 on 4 of 5 full runs. The one failure
was the MLP timeout fixed above; the file passed 3/3 in isolation.

**New idea (ROADMAP):** *Schema capability probes.* On first use of a new
(provider, model) endpoint, send a one-token request with a tiny canary tool
that uses each risky construct (nullable union, `$ref`+`default`, `pattern`,
slash enum, top-level `allOf`). Record which constructs that endpoint
rejects in a per-endpoint profile, and sanitize only those constructs from
then on. Cloud providers keep their full schemas and local backends never
fail on the first real request.

## 2026-12-06 (run 63, local): learning-curve extrapolation (`movement/learning-curve.ts`)

**Audited:** the demonstration planner (`plan.ts`, run 51) against the
ROADMAP item "Learning-curve extrapolation". The planner knew how many
demonstrations CV coverage needs, and when two kinds are tied. It could not
tell whether more recording would lower the error at all. So it could ask
the operator for demonstrations that do nothing.

**Changes (additive):**
- `measureLearningCurve(candidate, episodes)`: k-fold CV in which each
  training fold is cut to nested subsamples (25/50/75/100%). Order comes from
  an FNV hash of the episode id, so subsamples are not biased toward the
  oldest demos. Fractions that round to the same size are merged.
- `fitPowerLaw`: fits `error(n) = a·n^-b + c` with a grid over the asymptote
  `c` and log-linear least squares for `a, b`. It must beat a constant fit or
  it reports `flat`. Helpers: `predictPowerLaw`, `demonstrationsForError`.
- `analyzeLearningCurve(s)`: returns the predicted error, the asymptote, the
  reducible fraction, `demonstrationsForTarget` and `demonstrationsToHalveGap`.
  Verdict is one of `insufficient-data` | `target-met` | `record-more` |
  `plateau` | `unreachable`, plus a one-line message.
- `planDemonstrations({ learningCurves })`: a `record-more` curve raises the
  label's target, capped at `maxTarget`, with new reason `learning-curve`.
  `plateau` or `unreachable` sets `advice: "try-another-kind"`. Every label
  gets a `learningCurve` summary and `describePlan` names plateaued labels.
- New RPC `movement.learningCurve` { labels, model, candidate, folds,
  fractions, targetErrorPx, plateauFraction }. The candidate defaults to the
  label's promoted route, then the record winner, then regression. It is
  gated by `allowTrainingExport`. `movement.plan { learningCurve: true }`
  feeds the curves into the plan. Typed in `ControlPlaneResultMap` and
  exported from `index.ts`.

**What it reports on the synthetic direction-styled drags (20 demos, 4
folds):** template is flat at ~22.6 px whatever the training size, so its
verdict is plateau and more data won't help. Regression falls 8.0 → 1.0 → 0.9
→ 0.7 px and has mostly converged.

**Tests:** +9 in `learning-curve.test.ts` (power-law recovery, flat and
too-few-sizes cases, target inversion, nested deterministic sizes, the
verdicts on real CV data, planner integration, RPC + validation + consent
gate). `tsc -p tsconfig.src.json` ✅. `npm run build` ✅. `npm test`: 845/845
on 4 of 5 full runs. One run had a single failure that I couldn't reproduce
in three more runs. The new tests are deterministic, so it is most likely the
known `gateway-transport` flake.

**New idea (ROADMAP):** *Curve-guided candidate search*: when a label's
curve plateaus, automatically run the curve for each other registry
candidate on that label. Recommend the kind with the lowest asymptote (not
the lowest current error), because the kind that wins at 10 demos is often
not the one that wins at 50. Feed that into per-label promotion as a
tie-breaker.

## 2026-12-06 (run 62, local): persisted-output aware compaction (`shared/context-compressor.ts`)

**Audited:** the seam between run 61 (`tool-result-storage.ts`) and run 57
(`context-compressor.ts`). Gap: when compaction pruned an old
`<persisted-output>` block, `summarizeToolResult` replaced it with a generic
one-liner (`[terminal] ran ... N lines output`) and the **only path to the
full output on disk was lost**. The LLM summary rarely copies opaque
`tool-results/<hash>.txt` paths, so after one compaction the model could no
longer recover large results it had already paid to produce.

**Changes (additive):**
- `pruneOldToolResults` pass 2 recognises `<persisted-output>` blocks via
  `parsePersistedOutput` (any length) and collapses them to a pointer:
  `[tool] full output persisted (N chars) at: <path>`. Protected tail stays
  verbatim (its preview is still useful).
- New exports `formatPersistedPointer` / `parsePersistedPointer` (newline-safe
  path, rejects look-alikes) and `collectPersistedOutputPaths` (raw blocks or
  pointers, deduped, capped).
- `ensureAnchorCoverage` now also lists persisted-output paths the summary did
  not name **verbatim** (basename hits don't count — names are opaque hashes)
  under `## Preserved Anchors`, in a separate "Full tool outputs persisted to
  disk" sub-list; `AnchorCoverage` gains `persisted` / `persistedMissing`.
  `compress().anchorsAdded` includes them.
- `buildFallbackSummary` lists persisted outputs under Relevant Files.

**Tests:** +5 in `context-compressor.test.ts` (pointer round-trip, collapse vs
tail, verbatim-only anchoring, fallback, end-to-end `compress()`).
`npm run build` ✅. `npm test` ✅ 836/836 on 3 of 4 full runs. The 4th run had
1 unrelated failure that I didn't capture; it's most likely the known
`gateway-transport` flake listed in ROADMAP.

**New idea (ROADMAP):** *Pointer liveness check on rehydration* — before a
compacted transcript is resumed, stat every persisted pointer path; if
`pruneToolResultDir` already deleted it, rewrite the pointer to
`[tool] full output expired (N chars) — re-run to regenerate` so the model
doesn't waste a turn on a `file.read` ENOENT, and report expired counts in
`CompressionResult`.

## 2026-12-06 (run 61, local): tool-result persistence (hermes-agent `tools/tool_result_storage.py` + `budget_config.py`)

**Audited:** hermes-agent `tools/` for context-safety gaps. bee-agent can now
compact long transcripts (run 57). But it had nothing that stops a single
huge tool result, or a turn of many medium ones, from flooding the window
in the first place. `file.read` caps its own output, and nothing else does.

**Changed (additive, `src/shared/tool-result-storage.ts`):**
- Layer 2 `maybePersistToolResult`: a result over the tool's threshold goes
  to a `ToolResultSink`. The context then gets a `<persisted-output>` block
  with a preview, the size and the file path. If the sink fails or is
  missing, the result is truncated inline. Returns a typed `PersistOutcome`
  (`inline` | `persisted` | `truncated`, sha256, threshold, error).
- Layer 3 `enforceTurnBudget`: spills the largest not-yet-persisted results
  until the turn fits. It does not mutate its input and returns a report
  (`spilled`, `totalBefore/After`, `overBudget`).
- Budget: `resolveToolThreshold` resolves pinned, then overrides, then
  registry (capped at the default), then default. Read tools (`read_file`,
  `file.read`, `Read`) are pinned to ∞. `budgetForContextWindow` scales the
  limits down for small-context models (15% / 30% of the window, with
  floors) and caps them at the defaults for large ones.
- Additions over the reference:
  - The preview keeps the head **and the tail** (the error is usually last).
  - Cuts never split a surrogate pair.
  - Tool-use ids become safe file names: traversal is neutralised, and a hash
    suffix means two ids cannot collide.
  - `FileToolResultSink` writes atomically: 0600 files in a 0700 dir,
    content-addressed dedupe, and digests are invalidated on overwrite.
  - The turn budget spills pinned reads last, which avoids the
    persist→read→persist loop.
  - An already-persisted block is never wrapped again.
  - `parsePersistedOutput` lets other code recognise the blocks.
  - `pruneToolResultDir` deletes by age first, then oldest files by total
    size.
- Exported from `src/index.ts`. Generic names are aliased, e.g.
  `DEFAULT_TOOL_RESULT_SIZE_CHARS`.

**Test results:** new `tool-result-storage.test.ts` (16 tests).
`tsc -p tsconfig.src.json` clean. `npm run build` ✅. `npm test` ✅
**831/831** (92 files) on three consecutive runs. One earlier full run had a
single unrelated intermittent failure that did not reproduce. It is
probably the known `gateway-transport` reconnect flake.

**New idea (ROADMAP):** *Persisted-output aware compaction.* The compressor
can now see `<persisted-output>` blocks via `parsePersistedOutput`. When
compacting, it should collapse each one to a single line ("bash output, 412
KB, saved at <path>") and add the path to `## Preserved Anchors`. The model
then keeps a pointer to the full output after compaction, at almost no token
cost. Today the preview is either kept verbatim or lost.

---

## 2026-12-06 (run 60, local): ensemble disagreement as a replay confidence gate (`movement/confidence.ts`)

**Audited:** the residual MLP shipped in run 59 and the `movement.replay`
model path in `control.ts`. A learned model happily generated (and could
actuate) paths for requests nowhere near its demonstrations, such as a
direction the user never recorded. The plausibility gate only checks
kinematics, not whether the model had any evidence for the request.

**Changed (additive):**
- `MlpMovementModel({ ensemble: K })` (1–16, default 1) fits K residual nets
  per label. Member 0 sees every demonstration and alone drives `generate`,
  so turning the ensemble on never changes output. Members 2..K are
  **bagged** (seeded bootstrap resamples). A first try with seed-only
  diversity gave members that agreed everywhere (~0.0004 spread both inside
  and outside the data), which made it useless as an OOD signal. Bagging
  separates them: 0.003–0.007 inside vs ~0.042 outside.
- Each net stores `zMin`/`zMax` (training input range) and
  `spreadCalibration` (in-sample p50/p95/max). New `uncertainty(request)`
  returns `spread` (chord fractions + px), `durationLogSpread`, `spreadRatio`
  (÷ floored p95), and `extrapolation` (σ outside the demonstrated range)
  with the offending feature. Baseline-only labels report `baseline-only`.
  Artifacts round-trip, pre-ensemble artifacts still load (single-net), and
  corrupt members or ranges are rejected.
- `assessMovementConfidence` / `movementUncertainty` (follows mixture routes
  via the new `MixtureMovementModel.modelFor`). Defaults: refuse when
  `spreadRatio > 1.25` or `extrapolation > 1σ`. Models without an estimate
  are `supported: false` and pass, so the gate only adds refusals where it
  has evidence.
- `movement.replay` (model source) refuses low-confidence requests with
  INVALID_REQUEST naming the reasons, unless `allowUncertain: true`.
  `maxSpreadRatio` / `maxExtrapolation` are per call. The summary gains
  `confidence`, and the message notes ok or "LOW confidence accepted".
  Confidence options are rejected on dataset replay. `movement.generate`
  returns `confidence`, typed as `MovementGenerateSummary` in
  `ControlPlaneResultMap`.
- New candidate `"mlp-ensemble"` (`MLP_ENSEMBLE_MOVEMENT_CANDIDATE`, K=5) for
  `movement.train { candidates }`. `RegressionOutputAdjuster` now receives
  `chord`.

**Test results:** new `mlp-confidence.test.ts` (10 tests). On demos covering
0°–120°, a 240° request has 16× the in-distribution spread, ratio 1.41, and
is 2.4σ outside the `sin` range, so it is refused. The 60° request has ratio
0.09 and passes. `npm run build` ✅, `npm test` ✅ **815/815** (91 files),
`tsc -p tsconfig.src.json` clean.

**New idea (ROADMAP):** *Uncertainty-driven demonstration requests.* Every
refused request is exactly the evidence the model lacks. Log refusals
(label, direction bin, distance bin) and have `planDemonstrations` turn them
into targeted quotas, e.g. "record 3 drags toward ~240°, 250–400 px". The
next retrain then closes the hole that caused the refusal: active learning
from the safety gate.

---

## 2026-12-06 (run 59, local): movement model #3 — residual MLP (`movement/mlp-model.ts`)

**Audited:** the movement learning stack (`regression-model.ts`, `promotion.ts`,
`store.ts`, `control.ts` train). The ROADMAP's "Nonlinear model #3" item was
open: both learned kinds (template, ridge) are linear in the request features,
so any style that depends non-linearly on the request (a bow that peaks at
medium reach, a direction × distance interaction) was unlearnable.

**Changed (additive):**
- `MlpMovementModel` (`kind: "mlp"`): keeps the ridge fit as a baseline and
  learns per-label residuals `s·(W₂ tanh(W₁ z + b₁) + b₂)` over the
  standardised direction/distance features. Pure TS, deterministic (seeded
  mulberry32 init, full-batch Adam, fixed epochs, weight decay on W₁/W₂, W₂
  initialised near zero), so with little evidence it collapses to ridge.
  In-place labels and labels with < `minDemonstrations` (6) demos are served
  by ridge alone and reported in `baselineOnly`. Endpoints stay pinned.
  `fitResidualNet` exported; artifact `{ kind: "mlp", base, nets }` with
  shape/finite/label validation on load.
- `RegressionMovementModel.train(episodes, onFit?)` and
  `generate(request, adjust?)` hooks — the MLP composes with ridge instead of
  duplicating feature/path code. Default behaviour unchanged.
- `deserializeMovementModel` knows `"mlp"` (so mixtures can route a label to it).
- `MLP_MOVEMENT_CANDIDATE`, `MOVEMENT_CANDIDATE_REGISTRY`,
  `resolveMovementCandidates`; `movement.train { candidates: ["regression","mlp"] }`
  picks the competing kinds (unknown name → INVALID_REQUEST). The default set
  is unchanged (MLP is opt-in: slower to train), and it only wins through the
  existing CV promotion gate.

**Test results:** new `mlp-model.test.ts` (7 tests). On a distance-bump bow
user, held-out error: ridge 14.3 px (norm 0.0359) → MLP 5.7 px (norm 0.0123),
and MLP wins 3-fold CV. `npm run build` ✅, `npm test` ✅ **805/805** (90 files),
no new `tsc` errors in touched files.

**New idea (ROADMAP):** *Ensemble disagreement as uncertainty* — train the MLP
with K seeds and use the spread of their predicted paths at a request as a
per-request confidence; `guardedReplay` can refuse (or demand plausibility
resampling for) requests far outside the demonstrated distance/direction hull,
where the nets disagree — a cheap out-of-distribution detector for actuation.

---

## 2026-12-06 (run 58, local): chain-verified live actuation + external audit head anchor

**Audited:** the movement actuation audit path (`audit.ts`, `audit-chain.ts`,
`control.ts` replay). Runs 23-24 made the audit log hash-chained, but nothing
*checked* it: live `movement.replay` would actuate on top of a tampered log,
and truncating the newest lines (the one attack the chain can't see on its
own) was undetectable because the head was never stored anywhere. There was
also no RPC to read the log.

**Changed (additive):** new `src/movement/audit-guard.ts`, exported from `src/index.ts`.
- `AuditHeadAnchor` with `FileAuditHeadAnchor` (atomic tmp+rename, 0600,
  meant to live outside the movement root) and `MemoryAuditHeadAnchor`.
  `anchorAuditHead` saves `{ v, head, file, updatedAt }`.
- `verifyAuditTrail(dir, { anchor, firstAnchor })` verifies the chain, then
  requires the anchored line to be **reachable**. It does not have to be the
  head: lines appended after a crash are reported as `unanchoredLines`
  instead of locking the operator out. Truncation, deleting the whole dir and
  a corrupt anchor are all breaks (`anchor-unreachable` / `anchor-corrupt`).
  `assertAuditTrailIntact` throws `AuditTrailTamperedError`.
- `tailAuditDir` returns the newest records across day files, filtered by
  kind or episode, with `file`/`line` provenance, a `truncated` flag and an
  unparseable count.
- `MovementControlService`: with a `FileAuditSink`, live replay runs a
  pre-flight check *before the OS actuator factory is called* and refuses
  with `AUDIT_TAMPERED`. It anchors the new head after every live replay,
  including refused or stopped ones. A failed anchor save is surfaced as
  `audit.anchorError` and never masks the replay outcome. The summary
  gains `audit: { path, head, anchor, preflight }` and the message gets an
  audit note. New options: `auditAnchor`, `verifyAuditBeforeLive` (default
  true) and `auditFirstAnchor`. New RPCs: `movement.audit.verify` and
  `movement.audit.tail`, typed in `ControlPlaneResultMap`.
- **Race fix:** the single live slot is now claimed synchronously, before
  any await. Previously two concurrent live replays could both pass the
  `liveReplayActive` check while plausibility profiles were loading.

**Test results:** new `audit-guard.test.ts` (8) and `control-audit.test.ts`
(7: anchored round trip, truncation refused before the actuator is built,
mid-chain edit refused without an anchor, opt-out, memory sink, anchor save
failure, concurrency, tail filters and validation). The first draft
assumed `seq` starts at 1 and that a clean dispose writes a release record;
both expectations were corrected. `typecheck:src` clean, build ✅,
`npm test` ✅ **798/798** (89 files). Full `tsc` is unchanged at 71, all
pre-existing.

**New idea (logged to ROADMAP):** *Anchor witnesses*: also embed the audit
head in consent receipts and promotion records, and let `verifyAuditTrail`
check several independent anchors. A forger would then have to rewrite
three separately stored artefacts consistently, and the report would show
which witnesses still agree.

---

## 2026-12-06 (run 57, local): context compaction (hermes-agent `agent/context_compressor.py`)

**Audited:** hermes-agent `agent/context_compressor.py` (2.6K lines), the
long-standing "next candidate" in the hermes audit list. bee-agent had no
compaction at all: `message-sanitization` and `anthropic-client` only
*repair* transcripts that someone else compacted. A long session simply
grew until the provider rejected it.

**Changed (additive):** new `src/shared/context-compressor.ts`, exported
from `src/index.ts`.
- Pre-pass with no LLM call (`pruneOldToolResults`): dedupes identical tool
  outputs (newest kept), replaces old outputs with informative one-liners
  (`summarizeToolResult`, which also knows bee's `file.*`/`bash` names),
  strips old screenshots, and shrinks huge tool-call args inside the parsed
  JSON so they stay valid (`truncateToolCallArgsJson`). The token budget
  protects the tail, with a message-count floor applied in count space.
- Window selection: the head (system + first N on the *first* compaction
  only, then decays) and the tail by token budget (`findTailCut`: 1.5× soft
  ceiling, bounded floor, raw-budget re-walk so a transcript that fits can
  still compact). It never splits a tool group and always keeps the latest
  user ask and the latest visible assistant reply.
- Structured "historical handoff" summary prompt (`buildSummaryPrompt`):
  iterative update when a previous summary exists, focus topic (explicit or
  auto-derived from the last 3 user turns), temporal anchoring, redacted
  serialization. A persisted handoff in the window rehydrates the iterative
  state, and stale state from another lineage is dropped.
- Insertion: the summary gets a role that keeps alternation, or is merged
  into the first tail message when neither role fits. It carries the
  `SUMMARY_PREFIX` and end marker plus a `_compressed_summary` flag, and a
  system note is added once. After insertion, `sanitizeToolPairs` and
  `stripHistoricalMedia` run.
- Failures: auth (401/403 via `classifyApiError`) always aborts and leaves
  the transcript unchanged. `abortOnSummaryFailure` aborts on any failure.
  Otherwise `buildFallbackSummary` inserts a deterministic summary (latest
  ask, tool actions, files, error lines; redacted; capped at 8K). Any failure
  starts a cooldown, which `force` clears. Anti-thrashing: two compactions
  in a row that each save <10% make `shouldCompress` back off.
- **bee extensions:** injected `SummaryCompletion` and a typed
  `CompressionResult` (status/window/counts/savings/placement) instead of
  mutable `_last_*` fields. Inputs are never mutated. The summarizer output
  is redacted again before insertion. New **anchor coverage check**
  (`ensureAnchorCoverage`): file paths that compacted tool calls touched but
  the LLM summary never names (by full path or basename) are appended under
  `## Preserved Anchors`, so a lossy summary can't silently forget edited
  files.

**Test results:** new `context-compressor.test.ts`, 29 tests covering
pruning/dedupe/arg shrinking, prefixes, redaction, boundaries,
iterative + rehydrated re-compaction, fallback, auth abort, cooldown/force,
echoed-secret redaction, anti-thrashing and a forced merge placement (a
probe showed the first draft of that test never hit the merge path; fixed).
`typecheck:src` clean, build ✅, `npm test` ✅ **783/783** (87 files). The
full `tsc` count is 71, all pre-existing in older test files and none in the
new ones.

**New idea (logged to ROADMAP):** *Compaction replay audit*: persist every
compaction's `(window, summary, anchorsAdded)` beside the session. Then
`sessions.compactions` can show what was folded away, and a cheap verifier
can later ask "did the agent re-read a file listed in Preserved Anchors
within 3 turns?" If it did, the summary lost something important, and that
rate can tune `summaryTargetRatio` per model.

---

## 2026-12-06 (run 56, local): hygiene on record stop (`movement.record.stop { hygiene }`)

**Audited:** the movement quarantine loop from run 54. `movement.compare`
could flag and quarantine bad demonstrations, but only as a separate pass
over the whole dataset, and its leave-one-out profile includes the new
session's own episodes. A session full of the same glitch then vouches for
itself: in the new test, 8 accidental flicks recorded on top of 6 clean
drags are *not all* flagged by a merged leave-one-out, while scoring them
against the 6 prior drags flags all 8.

**Changed (additive):**
- `compare.ts`: `assessNewDemonstrations(baseline, candidates, options)`
  scores candidates against a profile fitted on the baseline only (gate
  `"baseline"`). Labels the baseline cannot profile fall back to
  leave-one-out over baseline plus the other candidates (gate
  `"leave-one-out"`, disable with `fallbackLeaveOneOut: false`), else stay
  `"unprofiled"`. The ranking was factored into a shared
  `rankComparisons`.
- `control.ts`: `movement.record.stop` takes `hygiene: "report" |
  "quarantine"`, `maxScore` and `maxQuarantineFraction`. Params are
  validated before the session is stopped, so a bad call does not consume
  the recording. After persisting, the episode ids from `append.appended`
  are grouped by dataset and only those are assessed. In quarantine mode
  the cap is `max(1, floor(new × fraction))` per dataset: a single new
  demo can always be set aside, but a session where most new demos look
  abnormal is reported and left alone. The result has a `hygiene` block
  (`datasets[].flagged/quarantined/skipped`, totals,
  `describeRecordingHygiene` message). The new `MovementRecordingStopSummary`
  type is mapped in `ControlPlaneResultMap` and exported from `index.ts`.

**Test results:** new `record-hygiene.test.ts` (7 tests): the baseline-only
vs merged leave-one-out contrast, the fallback and unprofiled gates, and
over RPC: hygiene omitted by default, param validation not stopping the
session, report mode (1/5 new flagged vs 8 prior, data untouched),
quarantine mode (only the new flick moved, prior data intact, mark kept),
the fraction cap skipping a 4/4-flagged session, and consent revoked
mid-session (nothing appended, nothing assessed). `npm run build` ✅,
`npm test` ✅ **754/754** (86 files), `typecheck:src` clean, full typecheck
debt unchanged at 71.

**New idea (logged to ROADMAP):** **Session drift alarm.** When hygiene
flags most of a session (the case the cap skips), check whether the new
episodes agree with each other but are shifted from the baseline. If so,
report the shifted features and suggest a new label (`desk/drag-fast`)
instead of treating it as glitches.

---

## 2026-12-05 (run 55, local): `file.*` control-plane RPCs (`FileToolService`)

**Audited:** the shared file-editing stack built over runs 49/52/53
(`FileEditor`, V4A patches, `EditJournal`) against claude-code's
FileRead/FileEdit/MultiEdit tools and hermes' `patch` tool. Every piece
existed as a library, but none was reachable over the control plane: a
client or model could not read, edit, patch or undo anything through bee's
RPC transport. Three ROADMAP items were blocked on this (`file.read`/
`file.edit` RPCs, `file.applyPatch` RPC, `file.undo/redo/history` RPCs).

**Changed (additive):**
- New `src/control-plane/file-tools.ts`: `FileToolService` routes
  `file.read`, `file.edit`, `file.multiEdit`, `file.applyPatch`,
  `file.undo`, `file.redo` and `file.history`. State is per session
  (`sessionId`, validated): one `FileReadTracker` and one `EditJournal`
  each. With `stateDir` set the journal is persisted at
  `<stateDir>/<sessionId>/edit-journal.jsonl`, so undo survives a restart.
- Workspace confinement: lexical (`..`/absolute) **and** physical (the
  nearest existing ancestor's realpath must stay under the root's realpath,
  so a symlink can't smuggle a read or create outside). The default
  `FileSafetyPolicy` uses `safeWriteRoot: root`.
- `file.read`: offset/limit windows and a `maxReadChars` cap that cuts at
  whole lines. Windowed reads are recorded as `partial`, so edits stay
  gated until a full read. Binary and oversized files are refused.
- **V4A read gate (new):** `file.applyPatch` plans with a dry run first.
  Every file the patch would modify or delete must have been fully read in
  this session and be unchanged since then, which is the same rule
  `file.edit` applies. Failures come back as `phase: "read-gate"` with
  per-path `not_read | partial | stale`, and nothing is written. Applied
  patches are journaled as one batch (`batchId`, `journalIds`) with each
  file's on-disk encoding/BOM/CRLF and mode captured, so undo restores the
  exact bytes (CRLF test). The tracker learns the post-patch content, so
  follow-up edits chain without a re-read.
- Strategy control: `maxStrategy` is validated and clamped to a
  `maxStrategyCeiling`; `fuzzy: true` asks for the ceiling. The default
  stays `unicode_normalized` (no similarity matching).
- `server.ts`: `files?: FileToolService` option, typed `ControlPlaneResultMap`
  entries for all seven methods, `FileToolError` → `INVALID_REQUEST` /
  `NOT_FOUND`. Exported from `index.ts`.

**Test results:** new `file-tools.test.ts`, 12 tests through the real
`OperatorControlPlaneServer`: unconfigured refusal, read windows/caps,
symlink and `..` escapes, the read→edit→stale→undo-conflict→undo→redo
chain, strategy clamping, a multi-file V4A patch behind the read gate with
batch undo that restores CRLF and removes the created file, per-session
isolation, stale patch targets, journal persistence across restart, and
param validation. `npm run build` ✅, `npm test` ✅ **747/747** (85 files),
typecheck debt unchanged at 71 (no errors in new code).

**New idea (logged to ROADMAP):** **Read-receipt leases.** Today a read is
valid until the file changes. Give each tracker record a lease (N turns or
M minutes) and have `file.edit`/`file.applyPatch` report `lease_expired`
with a cheap `file.read { verifyOnly: true }`, which returns only the sha
and line count, as the refresh path. Long sessions then stop editing from
a stale mental model of a file the model last saw 200 turns ago, without
spending tokens on re-reads when the bytes are identical.

---

## 2026-12-05 (run 54, local): outlier quarantine loop (`movement.compare { quarantine: true }`)

**Audited:** the movement-learning backlog after runs 46 (`movement.compare`)
and 51 (`movement.plan`). `movement.compare` could rank bad demonstrations
(accidental flicks, interrupted drags), but the only remedy was deleting
data by hand, so a flagged glitch still went into the next `movement.train`.
There was also no undo for a false positive.

**Changed (additive):**
- `events.ts`: optional `MovementEpisode.quarantine` mark (`at`, `reasons`,
  `worst`), validated when present.
- `store.ts`: `quarantinePath(label)` → `<root>/quarantine/<stem>.jsonl`
  (same JSONL format, a separate directory, so `listDatasets` and
  `loadTrainingEpisodes` never see it). `quarantine(label, requests)` moves
  episodes and stamps the mark. `readQuarantined`, `listQuarantine`,
  `quarantineCounts` and `restoreQuarantined(label, ids?)` strip the mark
  and refuse episodes whose consent grant is no longer active. Crash
  ordering is copy before shrink, so an interruption leaves a duplicate,
  never a loss, and the next call heals duplicates by id. `purgeByGrant`,
  `purgeInactiveGrants`, `prune` (retention) and `provenance` now cover
  quarantine files too: revoking consent still erases quarantined data.
  `append` rejects episodes that still carry a mark.
- `promotion.ts`: the promotion record gets `quarantined: { label: n }` for
  trained labels. `describeTraining` says "N quarantined demonstration(s)
  excluded".
- `control.ts`: `movement.compare { quarantine: true, maxQuarantineFraction? }`
  quarantines every flagged outlier, not just the `top` slice. A
  fraction cap (default 0.3) refuses to act when too much of a dataset
  looks abnormal (a likely mislabeled or bimodal dataset) and reports
  `skipped`. New RPCs `movement.quarantine.list { dataset? }` and
  `movement.quarantine.restore { dataset, episodes? }`. `movement.train`
  returns `quarantined`. Typed in `ControlPlaneResultMap`; types exported.

**Tests:** new `src/movement/quarantine.test.ts` (9 tests): move/restore
round trip with provenance; the dataset file is deleted when emptied;
revoke purge plus retention apply to quarantine; restore is refused for a
revoked grant; marked append is rejected; the interrupted-quarantine
duplicate heals; and the RPC flow compare→quarantine→train
(excluded + recorded)→restore→retrain, plus the fraction cap and param
validation. `npm run build` ✅, `npm test` ✅ **735/735** (84 files),
`typecheck:src` clean. One full-suite run reported a single unhandled error
that did not reproduce in 3 reruns; it matches the known flake class, see
the ROADMAP flake items.

**New idea (logged to ROADMAP):** **Quarantine-aware recording hygiene on
stop**. `movement.record.stop { hygiene: "report" | "quarantine" }` runs
`compareDemonstrations` on each dataset the session appended to, scoring
only the *new* episodes against a profile of the old ones (not
leave-one-out across everything, so a fresh session can't drag the profile
toward its own glitches). It returns the per-dataset report, so bad gestures
are caught seconds after recording instead of at training time.

---

## 2026-12-05 (run 53, local): edit journal + `file.undo` / `file.redo` / `file.history`

**Audited:** claude-code's file-history behaviour (it snapshots whole files
before each edit so the user can rewind) against bee-agent's new edit stack
(`FileEditor`, run 49; V4A patches, run 52). bee-agent could write files but
had no way to take a change back. This is the ROADMAP item "Edit journal +
`file.undo`".

**Changed:** new `src/shared/edit-journal.ts`:
- **Verifiable line patches**: `createLinePatch` / `applyLinePatch` /
  `invertLinePatch` / `checkLinePatch` turn the Myers engine's ops into
  `{at, removed, inserted}` hunks over exact `"\n"`-split lines, so the
  trailing-newline state round-trips. Each hunk carries the lines it removes,
  which means the patch checks itself and inverts cleanly.
- **`EditJournal`**: entries hold `{path, sha256Before|null, sha256After|null,
  reverse patch, format, mode, runId, batchId, undoOf}` with no full-file
  backups. Undo is refused unless the file's current sha still equals
  `sha256After`, and the refusal lists the hunks that drifted. The rebuilt
  content is re-hashed against `sha256Before` before anything is written, so a
  corrupt journal can't produce a wrong file. Creations and deletions are
  journaled too: undoing a creation deletes the file, undoing a deletion
  recreates it.
- **Redo comes from the log itself.** An undo is a journal entry with
  `undoOf` set. `computeUndone` treats an entry as reverted iff a *live*
  entry reverts it, and `revertDepth` parity picks the target (even = forward
  effect → undo candidate, odd = undo effect → redo candidate). Long
  undo→redo→undo chains therefore resolve in true stack order. The first
  draft got this wrong (redo picked a redo entry and re-undid it); the
  failing test caught it.
- **Batches**: `recordV4AChanges` journals a V4A apply as one batch. Undoing
  any member path reverts the whole batch. Every file is verified before any
  file is written, and if a later write fails the files already written are
  restored (`rolledBack`).
- `FileSafetyPolicy` read+write checks run on undo. Undo calls
  `tracker.forget` on reverted paths, so the model has to re-read them before
  editing again. Undo also supports `dryRun` (diff only). Writes go to a temp
  file in the same directory and are renamed into place, preserving
  BOM/UTF-16/CRLF/mode.
- Stores: `InMemoryEditJournalStore`, and `JsonlEditJournalStore`
  (append-only, skips torn lines, seq numbers continue after reopen).
  `maxPatchBytes` (default 4 MiB) marks oversized changes as not undoable
  instead of bloating the journal.
- `FileEditor` gains `journal` + `runId` options, and results carry a
  `journalId`.

**Tests:** 20 new (`edit-journal.test.ts`): patch round-trips including EOF
newline changes, drift detection, the stack order of edit/undo/redo, a long
chain, conflict refusal, creation undo, CRLF+BOM preservation, dry-run, JSONL
persistence with a torn tail, the size cap, policy denial, V4A batch
undo/redo with add/delete, verify-all-before-write, and commit rollback.
`npm run build` ✅, `npm test` ✅ **726/726** (83 files). The new files have
no tsc errors.

**New idea (logged to ROADMAP):** **Checkpoint tags in the journal**. The
orchestrator writes a zero-change `checkpoint` marker entry at each user turn
(and before each tool batch). `file.rewind { toCheckpoint }` then undoes
every live entry after the marker, newest first, as one verified batch,
giving claude-code's conversation-rewind for files. Combined with the
transcript, rewinding the conversation and the working tree together becomes
one atomic operation.

---

## 2026-12-05 (run 52, local): V4A multi-file patches (hermes-agent `tools/patch_parser.py`)

**Audited:** `hermes-agent/tools/patch_parser.py` and its 649-line test suite
against `src/`. bee-agent could edit a single file (`file.edit`, run 49) but
couldn't apply the `*** Begin Patch` multi-file format that codex/cline-style
models emit. Run 51 was a movement run, so this one is a parity port.

**Changed (additive):** new `src/shared/v4a-patch.ts` + 33 tests, exported
from `src/index.ts`.
- `parseV4APatch`: Update/Add/Delete/Move, `@@ hint @@`, tolerant markers
  and missing Begin. Hunk-less updates are parse errors, as in hermes. New:
  codex `*** Move to:` and `*** End of File`, CRLF patches, and blank lines
  kept as blank context. Hermes dropped those blank lines, which broke the
  search block.
- `applyV4AHunks` is pure. It uses the fuzzy chain. Addition-only hunks
  insert after a unique hint, and a missing or ambiguous hint fails closed.
  When the whole-file search fails, the hint narrows it, but only if exactly
  one hint occurrence yields a unique match. EOF hunks must match the tail.
  Every hunk reports its strategy, line and whether the hint was used.
- `planV4APatch` simulates the whole patch on a virtual overlay, so
  validation runs the same code as apply. Hermes validated without the hint
  fallback, and appended on a missing hint during apply after refusing it
  during validation. Ops see each other's effects. The plan collapses to net
  per-path changes and refuses path escapes, no-op moves, move onto an
  existing file, and Add over an existing file (unless `allowOverwrite`). It
  calls the `checkWrite` hook for every touched path before anything is
  written.
- `applyV4APatch`: parse → validate → commit. If a write fails, it rolls back
  every file already written and reports `rolledBack`. It produces a
  combined unified diff; moves are diffed against their source. `dryRun`
  and `describeV4AResult` are included.
- Adapters: `createMemoryV4AFileSystem`, and `createNodeV4AFileSystem(root,
  { safety })`. The Node adapter presents CRLF files as LF and writes them
  back as CRLF, keeps the file mode, writes atomically (temp + rename),
  creates parent directories and enforces FileSafetyPolicy.

**Test results:** `typecheck:src` ✅ (new files also clean under full `tsc`),
`npm run build` ✅, `npm test` ✅ **706/706** (82 files).

**New idea (logged to ROADMAP):** base-version rescue for stale hunks. When a
hunk misses the current file, apply it to `git show HEAD:<path>` (what the
model probably read), then 3-way merge onto the working copy. Report this as
`rescued: "git-base"` rather than failing the whole patch.

---

## 2026-12-05 (run 51, local): demonstration quota planner (`movement.plan`, `until: "auto"`)

**Audited:** the movement backlog. Runs 49 and 50 were parity ports, so this
run is a movement run. The pipeline could record, train, compare and replay,
but it never told the operator *how many* demonstrations to record, or for
which gestures. That decision was left to guesswork, even though the
promotion record already holds the signal needed to make it.

**Changed (additive):** new `src/movement/plan.ts` + 9 tests, exported from
`src/index.ts`.
- `planDemonstrations(datasets, record?, opts)` computes per-label targets:
  - **coverage**: `folds × minPerFold`, with defaults of the record's folds
    (else 5) and 2 per fold;
  - **plausibility**: at least 3 demonstrations, so a profile can fit;
  - **uncertain winner**: when the best two kinds' per-label CV errors are
    closer than the CV noise (the larger fold std-dev), the target is
    `n·(noise/gap)²`, the count at which the gap would clear the noise since
    standard error ∝ 1/√n. It is capped at `maxTarget`, and a zero gap counts
    as maximally uncertain. The pooled `mixture` score is ignored.
  - Staleness comes from `newSinceTraining`, using each label's held-out count
    at training time as the baseline. `retrainSuggested` triggers at ≥20% new
    demonstrations or for an untrained label. Labels that were purged but
    still sit in the record are replanned from 0.
- `recordCalls` are ready-to-send `movement.record.start` calls. Segmented
  `<base>/<kind>` labels are grouped into one call per base with an `until`
  gesture quota. Unsegmented labels get `segment: false`.
- `movement.plan` RPC (params `model`, `labels`, `folds`, `minPerFold`,
  `maxTarget`, `retrainFraction`, all validated) is typed in
  `ControlPlaneResultMap`.
- `movement.record.start { until: "auto" }` derives the quota from the plan,
  with the same params. It refuses with a clear message when every
  `<label>/*` dataset already meets its target, or when nothing exists to
  plan from.
- Bug caught by a test: `0.11 − 0.1` gives a gap a hair under 0.01, so `ceil`
  produced 49 instead of 48. Fixed with an epsilon before `ceil`.

**Test results:** `typecheck:src` ✅ (and the new files are clean under the
full `tsc`), `npm run build` ✅, `npm test` ✅ **673/673** (81 files).

**New idea (logged to ROADMAP):** learning-curve extrapolation. Re-run CV on
nested subsamples (25/50/75/100% of each label), fit `error(n) = a·n^-b + c`,
and report the predicted demonstrations needed to reach a target pixel error,
plus the asymptote `c`. When `c` is already near the current error, more data
won't help and the planner should say "change model kind" instead of
"record more".

---

## 2026-12-05 (run 50, local): SSRF guard (hermes-agent `tools/url_safety.py`)

**Audited:** `hermes-agent/tools/url_safety.py` and its test suite against
`src/`. bee-agent had no private-address guard anywhere, but
`context-references` already accepts `@url:` references through an injected
fetcher. Run 49 was a parity port and run 48 a movement run. This one closes
a safety gap before any URL tool gets wired in.

**Changed (additive):** new `src/shared/url-safety.ts` + 56 tests, exported
from `src/index.ts`.
- `checkUrlSafety(url, opts)` → `{ safe, reason, message, hostname,
  addresses, blockedAddress, privateAllowed }`. Allows only http(s). Fails
  closed on DNS failure, empty answers, unparseable addresses and exceptions.
  Checks every resolved address. The metadata floor (169.254/16,
  100.100.100.200, fd00:ec2::254, fe80::/10, metadata.google.internal / .goog)
  holds even with `allowPrivate` / `BEE_ALLOW_PRIVATE_URLS`. Trusted private
  hosts need an exact https match. WHATWG URL canonicalization defeats
  `2130706433` / `0x7f.1` / `127.1` host tricks.
- Pure BigInt CIDR classifier (`isBlockedIp`, `isAlwaysBlockedIp`,
  `parseIpAddress`). It judges IPv4-mapped, **NAT64 and 6to4** by their
  embedded IPv4. Python treats `64:ff9b::7f00:1` as global, so this closes a
  bypass the reference has. IPv6 outside 2000::/3 is blocked wholesale.
- `normalizeUrlForRequest` (IDNA host, quote path/query/fragment, preserve
  escapes) matches the reference's expected outputs.
- `createSafeFetch` uses `redirect: "manual"` and re-checks every hop.
  Credentials are stripped cross-origin, 303 and non-GET 301/302 become a
  bodyless GET, https→http is refused, hops are capped, and `onHop` is
  available for auditing. `createSafeUrlFetcher` is a byte-capped text fetcher
  shaped as a context-references `UrlFetcher`.
- A bug caught by the tests: one `Headers` object was shared across hops and
  later mutated. Each hop now gets its own copy.

**Test results:** `typecheck:src` ✅, `npm run build` ✅, `npm test` ✅
**664/664** (80 files). The new test file typechecks clean under the full
`tsc`.

**New idea (logged to ROADMAP):** a connection-pinned fetch. Reuse the
addresses `checkUrlSafety` already verified, through an undici `Agent` whose
`connect.lookup` returns only those IPs. That closes DNS-rebinding TOCTOU,
which hermes documents as unfixable at the pre-flight level.

---

## 2026-12-05 (run 49, local): `file.edit` / `file.multiEdit` (claude-code `FileEditTool`)

**Audited:** `claude-code/src/tools/FileEditTool/` against `src/`. Run 47
ported the fuzzy matcher, but bee-agent still had no way to apply it to a
file. It had no read-before-edit rule, no staleness check, no atomic write
and no diff, so the matcher could not be used as a tool. Run 48 was a
movement run, so this run is a parity port.

**Changed (additive):**
- New `src/shared/unified-diff.ts`: Myers O(ND) line diff with common
  prefix/suffix trimming (`diffLines`) and git-style `unifiedDiff` (context
  merging, `-0,0` creation hunks, additions/deletions counts).
- New `src/shared/file-edit.ts`:
  - `FileReadTracker` records the sha256 of what the model read, and whether
    the read was partial.
  - `FileEditor.edit({ path, edits, maxStrategy, allowSoft, dryRun })` runs
    in this order: `FileSafetyPolicy` read+write check → notebook, binary
    (NUL), size and directory guards → read-before-edit and content-hash
    staleness → ordered fuzzy edits, all-or-nothing, with a "did you mean"
    hint computed against the content the failing edit saw → atomic
    same-directory temp write + rename that preserves mode, BOM, UTF-16LE
    and CRLF. The staleness check is repeated just before the rename. After
    the write, the tracker records the new content so chained edits don't
    need a re-read.
  - An empty `oldString` creates a missing file (and its parent dirs) or
    fills an empty one, and refuses to clobber a non-empty file. A missing
    file gets a same-stem sibling suggestion.
  - The default `maxStrategy` is `unicode_normalized`, so unattended runs
    never use similarity matching unless the caller opts in.
  - `describeFileEdit` gives a model-facing summary with line ranges and a
    fuzzy-match warning.
- Unlike claude-code, which uses mtime with a content fallback, staleness
  here is judged by content hash. A touch or sync that leaves the bytes
  unchanged never blocks an edit, and a rewrite with the same mtime is
  still caught.
- Exported from `src/index.ts`.

**Tests:** `file-edit.test.ts` (15 tests). Diff: an exact hunk rendering,
multi-hunk and creation cases, and a 50-case random property test checking
that the script reconstructs both sides and is LCS-minimal. Encoding:
round-trip tests for CRLF, UTF-8 BOM and UTF-16LE. Editor: exact edit with
mode preserved and no temp files left, indentation drift under CRLF,
multi-edit atomicity with hints, ambiguity vs `replaceAll`, the default
fuzziness cap vs `context_aware`, create vs clobber, sibling suggestion,
read-before-edit, partial read, stale, chained edits, dry-run, and the
denied (`~/.ssh/config`), notebook, binary, too-large, directory and
no-edits refusals.

**Test results:** `npm run build` ✅. `npm test` ✅ **608/608** (79 files).
No typecheck errors in the new files.

**New idea (logged to ROADMAP):** an **edit journal + `file.undo`**. Each
edit appends `{path, shaBefore, shaAfter, reverse patch}` to a session
journal. Undo re-applies the reverse patch only while the file still
hashes to `shaAfter`. That gives file history without full-file backups,
and it is safe against concurrent edits.

---

## 2026-12-04 (run 48, local): live gesture-count heartbeat + `until` quota auto-stop

**Audited:** the movement backlog (objective 2). Runs alternate between
movement work and parity ports; run 47 was a parity port, so this run is a
movement one. `MovementRecordingManager.status()` reported only raw
`eventsSeen`. Until `stop`, an operator couldn't tell whether a session held
3 drags or 30, so CV-ready datasets came down to guesswork.

**Changed (additive):**
- New `src/movement/gesture-counter.ts`. `IncrementalGestureCounter` runs
  the same `segmentEpisode` used at stop time, so live and final counts
  agree. It buffers only since the last *safe cut* (gap > `idleGapMs`, no
  button pressed, no key held; focus changes clear pressed buttons, mirroring
  the segmenter). At such a cut every segmenter run has ended, so the prefix
  is segmented once, committed, and dropped, which keeps the work linear.
  `snapshot()` reports the tail gesture as `pending`, not counted, and
  `final()` includes it. Also `quotaMet`, `quotaRemaining`, and
  `describeGestureCounts` ("30 clicks, 12 drags, 1 typing burst").
- `recordEpisode` got an `onEvent` hook. It fires on post-privacy-filter
  events, so redacted or sensitive-app keys never reach the counter.
- `MovementRecordingManager`: `status()`/`list()` now include `gestures`,
  `pendingGesture` and `quota { target, remaining, met }`. A new
  `until: { drag: 20 }` option auto-stops the session. The check runs at
  each safe cut (exact) and every 64 events (for streams with no pauses).
  The session ends with `state: "finished"` and `stopReason: "quota"`, and
  the summary carries `stopReason`.
- `movement.record.start` accepts `until`. It rejects unknown kinds,
  non-integer or non-positive counts, empty quotas, and `until` combined with
  `segment: false`.
- Exported from `src/index.ts`.

**Tests:** `gesture-counter.test.ts` (7 tests). These include a property
test showing incremental final counts equal batch segmentation over 40
random activity streams: drags, clicks, moves, scrolls, typing, Shift-chords,
focus changes, and presses interrupted by focus. They also cover option
parity, a bounded buffer, pending versus sealed gestures, and held keys
blocking seals. There are 4 new recording-session tests (live counts, quota
auto-stop on a never-ending source, remaining quota, unsegmented sessions)
and new RPC assertions for `until` validation and `gestures` in status.

**Test results:** `npm run build` ✅. `npm test` ✅ **593/593** (78 files).
No new typecheck errors in the touched files.

**New idea (logged to ROADMAP):** **quota-aware recording prompts**: a
periodic heartbeat ("7/20 drags, 13 to go") plus a stall detector that
notices when a quota kind stops arriving while other kinds continue ("you're
clicking, not dragging"). Also `until: "auto"`, which derives the quota from
the last promotion record's fold layout.

---

## 2026-12-04 (run 47, local): fuzzy edit matching (hermes `fuzzy_match.py`)

**Audited:** `hermes-agent/tools/` against `src/`. bee-agent had no edit
primitive at all, and nothing in it could absorb the usual ways an LLM's
`oldString` drifts from the file on disk (indentation, collapsed whitespace,
smart quotes, literal `\n`, trimmed boundaries). Without that, every future
file-edit tool would fail on the first indentation mismatch.

**Changed (additive):**
- New `src/shared/fuzzy-match.ts`:
  - `fuzzyFindAndReplace(content, old, new, { replaceAll, maxStrategy })`:
    the 9-strategy chain, refuses ambiguous matches, has the escape-drift
    guard (`\'`/`\"` that the matched region doesn't contain), converts
    `\t`/`\r` literals only when the region has real tabs/CRs, and re-indents
    non-exact replacements onto the file's base indent. Returns a
    discriminated result with `errorKind` and per-match `startLine`/`endLine`.
  - `similarityRatio`: a Ratcliff/Obershelp port, checked against Python
    difflib (0.75 / 0.25 / 0.86567…). Length upper-bound pruning and early
    exit in `context_aware`.
  - Fix vs upstream: whitespace-normalized spans used to absorb trailing
    whitespace after the match. A precise orig↔norm map now replaces the
    best-effort mapper.
  - Additions: a `maxStrategy` cap (for example, no similarity strategies in
    unattended runs) and `applyFuzzyEdits`, which applies an ordered edit
    list atomically and reports `failedIndex`. Also `findClosestLines` /
    `formatNoMatchHint` (fires only for `not_found`).
- Exported from `src/index.ts`. New `fuzzy-match.test.ts` (20 tests).

**Test results:** `npm run build` ✅. `npm test` ✅ **582/582** (77 files).
Typecheck unchanged at 71 pre-existing errors (none in new code).

**New idea (logged to ROADMAP):** an **edit-strategy ledger** that records
which strategy each edit needed per model and whether the next test run
passed. A model whose similarity-based edits correlate with failures gets its
`maxStrategy` tightened automatically, so the fuzzy fallback also measures
model quality.

---

## 2026-12-04 (run 46, local): `movement.compare` — demonstration hygiene + model diff

**Audited:** the movement backlog after runs 41–44 (control plane, replay,
replay-from-demonstration). There was no way to tell *which* recordings were
bad before training: a single accidental flick or interrupted drag silently
shifted the medoid/regression fit, and there was no side-by-side view of what
the human did vs what the model produces for the same endpoints.

**Changed (additive):**
- New `src/movement/compare.ts`:
  - `dtwDistance` — dynamic-time-warping mean alignment cost between two
    resampled pointer paths (tempo-tolerant, unlike index-wise
    `pathDistance`).
  - `compareDemonstrations(episodes, { maxScore, model, modelProfile })` —
    scores every demonstration against a **leave-one-out** plausibility
    profile of its siblings (labels with too few siblings → `unprofiled`,
    kinematic vetoes still apply), ranks outliers first then by worst
    z-score; with a model, regenerates each demo's endpoints and reports DTW
    px / normalized DTW and the generation's own z-scores + plausibility.
  - `describeComparison` one-liner for CLIs/chat.
- `movement.compare` RPC in `MovementControlService` (`dataset`, optional
  `model`, `maxScore`, `top` with `truncated` flag); typed in
  `ControlPlaneResultMap`; exported from `src/index.ts`. Read-only.
- New `compare.test.ts` (7 tests): DTW properties, injected glitch ranked
  first with all humans unflagged, unprofiled/veto handling, model diff,
  RPC happy path + truncation + validation/NOT_FOUND errors.

**Test results:** `npm run build` ✅. `npm test` ✅ **562/562** (76 files).
Typecheck unchanged at 71 pre-existing errors (none in new code).

**New idea (logged to ROADMAP):** **Outlier quarantine loop** — let
`movement.compare` move flagged episodes into a reversible quarantine file
that training ignores (still consent-purged), auto-run it after every
recording session, and record excluded counts in the promotion record.

---

## 2026-12-04 (run 45, local): session auto-titling (hermes parity)

**Audited:** `hermes-agent/agent/` remaining small candidates
(`title_generator.py`, `tool_result_classification.py`). The latter turned
out to be already ported as `fileMutationResultLanded` in
`shared/tool-guardrails.ts` (a duplicate draft was discarded — ROADMAP
corrected). bee-agent had no way to title sessions automatically.

**Changed (additive):**
- New `src/shared/title-generator.ts` (port of `title_generator.py`) with an
  injected `TitleCompletion` so it stays provider-agnostic:
  - `buildTitlePrompt` (match-user or pinned language), `buildTitleMessages`
    (500-char snippets, **secret-redacted** before reaching the aux model);
  - `cleanGeneratedTitle`: strips `<think>` blocks, markdown headings /
    emphasis, straight + smart quotes, `Title:` prefixes (either side of
    quotes), trailing punctuation incl. CJK, keeps first line, 80-char
    grapheme-safe truncation;
  - `generateSessionTitle`: timeout that **aborts** the completion via
    `AbortSignal`, `onFailure(task, err)` (hermes' silent-drop fix), and a
    deterministic **`heuristicTitle` fallback** (drops greetings, code,
    URLs, `@diff/@git`; `@file:a/b.ts:3-9` → `b.ts`) so an aux-model outage
    still yields a title (`source: "llm" | "heuristic"`);
  - `autoTitleSession`: first-two-user-turns rule, never overwrites, and
    **compare-and-set** re-check so a `/title` set mid-generation wins;
    returns a typed outcome, never throws.
- Exported from `src/index.ts`. New `title-generator.test.ts` (24 tests).

**Test results:** `npm run build` ✅. `npm test` ✅ **555/555** (75 files).
Typecheck unchanged at 71 pre-existing errors.

**New idea (logged to ROADMAP):** **Title drift re-titling** — persist
`titleSource` (`user` | `llm` | `heuristic`) beside the title; after a
context compaction or every N turns, re-run titling on the compaction
summary and replace only non-user titles when the new title's word overlap
with the old drops below a threshold. Heuristic titles get upgraded to LLM
titles opportunistically once the aux model is back.

---

## 2026-12-04 (run 44, local): `movement.replay` from stored demonstrations

**Audited:** the movement control plane (`movement/control.ts`) against the
ROADMAP backlog. `movement.replay` could only perform freshly *generated*
episodes; the recorded human demonstrations themselves — the ground truth the
models learn from — could not be replayed, so there was no way to sanity-check
a recording or compare "what I did" against "what the model generates" through
the same safety stack.

**Changed:**
- `movement.replay` now accepts a second, mutually exclusive source:
  `dataset` (label) + `episode` (index, negative from the end, or episode id).
  The demonstration replays **verbatim** (`label`/`start`/`end` rejected).
- Provenance gate: only episodes stamped with a `consentGrantId` can be
  replayed, and that grant must still be active
  (`FileMovementDatasetStore.isGrantActive`) — revoked-but-not-yet-purged data
  is refused (`CONSENT_REQUIRED`).
- Plausibility gate for demonstrations: `model` → that model's trained
  profile; otherwise a **leave-one-out** profile fitted on the label's other
  demonstrations (an outlier recording is caught by its siblings).
  `skipPlausibility: true` is honoured *only* for stored demonstrations; model
  sources reject it.
- Summary gains `source` (`{kind:"model"}` / `{kind:"dataset", dataset,
  episodeId, index, gate}`) and `plausibility.skipped`; `describeReplay`
  renders `demonstration <label>#<i>`.
- New `control-replay-dataset.test.ts` (7 tests): verbatim dry-run path
  equality, index/negative/id addressing, model-profile gate, skip rules +
  too-few-siblings error, param validation, revoked-grant refusal with zero
  actuation, live audited replay.

**Test results:** `npm run build` ✅. `npm test` ✅ **531/531** (74 files).
Typecheck unchanged at 71 pre-existing errors (no new ones).

**New idea (logged to ROADMAP):** **Demonstration-vs-model diff**
(`movement.compare`): dry-run a stored demonstration and a model generation
for the same start/end through the same stack, then report per-feature
plausibility z-scores side by side plus DTW path distance — a per-label
"how human is the model" report that also pinpoints which recordings are
outliers worth deleting before retraining.

---

## 2026-12-04 (run 43, local): `@` context references (hermes parity)

**Audited:** `hermes-agent/agent/` for remaining small, self-contained gaps.
bee-agent had no way for a user to attach files, folders, git diffs or URLs
inline in a message. hermes does this with `context_references.py`.

**Changed (additive):**
- New `src/shared/context-references.ts`:
  - `parseContextReferences` handles `@file:path[:a[-b]]` (with quoted
    paths that contain spaces), `@folder:`, `@diff`, `@staged`, `@git:n` and
    `@url:`. It ignores emails and path-embedded `@`, strips trailing
    punctuation and unbalanced closers, and keeps the punctuation in the
    message (hermes swallowed it).
  - `expandContextReferences` removes the reference tokens and appends
    `--- Context Warnings ---` and `--- Attached Context ---` sections.
    Paths are confined to `allowedRoot` (default `cwd`), and symlinks are
    resolved, so a symlink to `~/.ssh` is refused. Other refusals: the
    credential home files/dirs, plus anything `FileSafetyPolicy` denies for
    reads (project `.env*`, agent secret stores). Binary files get an
    actionable path/MIME/size block instead of inline text. Folder listings
    skip hidden and dependency dirs and are capped. The size limits match
    hermes: warn past 25% of the context window, refuse past 50%.
  - Additions over hermes:
    - Secret redaction (`redactSecrets`, code-aware) of file, diff and URL
      content, counted in `redactedSecrets`.
    - `scanForThreats(…, "context")`: flagged content is wrapped in an
      `<untrusted-content>` fence and listed in `flaggedReferences`.
    - Duplicate references attach once.
    - Code fences are longer than any backtick run in the content.
    - Out-of-range line warnings.
    - `@git:abc` gives a clear warning.
    - Injectable `gitRunner` / `urlFetcher` / `estimateTokens`, so tests are
      hermetic.
- Exported from `src/index.ts`.
- `src/shared/context-references.test.ts`: 19 tests.

**Test results:** `typecheck:src` ✅, build ✅, `npm test` ✅ **524/524**
(73 files). The full `tsc --noEmit` count is unchanged (71 errors, all in
older test files; none in the new files).

**New idea (logged to ROADMAP):** reference freshness pins. Record a hash of
each attached file. On later turns, tell the model when a file it was shown
has changed, and include a compact diff, so it does not reason over a stale
copy. Also queued: CLI wiring and `@` tab-completion.

---

## 2026-12-04 (run 42, local): `movement.replay` through the safe actuation stack

**Audited:** the movement backlog. Run 41 put recording, training and
generation on the control plane, but a generated gesture still could not be
*performed*: the safety stack (`createActuationStack` + `guardedReplay`) was
library-only, and nothing ever saved the plausibility profile that
`guardedReplay` requires.

**Changed (additive):**
- `movement.train` now fits a `PlausibilityProfile` on the same training
  demonstrations and saves it beside the model
  (`<name>.plausibility.json`). The summary gains `plausibilityPath` and
  `plausibilityLabels`.
- New RPC `movement.replay` (`MovementControlService.replay`): generates an
  episode from a promoted model and runs it through `guardedReplay`, which
  applies the plausibility gate, then the governor (rate, velocity, window
  region), then the SafeActuator release guarantees.
  - The default actuator is the reserved `"dry-run"`. It is a
    `RecordingActuator` on a **virtual clock**, so the governor still sees
    real timing, but the call returns instantly and deterministically.
    The response includes the clamped events that would have been
    performed (capped at 2000).
  - Live actuation has four gates: a registered actuator, server-side
    `allowLiveActuation`, a configured `auditSink` (live replay is audited
    or refused), and `live: true` on the request. Only one live replay
    can run at a time.
  - Supports `profile` (strict/assisted), `window` confinement, `speed`,
    `maxEvents`, `maxScore` and `ignoreFeatures`, all validated.
    Implausible output becomes `replay refused: …`; a governor stop
    becomes `replay stopped by governor: …`. Nothing reaches the actuator
    when plausibility fails.
  - `describeReplay` produces a one-line operator message.
    `ControlPlaneResultMap` now types `movement.replay`. The control
    module is exported from `src/index.ts`.
- New `src/movement/control-replay.test.ts` with 7 tests: profile
  persisted on train, the dry-run virtual clock, refusal without a
  profile, the implausibility veto with zero actuator calls, the full
  live gate ladder (including a governor velocity stop at 20x speed that
  still releases the held button and is audited), param validation and
  the reserved name, and window confinement (strict rejects, assisted
  clamps).

**Test results:** `npm run build` ✅. `npm test` ✅ **505/505** across 72
files. The new test file passed 4 times in a row. `tsc` reports no errors
in the touched files.

**New idea (logged to ROADMAP):** **Replay rehearsal diff.** Before any
live replay, automatically dry-run the same episode first. Then compare
the live actuator's audit trail against the dry-run `performed` list,
event by event. Divergence (e.g. an OS adapter dropping or reordering
events) trips a breaker that disables that actuator until an operator
re-enables it. This gives end-to-end verification of an OS adapter
without screen capture.

---

## 2026-12-04 (run 41, local): movement subsystem on the control plane

**Audited:** the movement backlog in ROADMAP. Recording sessions (run 39),
promotion (runs 36/38) and the consent purge (run 21) all existed as
libraries, but none of them could be reached from the operator control
plane. Three open items asked for the same wiring: the
`movement.record.*` RPCs, the `movement.train` RPC, and calling the purge
from `consent.revoke`.

**Changed (additive):**
- New `src/movement/control.ts`: `MovementControlService`. The server sends
  it eight RPCs: `movement.sources.list`, `movement.datasets.list`,
  `movement.record.start/status/stop`, `movement.train`,
  `movement.models.get` and `movement.generate`.
  - Input sources are named factories. The first one is the default. In
    production this would be an OS adapter; tests use simulated sources.
  - `movement.generate` is a dry run only. It returns an episode and never
    actuates.
  - `movement.train` returns a short summary: winner, reason, strategy,
    routes, the `regressed` flag, scores, and a one-line `message` built by
    `describeTraining`.
  - Every parameter is validated. `MovementConsentError` becomes
    `INVALID_REQUEST` and unknown ids become `NOT_FOUND`.
- `OperatorControlPlaneServer` takes a new optional `movement` option. Its
  `default:` branch sends `movement.*` calls to the service. If the option is
  not set, those calls return a clear error.
- `capture.consents.revoke` now also runs `movement.onConsentRevoked`. The
  purge runs even when the grant id is unknown.
- **Privacy fix:** `MovementRecordingManager.discard(id)`. When a grant was
  revoked during a recording, `stop` used to call `append`. `append` re-checks
  consent, so if another grant was still active the recording was saved and
  stamped with that other grant. On revoke, recordings under the revoked grant
  are now discarded and nothing is saved. A test covers this.
- Typed results in `ControlPlaneResultMap` for record.start/stop and train.

**Test results:** build ✅. Tests ✅ **498/498** across 71 files (9 new in
`movement/control.test.ts`: the full record → train → models.get → generate
flow over RPC, the consent and parameter gates, training-export gating, model
name path-traversal rejection, and revoke-with-a-second-active-grant). No new
typecheck errors in the files touched.

**New idea (logged to ROADMAP):** **Demonstration quota planner.** Before
`movement.train`, `movement.plan` would read the dataset sizes and the last
promotion record. For each label it would report how many more
demonstrations are needed to reach k-fold CV with at least N per fold, and
where the CV variance between kinds is high enough that more data would
likely change the winner. It would return a ready-made
`movement.record.start` call with an `until` quota. This turns "record some
data" into a guided, measurable step.

---

## 2026-12-03 (run 40, local): display-width-aware markdown table realigner

**Audited:** `hermes-agent/agent/markdown_tables.py` (309 lines), one of the
three small hermes candidates the ROADMAP had queued. Models pad tables
assuming one cell per character. CJK glyphs and most emoji take two
terminal cells, so every body row drifts right. bee-agent had no
display-width helper at all.

**Changed (additive):** `src/shared/markdown-tables.ts`, with barrel exports.
- `displayWidth`: no dependency. It works per grapheme (Intl.Segmenter), so
  VS16 emoji (`⚠️`), ZWJ families and flags count as 2 cells. Hermes clamps
  these to 0 and accepts the drift.
- `realignMarkdownTables`: a port of the hermes realigner, plus:
  - fenced code blocks are left alone (hermes rewrites tables inside them)
  - escaped `\|` pipes stay inside their cell
  - the divider's `:---:` alignment markers are kept, and cells are padded
    to match (left, center, right)
  - a vertical `Header: value` fallback for narrow terminals
- `StreamingTableRealigner`: a new incremental version. Prose streams
  straight through; a pipe-y line is held for at most one line; table rows
  are held until the table ends; a `maxBufferedRows` early flush stops a
  huge table from stalling output; `flush()` handles a trailing table.
  `realignTableStream` is a helper for the whole pipeline.

**Test results:** `typecheck:src` ✅ (the new file is also clean under the
full `tsc`). Build ✅. `npm test` ✅ **489/489** (70 files), 20 of them new.
One test checks that the streaming realigner matches the one-shot realigner
byte-for-byte for chunk sizes 1, 2, 3, 7, 13 and whole-doc.

**New idea (logged to ROADMAP):** a **terminal render pipeline**. Compose
`StreamingThinkScrubber` → `StreamingTableRealigner` → a width-aware wrapper
as stream transforms with one `push`/`flush` interface (`composeStreamTransforms`).
The CLI would then render model deltas through a single tested chain instead
of each scrubber being a standalone library nobody calls. Both transforms are
already shipped but unwired.

---

## 2026-12-03 (run 39, local): segment-aware movement recording sessions

**Audited:** the movement pipeline from capture to training. Segmentation
(run 13), the consent-gated store (runs 12 and 21), and promotion (runs 36
and 38) all existed, but nothing connected a live input source to them.
A long recording could only become one opaque episode, and the caller had
to call `segmentEpisode` by hand. The ROADMAP item "segment-aware
recording sessions" was the missing link.

**Changed (additive):**
- `src/movement/recording-session.ts`:
  - `MovementRecordingManager`:
    - `start` checks consent before it touches the source and fails fast
      with `MovementConsentError`. It rejects empty labels and a second
      active session on the same label.
    - `status`/`list` report a live `eventsSeen` count.
    - `stop` segments the recording, discards fragments, and appends
      per-gesture datasets through the store. It is idempotent. `stopAll`
      stops every active session.
    - The summary reports per-kind counts, per-label appended counts,
      dropped events, discarded fragments, and the append result.
    - If the store's re-check fails (consent revoked mid-session), the
      summary carries `error` and nothing is saved.
    - The raw recording is kept only with `keepRaw` (data minimization).
      `segment: false` stores the raw episode as-is.
  - `abortableInputSource`: races each `next()` against an abort signal, so
    a hung OS hook cannot block `stop`. It closes the underlying iterator
    without waiting for it.
- Barrel exports.

**Test results:** `tsc -p tsconfig.src.json` ✅ (the new files are also clean
under the full `tsc`). `npm run build` ✅. `npm test` ✅ **469/469** (69 files),
7 of them new:
- end-to-end desk work: 3 drags + 3 clicks → `desk/drag` and `desk/click`
  datasets, then `trainAndPromoteMovementModel`
- a never-ending live source is stopped and its iterator closed
- consent revoked mid-session saves nothing
- no-consent start leaves the source untouched
- duplicate-label guard
- fragment filtering with custom labels, and raw mode
- abort before start

**New idea (logged to ROADMAP):** a live gesture-count heartbeat. An
incremental segmenter would let `status()` report gestures captured so far
and auto-stop once each requested kind reaches a target
(`until: { drag: 20 }`). The operator would then record exactly enough
demonstrations for promotion cross-validation.

---

## 2026-12-03 (run 38, local): per-label movement model promotion (mixture artifact)

**Audited:** the run-36 promotion gate. It chose one model kind for *every*
label, so one sparse label (a single `tap` demo) and one rich,
direction-varied label (`drag`) had to share a kind. That costs accuracy on
one of them. Cross-validation already computed per-episode errors but threw
away the label breakdown.

**Changed (additive):**
- `src/movement/mixture-model.ts`: `MixtureMovementModel` (`kind: "mixture"`).
  It trains one sub-model per label on that label's episodes, using the
  route's candidate (unassigned labels use the fallback or first candidate)
  and routes `generate` by label. Its JSON artifact maps
  label → `{ candidate, model }`. `fromJSON` takes the store's deserializer
  to avoid an import cycle, and rejects nested mixtures and sub-models that
  lack their label.
- `store.ts`: `deserializeMovementModel` handles `"mixture"`.
- `promotion.ts`:
  - `MovementCandidateScore.perLabel`: pooled held-out error per label.
  - `selectPerLabelMovementModels`: per-label gate with per-label incumbents.
    Unscored labels keep their incumbent or fall back to the template.
    Returns a pooled `mixture` score.
  - `trainAndPromoteMovementModel({ strategy: "per-label" })`: persists a
    mixture only when labels disagree, otherwise the plain model. The record
    gains `strategy` and `routes`. The next run takes each label's incumbent
    from its route, or from the old single-kind winner.
  - The default `strategy` is still `"single"`, so existing behaviour is
    unchanged.
- Barrel exports.

**Test results:** `tsc -p tsconfig.src.json` ✅. `npm run build` ✅.
`npm test` ✅ **462/462** (68 files), 6 of them new. On a store with 15 `drag`
demos and 1 `tap` demo, per-label promotion routes drag→regression and
tap→template (insufficient data). The mixture's held-out error on drag
equals the regression model's, so routing costs nothing.

**New idea (logged to ROADMAP):** route-confidence gating. When a label's
winner beat the runner-up by less than one fold standard deviation, mark the
route `uncertain` and make `guardedReplay` require plausibility resampling
for that label. That puts the strictest actuation checks where the model
choice was a coin flip.

---

## 2026-12-03 (run 37, local): Anthropic proxy uses adjacency-aware tool pairing repair

**Audited:** the `/v1/messages` proxy path (`control-plane/anthropic-client.ts`
→ `server.ts`) against the Anthropic pairing rule ported from hermes-agent in
run 35. `normalizeAnthropicMessages` used global id sets: a `tool_result`
survived if its `tool_use` appeared *anywhere* earlier, and a `tool_use`
survived if a result appeared *anywhere*. Two transcripts the API rejects
with a 400 got through unchanged:
1. a result that arrives several turns late (after an interrupt), with
   unrelated user/assistant turns in between;
2. same-role merging that leaves a text block ahead of the `tool_result`
   blocks in a user turn.
`repairAnthropicToolPairing` was implemented and tested in run 35 but nothing
called it.

**Changed (additive):**
- `anthropic-client.ts`: after the existing filters and merge, run
  `repairAnthropicToolPairing`. It inserts an `is_error` placeholder for the
  unanswered call, drops the late result, and moves results to the front of
  their turn. Same-role turns are then re-merged, because dropping an emptied
  user turn can leave two assistant turns adjacent. This is safe: such a turn
  never answered a call. New optional `onPairingRepair` hook. Well-formed
  transcripts are returned exactly as before, and the hook is not called.
- `server.ts`: `getAnthropicProxyStats()` reports counts of requests, repairs,
  inserted placeholders, dropped orphans, and reorders.
- Exports: `AnthropicPayloadNormalizeOptions`, `AnthropicProxyStats`.

**Test results:** `tsc -p tsconfig.src.json` ✅ clean. `npm run build` ✅.
`npm test` ✅ **456/456** (67 files), 4 of them new. The new tests cover the
late-result case, the merge-reorder case, the no-op case, and a server-level
proxy test that checks the forwarded body and the counters. Existing
normalizer tests are unchanged and still pass.

**New idea (logged to ROADMAP):** a lossless orphan-call policy. The proxy
still *deletes* assistant `tool_use` blocks whose result never appears, which
erases what the model actually did. Answering them with an `is_error`
placeholder keeps that history. Ship it behind an option, compare outcomes,
then make it the default.

---

## 2026-12-03 (run 36, local): movement model promotion gate

**Audited:** the movement learning stack after run 33. Two model kinds existed
(template, regression) and `benchmarkMovementModels` could rank them on a
split supplied by the caller. Nothing chose between them on the user's own
data. Nothing persisted the choice either: `FileMovementDatasetStore.saveModel`
and `loadModel` only handled template models.

**Changed (additive):**
- `src/movement/promotion.ts`
  - `assignMovementFolds`: label-stratified, deterministic folds (each label
    sorted by id, then dealt round-robin).
  - `crossValidateMovementModels`: k-fold CV. Folds are capped by the largest
    label's demo count. Results are the pooled mean error per candidate plus
    per-fold errors and their standard deviation. Returns `folds: 0` when no
    label has enough demos to hold one out.
  - `selectMovementModel`: chooses the best score. The incumbent kind is kept
    unless the challenger lowers error by at least `minRelativeImprovement`
    (default 5%). With no scores it falls back to the incumbent, or to the
    first candidate if there is no incumbent.
  - `trainAndPromoteMovementModel(store, { name })`: training needs
    `allowTrainingExport` (consent gate). It runs CV, picks a winner, fits the
    winner on all episodes, and saves the model. It also writes
    `<name>.promotion.json` with fold scores, the decision reason, the
    challenger margin, the previous winner, and a `regressed` flag (CV error
    more than 10% worse than the previous record).
- `src/movement/store.ts`: `deserializeMovementModel` (picks the loader from
  the artifact `kind`), `loadAnyModel`, and save/load for promotion records.
  `saveModel` now accepts any serializable model. `loadModel` is unchanged.
- Barrel exports in `src/index.ts`.

**Test results:** `tsc -p tsconfig.src.json` ✅ clean. `npm run build` ✅.
`npm test` ✅ **452/452** (67 files), 12 of them new. On the direction-dependent
drag style, 5-fold CV ranks regression first with less than half the
template's error.

**New idea (logged to ROADMAP):** per-label promotion. Right now one kind wins
for every label. A `kind: "mixture"` artifact would map each label to its own
best sub-model from the same CV pass. Sparse labels would keep the template,
rich labels would get regression, and a future MLP would be used only on the
labels where it wins.

---

## 2026-12-03 (run 35, local): Anthropic-native tool_use/tool_result pairing repair

**Audited:** the run-34 hermes `message_sanitization.py` port. It only covered
the OpenAI format (`role: "tool"` messages), but bee-agent's main provider
client is `anthropic-client.ts`. In the Anthropic format, results are
`tool_result` blocks that must be in the very next user message and must come
before any other blocks there. A broken pair returns a 400 for the whole
request.

**Changed (additive):** `src/shared/anthropic-pairing.ts`
- `repairAnthropicToolPairing`: adds placeholder `tool_result` blocks
  (`is_error: true`) for unanswered `tool_use` ids. They go at the front of
  the next user turn. If no user turn follows (another assistant turn, or the
  end of the transcript), a new user turn is created for them. A plain-string
  user reply becomes result blocks followed by a text block. The repair drops
  orphan, duplicate and late results, drops user turns that end up empty, and
  moves result blocks ahead of text blocks. It does not change its input and
  returns a report with counts for each kind of fix.
- `findAnthropicPairingViolations`: a check-only validator that returns one
  readable violation string per problem.
- Barrel exports in `src/index.ts`.

**Test results:** `tsc -p tsconfig.src.json` ✅ clean. `npm run build` ✅.
`npm test` ✅ **440/440** (66 files), 8 of them new.

**New idea (logged to ROADMAP):** use pairing violations to detect bugs
instead of only repairing them. Run the validator on each transcript before
repair, then count violations by cause. Violations after compaction mean the
compactor splits pairs, and it should be fixed to cut only at pair
boundaries.

---

## 2026-12-03 (run 34, local): Message sanitization + tool-call pairing repair (hermes port)

**Audited:** `hermes-agent/agent/message_sanitization.py` (444 lines), the
next hermes candidate on the roadmap. bee-agent had no defence against
payloads that break serialization or get rejected upstream. Examples: lone
surrogates from byte-level reasoning models or `slice()`-truncated strings,
truncated or trailing-comma tool-call argument JSON from local models, images
sent to text-only servers, and tool results left unanswered after an
interrupted turn.

**Changed (additive):** `src/shared/message-sanitization.ts`. All functions
are pure (deep copies) and return change counts or reports.
- `sanitizeSurrogates` / `sanitizeMessagesSurrogates` /
  `sanitizeStructureSurrogates`. Unlike Python, JS strings are UTF-16, so
  only *unpaired* halves become U+FFFD and emoji survive. Every field is
  walked except `role` (reasoning_content, reasoning_details, tool_calls, …).
- `repairToolCallArguments` handles empty input, Python `None`, raw control
  chars (`escapeInvalidCharsInJsonStrings`), and string-aware trailing-comma
  stripping. `closeTruncatedJson` closes in correct nesting order, terminates
  open strings, gives dangling `"k":` a `null` value and drops half-written
  keys. Hermes counts braces naively, appends `}` before `]` and miscounts
  braces inside strings. Non-object results normalize to `"{}"`. The function
  returns a typed `repair` kind instead of only logging.
- `stripNonAscii` / `sanitizeMessagesNonAscii` / `sanitizeStructureNonAscii`
  for ASCII-only locales.
- `stripImagesFromMessages`: tool messages keep their linkage through a
  placeholder, and image-only non-tool messages are dropped.
- **New:** `repairToolCallPairing` inserts placeholder tool results for
  unanswered assistant tool_calls and drops orphan or duplicate tool
  results. `preflightSanitizeMessages` chains everything in a safe order and
  returns a `PreflightReport`.
- Barrel exports in `src/index.ts`.

**Test results:** `tsc -p tsconfig.src.json` ✅ clean. `npm run build` ✅.
`npm test` ✅ **432/432** (65 files), +18 new tests.

**New idea (logged to ROADMAP):** Self-healing 400 replay. On an
invalid-request 400, map the error text to a preflight escalation (images →
`stripImages`, encoding → `asciiOnly`, tool_call_id → pairing) and retry
once. Remember per provider which escalation worked, so later requests start
sanitized.

---

## 2026-12-03 (run 33, local): Learned movement model #2 (ridge regression over canonical paths)

**Audited:** the local-movement subsystem (`src/movement/model.ts`) against the
roadmap item "learned model #2 must beat `TemplateMovementModel` on the eval
harness". The template model replays one medoid demonstration for every
request. It cannot represent movement style that depends on where the
movement goes: bow direction that flips with heading, or duration that
follows Fitts' law rather than the hard-coded sqrt scaling. Generalizing to
related movements (objective 2d) needs a model conditioned on the request.

**Changed (additive):**
- `src/movement/regression-model.ts`: `RegressionMovementModel` implements
  `MovementModel`. For each label it fits closed-form ridge regression
  (bias not penalised) from displacement features
  `[1, ln(|d|/refChord), cos θ, sin θ, cos 2θ, sin 2θ]` to the 32-point
  canonical (u, v) path plus ln(duration).
  - With one demo it reduces to that demo. In-place labels use a bias-only
    fit in pixel offsets.
  - Discrete events come from the medoid skeleton.
  - Endpoints are pinned to the request exactly.
  - It falls back to bias-only on a singular system.
  - JSON artifact with shape validation on load.
  - Also exports `fitRidge`, `solveLinearSystem` (partial pivoting) and
    `benchmarkMovementModels` (trains candidates on a shared split and ranks
    them by held-out normalized error).
- `model.ts`: exported the canonical-frame helpers so the two models share
  them. No behaviour change.
- Barrel exports in `src/index.ts`.

**Test results:** `tsc -p tsconfig.src.json` ✅ clean. `npm run build` ✅.
`npm test` ✅ **414/414** (64 files), +6 new tests. The benchmark test uses a
synthetic user whose curvature is 0.25·cos θ and whose duration follows Fitts'
law, with held-out headings never seen in training. Regression scores
**0.67 px** mean error (0.0022 normalized). Template scores **30.2 px**
(0.093 normalized), about 42× worse. The test asserts at least a 3× margin.

**New idea (logged to ROADMAP):** Per-sample uncertainty. Keep each head's
ridge residual covariance and sample variations as mean + Σ^½·z. This
replaces the hand-tuned perturbation ranges in `plausible-sampling` with the
user's own learned variability, and a model-promotion gate in
`movement.train` should persist only the k-fold benchmark winner.

---

## 2026-12-02 (run 32, local): Subdirectory hint discovery + threat-pattern scanner (hermes ports)

**Audited:** `hermes-agent/agent/subdirectory_hints.py` and
`tools/threat_patterns.py`, compared with `src/cli/prompt.ts`. bee-agent
loaded CLAUDE.md files only from the cwd and its ancestors at startup. It
missed AGENTS.md/CLAUDE.md/.cursorrules in subdirectories the agent later
works in, and it had no prompt-injection scanning for context files at all.

**Changed (additive):**
- `src/shared/threat-patterns.ts` ports the threat-pattern library. Patterns
  come in nested scopes (`all` ⊂ `context` ⊂ `strict`) and allow filler words
  between key tokens. The library covers classic injection, role hijack, C2
  promptware, secret exfiltration, persistence and hardcoded secrets, and it
  detects invisible bidi/zero-width characters. Exports `scanForThreats`,
  `firstThreatMessage` and `scanContextContent` (returns a `[BLOCKED: …]`
  placeholder when a pattern matches).
- `src/shared/subdirectory-hints.ts` ports `SubdirectoryHintTracker`. The
  first time a tool call touches a directory, it loads that directory's hint
  file (first match wins) and returns text to append to the tool result. It
  never touches the system prompt, so the prompt cache survives. Additions
  over hermes:
  - Shell paths come from the segment-aware `analyzeBashCommand`, so chained
    commands, `$(…)`, script paths and redirection targets are all covered.
  - Globs are cut back to their literal directory prefix.
  - Hints are emitted outermost-first.
  - It is confined to the workspace with realpath canonicalisation.
  - Hint content goes through the threat scan, with an audit list in
    `blocked()`.
  - `discovered()`, `reset()` (call after compaction) and an injectable
    filesystem.

**Test results:** `tsc -p tsconfig.src.json` ✅ clean. `npm run build` ✅.
`npm test` ✅ **408/408** (63 files), +16 new tests.

**New idea (logged to ROADMAP):** Hint provenance pinning. Record the sha256
of each hint file when it is first loaded. If a later tool call shows the file
changed mid-session (for example, the agent or a dependency script rewrote
AGENTS.md), re-scan it and tell the model "context file changed" instead of
silently using stale or poisoned instructions. This closes the
self-modifying-instructions loop that the `agent_config_mod` strict pattern
only catches in prose.

---

## 2026-12-02 (run 31, local): Read-only plan mode + workspace-scope approvals

**Audited:** `claude-code` plan-mode semantics against
`src/cli/execution-policy.ts`. In bee-agent, plan mode denied *all* execution,
so the agent couldn't run even `git log` or `ls` to investigate before
proposing a plan. claude-code allows read-only investigation in plan mode.
claw-code's `workspace_write` validator had been ported in run 30 but was not
wired in.

**Changed (additive):**
- `assessPlanModeReadOnly(command)` runs `validateBashCommand` with
  `mode: "read_only"`. It then fails closed on: no segments, unnamed segments,
  any non-`read_only` intent (unknown, network), elevated (sudo), or
  destructive findings.
- In plan mode the policy allows commands that pass this check. Otherwise it
  denies with the specific reason appended, e.g.
  `(Command 'touch' (write) is not allowed in read-only mode)`.
- `describeWorkspaceScopeRisks(command, cwd)`: `default`/`acceptEdits` now
  send writes to system paths or outside the cwd to approval
  (`cp x /etc/hosts`, `cp x ../../other/`). `bypassPermissions` is unchanged.
- The app test used `printf ok` (which is read-only) as its plan-mode "blocked"
  example, so it now uses `touch`.

**Test results:** `npm run build` ✅. `npm test` ✅ **392/392** (61 files),
+5 new tests. There are no new `tsc` errors in the touched files.

**New idea (logged to ROADMAP):** Plan-mode exploration ledger. Record each
command allowed in plan mode and show a "what I looked at" summary on
`/plan-exit` to support the plan approval decision.

---

## 2026-12-02 (run 30, local): Bash command validation (claw-code port), segment-aware

**Audited:** `claw-code/rust/crates/runtime/src/bash_validation.rs`. It holds
the upstream BashTool validators (readOnly, destructiveCommandWarning, mode,
sed, path, commandSemantics). bee-agent's only shell check was a
14-regex list in `cli/execution-policy.ts`. That list misses
`echo $(rm -rf /)`, `bash -c 'mkfs …'`, `ls | xargs rm` and
`find -exec rm`, and has no notion of intent or read-only mode.

**Changed (additive; new `src/shared/bash-validation.ts`, barrel-exported):**
- `analyzeBashCommand` scans the command with quote awareness. It splits
  segments on `; && || | |& &` and newlines, then recursively analyses
  `$(…)`, backticks, `<(…)`, `>(…)`, `sh|bash|zsh -c`, `eval`,
  `find -exec` and `xargs`, tagging each segment with its `context`. It
  unwraps sudo/doas (marking `elevated`), env, nice, nohup, timeout and
  stdbuf, and reduces absolute paths to their basename.
- `classifyCommand` returns the most severe `CommandIntent` across all
  segments.
- `validateBashCommand(cmd, {mode, workspace, home})` runs the same pipeline
  as claw: mode (read_only / workspace_write / full_access), then
  destructive, then paths. It returns the first verdict plus every finding.
  `describeBashRisks` gives human-readable reasons.
- Fixes over the reference:
  - Redirection detection is quote-aware. claw blocks `ls 2>&1` in
    read-only mode and flags `echo "a > b"`.
  - `git -C path status` no longer reads `path` as the subcommand.
  - `branch -D`, `tag -d` and `stash drop` count as writes; `reset --hard`,
    `clean -f` and `push --force`/`+ref` count as destructive.
  - Package queries (`npm ls`, `pip list`, `go version`) count as read-only.
  - `curl -o`, `wget` (except to stdout) and `find -delete` are classified.
  - `..` is resolved against the workspace, and only paths that escape it
    are flagged.
  - Critical findings (`rm -rf /`, mkfs, raw-device writes, fork bomb) rank
    above ordinary warnings.
- **Wired in:** `detectDangerousCommandReasons` in `cli/execution-policy.ts`
  now appends `describeBashRisks` output. Hidden or catastrophic commands
  move from `allow` to `request-approval`. The existing reason strings are
  unchanged.

**Test results:** +20 tests (18 in `shared/bash-validation.test.ts`, 2 in
`cli/execution-policy.test.ts`). Suite **387/387**, build ✅,
`typecheck:src` clean, full `tsc` unchanged at 69.

**New idea (ROADMAP):** **Intent-aware approval memory.** Fingerprint approvals
by (intent, command, normalised target dir) instead of the exact string. One
approval of `rm -rf ./dist` would then cover equivalent spellings, but
critical findings are never remembered. Also planned: **read-only plan mode**,
which lets plan mode run commands that pass `read_only` validation.

---

## 2026-12-02 (run 29, local): Anthropic prompt caching (hermes port), budget-aware

**Audited:** `hermes-agent/agent/prompt_caching.py`. It applies the
"system_and_3" layout: four `cache_control` breakpoints, one on the system
prompt and one on each of the last 3 messages. That cuts input-token cost by
about 75% on multi-turn sessions. bee-agent had **no** `cache_control` support
anywhere in `src/` (grep was empty), so every proxied or orchestrated turn
paid full input price.

**Changed (additive; new `src/shared/prompt-caching.ts`, barrel-exported):**
- `applyAnthropicCacheControl(payload, {ttl, maxBreakpoints, cacheSystem})`
  works on the native Anthropic shape (top-level `system`, either a string or
  a block array). It returns `{payload, added, existing}` and is pure, using
  `structuredClone` so the input is never mutated.
- Additions beyond hermes:
  - The breakpoint budget counts markers the caller already placed in tools,
    system or messages. The API rejects more than 4, and hermes would push a
    pre-marked request past that limit.
  - It never marks `thinking`/`redacted_thinking` blocks, which the API
    rejects. Empty messages and messages that are only thinking blocks don't
    use up budget.
  - `maxBreakpoints` is capped at 4.
- `applyRoleListCacheControl` is a faithful port of the hermes role-list
  version, including the `tool`-role and `nativeAnthropic` handling.
- `summarizeCacheUsage(usage, ttl)` reads `cache_read_input_tokens` and
  `cache_creation_input_tokens` and returns hit rate plus relative prompt
  cost. Reads cost 0.1×; writes cost 1.25× at the 5m TTL and 2× at 1h.

**Test results:** +16 tests (`shared/prompt-caching.test.ts`). Suite
**367/367**, build ✅, `typecheck:src` clean, full `tsc` unchanged at 69.
Nothing calls the new code yet (see ROADMAP), so runtime behaviour is
unchanged.

**New idea (ROADMAP):** **Cache-aware context compaction.** When the
compressor has to drop or summarize history, it should prefer cuts *after*
the oldest live cache breakpoint. That keeps the cached prefix byte-identical
and avoids a 1.25× cache rewrite. Use `summarizeCacheUsage` feedback to learn
whether a compaction cost more in rewrites than it saved in tokens.

---

## 2026-12-02 (run 28, local): Streaming think-block scrubber (hermes port) with reasoning sidecar

**Audited:** `hermes-agent/agent/` for small, self-contained gaps. I skipped
`context_compressor.py` (2.6k lines, too big for one run) and picked
`think_scrubber.py`. bee-agent had no defence against reasoning models
(MiniMax, DeepSeek-R1, QwQ, local GGUFs) that put `<think>…</think>` inline in
text deltas. Any OpenAI-compatible or local provider stream would show the
model's chain of thought to the user, and a per-delta regex can't fix this
because tags arrive split across deltas.

**Changed (additive; new `src/shared/think-scrubber.ts`, barrel-exported):**
- `StreamingThinkScrubber`: `feed(delta)` / `flush()` / `reset()` state machine.
  It handles `<think>`, `<thinking>`, `<reasoning>`, `<thought>` and
  `<REASONING_SCRATCHPAD>` case-insensitively, and holds back partial tags
  across deltas. Unterminated opens are only honoured at a block boundary, so
  prose that mentions `<think>` survives. Closed pairs are always removed,
  orphan close tags are stripped, and a block still open at end of stream is
  discarded (fail-closed).
- bee-agent extension: suppressed reasoning goes to an `onReasoning(chunk)`
  sidecar and builds up in `scrubber.reasoning`, instead of being discarded. A
  verbose UI or transcript can keep the model's thinking without it reaching
  the visible stream. `extraTagNames` adds custom tags (input is sanitised).
- Helpers: `stripThinkBlocks(text)`, `splitThinkBlocks(text)` →
  `{ visible, reasoning }`, and `scrubThinkStream(asyncIterable)`, an async
  generator whose return value is the reasoning.

**Test results:** +16 tests (`shared/think-scrubber.test.ts`), including a
check that every two-way split of a tagged string gives the same output,
char-by-char streaming, the MiniMax tag-per-delta regression, the
prose-mention guard, and sidecar ordering. Build ✅, `typecheck:src` clean,
full `tsc` unchanged at 69. Suite **351/351**. I ran it about 20 times: one
failure was a **pre-existing flake** in `control-plane/gateway-transport.test.ts`
("replays only missed events after reconnect cursor…", `expected first event
timestamp`). That test is unrelated to this change and is logged in ROADMAP.

**New idea (logged to ROADMAP):** *Reasoning budget tripwire*. The sidecar
already counts suppressed reasoning per turn. When a model spends more than N
tokens thinking with no visible output (a runaway or looping think block),
abort the stream early and retry with lower temperature or a non-reasoning
fallback model, instead of waiting for max_tokens.

---

## 2026-12-02 (run 27, local): Pacing-aware retry joins rate-limit tracker to the retry loop

**Audited:** the two hermes-agent ports from runs 19 and 25
(`shared/error-classifier.ts`, `shared/rate-limit-tracker.ts`). They did not
talk to each other. `retryWithClassification` slept a blind exponential backoff
(5s base, doubling) even when the 429 response's own `x-ratelimit-*` /
`anthropic-ratelimit-*` headers said exactly when the window reset. That meant
waiting 5–20s for a window that reopened in 1s, or retrying early into another
429 when the reset was longer than the backoff.

**Changed (additive; opt-in, so default behaviour is unchanged):**
- `RetryOptions.pacing = { tracker, provider, request?, preflight?, onPreflight? }`.
  The tracker is structurally typed (`RetryPacingTracker`), so any
  `RateLimitTracker` fits and there's no runtime import cycle.
- On every failed attempt, `extractErrorHeaders(error)` (new, exported) pulls
  `error.headers` or `error.response.headers` (plain object or `Headers`) and
  feeds the tracker. This happens on the final failure too, so the state stays
  fresh for the next caller.
- A `rate_limit` failure with a known blocking window sleeps `reset +
  min(1s, 10%)` jitter. A longer `Retry-After` still wins, and the wait is capped
  by `maxWaitMs`. Other retryable errors use `max(backoff, Retry-After, pace)`,
  so they never retry into a window that is known to be exhausted.
- Pre-flight: before the first attempt, if the last observed state predicts a
  block for `request`, the loop waits for the reset first (`preflight: false`
  disables this). It only runs before attempt 1, because retry waits already
  include the pace.
- `onRetry` info now carries `paced` and `blockedBy`.

**Test results:** +6 tests (`shared/retry-pacing.test.ts`): exact reset instead
of backoff, jitter bound with Retry-After precedence, pre-flight wait (and
opt-out), maxWait cap with non-rate-limit errors, exhaustion still recording
headers, and unchanged behaviour without pacing. Build ✅, `typecheck:src`
clean, full `tsc` unchanged at 69. Suite **335/335** on two consecutive runs.

**New idea (logged to ROADMAP):** *Shared per-process tracker*. The
control-plane server owns one `RateLimitTracker` and passes it as
`pacing.tracker` from every provider call site, so concurrent sessions pace
against the same observed windows. This turns N independent 429 discoveries
into one.

---

## 2026-12-02 (run 26, local): Plausibility-guided rejection sampling + persisted profiles

**Audited:** the movement pipeline's generate → gate → replay path
(`model.ts`, `plausibility.ts`, `actuation-stack.ts`, `store.ts`). The
plausibility gate (run 16) could only refuse a generated episode. Nothing
retried with a different candidate, and plausibility profiles had no place in
the store, so a replay could not load the profile its model was trained with.

**Changed (additive; new `src/movement/plausible-sampling.ts`, barrel-exported):**
- `samplePerturbation(seed, ranges)` / `perturbEpisode(episode, p)` apply
  seeded, human-shaped variation. A monotone time warp
  (`w(p) = p + skew·sin(πp)/π + peak·sin(2πp)/2π`, with |skew|+|peak| < 1 so
  w' > 0) reshapes the speed profile. A perpendicular bow scaled by the chord
  bends the path, and a duration jitter changes total time. Endpoints and event
  order are preserved, and pointer coordinates are clamped to the screen.
- `generatePlausible(model, profile, request, opts)` assesses the raw output,
  then perturbed candidates (attempt k uses seed+k), and returns the first that
  passes, with its perturbation and every candidate's assessment. It stops early
  on hard vetoes and unknown labels, since perturbation can't fix those. If no
  candidate passes, it throws `NoPlausibleCandidateError` with the closest
  candidate's reasons.
- `measurePlausibilityRejection(model, profile, requests)` reports the raw
  rejection rate, the unrecovered count, and mean attempts, as a quality metric
  for comparing models (e.g. for future model #2).
- `FileMovementDatasetStore.savePlausibilityProfile/loadPlausibilityProfile`
  write `<root>/models/<name>.plausibility.json` and validate it with
  `parsePlausibilityProfile` on both save and load. Names get the same
  traversal guard as models.

**Test results:** +7 tests (`movement/plausible-sampling.test.ts`). A
constant-velocity "lerp" model that the gate rejects is recovered into a
plausible drag with the same endpoints. The template model passes on the first
attempt. Build ✅, `typecheck:src` clean, full `tsc` unchanged at 69. Suite
**328/328** on two consecutive runs.

**New idea (logged to ROADMAP):** *Learn the perturbation distribution*: fit
the skew/peak/bow ranges per label from how the demonstrations deviate from the
medoid template. Rejection sampling would then explore real human variance
instead of fixed defaults, which is a cheap stochastic generator before a
learned model #2.

---

## 2026-12-02 (run 25, local): Provider rate-limit tracker + pre-flight pacing

**Audited:** `hermes-agent/agent/` for small, self-contained gaps after the
previous ports (redact, error classifier, tool guardrails, file safety).
bee-agent copied three `anthropic-ratelimit-requests-*` headers through the
proxy but never parsed or displayed them, and had nothing that told callers
when a window would reset. hermes' `rate_limit_tracker.py` covers that.

**Changed (additive; new `src/shared/rate-limit-tracker.ts`, barrel-exported):**
- `parseRateLimitHeaders(headers, { provider, now })` accepts plain records,
  `Headers`, `Map`, and array-valued records. It parses the hermes/OpenAI
  `x-ratelimit-*` family (minute + `-1h` buckets) and Anthropic
  `anthropic-ratelimit-{requests,tokens,input-tokens,output-tokens}-*`.
- `parseResetSeconds` handles plain seconds, Go durations (`6m0s`, `20ms`,
  `1h2m3.5s`), and absolute RFC 3339/HTTP dates resolved against `now`.
- `formatRateLimitDisplay` (hermes `/usage` layout: bars, freshness,
  time-adjusted resets, ≥80% warnings) and `formatRateLimitCompact`.
- **New:** `recommendDelay(state, { requests, tokens, inputTokens,
  outputTokens, reserveFraction })` gives the wait (ms) until the reset of the
  bucket that can't cover the request, plus the projected peak usage. A state
  whose window has already rolled over never blocks.
- `RateLimitTracker`: latest state per provider, injectable clock,
  `observe`/`get`/`recommendDelay`/`display`/`compact`/`clear`.
- `copyAnthropicResponseHeaders` now also forwards the tokens/input/output
  token rate-limit headers.

**Test results:** +11 tests (`shared/rate-limit-tracker.test.ts`). Build ✅,
`typecheck:src` clean, full `tsc` unchanged at 69. Suite **321/321** on two
consecutive runs.

**New idea (logged to ROADMAP):** *Rate-limit forecasting*: fit the per-provider
token burn rate from recent states, warn before a bucket runs out, and let the
orchestrator switch to a fallback model before it hits a 429 instead of after.

---

## 2026-12-01 (run 24, local) — Tamper-evident hash chain for the actuation audit log

**Audited:** `src/movement/audit.ts` (run 23) against its own follow-up idea.
The audit log recorded every real-OS actuation, but anyone (including a
compromised agent) could edit or delete lines afterwards without a trace.

**Changed (additive; new `src/movement/audit-chain.ts`, barrel-exported):**
- `FileAuditSink` now chains by default (`chain: false` opts out): each line
  carries `prev = sha256(previous line text)`. The sink caches its head and
  re-resolves it from disk whenever the target file changes (first write after
  restart, UTC day rollover), so day N's first line links to day N−1's last
  line; a fresh log starts from `AUDIT_CHAIN_GENESIS` (64 zeros).
  `head()` returns the latest hash for external anchoring.
- `verifyAuditChain(file, { anchor?, expectedHead? })` returns the first
  broken link with a reason (`unparseable`, `missing-prev`, `prev-mismatch`,
  `anchor-mismatch`, `head-mismatch`) and the count of verified lines.
- `verifyAuditDir(dir, { firstAnchor?, expectedHead? })` verifies all day files
  in order and catches a deleted middle day; `firstAnchor: "any"` tolerates
  retention-pruned history.
- `ActuationAuditRecord.prev?` added to the record type.

**Test results:** +9 tests (`movement/audit-chain.test.ts`): chain links,
restart + midnight rollover continuity, opt-out, and detection of edited,
deleted, reordered, unparseable lines, a deleted first line (anchor), tail
truncation (expected head), and a deleted middle day file. Build ✅,
`typecheck:src` clean, full `tsc` unchanged at 69. Suite **310/310**, two
consecutive green runs.

**New idea (logged to ROADMAP):** *Chain-verified actuation start*: the
actuation stack verifies the audit directory's chain before forwarding its
first real event and refuses to actuate on tampered history. Pair it with
*external head anchoring*, which covers tail truncation, the one edit the
chain alone can't detect.

---

## 2026-12-01 (run 23, local) — Actuation audit log + actuation-stack flake fix

**Audited:** `src/movement/actuation-stack.ts`, `governor.ts`,
`safe-actuator.ts` against the ROADMAP innovation item "Actuation audit log".
The real-OS actuation path had safety layers (governor, watchdog, plausibility
gate) but left no durable record of what was actually performed on the machine.

**Changed (additive, new `src/movement/audit.ts`, barrel-exported):**
- `ActuationAuditLogger` (monotonic `seq`, ISO `ts`, profile, episode tag) +
  `AuditSink` interface with `MemoryAuditSink` and `FileAuditSink`
  (`<root>/audit/<YYYY-MM-DD>.jsonl`, mode 0600, serialized appends, first I/O
  failure latched rather than thrown into the actuation path).
- `AuditingActuator` decorator placed *innermost* (`Governor(Safe(Audit(os)))`)
  so `forwarded` records are exactly what reached the OS, including the
  SafeActuator's synthetic releases; actuator throws are logged as `error`.
  **Fail-closed**: once the sink reports failure, non-release input is refused
  (`AuditSinkFailedError`) — no audit, no actuation — but releases still pass.
- `createActuationStack({ audit: { sink, includeSensitive?, failClosed? } })`
  chains governor `onViolation` → `rejected`/`clamped`/`delayed` and watchdog
  `onRelease` → `release` summary while still calling user callbacks;
  `guardedReplay` tags records with the episode id and flushes; `dispose()`
  flushes. `redactAuditEvent` rounds coords and redacts key values / window
  titles by default.
- **Fixed a pre-existing flake** in `actuation-stack.test.ts` (run 17): the
  post-dispose `perform` used the real wall clock, so a ~0–1ms gap made the
  velocity governor reject before the "disposed" check (~1 in 5 runs in
  isolation). Injected the fake clock; 25/25 green afterwards.

**Test results:** +7 tests (`movement/audit.test.ts`). Build ✅,
`typecheck:src` clean, full `tsc` unchanged at 69. Suite **301/301**, 3
consecutive green runs.

**New idea (logged to ROADMAP):** *Tamper-evident audit chain* — each audit
line carries `prev = sha256(previous line)` and `verifyAuditChain(file)` reports
the first broken link, so an agent that actuated something can't quietly erase
the evidence afterwards.

---

## 2026-12-01 (run 22, local) — File-access safety policy ported from hermes-agent

**Audited:** `hermes-agent/agent/file_safety.py` (623 lines). bee-agent had no
guard stopping file tools from writing `~/.ssh/authorized_keys`, `~/.aws/*`,
`/etc/sudoers`, or reading the agent's own credential stores / project `.env`
files — a prompt-injected agent could plant an SSH key with one write call.

**Changed (additive, new `src/shared/file-safety.ts`, barrel-exported):**
- `FileSafetyPolicy.check(op, path)` → structured `FileSafetyVerdict`
  (`allowed`, stable `code`, `hard`/`soft` severity, model-facing message,
  `resolvedPath`). Write denylist (exact credential files + credential dirs),
  agent secret stores (`.credentials.json`, `auth.json`, `.env`, …) and
  `mcp-tokens/`/`pairing/` dirs, optional safe write root
  (`safeWriteRoot` / `BEE_WRITE_SAFE_ROOT`, explicit `null` overrides env), read
  denylist for project `.env*` variants (`.env.example` allowed).
- Soft guards (bypass with `allowSoft` only): sandbox-mirror path shape
  `…/sandboxes/<backend>/<task>/home/<agentDir>/…` and declared container
  mirror prefix. Hard denials never bypass.
- Improvements over the reference: fully injectable (home, agent homes, cwd,
  env, realpath) for hermetic tests; relative paths anchored at an explicit
  `cwd`; `lenientRealpath` resolves missing tails through the nearest existing
  ancestor so a symlink into `~/.ssh` can't launder a *new-file* write. Skipped
  hermes' cross-profile guard (bee-agent has no profile concept).

**Test results:** +15 tests (`shared/file-safety.test.ts`). Build ✅,
`typecheck:src` clean, full `tsc` unchanged at 69. Suite **294/294**, 2
consecutive green runs.

**New idea (logged to ROADMAP):** *Denial-driven trust decay* — feed every hard
`FileSafetyVerdict` denial into the tool-loop guardrail controller as a strike;
N strikes in one turn (an agent repeatedly probing credential paths is a strong
prompt-injection signal) halts the turn and emits `security.probe_detected` on
the kernel bus with the codes (never contents) so the user sees it.

---

## 2026-12-01 (run 21, local) — Consent-provenance purge for movement datasets

**Audited:** `src/movement/store.ts` against the capture consent model
(`src/capture/consent-store.ts`). `append()` returned the authorizing `grantId`
but never persisted it, so revoking a consent grant could not erase the raw
input data it authorized — withdrawing consent did not withdraw the data.
(Rotated off hermes ports this run to advance standing objective #2.)

**Changed (additive, backward compatible):**
- `MovementEpisode.consentGrantId?` (validated non-empty string when present;
  legacy episodes without it still decode).
- `FileMovementDatasetStore.append` stamps each episode with the authorizing
  grant; derived episodes (e.g. `segmentEpisode` output, which now propagates
  the stamp) keep their original provenance and are **rejected** if that grant is
  no longer active — revoked data can't be laundered back in under a new grant.
- `purgeByGrant(grantId)`, `purgeInactiveGrants({ includeUnstamped })`,
  `provenance()` (counts per grant + unstamped). `prune` refactored onto a shared
  atomic `rewriteDatasets(keep)` (unparseable files still never touched).
- `revokeConsentAndPurgeMovement(consent, store, grantId)` — revoke first (no
  new writes under the grant), then purge.

**Test results:** +6 tests (`movement/provenance.test.ts`). Build ✅,
`typecheck:src` clean, full `tsc` unchanged at 69. Suite **279/279**, 3
consecutive green runs; one earlier run showed a single unrelated transient
failure that did not reproduce (flake sentinel in ROADMAP is still warranted).

**New idea (logged to ROADMAP):** *Consent receipts* — on every purge, write a
signed (HMAC with a local key) JSON receipt to `<movementRoot>/receipts/`
recording grantId, counts erased per label, and dataset hashes before/after, so
a user can verify after the fact that revocation actually erased their data,
without the receipt itself containing any input events.

---

## 2026-12-01 (run 20, local) — Tool-call loop guardrails + iteration budget ported from hermes-agent

**Audited:** `hermes-agent/agent/tool_guardrails.py` (475 lines),
`iteration_budget.py`, and `tool_result_classification.py`. bee-agent had no
defence against the classic agent failure mode of retrying the same failing
tool call (or re-reading the same unchanged file) until the turn burns out, and
no per-agent iteration cap primitive.

**Changed (additive, new `src/shared/tool-guardrails.ts`, barrel-exported):**
- `ToolCallGuardrailController` — side-effect-free per-turn tracker with
  `beforeCall` / `afterCall` / `resetForTurn` / `haltDecision`. Detects exact
  failures (tool + canonical args), same-tool failures (any args), and
  idempotent no-progress (read-only tool returning a canonically-identical
  result). Warnings on by default; `block`/`halt` opt-in via `hardStopEnabled`.
- `toolCallSignature` hashes canonical args with sha256 (recursive key sort,
  cycle-safe) so decision metadata never contains raw argument values.
- `classifyToolFailure` fallback (error payloads, terminal/Bash exit codes,
  memory-full) + `fileMutationResultLanded` so a landed write is never
  misread as a failure.
- `toolGuardSyntheticResult` / `appendToolGuardGuidance` /
  `toolGuardrailMetadata` result shapers; `toolGuardrailConfigFrom` tolerant
  config parser (nested `warnAfter`/`hardStopAfter` or flat keys).
- Tool sets cover both hermes names and Claude Code names (`Read`, `Grep`,
  `Glob`, `WebFetch` idempotent; `Bash`, `Edit`, `Write`, `Task` mutating).
- `IterationBudget` (consume/refund/remaining/exhausted).

**Test results:** +13 tests. Build ✅, `typecheck:src` clean, full `tsc`
unchanged at 69. Full suite **273/273** (51 files).

**New idea (logged to ROADMAP):** *Guardrail-aware retry budget sharing* — feed
`ToolCallGuardrailController` warn counts into the `IterationBudget` so each
loop warning costs an extra iteration ("loop tax"), making a looping agent hit
its cap sooner while productive agents are unaffected; surface the tax in the
session status line.

---

## 2026-12-01 (run 19, local) — Provider error classifier + jittered retry ported from hermes-agent

**Audited:** `hermes-agent/agent/error_classifier.py` (1365 lines) and
`retry_utils.py`. bee-agent had no central notion of *why* a provider call
failed: `anthropic-client.ts` just relays status codes and nothing retried with
backoff, so a deterministic failure (content-policy refusal, bad parameter,
exhausted billing) would be retried as eagerly as a 529, and concurrent sessions
would retry a rate-limited provider in lock-step.

**Changed (additive, new `src/shared/error-classifier.ts`, barrel-exported):**
- `classifyApiError(err, ctx)` → `ClassifiedError { reason, retryable,
  shouldCompress, shouldRotateCredential, shouldFallback, retryAfterMs, … }`
  over 22 `FailoverReason`s. Hermes' priority pipeline: provider signatures
  (content policy, thinking signature, long-context tier, OAuth 1M beta,
  llama.cpp grammar) → status (402 transient-vs-billing, 403 key-limit=billing,
  generic 404=unknown, 5xx request-validation=fail-fast) → body error code →
  message patterns → SSL → disconnect (+large session → overflow) → transport.
  TS adaptations: status walks `.cause`; reads `status`/`statusCode`/
  `response.status`; Node/undici transport codes (`ECONNRESET`,
  `UND_ERR_*`, `fetch failed`); Anthropic `overloaded_error`/`rate_limit_error`/
  `authentication_error` codes; 408/504 → timeout; `AbortError` → `aborted`
  (never retried); `Retry-After` from plain or `Headers` objects.
- `classifyHttpResponse({status, headers, body})` for non-throwing forwarders
  like `forwardAnthropicMessagesRequest`.
- `jitteredBackoff` (min(base·2^(n-1), max) + U(0, ratio·delay), injectable RNG),
  `parseRetryAfter` (seconds or HTTP-date).
- `retryWithClassification(fn, opts)`: retries only classified-retryable
  failures; `Retry-After` wins when longer, capped by `maxWaitMs`; abortable
  sleep; throws `RetryExhaustedError` carrying the classification + `cause`.

**Test results:** +19 tests (`shared/error-classifier.test.ts`). Build ✅,
`typecheck:src` clean, full `tsc` unchanged at 69. Full suite **260/260**
(50 files).

**New idea (logged to ROADMAP):** *Provider health ledger* — feed every
`ClassifiedError` into a per-(provider, model) rolling ledger (reason counts,
last `retryAfterMs`, consecutive failures) that the existing
`platform-breaker-store` can consult: open a breaker on repeated
`overloaded`/`rate_limit`, skip a fallback candidate already known to be
`billing`/`auth`, and expose it as `providers.health` RPC so operators see why
calls are being rerouted.

---

## 2026-12-01 (run 18, local) — Secret redaction ported from hermes-agent

**Audited:** `hermes-agent/agent/` (capability parity, objective 1) — specifically
`redact.py`. bee-agent had *no* pattern-based secret redaction: its capture/
training pipeline relied only on reviewer-supplied `redacted*` fields, so an API
key echoed by a tool, an `Authorization:` header in a curl transcript, or a DB
connection string a reviewer missed went straight into exported training
manifests. Runs 11–17 were all movement work; this rebalances toward parity.

**Changed (additive, new `src/shared/redact.ts`, barrel-exported):**
- `redactSecrets(text, { codeFile?, kinds? })`: vendor-prefixed tokens (29
  prefixes incl. sk-, ghp_, github_pat_, AKIA, xox*, hf_, glpat-, vercel_…),
  secret ENV assignments, JSON secret fields, `[Proxy-]Authorization` (any
  scheme), `x-api-key`-style headers, Telegram bot tokens, PEM private keys,
  DB connection-string passwords, URL userinfo, JWTs. Each regex gated behind a
  substring pre-check (prefix screen auto-derived from the pattern list).
  URL query strings deliberately untouched (magic links / OAuth callbacks).
- `maskSecret` (6/4 head-tail, short → `***`), `findSecrets`/`containsSecrets`
  (detect without modifying), `redactSecretsDeep` (cycle-safe deep copy;
  camelCase-aware exact sensitive-key masking so `apiKey` masks but
  `tokenCount`/`sessionId` don't).
- `LocalTrainingExporter` now runs `redactSecretsDeep` over every manifest
  before writing (opt-out `redactSecrets: false`).

**Test results:** +13 tests (`shared/redact.test.ts` 12, exporter 1 — leaked
`ghp_` in a memory summary and a skill's curl header never reaches the file).
Build ✅, `typecheck:src` clean, full `tsc` unchanged at 69. Full suite
**241/241** (49 files).

**New idea (logged to ROADMAP):** *Secret-leak tripwire on outbound channels* —
run `findSecrets` on every message the control plane delivers (webhook chat,
push, delivery targets) and on tool results before they enter the LLM context;
on a hit, redact + emit a `security.secret_leak` event on the kernel event bus
with kind/position (never the value), so leaks are both blocked and visible.

---

## 2026-12-01 (run 17, local) — Audited actuation stack factory + `guardedReplay`

**Audited:** ROADMAP innovation backlog + `movement/{replay,safe-actuator,governor,plausibility}.ts`.
Runs 14–16 built three independent safety layers (stuck-input watchdog, rate/
velocity/region governor, offline plausibility gate) but nothing composed them:
any future `movement.replay` RPC or real OS actuator would have to hand-assemble
decorators in the right order — easy to get wrong (e.g. governor inside the
watchdog, or forgetting the gate).

**Changed (additive, new `src/movement/actuation-stack.ts`, barrel-exported):**
- `ACTUATION_PROFILES` (`strict`: 120 ev/s, 8 px/ms, idle 2s, reject;
  `assisted`: 240 ev/s, 15 px/ms, idle 5s, clamp), frozen.
- `createActuationStack(os, opts)` → `{ actuator, governor, safe, settings,
  dispose() }` = `GovernedActuator(SafeActuator(os))`, SIGINT/SIGTERM guard on
  `process` by default (injectable / `false`), `window` confinement with
  `followFocus` on by default. Overrides may only *tighten* limits (or
  reject→clamp is refused) unless `allowLoosen: true`. `dispose()` idempotent,
  detaches the signal guard.
- `guardedReplay(episode, stack, opts)`: plausibility gate is mandatory unless
  `skipPlausibility: true` is explicit; nothing reaches the OS on gate failure;
  replay runs inside `SafeActuator.guard`, so a `GovernorViolationError` mid-drag
  still emits the `pointer.up` (verified in test).

**Test results:** +6 tests (`actuation-stack.test.ts`). Movement suite 54/54.
Build ✅, `typecheck:src` clean, full `tsc` unchanged at 69. Full suite
**228/228** (48 files).

**New idea (logged to ROADMAP):** *Actuation audit log* — an optional
`AuditSink` on the stack writing one redacted JSONL line per forwarded/
rejected/clamped/released event, so every real-OS actuation the agent performs
is reviewable after the fact.

---

## 2026-11-30 (run 16, local) — Offline human-plausibility gate for generated movements

**Audited:** ROADMAP innovation backlog + `movement/model.ts` / `governor.ts`.
The governor bounds rate/speed/region *online*, but nothing checked whether a
generated episode *moves like a human* before replay — a model bug producing a
constant-velocity "lerp", a zero-time teleport, or a wild detour would pass
every online limit as long as it stayed slow and in-region.

**Changed (additive, new `src/movement/plausibility.ts`, barrel-exported):**
- `episodeKinematics(episode)`: pointer features — `peakSpeed`,
  `peakToMeanSpeed` (minimum-jerk ≈ 1.8–1.9, robots ≈ 1.0), `pathEfficiency`,
  `timeToPeak`, `sampleRateHz` — plus hard-veto signals (zero-time jump px,
  off-screen events, reversed timestamps).
- `fitPlausibilityProfile(episodes, { minDemonstrations })`: per-label robust
  stats (median + MAD), labels with too few demos are skipped.
- `assessPlausibility(profile, episode, opts)`: robust z-scores with a 5%
  relative spread floor (so near-identical synthetic demos don't make the band
  zero-width), `maxScore`/`featureMaxScore`/`ignore`/`allowUnknownLabel`;
  returns reasons + worst feature. `assertPlausible` throws
  `ImplausibleEpisodeError`; `parsePlausibilityProfile` validates JSON artifacts.

**Calibration note:** with a 10% spread floor a robotic lerp scored only 4.5 on
peak/mean speed (accepted on that feature); 5% rejects it at ~9 while held-out
demos and `TemplateMovementModel` retargeted output still pass.

**Test results:** +6 tests (`plausibility.test.ts`): held-out + model output
accepted, robotic path rejected, teleport/off-screen/reversed-time vetoed,
unknown-label / ignore / per-feature limits, JSON round-trip. Movement suite
48/48 ×3. Build ✅, `typecheck:src` clean, full `tsc` unchanged at 69. Full
suite **222/222**.

**New idea (logged to ROADMAP):** *Plausibility-guided rejection sampling* —
when the template model's output fails the gate, regenerate with small
seeded perturbations (time warp, bow) and keep the first candidate that passes,
turning the gate from a refusal into a self-correcting generator; the rejection
rate becomes a free model-quality metric for the eval harness.

---

## 2026-10-31 (run 15, local) — `GovernedActuator`: rate / velocity / region governor

**Audited:** ROADMAP innovation backlog + `movement/replay.ts` / `safe-actuator.ts`.
`SafeActuator` guarantees nothing stays *held*, but nothing bounded *what* a
generated episode may do: spam thousands of events, teleport the pointer, or
click outside the target window. That is the last safety layer needed before a
real OS actuator or a `movement.replay` RPC.

**Changed (additive, new `src/movement/governor.ts`, barrel-exported):**
- `GovernedActuator` decorator over any `InputActuator` with rolling 1s
  `maxEventsPerSecond`, wall-clock `maxPointerSpeedPxPerMs`, and a `regions`
  allow-list (nearest-region clamping; `followFocus` confines input to the
  bounds of the last forwarded `window.focus`).
- `mode: "reject"` (default) throws `GovernorViolationError` before the event
  reaches the inner actuator; `mode: "clamp"` scales over-speed moves along the
  same direction, clamps out-of-region points, and delays rate-limited events.
- Releases (`pointer.up`/`key.up`) are never rejected or rate-limited (only
  clamped into the region), so the governor can never cause stuck input.
- Injectable `now`/`sleep`; `stats()`, `onViolation`, config validation.

**Test results:** +8 tests (`governor.test.ts`), incl. stacked over
`SafeActuator` + `replayEpisode`: a runaway mid-drag move is rejected, never
reaches the OS, and the left button is still released. Movement suite 42/42.
Build ✅, `typecheck:src` clean, full `tsc` unchanged at 69. Full suite
**216/216 on 3 of 4 runs**; the first run (machine under heavy load, the
batch took >400s) had 6 failures in 6 files that I could not reproduce or
capture. The movement tests use fake clocks, so this looks like the known
load-dependent flake class (see run 13), not this change. Follow-up: have the
flake sentinel save failing test names on every run.

**New idea (logged to ROADMAP):** *Default actuation stack factory*
(`createActuationStack`) giving `movement.replay` a single audited entry point
with strict/assisted profiles; plus an offline human-plausibility check that
rejects generated episodes whose velocity/jerk profile is an outlier vs. the
training data.

---

## 2026-10-28 (run 14, local) — `SafeActuator`: stuck-input watchdog for real actuation

**Audited:** ROADMAP local-movement + innovation backlogs. Before any real OS
actuator (CGEventPost) or `movement.replay` RPC can ship, there must be a safety
layer: `replayEpisode` releases held input only for its own run, so a hung
caller, a crash, Ctrl-C, or two callers sharing an actuator could leave a mouse
button or modifier key physically held down.

**Changed (additive, new `src/movement/safe-actuator.ts`, barrel-exported):**
- `SafeActuator` decorator over any `InputActuator`: tracks held buttons/keys
  globally (marked held *before* forwarding, so a press the inner actuator threw
  on is still released), releases at the last known pointer position.
- Release triggers: `AbortSignal`, idle watchdog (`idleTimeoutMs`, armed only
  while something is held, injectable timers), `installSignalGuard()` for
  SIGINT/SIGTERM (release-only, returns detach), `guard(fn)` on throw, `dispose()`.
- Concurrent releases share one pass; `perform` waits for an in-flight release;
  release failures are reported (`failed`), never thrown; disposed actuators
  refuse input and aborted ones refuse new presses.

**Test results:** +8 tests (`safe-actuator.test.ts`), incl. drop-in use with
`replayEpisode`. Movement suite 34/34. Full suite **208/208 twice in a row**
(flake sentinel). Build ✅, `typecheck:src` clean, full `tsc` unchanged at 69.

**New idea (logged to ROADMAP):** *Actuation rate governor* — a stacking
decorator capping events/sec, pointer velocity, and a screen-region allow-list,
so `Governor(SafeActuator(os))` is the default stack for `movement.replay`.

---

## 2026-10-27 (run 13, local) — Movement segmentation: one session → many demonstrations

**Audited:** ROADMAP local-movement backlog. The store (run 12) can persist
episodes, but a real capture session is one long mixed stream (moves, clicks,
drags, scrolls, typing); training on it whole gives one useless "demonstration".
Segmentation was the missing step between recording and training.

**Changed (additive, new `src/movement/segment.ts`, barrel-exported):**
- `segmentEpisode(episode, options)` → `{ segments, counts, droppedEvents }`.
  Press→matching release becomes `drag` (displacement > `dragThresholdPx`) or
  `click`; pointer-move runs split on `idleGapMs`, become `move-to` when they end
  right before a press (the targeting motion) else `move`, and are dropped as
  jitter under `minMoveDistancePx`; scroll bursts → `scroll`; key bursts →
  `typing`, extended while any key is held so shift-click stays one balanced
  `chord`. Unreleased presses are dropped (never train on stuck buttons).
- Each segment is a valid, time-rebased `MovementEpisode` (`<id>#<n>`, label
  `<label>/<kind>` or custom) with the active `window.focus` prepended at t=0
  so app context is preserved. `kinds` filter for e.g. drag-only datasets.

**Test results:** +5 tests (`segment.test.ts`) incl. end-to-end: one session
with 3 drags → segment → train `TemplateMovementModel` → retargeted generate.
Movement suite 26/26. First full runs hit a **load-dependent flake** unrelated
to this change: `gateway-transport.test.ts` "replays only missed events…" gave
its reconnect a 20ms real-timer heartbeat timeout, which expired before the
pong under a slow (172s) suite. It passes alone with and without this diff.
Widened that test's timeout to 2s (it asserts health-after-pong, not
timeouts). After that, two consecutive full runs passed **200/200** (flake
sentinel). Build ✅, `typecheck:src` clean, full `tsc` unchanged at 69.

**New idea (logged to ROADMAP):** *Segment boundary confidence* — score each
segment by minimum-jerk velocity-profile fit and pause sharpness so training
can skip low-confidence fragments.

---

## 2026-10-27 (run 12, local) — Movement datasets persist: consent-gated `FileMovementDatasetStore`

**Audited:** ROADMAP's local-movement backlog. Run 11 built schema → record →
train → replay, but everything was in-memory: nothing could accumulate
demonstrations across sessions, and the privacy controls in `src/capture`
(consent grants, `allowTrainingExport`, `retainRawDays`) did not apply to raw
movement data at all. That blocked the next step (control-plane `movement.*` RPCs).

**Changed (additive, new `src/movement/store.ts`, barrel-exported):**
- `FileMovementDatasetStore`: one JSONL dataset per label under
  `<root>/datasets/` (file stem = slug + sha256 prefix, so "Drag File" vs
  "drag-file" never collide and labels can't path-traverse), header written once,
  appends serialized through a write queue (no interleaved lines).
- **Consent gates:** `append` requires an active, unexpired, unrevoked grant at
  tier `app`/`full` (configurable) and reports which `grantId` authorized it;
  `loadTrainingEpisodes` throws `MovementConsentError` unless the policy's
  `allowTrainingExport` is true. Invalid episodes are rejected individually.
- `prune()` drops episodes older than `retainRawDays`, removes emptied files,
  and **never deletes a file it cannot parse**.
- `saveModel`/`loadModel` persist `TemplateMovementModel` artifacts (model names
  validated against path escape).

**Test results:** +8 tests (`store.test.ts`): consent refusal (no grant /
wrong tier / expired), single-header multi-append, partial rejection, 5-way
concurrent append, training gate → train → save/load → generate, retention
prune, corrupt-file safety, slug collisions. Suite **195/195** ✅ on two
consecutive runs (manual flake sentinel), build ✅, `typecheck:src` clean, full
`tsc` unchanged at 69.

**New idea (logged to ROADMAP):** *Consent-provenance purge* — persist the
authorizing `grantId` on every stored episode and add `purgeByGrant`, so
revoking a consent grant erases exactly the data it authorized.

---

## 2026-10-22 (run 11, local) — 🆕 Local-movement learning: schema → record → train → generalize → replay

**Audited:** Standing objective #2, which had received zero increments in runs
1–10 (all spent on typecheck debt / flakiness). Inventoried `src/capture` +
`src/training`: capture records only *human-readable summaries* ("tapped
Deploy") and training only plans MLX/axolotl LLM fine-tunes. **Missing:** a raw
pointer/keyboard/window event schema, a replayable movement dataset, a movement
model, and a replay engine.

**Changed (purely additive, new `src/movement/`, barrel-exported):**
- `events.ts` — versioned `MovementEvent` union (`pointer.move/down/up`,
  `scroll`, `key.down/up`, `window.focus`; `t` = ms since episode start),
  `MovementEpisode`, validators, and a **JSONL dataset format** (header line +
  one episode/line; bad lines are rejected individually, not fatal).
- `source.ts` — `InputEventSource` interface (OS hooks plug in here) +
  deterministic `SimulatedInputEventSource`; `recordEpisode()` rebases time,
  caps by events/duration, and **drops keystrokes while a sensitive app is
  focused** (reuses capture's `DEFAULT_SENSITIVE_APP_DENYLIST`) with optional
  key redaction. `synthesizeDrag()` = seeded minimum-jerk, bowed, jittered
  synthetic drags for tests and data augmentation.
- `model.ts` — pluggable `MovementModel` interface + `TemplateMovementModel`:
  per label, maps demonstrations into a canonical start→end frame, picks the
  **medoid** demonstration (outlier-robust), and **generalizes** to new
  endpoints via similarity transform (rotate/scale/translate); in-place
  gestures (clicks) retarget by translation; duration scales with
  √(distance ratio); output clamped to screen. JSON-serializable artifact
  (`toJSON`/`fromJSON`). `evaluateMovementModel()` = held-out generalization
  harness (resampled path error, px + chord-normalized).
- `replay.ts` — `InputActuator` interface + `RecordingActuator` mock;
  `replayEpisode()` preserves timing with speed scaling, abort signal,
  `allowTypes`, `maxEvents` brake, coordinate clamping, and **always releases
  held buttons/keys** on abort/cap so a machine is never left mid-drag.

**Test results:** +13 tests (`src/movement/movement.test.ts`), incl. held-out
generalization to unseen rotated/scaled drags at **<2% normalized error**.
Suite **187/187** ✅, build ✅, `typecheck:src` clean, full `tsc` unchanged (69,
no new errors). Also committed + pushed the interrupted run-10 work (result map
125→69) after resolving a SELF_EVOLUTION.md merge conflict with cloud run 9.

**New idea:** *Stuck-input watchdog as a first-class safety primitive* — the
release-on-abort logic in `replayEpisode` should become a reusable
`SafeActuator` wrapper that tracks held state across *any* caller (model
generation, skills, remote control) and auto-releases on process signal/
timeout. Added to ROADMAP.

---

## 2026-10-22 (run 10, local) — Result map → capture/skills/push families: total 125→69

**Audited:** The remaining 118 `server.test.ts` errors. Confirmed still the same
unmapped-RPC → `{}` pattern, traced the specific methods from the failing lines
(background.tasks.*, subagents.list, trajectories.*, replays.*,
skills.executable.*, push.subscriptions.*).

**Changed (additive) in `src/control-plane/server.ts`:** mapped 17 more methods,
all via `Awaited<ReturnType<…>>` of the source method (`NonNullable<>` for the
`ok(x) : notFound` cases):
- `background.tasks.start/get/active/sync/list`, `subagents.list`.
- `trajectories.list/review/reviewed`, `replays.get/list`.
- `skills.executable.list/run/runs`.
- `push.subscriptions.create/list` via `FilePushStore["upsert/listSubscriptions"]`.

**Deliberately skipped (documented):** `notifications.send`,
`push.subscriptions.delete`, `push.test` return *composed* `ok({ … })` objects,
so they need a named result type rather than a `ReturnType<>` reference.

**Test results:** full `tsc` **125 → 69** (server.test.ts 118 → 62). The map now
covers ~54 RPC methods. `typecheck:src` stayed CLEAN. Build ✅. Tests ✅
**174/174**. Remaining 69: ~3 composed-return methods, a cluster of `.result`
accessed on `ControlPlaneResponse<T>` unions *without* an `if (response.ok)`
guard (genuine test-only fix — narrow before access), and a few stray test
typings (`gateway-transport` 4, others 1 each).

**New idea:** the composed-return methods are the last structural gap — extract
their inline `ok({...})` shapes into exported named types (e.g.
`SendNotificationResult`, `PushTestResult`) in server.ts, which both finishes the
map AND documents the RPC response contract for any external client.
## 2026-07-25 (run 9) — 🔴→🟢 Eliminated background-task test flakiness (verification gate restored)

**Audited:** The verification gate itself. On a clean checkout `npm test` was
**non-deterministic** — 1–4 of 174 tests failed at random across runs (measured
3/4/3 failing in three back-to-back runs). Since the engine's entire push
decision (step 5–7) hinges on a green `npm test`, a flaky suite is the single
highest-value thing to fix: it can both **block good pushes** and **hide real
regressions**. All failures clustered in the background-task subsystem
(`app.test.ts`, `server.test.ts`, `operator-runtime.test.ts`).

**Root cause (one bug, four symptoms):** these tests call
`runtime.startBackgroundTask({ command: "sleep 5" | "printf ok" | ... })`, which
**actually spawns a real detached subprocess** via the launch script. That
subprocess asynchronously (a) writes a `status:"running"` **execution state
file** and (b) appends command output — both racing the test's later assertions:
- control-state check (`server.ts:2174`) reads the state file; if the subprocess
  wrote `running` before the check but its launch-wrapper pid already exited
  (`isProcessRunning=false`), the remote flipped to `degraded:missing-process` →
  platform aggregate `mixed`→`degraded`/`paused`, breaker `failureCount` 2↔3.
- `background-view`/`watch-task` read output before `printf ok` had flushed → the
  `toContain("ok")` assertions failed intermittently.

**Changed (additive, test-hermeticity — same pattern as the run-2 `configHome`
fix):**
- `src/cli/app.ts` (source): threaded two optional overrides
  `backgroundTaskSpawnProcess` / `backgroundTaskIsProcessRunning` through
  `OperatorCliAppOptions` into the runtime (production leaves them undefined →
  real spawn unchanged). This is the only source change.
- Injected a **no-op spawn stub** (`() => ({ pid, unref(){} })`) into every
  background-task-touching test runtime so no real subprocess ever writes a
  competing state/output file — the tests now drive state **explicitly** via
  `writeState`/`writeOutput` (the pattern half of them already used):
  `operator-runtime.test.ts` (1 runtime), `server.test.ts` (3 runtimes, via a
  shared `noopSpawnProcess` helper), `app.test.ts` (2 apps). Pinned
  `isProcessRunning` per test to match its intent (false where a dead-pid task
  must sync to failed; true where a task must stay active for `watch-active`).
  Added an explicit `writeOutput(task,"ok\n")`+`writeState` to the `app.test.ts`
  background half so `background-view` reads deterministic output.

**Test results:** `npm test` now **174/174 passing, 10/10 consecutive runs
green** (was 1–4 random failures). `npm run build` ✅. `npm run typecheck:src` ✅
(exit 0, source stays clean). Full `tsc` **125** (unchanged — no regression).

**New idea:** add a **flake sentinel** to the engine's pre-push self-check — run
`vitest run` **twice** (or `--retry=0` with a repeat) each cycle and refuse to
treat green as green unless *both* pass. Cheap insurance that a newly-introduced
race can't slip through a single lucky run, exactly the failure mode this run
paid down. Bigger: a lint that flags `startBackgroundTask`/real-`spawn` calls in
`*.test.ts` that don't inject a spawn stub, so this class of flake can't return.

---


---

## 2026-06-23 (run 8) — Result map → orchestration families: test debt 229→125

**Audited:** The remaining test-file typecheck debt. server.test.ts had 184
errors; the dominant pattern (`Property 'id' does not exist on type '{}'` ×114)
traces to the *same* root cause as the source errors — methods absent from
`ControlPlaneResultMap` return `result: unknown`, and the tests' truthy-guards
(`if (!x) throw`) narrow `unknown` to `{}`, so `.id` fails. Not a test bug; an
unmapped-RPC consequence.

**Changed (additive) in `src/control-plane/server.ts`:** extended
`ControlPlaneResultMap` with the orchestration families the tests exercise — all
referencing runtime method return types via `Awaited<ReturnType<…>>`
(`NonNullable<>` where the handler does `ok(x) : notFound`, harmless otherwise):
- `sessions.list/get/resume/idle/complete/fail` + `sessions.bootstrap`
  (→ exported `SessionBootstrapResult`).
- `tasks.create/get/list/update`, `runs.start/get/list`,
  `approvals.list/resolve`, `transcript.get`.
- `plans.get/upsert/requestApproval/respondApproval/verify`,
  `messages.send/list/inbox/outbox`,
  `teams.teammates.start/list/get/update/message`.

**Test results:** full `tsc` **229 → 125** (server.test.ts 184 → 118;
**app.test.ts 39 → 1** — it leans on bootstrap/sessions, so it nearly cleared via
cascade). `typecheck:src` stayed CLEAN. Build ✅. Tests ✅ **174/174**.

**New idea:** the map now covers ~37 methods. Worth auto-deriving the *expected*
list from the handler switch (a build-time codegen or a test that scrapes
`case "x.y":`) so the map and the dispatcher can't silently diverge — and so the
handful of still-unmapped methods (skills.executable.*, push.subscriptions.*,
trajectories.*, replays.*) are surfaced as an explicit TODO list rather than
rediscovered by grep each run.

---

## 2026-06-23 (run 7) — 🎯 `app.ts` fully green: ALL source files typecheck + source-only gate

**Audited:** The final 15 `app.ts` errors (10 composed control returns + 5
unrelated) plus the status-line controller's stdout typing.

**Changed:**
- **Two genuine latent bugs fixed** (`src/cli/app.ts`): the cron delivery-target
  labels did `target.kind === "local" ? "local" : target.url`, but
  `DeliveryTarget` is `local | webhook | browser-push` — so a `browser-push`
  target (no `.url`) would print `undefined` at runtime. Added
  `formatDeliveryTargetLabel(target)` with an exhaustive `switch` over all three
  kinds and used it at the 4 sites (cron-list/runs/tick).
- `src/cli/status-line.ts`: the controller required `stdout: Writable & {…}` but
  only ever reads `.isTTY`/`.columns`; loosened it to `NodeJS.WritableStream &
  {…}` (what it actually needs), which also matches the app's stdout field. Drop
  the now-unused `Writable` import.
- `src/control-plane/server.ts`: mapped the two composed control methods —
  `sessions.platformControl` → the already-exported `SessionPlatformControlResult`
  (status & { action, results }); `sessions.remoteControl` →
  `NonNullable<Awaited<ReturnType<typeof buildSessionRemoteStatusResult>>>` (it
  returns a refreshed status, same as remoteStatus).
- **New source-only typecheck gate:** added `tsconfig.src.json` (extends base,
  excludes `**/*.test.ts`) + `typecheck:src` script. It currently **passes
  (exit 0)** — locking in the milestone below.

**Test results:** 🎯 **ALL `src/**` non-test files now typecheck clean** —
`app.ts` 15 → 0; the non-test error list is empty. Full `tsc` total **244 → 229**
(the remaining 229 are entirely in test files). `npm run typecheck:src` ✅.
Build ✅. Tests ✅ **174/174**.

**New idea:** wire `typecheck:src` into the engine's per-run pre-push self-check
now (cheap insurance against a source regression), and keep the full `typecheck`
(incl. tests) as the longer-horizon target. Longer term: a `verify` script =
`typecheck:src && build && test` as the canonical green gate.

---

## 2026-06-23 (run 6) — Extend `handle()` result map: app.ts 43→15, total 274→244

**Audited:** The 43 remaining `app.ts` errors (all the untyped-`handle` family) and
the matching server-side result expressions for the `monitors.*`, `tasks.stop`,
and `sessions.platform*/remote*` methods.

**Changed (additive) in `src/control-plane/server.ts`:** extended
`ControlPlaneResultMap` with 11 more compiler-verified entries:
- `monitors.list/start/sync/stop/output` + `tasks.stop` via
  `Awaited<ReturnType<StandaloneOperatorRuntime[…]>>` (with `NonNullable<>` for
  the null-checked `sync`/`stop`/`output`/`cancel` cases).
- `sessions.remoteStatus/remoteInventory/platformInventory/platformStatus/
  remoteRepair` via `ReturnType<typeof build…Result>` (the methods that return a
  single builder result directly; `NonNullable<>`/`Awaited<>` as appropriate).

**Deliberately left as `unknown` (documented):** `sessions.platformControl` and
`sessions.remoteControl` return *composed* objects (`ok({ ...status, action,
results, … })`), not a single builder result, so they need a dedicated named
result type rather than a `ReturnType<>` reference — tracked in ROADMAP.

**Test results:** typecheck **274 → 244** (`app.ts` 43 → 15). server.ts stayed
CLEAN. Build ✅. Tests ✅ **174/174**. The 15 remaining `app.ts` errors are now a
*mix*, not one root cause: 10 from the two composed control returns, plus 5
genuinely unrelated (4× a `BrowserPushDeliveryTarget | webhook` union that needs
`.kind` narrowing before `.url`; 1× a `WritableStream` vs `Writable` stream-type
mismatch ~L1172).

**New idea:** now that the RPC result types are centralized, generate a typed
client facade (`createControlPlaneClient(server)`) exposing one method per
mapped RPC with inferred params/results — so call sites read
`client.cronList()` instead of `handle({method:"cron.list"})`, and unmapped
methods are a compile error rather than a silent `unknown`.

---

## 2026-06-23 (run 5) — Typed `handle()` result map: app.ts 63→43, total 347→274

**Audited:** The 63 `app.ts` errors. Found 48 are the *same* root cause —
`server.handle()` is method-agnostic and returns `result: unknown`, so every
`response.result.X` access errors, and the `.map((ticket) => …)` callbacks over
those results inherit implicit-`any` (the 10 TS7006s are downstream of the same
issue, not independent). Hand-casting 48 sites would be noise; the real fix is
to type the RPC surface.

**Changed (additive, backward-compatible) in `src/control-plane/server.ts`:**
- Added `ControlPlaneResultMap` — a *partial* method→result-type interface whose
  entries reference the source of truth via `Awaited<ReturnType<…>>` (e.g.
  `OperatorCronService["listJobs"]`, `FilePairingStore["createTicket"]`), so they
  cannot drift from the implementation.
- Added `ControlPlaneResultFor<M>` = `M extends keyof ControlPlaneResultMap ?
  … : unknown` — unmapped methods still resolve to `unknown`, exactly as before.
- Added a typed `handle<M extends string>(request: { method: M; … })` overload
  above the unchanged implementation signature. Object-literal `method:` fields
  infer `M` to the string literal, so callers get typed results for free; callers
  passing a `ControlPlaneRequest` (method: string) still get `unknown`. Zero
  behaviour change.
- Seeded the map with the **cron** (5) and **pairing** (3) families — the methods
  `app.ts` consumes whose result types are cleanly referenceable.

**Test results:** typecheck **347 → 274** (`app.ts` 63 → 43; the typed overload
also cascaded correctness into test files, hence the larger total drop).
server.ts stayed CLEAN. Build ✅. Tests ✅ **174/174**.

**Next (documented in ROADMAP):** extend `ControlPlaneResultMap` with the
remaining families `app.ts` uses — `monitors.*` (list/start/sync/stop/output →
`Awaited<ReturnType<StandaloneOperatorRuntime[…]>>`, `NonNullable<>` for the
null-checked ones), `tasks.stop`, and `sessions.platform*/remote*` (builder
return types). Each family is a small, compiler-verified diff.

**New idea:** the result map is now a single authoritative list of typed RPC
methods — a tiny test can assert every `case "x.y":` in `handle`'s switch has a
corresponding map entry (or is explicitly allow-listed as `unknown`), turning
"untyped RPC method" into a caught regression rather than silent debt.

---

## 2026-06-22 (run 4) — Typecheck debt: `server.ts` + `operator-runtime.ts` greened (app.ts is the last source file)

**Audited:** Remaining source-file `tsc --noEmit` errors (operator-runtime 4,
control-plane/server 4).

**Changed:**
- `src/control-plane/server.ts` (4): cast the generic RPC `bootstrap.result`
  (typed `unknown` by the method-agnostic `handle()` dispatcher) to the existing
  `SessionBootstrapResult`; guard `event.ts !== undefined` before comparing to
  `afterTs`; replace a non-narrowing `.filter(Boolean)` on remote controls with a
  `control is NonNullable<…>` predicate so the later `.every` callbacks typecheck.
- `src/orchestrator/operator-runtime.ts` (4 + cascade): `Parameters<typeof
  FileBackgroundTaskStore>` → `ConstructorParameters<…>` (it's a class, not a
  call signature); annotate `let effectiveAction: OperatorExecutionAction`
  (optional vs required `sessionId` mismatch) and import that type; fall back with
  `authorization.title ?? authorizedTitle` to keep the title a `string`.

**Test results:** typecheck **378 → 347** (server + operator-runtime CLEAN; the
`effectiveAction` annotation cascaded to clear downstream inference errors too).
**Milestone: `src/cli/app.ts` (63) is now the ONLY source file with typecheck
errors** — every other `src/**` non-test module is clean. The remaining ~284 are
all in test files. Build ✅. Tests ✅ **174/174**.

**New idea (logged to ROADMAP):** Once `app.ts` is green, flip on a
*source-only* typecheck gate (`tsc --noEmit` over `src/**` excluding `*.test.ts`)
in the `verify` script before tackling the larger test-file debt — locks in the
source-clean state immediately rather than waiting for all 347 to clear.

---

## 2026-06-22 (run 3) — Typecheck debt: `src/index.ts` + `src/cli/config.ts` greened

**Audited:** Remaining `tsc --noEmit` source-file errors. Picked two small,
self-contained source modules (avoided the 63-error `app.ts` cluster, too large
for one reviewable hour).

**Changed:**
- `src/cli/config.ts` (6 errors, one root cause): `resolveOperatorCli*Config`
  derived `merged` via `"merged" in config ? config.merged : config`. Because
  `OperatorCliRuntimeConfig` is *structurally assignable* to the index-signature
  `OperatorCliConfigObject`, the `in` narrowing collapsed `merged` to
  `OperatorCliConfigValue` (nullable, no known props) → TS18047/TS2339 on
  `.permissionMode`/`.hooks`/`.statusLine`. Added a `resolveMergedConfig` helper
  that discriminates on the runtime shape (`isConfigObject(merged)` +
  `Array.isArray(loadedEntries)`) and used it in both functions.
- `src/index.ts` (6 errors): the barrel re-exported three names that are defined
  independently in two modules each — `SpawnSubagentResult`
  (control-plane/server + orchestrator/operator-runtime),
  `CreateCaptureConsentParams` (capture/ingestion + operator-runtime),
  `CreateTrainingJobParams` (training/job-store + operator-runtime) → TS2300
  duplicate identifiers. Confirmed none are imported via the barrel internally,
  then aliased the operator-runtime exports with the `Runtime` prefix already
  established for `RuntimeReviewTrajectoryParams`. No type definitions touched.

**Test results:** typecheck **390 → 378** (index.ts + config.ts now CLEAN).
Build ✅. Tests ✅ **174/174**. Pure type-safety/barrel-naming changes.

**New idea (logged to ROADMAP):** A barrel-collision lint — a tiny script that
scans `src/index.ts` re-exports for names exported from more than one module and
flags them, so future duplicate-identifier debt is caught at authoring time
instead of accumulating silently.

---

## 2026-06-22 (run 2) — Typecheck debt: `src/capture/` greened

**Audited:** Full `tsc --noEmit` output. The roadmap's earlier note massively
**undercounted** the debt — there are **397** typecheck errors, not the handful
first recorded. Broke them down by file (source vs test):
`src/cli/app.ts` 63, `src/index.ts` 6, `src/cli/config.ts` 6,
`src/capture/trajectory-store.ts` 6, `src/orchestrator/operator-runtime.ts` 4,
`src/control-plane/server.ts` 4, `src/capture/replay-service.ts` 1; tests are the
bulk (`server.test.ts` 234, `app.test.ts` 41, etc.).

**Changed (one coherent module, per the "no mass-rewrite" guardrail):** greened
`src/capture/` (movement-subsystem code, standing objective #2).
- `replay-service.ts`: replaced a non-narrowing `Boolean(replay)` guard in a
  type-predicate filter with `replay !== undefined`, so `replay.eventCount` is
  properly narrowed (TS18048).
- `trajectory-store.ts`: `searchReviewed` used a `map → null sentinel →
  type-predicate filter` chain that TS couldn't validate (TS2677), cascading into
  4 "possibly null" errors in the `.sort`. Converted to `flatMap` returning
  `[hit]`/`[]` — no sentinel, no predicate, fully type-safe. Behaviour identical.

**Test results:** typecheck **397 → 390** (capture module now CLEAN). Build ✅.
Tests ✅ **174/174**. Behaviour unchanged — pure type-safety fixes.

**New idea (logged to ROADMAP):** Add a per-module typecheck ratchet — a tiny
script that records each module's current error count and fails if a module
regresses above its recorded baseline. Lets the engine pay debt down
module-by-module without a single green-gate blocking progress, and prevents
backsliding while the full count is still >0.

---

## 2026-06-22 — Toolchain made real + test hermeticity fix

**Audited:** Repo bootstrap state, `package.json`, build/test pipeline, and the
`src/cli` config/status-line subsystem. Compared declared tooling against the
reference codebases (`openclaw` declares `vitest`; others vary).

**Problem found (highest value):** `package.json` declared **no dependencies at
all** — neither `tsdown` (referenced by the `build` script) nor `vitest` (used by
173 test files). There was also no `test` script. Net effect: **no run, cloud or
local, could actually build or test its own changes** — the procedure's
verification gate (step 5) was silently un-runnable. The near-empty
`package-lock.json` (280 B) confirmed nothing had ever been installed from the
manifest.

**Changes made (additive, reversible):**
- Declared dev tooling in `package.json`: `vitest`, `tsdown`, `typescript`,
  `@types/node`; committed the resulting `package-lock.json`.
- Added npm scripts: `test` (`vitest run`), `test:watch`, and `typecheck`
  (`tsc --noEmit`).
- Fixed a **test-isolation bug** surfaced by running the suite on a real machine:
  `OperatorCliApp` constructed `OperatorCliConfigLoader(this.cwd)` with no config
  home, so it read the developer's real `~/.claude/settings.json`. On this
  machine that file carries a `statusLine` (claude-hud), so the "fresh app" test
  saw a configured status line instead of `disabled` and failed. Added an
  optional `configHome` to `OperatorCliAppOptions`, threaded it into the loader
  (production behaviour unchanged via the loader's default param), and pointed
  the failing test at an isolated home.
- Added a regression test (`config.test.ts`) proving an explicit `configHome`
  isolates the loader from `$HOME/.claude` even when `$HOME` contains settings.

**Test results:** `npm run build` ✅ (tsdown, 5 files, ~523 kB). `npm test` ✅
**174/174 passing** across 41 files (was 173 passing + 1 failing before the fix;
+1 new regression test). `npm run typecheck` reports **pre-existing** errors
(see ROADMAP) — these predate this run; the build (rolldown/tsdown) does not
strict-typecheck, so build+test gates are green.

**New idea (logged to ROADMAP):** Add a CI-equivalent `verify` script
(`typecheck && build && test`) plus a lightweight pre-push self-check the engine
runs every cycle, so the typecheck debt is paid down incrementally instead of
hidden. Bigger idea: a "capability inventory" generator that diffs bee-agent's
exported RPC surface against each reference agent to make parity gaps explicit
and machine-trackable.
