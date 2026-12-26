# Changelog

## 0.4.36 — 2026-12-26

- `zils train prepare` (and MCP `train_prepare`) reads OpenAI fine-tuning files: chat JSONL
  whose last assistant message is a label, a JSON field or a tool call's arguments.

## 0.4.35 — 2026-12-24

- Added Wave 3 Zils Primitives v2 across Python (`zils_sdk`) and TypeScript (`@zils/sdk`):
  - Evidence-backed `verify` / `async_verify` (`evidence_units` / `evidenceUnits`) returning structured `evidence_refs` (local quote slices, offsets, caller IDs) and `coverage` metadata (`checked_sufficient` / `checked_contradicts`).
  - `first_error` / `async_first_error` (`firstError`): `allow_clean` (`allowClean`) companion Noul check so clean traces return `step=None` (`is_clean=True`), plus 2-pass `window_size` (`windowSize`) localization for long trajectories with `evidence_refs` and `coverage` (`located_only`).
  - `keep` / `async_keep`: `mode="independent_noul"` batched per-item filtering with honest empty-set (`[]`) support.
- Upgraded `cascade` / `async_cascade` with `CalibrationProfile` (loadable directly from `zils fit run --json` via `CalibrationProfile.from_fit_report` / `calibrationProfileFromFitReport`) and `DriftBreaker` rolling online spot-check circuit breaker (`source="circuit_open"`).
- Added zero-dependency agent-memory lifecycle plugins (`zils_sdk.memory` and `@zils/sdk` `memory.ts`): `MemoryLifecycleGate`, `ZilsMem0Memory`, `ZilsLangMemStore`, `ZilsGraphitiGuard`, and `createZilsMem0Adapter`, plus cookbook recipes in `examples/memory-plugins/`.

## 0.4.34 — 2026-12-23

- Routed `clarify` / `async_clarify` to the hosted calibrated `zils-clarify`
  (`CLARIFY_MODEL`) primitive by default on standard `zils-shared` clients,
  preserving explicit `model` overrides and custom client defaults.
- Added `@zils/ai-sdk` (`packages/ai-sdk`), a Vercel AI SDK v4 decision model
  provider implementing `Experimental_DecisionModelV4` for `experimental_decide`
  (`examples/vercel-ai-sdk/`).
- Added optional LangChain `ZilsClassifier` (`zils_sdk.langchain` and
  `zils-sdk[langchain]` extra for `langchain-core>=1.8.0`, with native sync/async
  `BaseDecisionModel` and LangSmith tracing, plus `examples/langchain/`).
- Added `zils fit import` to import logged decision traces and annotations from
  LangSmith, Braintrust, S3, and JSONL into `fit-log.jsonl`.
- Added direct-API confidence-gated abstention and fallback helper `cascade` /
  `async_cascade` (`abstain_below` / `abstainBelow`) in Python and TypeScript.
- Added optional Pydantic AI integration helpers (`zils_sdk.pydantic_ai` and
  `zils-sdk[pydantic-ai]` extra) plus recipes in `examples/pydantic-ai/`.
- Added Claude Code `PreToolUse` tri-state `allow`/`ask`/`deny` gating
  (`zils guard pre-tool` and `zils guard install --pre-tool`) backed by
  `zils-approve`, plus outbound MCP `tools/call` gating (`zils guard mcp --gate-calls`).
- Added decision-API protocol classification (`openrouter_v1`, `openai_v1`,
  `typesafe_systemone`, etc.) to `zils fit scan` review hits.
- Added an end-to-end support agent workflow example (`examples/support-agent-workflow/`).

## 0.4.33 — 2026-12-21

- Fit scan and MCP now report decision API hints as `review` instead of
  `drop-in`. Check request and answer shapes before switching providers.
  Fit rejects multi-select questions before replay.

## 0.4.32 — 2026-12-19

- Routed `approve`, `verify`, and binary `commit` (`typed=False`) to the hosted
  calibrated Zils Primitives aliases (`zils-approve`, `zils-verify`, `zils-commit`)
  by default when `model` is omitted on a standard `zils-shared` client.
- Exported `APPROVE_MODEL`, `VERIFY_MODEL`, and `COMMIT_MODEL` constants and
  exposed `client.default_model` (Python) / `client.defaultModel` (TypeScript) so
  custom client defaults (e.g. local loopback servers) and explicit `model="zils-shared"`
  overrides are always preserved.
- Added zero-dependency agent middleware helpers and framework recipes
  (`examples/agent-middleware/`): `guard_tool` / `async_guard_tool` and
  `guard_output` / `async_guard_output` in Python; `guardTool`, `guardOutput`,
  and `createPrimitiveMiddleware` in TypeScript.

## 0.4.31 — 2026-12-18

- Added Wave 2 Zils Primitives (`approve` and `verify`) to the Python (`zils_sdk`)
  and TypeScript (`@zils/sdk`) SDKs:
  - `approve` / `async_approve`: pre-execution tool/action authorization gate
    (`allow` vs `block`, optional `history`, default threshold `0.50`).
  - `verify` / `async_verify`: groundedness check of an output claim against
    source evidence (`verified` vs `unverified`, optional `query`, default
    threshold `0.50`).
- Updated READMEs and `docs/developer-tools.md` to document all seven Zils Primitives.

## 0.4.30 — 2026-12-17

- Added four compiled agent control-plane primitives alongside `supersession` in
  the Python (`zils_sdk`) and TypeScript (`@zils/sdk`) SDKs:
  - `commit` / `async_commit`: write-time memory gate (`commit` vs `skip`,
    `exchange` or `session`, binary or 4-way `typed` classification).
  - `clarify` / `async_clarify`: act-vs-ask safety gate (`act` vs `ask`,
    default threshold `0.80`) before mutating state.
  - `first_error` / `async_first_error` (`firstError` in TypeScript):
    single-pass root-cause step localization across 2–255 trace steps.
  - `keep` / `async_keep`: single-pass selective retention across 2–64
    chronological excerpts.
- Documented all five primitives in the READMEs and `docs/developer-tools.md`.

## 0.4.29 — 2026-12-15

- Added `supersession` to the Python and TypeScript SDKs and `async_supersession`
  to Python. Pass an update and up to 16 individual records to identify which
  records it replaces, overrides or withdraws. The helper returns the action,
  target IDs, scope and whether to keep the original records.
- Blank records are skipped. Target IDs keep their original positions, so
  `["", "A", "B"]` identifies `B` as `r3`.
- Added the `examples/pr-slop-guard/` Python CLI and GitHub Action example
  for screening incoming pull requests.

## 0.4.28 — 2026-12-10

- `zils guard`: new CLI subcommand group to screen fetched web pages, fetch-like
  shell commands (`curl`, `wget`, `gh`, `glab`, etc.), and MCP tool outputs for
  off-task instructions aimed at AI agents (`zils guard check`, `install`,
  `uninstall`, `hook`, `report`, `label`, `train`).
- `zils guard mcp -- <server>`: zero-dependency stdio MCP screening proxy that
  tracks `tools/call` arguments for task context and screens responses before
  the host LLM sees them (`--mode warn` or `--mode block`, `--skip-tools`,
  `--fail-closed`). Works with Claude Code, Cursor, Codex, and any stdio MCP host.
- Added standalone `examples/page-guard/` example and `docs/guard.md` guide.

## 0.4.27 — 2026-12-10

- `zils fit train` marks each row in `held-out.jsonl` with its split. The
  training service tunes a model's confidence on the calibration split, so
  `zils fit run` now picks the cutoff on calibration rows and checks it on test
  rows, which nothing has seen; `handled`, `accuracy_handled` and the `ok` status
  come only from test rows. Logs without a split are measured as before (ZIL-232).
- The `zils-fit` skill names one Python install (the release wheel, pinned to the
  CLI version), says what stays out of a switch pull request, and asks for the
  current model's price with a link to the provider's pricing page (ZIL-232).

## 0.4.26 — 2026-12-10

- `zils fit train` (and the `train_prepare` MCP tool for logs) also writes
  `held-out.jsonl` and `held-out-questions.json`: the rows the model does not
  train on, asked the way it is trained. Measure the trained model with
  `zils fit run` on those files, never on the whole log, which holds its
  training rows (ZIL-232).
- The `zils-fit` skill can switch an LLM call to Zils in a pull request, only
  for a question that measured `ok`: Zils answers at or above the measured
  cutoff, and the existing call runs below it, on an error or on a timeout. It
  adds an off switch and tests, and the agent never merges (ZIL-232).

## 0.4.25 — 2026-12-07

- `--base-channel latest` keeps working when the latest channel moves to a new
  weekly z3-mini soup. The SDK, CLI and MCP now accept a weekly profile this
  release has never seen (`d3-mini-4.5b-YYYYwNN`), but only inside fixed bounds:
  the weights must be in `zils-ai/z3-mini-weekly` at an exact commit, with the
  pinned `d3-mini-4.5b-v1` as the parent. Profiles this release lists keep their
  exact pins, and anything outside the bounds is still refused before a request
  is sent (ZIL-231).

## 0.4.24 — 2026-12-05

- `zils train submit --base-channel latest` (and `base_channel="latest"` in the
  SDK and MCP) works again. The service's latest channel now trains on
  `d3-mini-4.5b-2026w49`, the weekly z3-mini soup for 2026 week 49, and earlier
  releases refused that profile before sending the request.

## 0.4.23 — 2026-11-18

- The MCP server's instructions say every `zils` command also runs as
  `npx -y @zils/cli`, for example `npx -y @zils/cli login`. A user who added the
  server with npx may have no `zils` command, so agents now give both forms when
  sign-in is missing.

## 0.4.22 — 2026-11-14

- `train_status` (MCP) and `zils train status --json` say when a job was created,
  last updated and when a worker started training it. While the job is still
  going they also give the service's rough estimate: `expected_seconds`, how long
  the job takes once a worker starts it, and `expected_finish_at`. Waiting for a
  worker is not part of the estimate.
- `train_list` (MCP) returns each job once, newest first, with its created time.
  It returns the latest 20 by default; pass `limit` for more, and `total` says how
  many there are. It no longer repeats ready models in a second `models` list.
- The training guide tells agents to quote the service's estimate instead of
  guessing how long training takes.

## 0.4.21 — 2026-11-11

- `zils train guide` prints the step-by-step training guide for a coding agent.
  It is the guide the MCP `train_guide` tool returns, with a short list of which
  `zils` command stands in for each MCP tool. Agents that have no MCP server
  (skills installed with `npx skills add`, Pi) can now follow the whole training
  path from a shell. No login, nothing sent.

## 0.4.20 — 2026-11-11

- The MCP server can be listed in the official MCP Registry as `ai.zils/zils`.
  `packages/cli/server.json` describes it (the npm package, run as
  `npx -y @zils/cli mcp` over stdio), and the npm package declares the same name
  in `mcpName`, which the Registry checks. The listing itself is published
  after this release is on npm.

## 0.4.19 — 2026-11-11

- `zils train prepare` keeps rows from one case together without `--group`. It
  uses a column named like a case (`conversation_id`, `thread_id`, `ticket_id`,
  `customer_id`, `case_id` and similar) when every row has a value and values
  repeat, and prints which column it used. Before, every row was its own case
  unless `--group` was given, so replies from one thread could land in both
  training and test. A column named in `--read` is never taken; `--group` still
  chooses the column. The MCP `train_prepare` tool does the same.

## 0.4.18 — 2026-11-09

- Open-tier limits get a plain answer. When the service refuses an open-tier
  run (3 per account in 24 hours, or the daily limit across Zils), the CLI says
  so and points to `--tier private` instead of "Check the job and account".
- `zils train download` refuses open-tier models before calling the service:
  they are served by Zils and used through the API (`zils train status` shows
  the model ID); model files come with private training.
- The CLI docs and `train_guide` state the open tier's limits per run: 5,000
  examples and 5,000,000 training tokens, and no model download.

## 0.4.17 — 2026-11-08

- `zils fit train` trains a model on logged decisions: it prepares the three
  splits from a `record` log (or a folder with one log per episode) and submits
  them with the same options as `zils train submit`. Measure the result with
  `zils fit run --model`.
- `zils train prepare` reads `record` logs as well as tables. Each episode (a
  file in the folder, or an `episode` field) stays in one split, the logged state
  is kept as JSON, repeats of an earlier situation are left out and counted, and
  `--questions` takes the wording and options from `zils fit scan`'s file. Choice
  and yes/no questions.
- MCP gains `fit_scan` (find decision calls and draft their questions, local) and
  `fit_run` (measure a model, untrained or trained, on logged decisions; refuses
  beyond `max_rows`). `train_prepare` takes `record` logs and fit's questions too.
  `train_guide` covers decisions made inside the user's program, and the zils-fit
  skill goes on to `zils fit train` when a question misses.
- `zils fit run --log` also reads a folder of logs.

## 0.4.16 — 2026-11-08

- `zils train submit --pool d3-mini` (and `train_submit` with that pool) works
  on a training service without a model-pools catalog. The pool is implied
  there, so it is no longer sent; such a service refused it, and the job
  failed with no reason given.
- When the training service refuses a new job, "Job creation could not be
  verified" now keeps the SDK's own explanation: the HTTP status and what to
  do (sign in again, add credit). The service's own error text is still never
  shown.

## 0.4.15 — 2026-11-08

- The MCP server gains `train_guide`, a step-by-step walkthrough for agents
  training a model for the user: which columns to read, agreeing the pass bars
  and the open or private tier with the user, how to tell a run has finished,
  and calling the model with an inference key. The server tells agents to read
  it first.
- `zils train prepare` (and `train_prepare`) lists columns that give the answer
  away, like the agent who handled a ticket, under `leaks`. Without `--read`
  they are left out; named in `--read`, they are kept and still listed.
- Open-tier jobs need no cost limit: `--max-cost` and `max_cost_usd` are
  ignored for them, including 0. In MCP `max_cost_usd` is now optional, and
  `train_submit` refuses a private job without one before sending anything.

## 0.4.14 — 2026-11-08

- `zils train prepare` turns a file of past examples into the three training
  splits: CSV, TSV, a JSON array of objects, or JSON Lines. `--decide` names
  the answer column, `--read` the columns the model reads (default: every
  other column except ID-like ones), and `--group` the case each row belongs
  to, so related rows stay in one split. It follows the zils.ai training
  page's rules and writes the same splits for the same file. It runs locally
  (no login, nothing sent), never overwrites, and prints the counts, the most
  training can cost and the matching `zils train submit` command. The MCP
  server gains the same tool, `train_prepare`.
- `zils train submit --tier open|private`. Open runs are free and trained by
  Zils network miners, who receive the training split and must delete it
  within 7 days; they also need `--allow-open-tier-training`. Private runs
  (the default, as before) are paid and trained only by Zils workers;
  `--max-cost` applies to them. The MCP tool `train_submit` now requires
  `tier`, so an agent asks the user. Against a service without the open tier,
  an open job is cancelled before anything is uploaded or charged. Job status
  shows the tier.

## 0.4.13 — 2026-11-05

- The MCP server can train. New tools: `train_check` (local split checks and
  the most a job can cost), `train_submit`, `train_list`, `train_status` and
  `train_cancel`. They use the browser account login from `zils login`, never
  a key in tool arguments. `train_submit` requires `max_cost_usd` and refuses
  before sending anything when the job could cost more.
- `zils train submit --max-cost <USD>` does the same check in the terminal.
  The ceiling prices every train case at the 8,192-token cap:
  `max($2, cases × 8,192 × $0.20 / 1M)`.
- One-line agent setup: `zils mcp` runs the MCP server, and the npm CLI's
  private runtime now installs the MCP library (best effort, like `zils
  merge`). Add it with `claude mcp add zils -- npx -y @zils/cli mcp` or the
  Codex equivalent; no source checkout or separate Python install.

## 0.4.11 — 2026-11-01

- `zils train` explains running out of credit. When the service refuses to
  start a job for credit (HTTP 402), the message says so, links to
  https://zils.ai/billing and prints the exact `zils train resume <job> --train
  … --calibration … --test …` command: the job keeps its uploads, so after
  adding credit, resume submits it without uploading again. It used to say only
  "Training service returned HTTP 402. Check the job and account".
- `zils train status` and `list` show why a job failed, for example the price
  when a dataset costs more than the available credit. Cancelled jobs are shown
  as before. Training errors still never echo the service's error responses.
- The TypeScript SDK is versioned alongside the CLI; its runtime is unchanged.

## 0.4.10 — 2026-11-01

- `zils merge --pool d3-lite` (or another soup pool) checks the result as a
  soup body right after merging, with the Zils miner's own check
  (`zils-miner commit-body --check`). It prints why a folder is not a body yet,
  for example a merge of text-only exports, which has no vision tower. Without
  the miner it prints the install line and the check to run later; a miner too
  old for the check is told to update.
- `zils merge` accepts a zero portion, as long as one model's is above zero.
  `--weights 0,1` writes the second model's exact values in the first model's
  layout, keeping the first model's other tensors. That turns a text-only
  fine-tune into a full Qwen3.5 model with its parent's vision tower:
  `zils merge Qwen/Qwen3.5-0.8B <cousin> --weights 0,1 --pool d3-lite`.
- Merges keep signed zeros: a weight that is −0 in every model stays −0
  (it was written as +0).
- The TypeScript SDK is versioned alongside the CLI; its runtime is unchanged.

## 0.4.9 — 2026-11-01

- `zils` on its own prints the Zils wordmark and the help (it used to exit
  asking for a command); `zils --help` and `-h` show the wordmark too. Other
  commands stay quiet, and the wordmark is plain text when output is not a
  terminal or `NO_COLOR` is set.
- Includes 0.4.8 (miner commands run `zils-miner`), which was released on
  GitHub but not published to npm.
- The TypeScript SDK is versioned alongside the CLI; its runtime is unchanged.

## 0.4.8 — 2026-11-01

- One `zils` for customers and miners. The miner commands (`setup`, `doctor`,
  `update`, `commit-candidate`, `commit-body`, `announce-serving`, `serve`) now
  run the Zils miner's own command, `zils-miner`, with the same arguments and
  exit code. Without a miner install, `zils doctor` and the others say how to
  get one (`curl -fsSL https://zils.ai/install.sh | sh`). `zils --help` lists
  both groups.
- The miner installer used to link the miner as `zils`, which hid this CLI on
  machines with both. It now links `zils-miner` and removes that old link.
- The TypeScript SDK is versioned alongside the CLI; its runtime is unchanged.

## 0.4.7 — 2026-11-01

- `zils merge` cooks a soup: it merges 2–5 models of the same family. Every
  model gets an even portion by default, as in the subnet's soup;
  `--weights 2,1,1` sets portions in order. `--weight` (two models) and
  `--method slerp` (exactly two) work as before.
- `merge.json` records `weights` (one per model) instead of `weight`, and
  other models' licences are copied as `LICENSE-model-2`, `LICENSE-model-3`, ….
- The TypeScript SDK is versioned alongside the CLI; its runtime is unchanged.

## 0.4.6 — 2026-11-01

- `zils merge` works on Python 3.15. It downloads Hugging Face models with its
  own small downloader (httpx, already a dependency) instead of
  huggingface_hub, so its only extra dependency is numpy. Downloads resume
  where they stopped, weight files are checked against the SHA-256 the Hub
  lists, and `HF_TOKEN` (for gated or private models) is sent to Hugging Face
  only. Models are cached under `zils/models` in your cache folder.
- The TypeScript SDK is versioned alongside the CLI; its runtime is unchanged.

## 0.4.5 — 2026-11-01

- Fix: on Python 3.15 the npm CLI's first-run setup failed and no command
  worked, because a `zils merge` dependency (pyyaml, via huggingface_hub) has
  no 3.15 build yet. Setup now installs the CLI first and `zils merge`'s
  dependencies separately; if they can't install, every other command still
  works and `zils merge` says how to use Python 3.11–3.14.
- The TypeScript SDK is versioned alongside the CLI; its runtime is unchanged.

## 0.4.4 — 2026-11-01

- `zils merge FIRST SECOND --out DIR` merges two models of the same family
  (folders or Hugging Face repo ids) on your machine, by linear average or
  SLERP, keeping the first model's files and layout. It needs numpy and
  huggingface_hub: the npm CLI installs them; from source use
  `pip install 'zils-sdk[merge]'`.
- `zils merge` ignores the second model's extra output heads (`mtp.*`,
  `lm_head`) and vision tower when the first model has none, instead of
  refusing, so d3 models merge with Qwen bases and their fine-tunes.
- The TypeScript SDK is versioned alongside the CLI; its runtime is unchanged.

## 0.4.3 — 2026-10-23

- Training help and current documentation use the z3 public model-line names.
- Existing d3 pool keys, model profiles and API behavior remain unchanged.
- The TypeScript SDK is versioned alongside the CLI; its runtime is unchanged.

## 0.4.2 — 2026-10-21

- One sentence to paste into a coding agent: "Use `npx -y @zils/cli fit agent` to
  install the Zils skill, then see where Zils fits in this repo." The skill checks
  sign-in first and runs `zils login --yes`, so the person only approves the
  browser sign-in. `zils login --yes` creates the machine's API key without a
  terminal prompt. `zils fit agent` tells the agent to read the skill and continue.

- `zils fit agent` installs a `zils-fit` skill into the project (`.claude/skills/`
  for Claude Code, `.agents/skills/` for other agents). Then ask your coding agent
  "See where Zils fits in this repo": it finds the decisions, writes test cases
  from the app's own rules, runs them through `zils fit run`, applies the app's
  thresholds, and reports in plain words. It asks before spending over 100
  requests and doesn't change code unless asked.
- `zils fit run --answers FILE` saves every input with its expected answer and
  Zils's full answer, and the JSON report lists `agreed` and each disagreement
  (most confident first).
- API errors in the CLI include the service's own message.
- `zils fit` on its own (or `zils fit <folder>`) is now a guided first run. It
  opens with the Zils wordmark, then steps through reading the code, listing the
  questions your code asks an AI in plain words ("Is this cold email?", "Which
  status?"), trying one live on an example you paste, and how to check Zils on
  real traffic. It asks for the possible answers when the code builds them at run
  time. Piped output stays plain and asks nothing. `zils fit scan` and
  `zils fit run` are unchanged for scripts.

## 0.4.1 — 2026-10-21

- `zils login` now offers to create an API key for this machine after browser
  sign-in ("Create an API key for this machine? [Y/n]"), so `zils decide` and
  `zils fit run` work without a second login. The key is named after the host,
  saved owner-only, and can be revoked on zils.ai. Without a terminal, or with a
  key already saved, nothing is created.
- `zils fit scan` and `zils fit run` print grouped, aligned results with colour in
  a terminal (plain text when piped, with `NO_COLOR` or `TERM=dumb`; `--json` is
  unchanged). Free-text calls are counted and listed only with `--all`. `run`
  shows live progress.
- The scanner names arrow and generic functions, reads schemas defined above the
  call (`const schema = z.object(...)`), treats `z.enum(variable)` and
  classification fields such as `category: z.string()` as choices with TODO
  options, ignores providers mentioned in comments, lists one drop-in per file,
  and counts `.decide(` only with a questions body nearby. On Inbox Zero it now
  finds 6 decisions and 1 drop-in instead of 1 and 4.
- `zils fit run` stops after the first 5 requests fail and reports the error,
  instead of sending the whole log.

## 0.4.0 — 2026-10-21

- Add `zils fit`. `zils fit scan` lists model calls that make typed decisions
  (OpenAI, Anthropic, Vercel AI SDK, LangChain; Jev-shaped calls as drop-ins),
  skips test files, and drafts Zils questions. `record` (Python decorator and
  TypeScript wrapper) shadow-logs a decision function's inputs and answers to an
  owner-only JSONL file without changing its behaviour. `zils fit run` replays the
  log on Zils (one paid request per input, capped by `--max-rows`) and reports,
  per question, the share Zils handles and its agreement with the logged answers,
  with thresholds picked on half the inputs and checked on the other half.
  Agreement with your current model is not accuracy; see `docs/fit.md`.
- `zils train submit` accepts the d3-mini text profile the hosted service now
  offers (`d3-mini-4.5b-v1`, base `zils-ai/d3-mini-4.5b-v1` at revision
  `b54402a963373cc44713f18c9596c580e31cc68b`). Before this, the CLI refused every
  new job because the service no longer offers H2O or JevK5.
- New submissions require d3-mini. `zils train download` still accepts older
  H2O and JevK5 results, and requires the pinned profile in d3-mini `model.json`
  as it does for H2O. CLI training stays text-only.

## 0.3.0 — 2026-10-13

- Add optional `group_size` / `groupSize` to Python sync/async and TypeScript
  `rank`. Groups accept 2–10 items, capped to the list length; four is a starting
  point for evaluation. Overlapping cyclic groups balance presentation positions
  and use `n` Choice judgments in one request, with a local Luce choice-strength
  fit across groups. Ten items use 10 judgments instead of 90.
- Preserve all-pairs ranking by default, the 2–10-item cap, result shape, input
  validation, and billing/retry behavior. Group probabilities are floored and
  renormalized before fitting; incomplete or invalid answers fail without repair
  requests. Shared synthetic fixtures cover strengths, position bias, short
  lists and duplicates. A small synthetic live pilot found lower ordering
  quality with grouped comparisons. Customer accuracy, public API latency and
  billed savings have not been measured; grouped ranking remains experimental.
- Update the npm CLI's bundled Python package to 0.3.0. No ranking CLI command,
  MCP tool, HTTP endpoint or model change is included.

## 0.2.0 — 2026-10-12

- Add experimental `rank` to the Python synchronous/asynchronous clients and the
  TypeScript client. Rank 2–10 JSON items against a criterion using the existing
  model, with both orders of every pair in one decision request.
- Return original item indices, relative Bradley–Terry strengths, comparison
  count, model identity, and unmodified token usage. No new model or HTTP route.
- Validate inputs before sending and reject incomplete or invalid comparisons.
  Existing timeout, cancellation, billing, and retry behavior is preserved.
- Update the npm CLI's bundled Python package to 0.2.0. No ranking CLI command
  or MCP tool is added.

Scores are not confidence or absolute quality. Ranking remains experimental:
evaluate it on the intended task, and use ordinary code for exact arithmetic and
numeric sorting. Ten items require 90 model judgments; a single HTTP request is
not a single model evaluation. See the [ranking guide](docs/developer-tools.md#ranking).
