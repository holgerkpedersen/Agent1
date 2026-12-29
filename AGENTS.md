# AGENTS.md — Agent1 (self-improving AI coder agent)

Project memory for AI-agent sessions. Read this first; it encodes hard-won invariants
that cost a deleted `agent.py` to learn.

## What this is

A Python agent system (REPL + workflow pipeline) that uses local LM Studio models
or the hosted opencode-go API (persisted model/provider choice in `model.json`;
currently `qwen/qwen3.8-27b` under `deep-analysis`) to analyze, plan, implement,
and test code changes in its own workspace. It records every design decision and
is being extended to audit its own file effects (self-improvement).

## Text encoding: always UTF-8 (hard invariant)

- All text files this project reads or writes (source, config, docs, reports,
  test fixtures, prompts) are UTF-8 without BOM.
- Never rely on the platform default. On Windows, `open()`, `Path.read_text()`
  and `Path.write_text()` default to cp1252 and silently corrupt non-ASCII text.
  Always pass `encoding="utf-8"` explicitly, including in subprocess text mode
  (`text=True` needs `encoding="utf-8"`, `errors="replace"` if output is untrusted).
- Binary data (mail/eml/mbox bytes, TLS files, `tomllib` input, and any file
  whose bytes must round-trip) stays in `"rb"` / `"wb"`. Never decode and
  re-encode it.
- Test fixtures with non-ASCII text are written and read as UTF-8.
- When adding a new file-I/O call, grep for `open(`, `read_text(`, `write_text(`
  and check each one has an explicit encoding or is binary.

## Local machine / installed tooling (paths)

- **Strata is installed at `C:\Dev\Strata`** (source checkout + `.venv`). It is
  NOT on `PATH` (`where strata` -> not found), so always call it by full path
  from this workspace: `C:\Dev\Strata\bin\strata.cmd <command>` (or
  `C:\Dev\Strata\bin\strata.ps1`). The launcher resolves a Python in order
  `STRATA_PYTHON` -> `<root>\python\python.exe` -> `<root>\.venv\Scripts\python.exe`
  -> `py -3`/`python`, and runs `<root>\strata.py`.
- Verified 2026-11-15: `bin\strata.cmd --version` -> `strata 0.2.6 (build
  0.1.51; python 3.14.4 at C:\Dev\Strata\.venv\Scripts\python.exe)`.
  The `--version` flag is a top-level option — `strata version` is an invalid
  subcommand. Subcommands: `serve, profile, repair-access, doctor, components,
  update, models, drafting, engine, install, runtime, ops, bench, timeskip,
  tune, presets, launch, connect, status, monitor, logs, connection, config,
  code`.
- Machine: Ryzen AI Max+ 395 / Radeon 8060S iGPU (`gfx1151`), 128 GiB unified
  memory (no NVIDIA GPU, no CUDA). AMD LLM paths are the NPU via Lemonade and
  the iGPU via LM Studio (see the provider sections below).

## Architecture map

- `agent.py` — entry point; REPL `run_interactive`; the `Agent` class: `chat_nlp`
  tool-call loop, memory stores (`_files_read`, `_semantic_index`, `_knowledge_graph`,
  `_working_memory`, `_history`, `_file_mtimes`), and persistence via
  `chat_history.json` + `agent_memory.json` (repo root, gitignored).
- `agent_core/commands/*_cmd.py` — registry commands (REPL): `read, write, search,
  analyze, plan, entities, taskplan, implement, fix, workflow, decide, clear, model,
  run, self_heal, optimize, perf, paste, paste_image, display, cleanup, review,
  reconstruct, mode`; `agent_core/commands/plan_verifier.py` — deterministic
  regression gate over generated plan/entities/taskplan docs (decision #076).
- `agent_core/symbol_intel.py` — pure-AST code intelligence backing the NLP
  `definitions`/`references` tools (signatures + line spans; capped whole-word
  reference search); both are read-only and allowed in plan mode.
- `agent_core/tools/git_merge.py` — the NLP `merge` tool's state machine
  (`status`/`start`/`continue`/`abort`/`quit`). Owns merges instead of
  forwarding a string to the generic `git` tool because `git merge --continue`
  blocks forever on an editor with no `GIT_EDITOR`, and rejects every argument
  (`--continue expects no arguments`). Always runs non-interactively
  (`GIT_EDITOR` no-op + `GIT_MERGE_AUTOEDIT=no` + `stdin=DEVNULL` + hard
  timeout), inspects real state (`MERGE_HEAD`, unmerged paths) so no-op calls
  answer with guidance rather than a wasted git call, and is mutating — so
  plan mode blocks it.
- `agent_core/modes.py` — session modes (`build` default, `plan` read-only);
  enforced at schema level AND in `_execute_tool_call` (decision #077).
- `agent_core/session/` — named chat sessions. One process-global ACTIVE session
  (`context.py`) owns conversation, memory, turn-log, model/provider and mode;
  the shared ledger/metadata layer (`.decisions.json`, `.issues.json`, reports)
  stays in the main checkout. `models.py`/`store.py` define `SessionPaths` (meta
  schema v2: `worktree` + `repo` paths) and `.sessions/<id>/`; `lock.py` takes
  an exclusive OS lock per session (same session cannot run in two processes)
  and reports live peers; `cli.py` handles `--session`, `--new-session`,
  `--list-sessions`, `--base` and `--no-worktree`. The `default` session aliases
  the legacy repo-root `chat_history.json`/`agent_memory.json`/`turn_log.jsonl`
  (no migration); `current_paths()` falls back to agent module globals so the
  test suite's monkeypatched paths keep working. Named-session model choices live
  in the session's `session.json`; `default` keeps global `model.json`/`.env`.
  `agent_core/commands/session_cmd.py` is the REPL surface
  (`list/current/info/peers/new/use/rename/delete/prune`; mutating subcommands
  are blocked in plan mode). `Agent.switch_session` saves the old session,
  activates the new one, reloads history/memory and applies its model, and
  rebinds `workspace`/`fs`/`searcher`/`_full_run_gate` to the target session's
  live tree; `turn_loop` stamps the session id into trace and turn-log records.
  Session provider metadata is taken from the LIVE provider (never
  `provider_for` with the settings default), and startup repairs old snapshots
  that mislabeled a local model as `opencode`; otherwise a restart sends e.g.
  `recursivesi/flint` to the hosted API. `AgentCore.build_transport` returns
  `client._provider` (the provider already built with the session override)
  instead of rebuilding from only the model name.
- `agent_core/session/worktrees.py` — per-session git worktrees (decision #129),
  opt-in via `AGENT_SESSION_WORKTREES=1`: a new named session is bound to
  `<root>/<id>` (default `<repo>/.worktrees`, `AGENT_WORKTREE_ROOT` overrides)
  on a fresh `session/<id>` branch from `--base` (default HEAD) before the
  session is created, and the session's recorded workspace becomes the worktree
  path, so the meta's workspace is the LIVE tree. `default` is never bound
  (main checkout). `delete` unbinds before rmtree — dirty refuses without
  `--force` (fail closed); `rename` moves worktree + branch first; a missing
  worktree is recreated at startup, a non-git workspace degrades to shared.
  Plumbing runs with cwd = the MAIN repo, never the worktree being
  moved/removed (Windows locks its own cwd); `merge_environment` + timeouts +
  3x retry on transient Windows `Permission denied` are built in. The
  workspace-tree walkers (`file_searcher._IGNORED_DIRS`, `analyze_cmd`,
  `analysis_verifier`, `decisions._SKIP_DIRS`, `issue_loop`) skip `.sessions`
  and `.worktrees`, and `file_protection.PROTECTED_PREFIXES` protects both
  trees. Concurrent sessions sharing one tree (e.g. `--no-worktree`) are
  allowed with a last-write-wins warning, never serialized.
- `agent_core/commands/speculate_cmd.py` — REPL `speculate`: N independent
  speculative branches run on the thread pool, each carrying the agent's LIVE
  system prompt (`_chat_history[0]` after `_refresh_system_message`) and a
  bounded READ-ONLY tool loop (`_BRANCH_TOOLS` = search/read/list_files/
  definitions/references/web_search/arxiv; any other name is refused BEFORE the
  executor, so parallel branches cannot mutate) to ground its answer; a judge
  LLM scores each and `ProbabilisticOrchestrator.run_speculative` COMMITs the
  best at `--threshold` or REFUSEs. Branch-dispatch timeout default 300s.
  A branch whose tool-call syntax leaks through as TEXT (e.g. gemma's
  `<|tool_call>call:run{...}`) is failed, not committed, and the judge scores a
  non-answer 0.0 without asking the model. `--judge jev` scores with the
  dedicated small model while the reasoning model still generates the branches
  (the smart split: big model thinks, small model decides); `--branch-model jev`
  also generates the branches on the Jev model (cheap/offline, but a 1.5B
  cannot ground a repo question — expect REFUSE); `--escalate` opts into
  gray-band escalation to the chat-model judge; `--judge both` averages the
  two judges. The header prints `branch_model=` / `jev_model=` / `escalate=`.
  Grounding: a repo/code question (`_is_repo_question`) requires every branch
  to execute at least one tool whose EVIDENCE mentions a subject term
  (`_question_subject_terms` / `_grounded_in_subject`; `grounding=on`;
  `--no-grounding` disables) — calling an unrelated tool does not count — and
  the answer must carry a `file:line` citation. Corroboration: `--agree N`
  (default 2) requires N independent branches to cite the SAME evidence files
  (`_evidence_signature`) before COMMIT. Calibration: `--threshold auto` uses
  the threshold fitted from labeled outcomes (`jev label <id>
  correct|incorrect` -> `harnessfix/jev_telemetry.load_suggested_threshold`).
  Before COMMIT, every `file[:line]` claim in the winning answer is verified
  against the workspace (`_verify_claims`: missing file / line past EOF / bare
  basename resolved by rglob / a backticked symbol next to the citation must
  appear within ±3 lines of the cited line) and the command REFUSEs on a
  mismatch — all guards are deterministic and free. Also exposed as the
  read-only NLP tool `speculate` (LLM calls it on demand via
  `Agent._nlp_speculate`; JSON args question/branches/judge/branch_model/
  threshold; output is captured into the tool result, nothing leaks to REPL
  stdout) and in `PLAN_MODE_TOOLS` — branches can never mutate. Field notes
  from live runs on local providers: a SLOW local chat model can push a full
  deliberation past the default 600s branch-dispatch timeout (every branch
  carries the whole system prompt plus several tool round-trips) — the run
  times out instead of committing; and a small local Jev model cannot ground
  repo questions (`branch_model='jev'`), so expect REFUSE via the
  deterministic guards (fabricated tool output / ungrounded claims) rather
  than a commit. That is by design: refuse over fabricate — use `speculate`
  for fast corroborated repo answers on providers where chat-mode branches
  finish in seconds, not minutes.
- `agent_core/jev_engine.py` — the Jev decision engine: a TYPED, probabilistic
  micro-decision (`yesno` -> P(yes)/P(no)/TRUE-FALSE-UNKNOWN, `choice` ->
  distribution over options/argmax-UNDECIDED, `score` -> 0-100 + spread) run on
  a DEDICATED small model (`settings.jev_model`, default
  `qwen2.5-coder-1.5b-instruct` via catalog `_defaults.jev_model`; env
  `AGENT_JEV_MODEL`) — it builds its OWN   provider with `single=True`: ONE
  pinned provider, NO failover chain, and it never touches `agent.llm`. (A
  failover chain was the bug: a Jev call silently drifted to DeepSeek/
  OpenRouter/the 27B when LM Studio was unreachable.) Every prompt carries the
  current local date/time and a NAMED time of day (`_now_context` /
  `_time_of_day`: "time of day: night"), so time-dependent questions
  ("is it evening?") get a real probability instead of a guess. Before the
  first request
  the engine AUTO-SELECTS its model (`LMStudioProvider.ensure_model_loaded`,
  run once per engine) so a `model` switch that evicted the small model from
  VRAM cannot break a Jev command. NOTE: pick a
  NON-thinking model — `google/gemma-4-e4b` is a
  THINKING model whose reasoning-off knobs do NOT work (it needs
  `jev_max_tokens` >= 512 to reach the verdict, and it is a bad speculate
  branch model). `qwen2.5-coder-1.5b-instruct` answers terse and verified 5/5
  on every primitive. Mechanisms: `logprobs` (one call via
  `LMStudioProvider.chat_logprobs`) and `vote` (N samples;
  agreement IS the probability), `auto` = logprobs then vote. Provider errors,
  timeouts, empty output, unparseable tokens and leaked tool calls are
  ABSTENTIONS (majority -> UNKNOWN), never fabricated votes. Decisions are
  memoised PER ENGINE (`JevEngine._memo`; key = kind/text/options/rubric/state,
  TTL `DECISION_CACHE_TTL_S` = 300s, bound `DECISION_CACHE_MAX` = 1024,
  oldest-dropped) and NEVER module-global: two engines can differ in model,
  sample count, mechanism or threshold, so a shared memo answered under the
  wrong config. A hit skips the model call but STILL appends its telemetry
  record — the ledger counts decisions, so a repeat is cheap, not invisible.
  Consumers: REPL
  `jev` (`agent_core/commands/jev_cmd.py`) and the read-only NLP tool
  `jev_decide` (`PLAN_MODE_TOOLS`). Configured with `model jev [<name>]`
  (shows the resolved provider + LM Studio status; `model jev <name>` persists
  `AGENT_JEV_MODEL` to model.json + .env) — the Jev model is independent of
  the selected chat model and `speculate` prints `jev_model=<name>` in its
  header so the judge model is visible before the branches run.
- `harnessfix/jev_telemetry.py` — Jev decision telemetry + calibration: every
  `JevEngine.decide` appends one record (source/model/kind/mechanism/
  probabilities/decision/threshold) to `reports/history/jev.jsonl`
  (gitignored, same tree as the execution ledger); best-effort (never breaks a
  decision) and opt-out via `AGENT_NO_JEV_LOG=1` (tests set it so fake
  providers never pollute the ledger). `record_outcome(id, correct|incorrect)`
  labels a decision (REPL: `jev label <id> correct|incorrect`); `jev stats
  [--last N] [--json]` renders counts, predicted-vs-observed calibration bins
  and the threshold that best separates correct from incorrect yesno decisions
  (`load_suggested_threshold` is the consumer `speculate --threshold auto`
  uses) — the measurement loop that makes the hardcoded 0.7/0.3 thresholds
  calibratable from real outcomes.
- `_nlp_read` (in `agent.py`) — paging is line-based and ALWAYS honored: the
  AST `definitions` summary is returned only for a BARE read (no `offset`/
  `limit`) of a `.py` file over `_CONTEXT_AST_THRESHOLD_KB` (50); returning it
  for every offset made the model loop forever on large files. A directory
  path is rejected with a clear `Not a file (directory)` message (never a raw
  `[Errno 13]`); `analyze` by contrast accepts a FILE or DIRECTORY (a folder is
  summarized from a bounded 40-file / 200k-char sample) and no path = the whole
  workspace.  A `read` call may also pass **`paths`** (array) to fetch several
  files in ONE call (`_nlp_read_many`, capped at `_MAX_READ_FILES`), so a model
  asked to "read two files" no longer refuses with "I can only read one file
  at a time".
- `agent_core/llm/tool_loop.py` — `ToolLoopRunner`: NLP tool-call execution loop.
  QUIET/INTENT/NORMAL display detects `<think>` reasoning leaked into assistant
  content and replaces it with ONE extra LLM summary call
  (`reasoning_summary_fn`, wired in `turn_loop.py`); the raw reasoning is never
  printed. The summary is cached per reasoning text, and an empty/error summary
  falls back to the visible narration (or the tool-purpose phrase) rather than
  a truncated dump. NORMAL (`display normal`) is the opencode-style transcript:
  per round it prints the condensed thinking note
  (`_print_normal_round` / `_condense_thought`), plain-language action rows
  (`_normal_action_phrase` — never tool names or argument dumps), and ONE
  evidence row per result (`_normal_evidence`: line/match counts, first hit,
  test summary, syntax check; failures marked with a red cross), capped at 4
  actions / 6 evidence rows per round and flushed after the batch so concurrent
  reads stay ordered. `_finish_turn` then prints `✓ done · <time> · <steps> ·
  <files changed>` and the changed-file list instead of the technical
  self-review note. `normal_mode_system_suffix` asks the model for the
  per-round thinking note and a closing answer that cites its evidence.
  Non-ASCII glyphs need `agent_core.bootstrap`'s UTF-8 stdout reconfigure (a bare
  `ToolLoopRunner` in a cp1252 pipe cannot encode the check marks).
  **Intent/action mismatch guard (Flint-v1.1 loop, 2026-12-10):** a small model
  can announce "I'll write the test file now" for six straight rounds while every
  emitted call is a read-only `run` command — and EVERY other guard misses it
  (each command differs, so the exact-duplicate guard never fires; each new
  command counts as discovery, so the progress guard never fires; results differ,
  so the same-result streak never fires). `_announced_mutation(prev_text)` parses
  the narration's first-person commitment whose FIRST verb is mutating
  ("I'll write/create/add/edit/implement/patch"; "I'll read X to add Y" is prep,
  not a match); when `_INTENT_MISMATCH_LIMIT` (2) consecutive rounds announce a
  mutation but the batch has no `MUTATING_TOOLS` call, a deferred directive note
  (`GUARD_INTENT_MISMATCH`) reflects the model's OWN announced target back
  ("emit the write tool call NOW"), remembering the last concrete filename across
  the streak so a later generic "the file" still names it. Resets on a mutating
  call or when the narration stops announcing; re-fires only if drift continues.
  Like every guard note it is ephemeral (stripped from the returned history at run
  end) — it steers the MODEL mid-run, verified via the trace sink / next LLM call,
  not the persisted messages. **Failure-aware duplicate note:** a repeated call
  whose OWN last result was a failure (`call_key == prev_call_key` and
  `_result_reports_failure(prev_result)`) no longer gets the generic "the result is
  identical / already done" wording — replaying a cached traceback gave the model
  zero new information (same context → same prediction → same call → third-strike
  halt). It now names the FAILURE and directs a CORRECTED call; the INTENT display
  says "already failed — not re-run" instead of "already done". The generic note
  block stays byte-identical so the `stuck-repeat-tool-hints` repair's apply/revert
  regex and its 28-space roundtrip test still match. Tests:
  `tests/test_tool_loop_nlp.py::TestIntentMismatchGuard` (8).
- `agent_core/llm/lemonade_provider.py` — first-class AMD Lemonade (NPU)
  provider. Lemonade is AMD's OpenAI-compatible local server that runs LLMs on
  the Ryzen AI XDNA NPU (FastFlowLM / Ryzen AI LLM) or the iGPU; the agent talks
  to it exactly like LM Studio (no model management — Lemonade owns loading).
  Model ids are namespaced `lemonade/<id>`, `model list` shows a `[lemonade]`
  section, and `model lemonade/<id>` / `model <name> -p lemonade` switch to it.
  `LemonadeProvider.health_check()` probes `/models`; base URL comes from
  `model_catalog.json` `_defaults.lemonade_base_url` (default
  `http://localhost:13305/api/v1`, override `LEMONADE_API_URL`; optional default
  model `AGENT_LEMONADE_MODEL`). Install/run with `lemonade run <model>`
  (lemonade-server.ai). Tests: `tests/test_lemonade_provider.py` (26).
- `agent_core/llm/magnitude_provider.py` — Magnitude (Apache-2.0 local,
  agent-first server) provider. Standard OpenAI `/chat/completions`, so it is
  addressed like LM Studio — only the base URL differs. Model ids are namespaced
  `magnitude/<id>` (agent-side only; `_http_model_id` strips it at the HTTP
  boundary), `model list` shows a `[magnitude]` block read from the LIVE
  `GET /models`, and `model <name>` / `model provider magnitude` switch to it.
  Base URL is catalog data — `model_catalog.json` `_defaults.magnitude_base_url`
  (default `http://127.0.0.1:10100/inference/v1`, override `MAGNITUDE_API_URL`)
  read into `DEFAULT_MAGNITUDE_API_BASE`; `_routing.magnitude` sits BEFORE the
  LM Studio family keys so `magnitude/qwen…` is not hijacked. `max_tokens` is
  capped at the served context window, and a reasoning-only answer
  (`content: null` + `reasoning_content`) is recovered instead of degrading to
  `(no output)`. A cold model load measured 113 s, so a "not loaded yet" error
  says so. Retries cover 429/5xx only; a permanent 4xx is reported at once and
  does not burn the failover gate. `KNOWN_PROVIDERS` in `llm/provider.py` is the
  ONE provider-name list. `MAGNITUDE_API_URL` / `AGENT_MAGNITUDE_MODEL` are
  read from `.env` as well as the process env (process env wins), so a
  provider switch can live in the checked-in settings file. Tests:
  `tests/test_magnitude_provider.py` (54).
- `agent_core/llm/engines.py` — engine/accelerator abstraction: a named engine
  (`npu`→lemonade, `igpu`→lmstudio, `llama`, `cloud`→opencode/openrouter) maps
  to a provider + `device`; `resolve_engines` picks one model per engine from
  the live catalogs.  `agent_core/llm/context_budget.py` — per-provider context
  budgeting (`provider_context_limit` / `trim_messages_to_context`): the oldest
  turns are trimmed to fit a small NPU window so a prompt that fits the iGPU
  cannot overflow the NPU.  `run_parallel` gained `provider_overrides` + `warm`
  and every `ParallelResult` carries `device`; `multillm --engines npu,igpu
  [--warm]` runs one model per accelerator at once.  `LemonadeProvider` exposes
  `context_length()` / `ensure_model_loaded()` / `unload_model()` (residency),
  and the Jev engine can run on the NPU (`model jev lemonade/<small-FLM>`)
  since it votes when the provider has no `chat_logprobs`.
- `agent_core/security/` — sanitizers, command allowlist, secrets store (OS keyring
  + encrypted-file fallback); `agent_core/file_system.py`, `path_utils.py` — real
  path utilities (`to_windows_path`, `normalize_path`, `safe_path`, `resolve_path`);
  `agent_core/commands/freshness.py` — REPL stale-module guard (warns when loaded
  `agent_core`/`harnessfix` files change on disk mid-session); **do NOT invent new ones**.
- `agent_core/mcp/` — MCP (Model Context Protocol) consumer: `jsonrpc.py`
  (typed JSON-RPC 2.0 framing), `transports.py` (Stdio argv-list Popen +
  HTTP/SSE, every request wall-clock capped), `config.py` (`mcp.json`,
  gitignored; secrets only via `secret:<keyring>` / `${VAR}` refs, fail-closed),
  `client.py` (schema-validated tool calls, 20k-char result cap), `manager.py`
  (lock-guarded lifecycle, process-wide singleton). REPL `mcp` command
  (`mcp_cmd.py`) is the ONLY writer of mcp.json; the dashboard `/mcp` page
  can connect/disconnect/call but never read or write config; POST endpoints
  enforce exact-loopback Origin+Host checks. LLM bridge tools
  `mcp_tools`/`mcp_call` fire only for servers with `expose_to_llm: true`
  (default false), re-checked under the manager lock at call time.
- `agent_core/monitoring/chat_api.py` — the dashboard's **alternate chat**
  (`/chat`, sidebar "Chat"): a second conversation surface beside the terminal
  REPL, wired by `agent_dashboard._build_dashboard` so `--serve` and
  `--dashboard` both get it. It runs the REPL's own turn pipeline
  (`AgentTurnRunner` -> `Agent.chat_nlp`), so tools, plan mode and history are
  shared; a live REPL agent is reused instead of forking a second conversation.
  `ChatService` is the LLM-only fallback (no tools) for embedders. The agent /
  LLM client is built lazily on the first message (a down backend cannot break
  dashboard boot), history is capped in memory, one lock serialises a whole
  turn, and every failure returns `{"ok": false, "error"}` instead of raising.
  `/api/chat/send` and `/api/chat/reset` reuse the MCP loopback-Origin/Host
  guard and 64 KB body cap; `/api/chat/history` is GET-only. The page renders
  model output with `textContent` only (never `innerHTML`).
- `harnessfix/` — self-improvement consumers: `tracing.py` (`TraceWriter`, ON by
  default, opt-OUT via `AGENT_NO_TRACE=1`; `agent.py` already wires it into the
  live tool loop so every run leaves a trace under `reports/traces/`),
  `reader`, `diagnose`, `gates`, `loop`, `htir`, `links`, `corpus`, `review.py`
  (human verification ledger + diagnosis-pinning regression export), `autoreview.py`
  (evidence-rule auto-labeling behind `review auto`), `history.py` (trace-index +
  execution-ledger queries and PAST EXECUTION NOTES formatters that implement/fix
  inject into prompts).
- `scripts/autonomous_self_improve.py` — fully autonomous self-improvement driver.
  Repeats the HarnessFix `loop` with `auto_approve` (machine-gated: applies a
  repair, commits ONLY if test + security + benchmark gates all pass; never merges
  on ambiguity). Requires `AGENT_AUTONOMOUS=1` (or `--auto`) to engage; halts on a
  `STOP_AUTONOMOUS` file/env kill-switch; leaves a git checkpoint before each
  iteration so any change is a one-step `git revert`.
- `tests/` — pytest, **2572 collected** (~2 min full run with `--no-cov`;
  `testpaths=["tests"]`).
- `agent_core/tests/` — entry-point/component test package (**148 tests**, runs only when
  targeted: `python -m pytest agent_core/tests -q --no-cov`); reconstructed 2026-08-19
  after the source was deleted uncommitted (decision #058).
- `.decisions.json` — decision ledger (76 records, gaps ok; latest #077).
- `.docs/<timestamp>/` — one folder per workflow run (spec/analysis/plan/entities/tasks).
- `backups/` — implement's pre-run copies of existing targets (timestamped).

## Workflow pipeline

`workflow <target> [--brainstorm] [--desc "..."] [--auto] [--continue] [--force]` →
`.docs/<ts>/project_{spec,analysis,plan,entities,tasks}.md` → prompts to continue
into `implement <tasks> <analysis> <plan> <entities> --workspace . --modify`
(`--auto` runs the tailored implement inline; `--continue` resumes the newest run).

## CRITICAL INVARIANTS (do not regress)

1. **Implement must NEVER delete a pre-existing file it did not write.**
   History (2026-08-18): the post-loop dependency cascade unlinked an untouched
   `agent.py` because it imported a wholesale-rewrite-rejected `tool_loop.py`.
   Now: only `written_files` may be removed; pre-existing importers are KEPT
   (`KEPT: ... existing file left untouched`); originals are backed up to `backups/`
   before any write. Regression tests: `TestDependencyCascadeSafety`.
2. **Wholesale-rewrite guard**: existing files are rejected unless `--allow-rewrite`
   (or `--force`). Only files actually applied count as implemented.
3. **`[FILE:]` names must match the planned batch**; foreign names are ignored with a
   warning (a `secrets.py` batch once returned a `sanitizer.py` block).
 4. **Commit after every session.** Uncommitted work is unrecoverable — the deleted
    `agent.py`'s uncommitted changes existed nowhere (not even git objects).
    History (2026-08-19): the 5 `agent_core/tests/*` files written by the 2026-08-18
    23:18 implement run were deleted before commit; only the `__pycache__/*.pyc`
    survived, and the tests were reconstructed from the marshalled code objects
    (names/docstrings/constants) — decision #058.
5. **Extend existing modules, don't regenerate them.** Planned new modules are checked
   against workspace reality (`_check_planned_duplicates`). Phantom modules exist in
   the wild — planned files that were never written (the original `secrets.py`
   phantom was later implemented as the 2026-08-17 secret manager; the check still
   guards against new phantoms).
6. **`_ensure_package_inits` must skip `tests/` and `src/` trees** (PEP 420 namespace
   packages; `tests/__init__.py` breaks pytest sibling imports).
7. **Memory persistence**: `agent_memory.json` holds files-read/semantic-index/
   knowledge-graph/working-memory; `clear` deletes both `chat_history.json` and
   `agent_memory.json`. Mtimes are session-scoped (never persisted).
8. **Chat history projection** keeps system prompt + bounded multi-exchange window
   (60 msgs) — the old last-exchange-only projection was removed deliberately.
9. **Never claim completion without evidence.** `turn_loop._run_chained_tool_loop`
   has a deterministic claim-vs-evidence guard: when EVERY tool call in the run
   failed/was refused (or none was made on an imperative turn) and the answer
   claims success, the turn continues ONCE with an honesty note
   (`_EVIDENCE_NOTE` / `_NO_WORK_NOTE`) instead of ending. History
   (2026-11-16): `run(pytest)` was refused by the full-suite gate and the next
   answer was "Task complete ... Git commit verified" — reporting a REAL commit
   from an earlier session (14:44) as this turn's result; `_looks_incomplete`
   saw an answer and the Jev delivery check voted DELIVERED (p(no)=0.33).
   Never replace this with a probabilistic check alone.
10. **Write/edit verification is two-tier.** `[verify] py_compile …` (does it
   parse) then `[verify] ruff …`. ONLY `E9xx` (syntax) and `F821` (undefined
   name) — the codes CI actually gates on — render as `✗`. Style findings
   (E501/W293/W292/F401, ...) render as `ruff style N (advisory …)` and must
   NOT be turned back into a `✗`: on 2026-11-16 a 119B model read a style `✗`
   as "the write failed" and spent six edits chasing E501 in a scratch script
   instead of running it.
11. **Verification stays valid until the tree changes (state-change rule,
   2026-11-27).** `agent_core/pytest_repeat_guard.py` refuses an idempotent
   pytest RE-RUN: it memoises (command, tree fingerprint, result summary) per
   session and, when the same command is issued again over an unchanged tree,
   returns the PREVIOUS result instead of running it (the refusal text carries
   the old summary). The fingerprint is deterministic and free — `git status
   --porcelain -uall` plus content hashes of the differing paths, housekeeping
   trees (`.pytest_cache/`, `__pycache__/`, `.git/`) excluded so a run cannot
   legitimise its own repeat. It FAILS OPEN (no git view, oversized tree,
   broken probe -> the run is allowed), is per session (`clear` resets it, a
   new named session rebinds it), and never covers non-pytest commands.
   Escape hatch for a deliberate flakiness check:
   `AGENT_PYTEST_REPEAT_GUARD=off`. Never weaken this into "skip tests when a
   file was not saved" — it keys on the tree, not on a feeling.

12. **Strict mode also fixes the WORKSPACE, not just the binary (2026-11-17).**
   `AGENT_RUN_SANDBOX=strict` allow-lists the program a shell segment starts
   with, so an allow-listed binary aimed at another repo (`python -m pytest
   C:\Dev\Kanban\tests`) ran unchallenged while a harmless `cd <other repo>`
   was refused with a message about binaries that never named the real
   problem. `agent_core/workspace_grant.py` adds the missing half: the `run`
   tool now refuses a command whose path tokens reach outside the working root,
   and the refusal carries the exact human command to fix it
   (`workspace grant <path>`). Two rules must not be weakened: (a) grants are
   written ONLY by the `workspace grant` REPL command — no tool exposes REPL
   commands, so the model can never widen its own scope; (b) a missing/corrupt
   grant file fails CLOSED to "no grants", while an internal error inside the
   check fails OPEN, so a bug can never wedge `run`. System roots
   (`SYSTEMROOT`, `ProgramFiles`, `APPDATA`, …), the temp dir and site-packages
   are exempt, and prefix matching uses a path separator so `C:\Dev\Agent1`
   never "contains" `C:\Dev\Agent1x`. Grants live in
   `.sessions/<id>/workspace_grants.json`, so they die with the session
   ("for the current session"). Regression tests:
   `tests/test_workspace_grant.py` (28).

## Verification commands

- **pytest exit noise from a wedged `pytest-current` link (2026-11-12, SOLVED)**:
  a wedged `%TEMP%\pytest-of-<user>\pytest-current` symlink (delete-pending —
  enumerable but every open/stat/delete gets WinError 5) made pytest's atexit
  `cleanup_dead_symlinks` sweep raise `PermissionError` on EVERY tmp-using run
  ("Exception ignored in atexit callback"; exit code stayed 0). Both repos now
  arm `_harden_pytest_temp_cleanup()` from conftest (wraps
  `_pytest.pathlib.cleanup_dead_symlinks`, OSError-only, idempotent) — do NOT
  remove it. The wedged name itself clears at reboot (delete-pending) and an
  unprivileged shell cannot recreate `pytest-current` (`os.symlink` ->
  WinError 1314), so the artifact is a one-off of a crashed/privileged run.
  Old workaround `--basetemp=C:\Dev\Kanban\.pytest_tmp_recover` is obsolete.
- **Test efficiently — never pay for the whole suite twice.**
  - **Full-suite gate (2026-09-30)** `agent_core/pytest_gate.py`: a
    WHOLE-SUITE run (no test path, or `tests`/`.` spelled out) is REFUSED by
    the `run`/`tests` tools unless (a) a REAL tracked source file differs from
    the session baseline (`git status --porcelain -uall`; scratch paths
    `_tmp_*`, `tmp/`, `*.bak`, `reports/`, `.docs/`, `__pycache__` never
    count) and (b) the per-session budget `AGENT_MAX_FULL_PYTEST_RUNS`
    (default **1**) is not spent. The refusal text names the cheap lanes, so
    the model self-corrects from the tool result. Escape hatch:
    `AGENT_PYTEST_FULL_RUN_GATE=off` (or raise the budget) for a deliberate
    second pass. **Cross-repo work (2026-11-07)**: the EARNED rule is
    evaluated against the repo the COMMAND runs in — `effective_repo_root()`
    follows `cd`/`Set-Location` segments (`cd C:\Dev\Kanban; python -m pytest`
    is judged on Kanban's git status, not the session workspace's; a clean
    foreign repo's refusal names the checked repo). Foreign repos have no
    session baseline: any real tracked change there earns the run. Also fixed
    here: `--lf` / `--nf` / `--new-first` /
    `--testmon` select a SUBSET and are no longer classified as full runs by
    either classifier (`agent._is_full_pytest_command`, `conftest._is_full_run`)
    — they were being given the whole-suite budget *and* the gate.
  - **No redundant re-verification (2026-11-27)** `agent_core/pytest_repeat_guard.py`:
    the `run` and `tests` tools memoise each pytest command with a fingerprint
    of the tree it read plus its result summary. Issuing the SAME command again
    over an unchanged tree is REFUSED without spawning a process; the refusal
    text quotes the previous result (`12 passed in 0.50s`) so the model still
    has the evidence. Any real change (edit, new file, deletion, a different
    lane) lifts the refusal; `AGENT_PYTEST_REPEAT_GUARD=off` is the escape
    hatch for a stated flakiness check. See invariant 11.
  - Full suite (only before commit/push, and only via the one earned run):
    `python -m pytest -q --no-cov`.
    Bare `pytest` and the whole tree spelled out (`pytest tests/`, `pytest .`)
    are all treated as full runs: they record their elapsed time and get a
    budget of `max(PYTEST_FULL_SUITE_TIMEOUT, last * 1.50)`. An overrunning run
    records its abort time, so the next budget grows instead of repeating.
    The NLP `run`/`tests` tools inject that same budget, so `pytest tests/`
    can no longer be killed at a guessed 120/300s.
  - Re-run only what failed: `python -m pytest --lf -q --no-cov`.
  - Only what changed: `python -m pytest --testmon -q --no-cov` (affected
    tests only; first run builds the map).
  - Fast lane: `python -m pytest -q --no-cov -x -m "not integration and not harnessfix_self_test" --ignore=tests/performance --ignore=tests/integration`.
- Targeted: `python -m pytest tests/test_implement_safety.py tests/test_tool_loop_nlp.py -q --no-cov`.
- **POSIX-only tests (pty / termios) on this Windows box.** `tests/test_repl_line_editing.py`
  drives a real pseudo terminal, so it skips on `win32` — but CI runs the suite on
  `ubuntu-24.04` too, where all six tests must PASS (they are not dead weight). To
  reproduce that lane locally instead of trusting CI, use the installed WSL distro:
  `wsl -d Ubuntu-24.04 -e bash -lc "cd /mnt/c/Dev/Agent1 && python3 -m pytest tests/test_repl_line_editing.py -q --no-cov -p no:cacheprovider"`.
  Measured 2026 session: **6 passed in 5.5s** (Python 3.12.3, readline/pty/termios present).
  The skip is guarded on the `pty` IMPORT, not on `sys.platform` — see
  `tests/test_pty_skip_guard.py`, which fails if the guard reverts to a platform-string
  check (that version collected all six tests on a pty-less non-`win32` interpreter and
  failed every one with `AttributeError: 'NoneType' object has no attribute 'fork'`).
- mypy: `python -m mypy <file>`. CI runs `mypy agent_core --strict` with
  `continue-on-error: true` (.github/workflows/ci.yml), so a mypy error is
  **advisory** and never fails the build — do not treat it as the CI blocker.
  **Measured baseline: 305 errors in 61 files** (`python -m mypy agent_core
  --strict`), concentrated in harnessfix/kanban_bridge.py `name-defined`, the
  missing `psutil` stubs, `agent_core/tests/test_plan_workflow.py`
  annotations and `no-any-return` in the handlers. Do not silently "fix" them
  as part of an unrelated change; do NOT introduce new errors.
- ruff config lives in `pyproject.toml` (`[tool.ruff]`); CI runs
  `ruff check agent_core harnessfix fixcommand tests performance_dashboard`
  with a **blocking** `--select F821` gate plus an advisory full-lint step.
- A local pre-commit hook (`.git/hooks/pre-commit`, tracked copy in
  `.githooks/pre-commit`) mirrors CI: it blocks commits that introduce
  F821/parse errors in staged files and prints the advisory lint. Install once
  with `git config core.hooksPath .githooks` (or copy
  `.githooks/pre-commit` to `.git/hooks/`). Run `ruff check --fix` yourself
  before committing if you want the advisory issues cleaned too.
- A `commit-msg` hook (tracked at `.githooks/commit-msg`, active via the same
  `core.hooksPath`) enforces the commit-subject convention below. It loads
  `agent_core/commit_policy.py` **by path** (never via the `agent_core`
  package, which would drag the whole agent stack into a git hook) and is
  stdlib-only. Vacuous subjects (`"commit changes"`, `wip`, a bare filename)
  are **errors** and block the commit; format deviations (no type prefix,
  unknown type, trailing period, >88 chars) are **warnings** and never block
  you. Covered by `tests/test_commit_policy.py`.
- **A UTF-8 BOM in the message file is stripped, never counted.**
  `_strip_bom` removes a leading U+FEFF in `check_message`/`validate_subject`
  before any check runs. `git commit -F`, PowerShell `>` redirection and
  `Set-Content -Encoding utf8` all write one; the hook decodes with
  `errors="replace"`, so the BOM arrived as a real character and — sitting
  before the type prefix — stopped the prefix regex matching. That turned a
  perfectly good `fix: …` subject into a **blocking** "vacuous subject" error
  and inflated the length gates by one column. Regression tests:
  `TestCheckMessage::test_utf8_bom_does_not_hide_the_type_prefix`,
  `::test_bom_does_not_rescue_a_genuinely_vacuous_subject`,
  `::test_bom_still_measures_the_real_subject_length`.
- **Hooks must stay Windows-portable.** They start with `#!/bin/sh` plus a
  one-line sh/Python polyglot (`exec python3` falling back to `python`), never
  a bare `#!/usr/bin/env python3`: Windows has no `python3`, so git would fall
  back to sh and every commit would die with `python3: No such file or
  directory`. CI is ubuntu-only and cannot catch this, so
  `tests/test_commit_policy.py::TestCommitMsgHookPortability` does. Hooks are
  also pinned to `eol=lf` in `.gitattributes` — a CRLF checkout appends `\r`
  to each command and sh fails on it.
  **The `/bin/sh` warning on every commit is known noise — do not "fix" it.**
  Each commit prints `[WARNING] A shebang '/bin/sh' was found but does not match
  any supported or configured template` / `[ERROR] Could not launch '/bin/sh'.
  Using default interpreter instead.` That is git-for-Windows' own hook launcher
  (`git 2.54.0.windows.1`) tripping over the polyglot shebang, not this repo's
  code. The hooks still run and still gate: verified 2026 session via
  `git hook run commit-msg` — subject `wip` → **exit 1**, a valid subject →
  **exit 0**. The config key the message names (`shebang_can_run_anything`) is
  not a real git key (no docs, snake_case where git config is camelCase), and
  `git -c hook.shebangCanRunAnything=false hook run commit-msg` does not
  silence it. Leave the shebang alone: changing it to a bare `#!/usr/bin/env
  python3` would reintroduce the fatal every-commit failure described above.
- Implement auto-runs `py_compile` on every written file.

## Conventions

- Commit style: short `fix:` / `feat:` / `docs:` subjects (see `git log`).
  **Enforced** by `.githooks/commit-msg` via `agent_core/commit_policy.py`:
  write WHAT changed and WHY. `"commit changes"` is rejected — don't pass a
  lazy subject straight to `git commit -m`.
- **Every bug fix ships with a regression test** (e.g. `TestDependencyCascadeSafety`,
  `TestPersistentMemory`, `TestAnalysisVerifier`).
- Decisions are recorded via the `decide` step; candidates carrying unverified claims
  require explicit confirmation before recording.
- Windows shell is `cmd.exe` — no grep/tail; use `python -c "..."` one-liners inside
  the agent REPL; normalize paths via `to_windows_path`.
- The NLP `search` tool's `path` argument is a **DIRECTORY to search recursively**,
  not a filename filter. Mechanism (`agent_core/file_searcher.py::_walk_search`,
  the `if not os.path.isdir(local_path): return matches` guard): a non-directory
  short-circuits to zero matches, which `_nlp_search` renders as the misleading
  `No files found matching that query.` So pointing it at a FILE
  (`path="types.py"`, `path="agent_core/memory/types.py"`) returns no hits even
  though the query matches that very file. Both separators work
  (`agent_core/memory` and `agent_core\memory` both match), so a forward slash is
  never the problem; a non-existent directory is (e.g. bare `memory` — paths
  resolve against the workspace root, not CWD). Do NOT misdiagnose this as
  filename filtering. For "where is X defined/used?", prefer `references`
  (one call, whole-word, capped) over `search` — it cannot misfire this way.
- Analysis claims are verified against real files/symbols (`analysis_verifier`):
  typed annotated attrs (`self._x: T = ...`), segment-scoped symbol resolution,
  dotted-module references all count as verified.
- **No emojis or pictographs in repo text files** (decision #079). Plain-text
  status markers instead (`[DONE]`, `[Q]` quick win, `[S]` strategic). Monochrome
  CLI glyphs are exempt (check/cross/warning marks, box drawing — they are
  load-bearing terminal output asserted by tests). Enforced as audit check 6:
  `python scripts/audit_invariants.py` fails on findings (`agent_core/text_policy.py`).
- Runtime state files (`chat_history.json`, `agent_memory.json`) and the
  `.docs/`, `backups/`, `reports/` trees are exempt from content scans.

## Issues ledger (.issues.json) — systematic, autonomous-handled work

Decisions live in `.decisions.json` (*why*); concrete, locatable work items
live in the committed `.issues.json` (*what to fix*). The two ledgers never
overlap. The autonomous driver consumes `.issues.json` and may work items
incrementally as its capability grows — human stays in control.

- **REPL command `issue`** (`agent_core/commands/issue_cmd.py`): `issue add
  <category> <file:line> [--title ...] [--approach ...] [--level N]
  [--severity S]`, `list`, `show <id>`, `resolve <id> [resolved|deferred|
  wontfix]`, `promote <id> <0|1|2>`, `autonomy`. Mutating subcommands are
  blocked in plan mode.
- **Collector** `scripts/collect_issues.py`: scans the repo (excluding
  `reports/ backups/ .docs/ generated/` etc.) via two detectors in
  `harnessfix/issue_loop.py` — `duplication` (duplicate/unreachable `except`
  handlers) and `best-effort-except` (inline log-and-swallow `except Exception:
  logger.<level>(..., traceback.format_exc())`). Seeds `.issues.json`
  idempotently (stable ids from category+location), never overwriting a
  human-set status/level. Safe to run in pre-commit/CI.
- **Autonomy levels** (per issue): `0` human-only, `1` auto-safe (tests +
  security gates pass), `2` benchmark-required (explicit `issue promote`).
  New issues default to `1`. The driver's `AGENT_AUTONOMY_LEVEL` env caps what
  it may touch; raise it gradually as categories prove safe.
- **Resolution engine** `harnessfix/issue_loop.resolve_issue`: verifies via the
  SAME detector that raised the issue (acceptance = detector no longer flags
  its files), generates the fix through the existing `fix` command (so the
  AGENTS.md file-safety invariants hold), then runs the existing
  `harnessfix.gates` (test + security + optional benchmark). Fail-closed: any
  ambiguity leaves the tree untouched and stops (no merge). The autonomous
  driver (`scripts/autonomous_self_improve.py`, `--source issues|catalog|both`)
  commits ONLY the issue's files plus `.issues.json`, with `STOP_AUTONOMOUS`
  and a per-iteration git checkpoint intact.

## Roadmap (recorded, in .decisions.json / .docs/2026-08-18_10-45-11/)

- #047 — sanitize shell commands and file contents before trace persistence.
- #048 — instrumentation invisible unless tracing enabled (`AGENT_NO_TRACE=1`).
- **#049 — files-affected recording per tool/nlp (DONE)**: `ToolLoopRunner`
  gains `effects_fn` (`(tool_name, args) -> [paths]`); `tool_result`/`tool_error`
  events carry `affected_files`; only invoked when a trace sink exists. `Agent`
  arms `_pending_effects` only while a `TraceWriter` exists, notes
  read/write/edit/fix targets. REPL registry **commands** still uninstrumented
  (next increment); trace consumers (`harnessfix/reader`) not yet reading
  `affected_files`.
- **#050-#056 — verification gate increment (DONE, 2026-08-18)**:
  - #050 — traces self-describing: `TraceWriter(meta={model, profile})` stamps
    every record; `task_begin` event carries the user prompt (`PROMPT_CAP=500`);
    `chat_nlp` wraps the loop in `CorrelationIdContext`; dashboard shows
    prompt/model/profile/affected-files per task.
  - #051 — collision guard no longer self-blocks: `GUARD_TEST_FILENAMES`
    (guard fixture tests) excluded by default; hits recorded as
    `ignored_guard_test_hits`; real pinning tests still block.
  - #052 — interrupted runs (no `loop_end`, >=3 events) count as failed;
    abandonment diagnosis uses `affected_files` ("task ended non-completed
    after mutating N file(s)"); stuck mechanism names the repeating tool.
    Refined: guard-terminated runs (stuck/cap/no_progress) that still
    delivered a substantive final answer count as DELIVERED, not failed
    (`TraceGraph.has_final_answer`); diagnosis signatures never match inside
    `tool_result` text (file contents — a read mentioning "truncation"
    caused a bogus context diagnosis on task a669a26e...).
  - #053 — **human verification gate**: `harnessfix/review.py` + REPL `review`
    command (`refresh/list/show/label/export`); ledger
    `reports/harnessfix/review.json` (gitignored); dispositions
    bug|regression|noise|ok; `export` writes diagnosis-pinning pytest files.
  - #054 — `decide review`: `find_stale_decisions` (non-mutating) flags
    decisions whose `affected_files` no longer exist; reports open
    contradictions.
  - #055 — benchmark keyed `model|profile` (`--profile` flag, gate reads
    `model|profile` key, list-form report parsing fixed); `--max-tokens`
    default 2048 (reasoning models starved at 512 → empty content).
    **Baseline: qwen/qwen3.8-27b|deep-analysis = 84.7%** (coding 93.3,
    avg 12.3s).
  - #056 — `scripts/audit_invariants.py` (git-dirty, paired memory files,
    phantom modules from latest `.docs/`, trace health, backups/; `--strict`
    escalates git-dirty to ERROR).
- **#060 — history-assisted implement/fix (DONE, 2026-08-19)**: new
  `harnessfix/history.py` builds a process-cached index over `reports/traces/`
  plus a structured execution ledger `reports/history/executions.jsonl`
  (gitignored) and renders compact PAST EXECUTION NOTES blocks. `implement`
  injects them per batch (next to the decisions block; `--no-history` opt-out)
  and appends a structured summary per run; `fix` injects per-file history in
  both `_fix_traceback` and `--desc` modes and appends run summaries.
  Recording got richer too: `search`/`list_files`/`analyze` now record
  `affected_files` in traces (read/write/edit/fix already did). Matching
  handles old-format traces via args-path suffix (abs→rel) and new-format
  `affected_files`; directory args only match direct children to avoid
  workspace-wide noise. 20 tests in `tests/test_harnessfix_history.py`.
  - **Manual next steps for the user**: `review refresh` to build the ledger
    over the ~64 real traces; label the first batch; the benchmark gate now
    works with the qwen3.8-27b baseline in `reports/benchmark_harnessfix.json`.
- **Trace-based file recovery (DONE, 2026-08-20)**: `reconstruct
  [--start <file>] [--end <file>] [--search <query>] [--dry-run] [--force]`
  scans `reports/traces/*.jsonl` for write/edit tool ops, groups them by target
  path, and replays them in timestamp order to rebuild the final state of each
  file — the recovery path for the #058 incident (pyc reconstruction was the
  fallback when it happened). Edits whose `old_text` no longer matches are
  skipped with a warning.
- **#077 — Plan mode (opencode-style session modes, DONE, 2026-08-24)**:
  `agent_core/modes.py` defines `build` (default) and `plan` (read-only
  research) session modes; the `mode` REPL command switches them. In plan
  mode the NLP tool loop only offers the verified read-only tools
  (`search`, `read`, `list_files`, `diff`, `web_search`, `arxiv`) — mutating schemas
  are filtered out of the LLM toolset AND rejected at `_execute_tool_call`
  (the choke point shared by `chat_nlp` and `multillm`), so no file changes.
  A system-prompt suffix + per-turn note steer the model to end with a plan
  as text. Tests: `tests/test_plan_mode.py`.
- **#076 — Regression gate for generated plan docs (DONE, 2026-08-24)**:  `agent_core/commands/plan_verifier.py` runs deterministic checks over
  freshly generated `plan`/`entities`/`taskplan` docs (zero LLM tokens):
  backticked paths must exist or be marked new (`[NEW]` tag / create-add
  wording), `[MODIFY]` targets must already exist, entities python fences must
  parse (`ast.parse`) with unique top-level names, taskplan-referenced existing
  modules must not duplicate top-level definitions in the same directory.
  Findings are appended as a `## Verification Report` (analysis_verifier
  style); flagged docs pause for confirmation unless `--force`, and autonomous
  mode auto-DECLINES (safe default). Wired into all workflow inline write
  sites via `_plan_doc_gate()` and into the standalone plan/entities/taskplan
  commands. Tests: `tests/test_plan_verifier.py`.
- **agent.py DRY refactor (2026-08-24)**: monolithic `_execute_tool_call`
  if-chain replaced by `_nlp_tool_handlers()` dispatch table — one small
  `_nlp_*` method per tool; shared helpers `_truncate_output`,
  `_run_subprocess_captured`, `_shape_run_stderr`, `_save_verify_note`,
  `_run_command_quietly`, `_effective_ws_dir`; `_SYSTEM_PROMPT` hoisted to a
  module constant; REPL banner derives its command list from the registry
  itself (`_build_registry`) so it cannot drift; both dashboard entrypoints
  share `_build_dashboard`. Handler exceptions are contained per call (a bad
  tool call returns an error string instead of killing the turn). Tests:
  `tests/test_agent_improvements.py`, `tests/test_agent_dry_refactor.py`.
- Taskplan-time phantom-module gate (plan-time existence check for planned files).
- **Agentic quick-win batch 2 (DONE, 2026-08-25)**: #6 post-mutation
  self-review note (`chat_nlp` prints `[self-review] <files>` after turns
  whose write/edit results carry py_compile verification lines; extraction
  via `_mutating_files_this_turn`, display via `_print_self_review_note`)
  and #19 uncommitted-changes reminder at every REPL shutdown path
  (`_warn_uncommitted`: invariant-#4 nudge listing up to 5 paths when
  `git status --porcelain` is non-empty; silent on clean repos / outside
  git). Tests: `tests/test_quickwins_batch2.py` (12). Full suite:
  1482 passed / 2 skipped.
- **#8 symbol-level tools (DONE, 2026-08-25)**: new `agent_core/symbol_intel.py`
  + two NLP tools: `definitions(path)` (every class/function with compact
  signature and line span via pure AST) and `references(symbol, max_results)`
  (capped file:line list of uses across workspace .py files; whole-word,
  attribute-aware matching so `run` never hits `run_interactive`; oversized
  files skipped). Both read-only → in `PLAN_MODE_TOOLS`. System prompt
  steers the model to prefer them over grep+read paging. Tests:
  `tests/test_symbol_intel.py` (17). Full suite: 1501 passed / 2 skipped.
- **Agentic quick-win batch (DONE, 2026-08-25)**: improvement plan in
  `docs/AGENTIC_IMPROVEMENT_PLAN.md` (19 audited items, progress log there).
  Landed: #1 decisions block injected into the chat_nlp system message
  (`_decision_constraints_block`, rebuilt per turn via
  `_strip_dynamic_system_blocks` so blocks never accumulate); #5 char-budget
  chat-history trimming (`_HISTORY_CHAR_BUDGET` = 75k chars + the 60-message
  cap; oldest-first contiguous trim, compaction note, assistant/tool pairs
  never split); #7 LM Studio now retries transient HTTP 429/5xx
  (`TransientHTTPError` from `_open_chat`, matching opencode's taxonomy);
  #14 plan-mode answers persisted to `.docs/<ts>/plan_proposed.md`;
  #15 `multillm --synthesize`; #18 db_io duplicate imports +
  `llm/config.ProfileType` unified onto `llm_types`. Tests:
  `tests/test_llm_retry_policy.py`, `tests/test_quickwins_2026_08_25.py`.
  Full suite: 1470 passed / 2 skipped.
- **No-emoji policy + audit gate (decision #079, DONE, 2026-08-25)**: new
  `agent_core/text_policy.py` (stdlib-only emoji/pictograph detector with an explicit
  monochrome-glyph allowlist; `scan_tree` skips runtime-state files) wired into
  `scripts/audit_invariants.py` as check 6 (findings are ERRORS). Cleaned AGENTS.md
  ([DONE] markers), the improvement plan ([Q]/[S] tags) and repaired a mojibake
  byte in CHANGES.md. Regression found by the new tests: `_mutating_files_this_turn`
  scanned restored history from previous sessions — fixed with a per-turn boundary
  (`Agent._turn_start_index`). Tests: `tests/test_text_policy.py` (26),
  `tests/test_quickwins_batch2.py::TestTurnBoundaryAfterRestart` (3).
- **read paging + speculative tool loop (DONE, 2026-09-24)**: `read` on a
  >50 KB `.py` file honours an explicit `offset`/`limit` (returns lines); only a
  BARE read yields the AST `definitions` summary (now with a how-to-page note).
  Regression: `tests/test_agent_robustness.py`. `speculate` branches now carry
  the agent's system prompt and run a read-only tool loop (hard allowlist;
  mutating tools refused before the executor); branch-dispatch timeout
  60 -> 300s. Tests: `tests/test_speculate_cmd.py` (8).
- **LM Studio prefill-aware socket timeout (DONE, 2026-09-24)**: `_scaled_timeout`
  sizes the socket timeout to the estimated prompt PREFILL (tokens, ~3.5
  chars/token; `LMSTUDIO_PREFILL_TOKENS_PER_SEC` default 15, pessimistic)
  instead of ~1s per 50 KB, so a >600s prefill no longer trips LM Studio's
  "Client disconnected. Stopping generation...". Floor `LMSTUDIO_CHAT_TIMEOUT`
  (600), cap 3600s. Tests: `tests/test_lmstudio_payload.py`.
- **Reasoning-budget auto-recovery (DONE, 2026-09-27)**: `LMStudioProvider.chat`
  retries ONCE with thinking disabled AND an escalated `max_tokens`
  (`_escalated_max_tokens`: floor 4096, x4, cap 32768) when a reasoning model
  returns only `reasoning_content` and no content (`_is_thinking_budget_error`).
  Before, this surfaced `[Error: model consumed N reasoning bytes with no
  output]` and ended the turn.  Live (2026-09-27): `qwen/qwen3.5-9b` IGNORES the
  reasoning-off knob, so the larger budget is what actually recovers it (250-token
  request -> retry at 4096 -> full answer).  Tests: `tests/test_llm_retry_policy.py`.
- **Tool-path failure = FAIL FAST, never drop tools (DONE, 2026-09-28)**:
  when ``tools`` are sent to a model whose LM Studio TOOL path crashes the
  engine, `chat` detects it (`_is_tool_path_engine_error`: peg-native grammar,
  ``channel error``, ``terminated``, engine predict stream/request failure) and
  returns a FAILOVER-WORTHY error built by `_tool_unsupported_error` instead of
  retrying the same prompt without tools.  The earlier drop-tools recovery
  (2026-09-27) was removed: a tool-less reply is indistinguishable from a
  finished task (the model writes "I created the file" in prose while no tool
  ever ran), so the degradation HID the failure — it is what made the
  ``inkling-2-mini-abliterated-fit`` subagent appear to finish without acting.
  The model is remembered in `_tools_unsupported`, and later tool-using turns
  short-circuit to the same error with NO request sent; plain chat (no tools)
  still works.  The memo is KEYED BY MODEL with an expiry: a deterministic
  peg-grammar failure is remembered permanently (`None` deadline), while a
  transient engine crash (`channel error`, `terminated`, predict `fetch
  failed`) expires after `TOOLS_UNSUPPORTED_TTL_S` (600s) so an engine restart
  or upgrade is retried instead of leaving the model banned for the session.
  `is_connection_failure` matches the
  ``cannot use tools in this setup`` marker so the chain reaches a tool-capable
  model.  The rule is spelled ONCE, in `_classify_tool_path_failure`, and
  applied to EVERY result `chat` accepts — the first request AND the
  reasoning-budget retry, which is also a tool-using request.  It used to be
  inlined after the first request only, so a `channel error` surfacing on the
  retry came back RAW: the model was never memoised (every later turn re-sent
  the doomed request) and the turn lost the fail-fast explanation, while the
  chain still recovered because the raw text matches the failover regex — which
  is exactly why that leak stayed invisible.  `_engine_server_error` EXCLUDES
  peg/OOM from transient retries (deterministic), and a tool-path crash
  (`_TOOL_PATH_CRASH_MARKERS`: `channel error`, `terminated`, predict `fetch
  failed`) is not RE-SAMPLED when the payload carries tools either
  (`_is_tool_path_retry_worthless`): the crash is caused by the tool payload, so
  every attempt fails at the same point after burning a full prefill (live:
  3 attempts of ~13 min for ONE turn, then the fail-fast error anyway).  The
  check reads `payload["tools"]` inside `_make_request`, so `_open_chat` needs
  no new argument and the reasoning-budget retry cannot forget to pass it; a
  plain engine `server_error` on a tool-using turn is STILL retried (a re-sample
  recovers those) and a tool-less call is never affected.
  Tests: `tests/test_llm_tool_path_no_resample.py`.  Server-side root cause is a
  llama.cpp/LM Studio parser bug;
  mitigations are a newer LM Studio / higher quant (Q4_K_XL, not Q4_K_S).
  Live-proof context: with `llama-4-scout-17b-16e-instruct` the engine dies on
  tools (`bad allocation`/`terminated`).  Tests:
  `tests/test_llm_retry_policy.py::TestToolGrammarRecovery`,
  `::TestToolPathEngineFailure`.
- **Engine OOM recovery (DONE, 2026-09-27)**: `LMStudioProvider._open_chat`
  detects a `std::bad_alloc` engine 400 (`_is_engine_oom_error`: "bad
  allocation"/"out of memory"/...) and raises a RuntimeError with an actionable
  message ("free VRAM/RAM or use a smaller model/quant") instead of a transient
  error — OOM is deterministic, so retrying is wasted.  `_engine_server_error`
  excludes OOM, and `_CONNECTION_FAILURE_RE` gained `out of memory|bad
  allocation|failed to allocate|insufficient memory` so the chain fails over.
  Live: `llama-4-scout-17b-16e-instruct` (~63 GB GGUF) intermittently OOMs on
  load/alloc; the turn now degrades to failover.  Tests:
  `tests/test_llm_retry_policy.py::TestEngineOomRecovery`.
- **Jev decision engine (DONE, 2026-09-25)**: `agent_core/jev_engine.py` +
  REPL `jev` + NLP `jev_decide` + `speculate --judge jev|both`. Typed
  yesno/choice/score decisions on a DEDICATED small model
  (`settings.jev_model`, default `qwen2.5-coder-1.5b-instruct`) via logprobs or sample
  votes; abstains rather than fabricating a probability. New settings
  (`jev_model`/`jev_provider`/`jev_samples`/`jev_temperature`/`jev_max_tokens`/
  `jev_timeout`), `LMStudioProvider.chat_logprobs`, catalog
  `_defaults.jev_model`. Tests: `tests/test_jev_engine.py` (43),
  `tests/test_jev_cmd.py` (16), `tests/test_lmstudio_payload.py` (26),
  `tests/test_speculate_cmd.py` (16).
- **Jev telemetry + calibration (DONE, 2026-09-25)**: `harnessfix/jev_telemetry.py`
  records every decision to `reports/history/jev.jsonl` (best-effort, opt-out
  `AGENT_NO_JEV_LOG=1`), `record_outcome(id, ...)` labels it, and `jev stats`
  reports counts, predicted-vs-observed calibration bins and a suggested yesno
  threshold. `speculate --judge jev` also gained the gray-band cascade
  (`--low`, default 0.3): confident accept/reject costs one small-model call,
  only `low < P < threshold` escalates that candidate to the LLM judge — but
  escalation is now opt-in via `--escalate`, because `--judge jev` runs the
  whole command (branches + judge) on the dedicated model and must not touch
  the selected chat model by default.
  Tests: `tests/test_jev_telemetry.py` (13), `tests/test_jev_cmd.py` (20),
  `tests/test_speculate_cmd.py` (19).
- **Lemonade / AMD NPU provider (DONE, 2026-09-27)**: new
  `agent_core/llm/lemonade_provider.py` (`LemonadeProvider`) + catalog
  `_defaults.lemonade_base_url` + `_routing.lemonade` + `AgentSettings.
  lemonade_api_url`/`lemonade_model` + `_LLM_PROVIDERS` entry.  Routing is
  namespaced `lemonade/<id>` (the `lemonade` ROUTER key sits BEFORE the LM
  Studio family keys so `lemonade/qwen…` is not hijacked by the `qwen` key);
  `model list` gains a `[lemonade]` section, `model <name> -p lemonade` and
  `model lemonade/<id>` switch to it, and the provider exposes
  `health_check()` + `list_models()`.  Fetch errors retry 429/5xx and fall over
  via the shared `(connection error)` marker.  Tests:
  `tests/test_lemonade_provider.py` (26).
- **NPU+iGPU parallelism foundation (DONE, 2026-09-27)**: engine/device
  abstraction (`agent_core/llm/engines.py`), per-provider context budgeting
  (`agent_core/llm/context_budget.py`), model residency on Lemonade
  (`context_length`/`ensure_model_loaded`/`unload_model`), and device-aware
  parallel dispatch (`run_parallel(provider_overrides=..., warm=...)`,
  `ParallelResult.device`, `multillm --engines npu,igpu [--warm]`).  NPU Jev
  offload works out of the box (`model jev lemonade/<small-FLM>` → vote
  mechanism).  Tests: `tests/test_engines.py`, `tests/test_context_budget.py`,
  `tests/test_parallel_engines.py`, `tests/test_lemonade_provider.py`.
  Fix (2026-09-27): `build_provider` with a multi-provider chain now adds a
  SYNTHETIC FRONT ENTRY when the active model routes to a provider the chain
  does not list (e.g. a `lemonade/…` model with the default cloud-only chain).
  Before, the model was silently dropped and the chain's first entry answered —
  `multillm` ran `opencode-go/deepseek` instead of the NPU for a lemonade model,
  because only `model lemonade/…` (which passes `provider_override`) had
  reached Lemonade.  Now the NPU is tried first, the chain stays as fallback.
- **#080 — collision guard distinguishes pins from producers (DONE, 2026-09-27)**:
  `harnessfix/repairs/collisions.py` reported every test-suite occurrence of a
  repair-affected fragment, including tests that merely *produce* it.  With the
  accepted `tool-interface-error-detail` repair already in the tree, the two
  executor doubles in `tests/test_tool_loop_nlp.py` (`return "Tool error: boom"`)
  made every loop iteration end `skipped_test_collision` — the loop deadlocked
  reporting a collision the file's real assertion no longer had (it pins the NEW
  `"Tool error (<ExcType>): "` form).  The guard now groups lines into logical
  statements (`_logical_statements`, bracket-depth, so a wrapped `assert (` …
  `) in out` stays ONE statement) and reports a hit only when the statement
  PINS the fragment (`_statement_pins`: no `return`/`yield`/assignment, and an
  `assert`/comparison/`in`/`.startswith(`/`.count(` marker).  Classification errs
  toward MISSING a pin — a missed pin costs one gate run (the test gate reverts
  the repair), a false collision blocks the repair forever.  Verified: 0
  non-guard pins for all three catalog fragments, `test_tool_loop_nlp.py` clean,
  real pins still caught.  Tests: `tests/test_harnessfix_collisions.py` (12).

## Git / remote auth (non-interactive)
`git push`/`ls-remote` must NOT prompt for credentials (no human at the keyboard).
The token is never written into `.git/config` or the remote URL.

Repo-scope `credential.helper` is an ORDERED list, tried top to bottom. The order
matters, and getting it wrong is what broke pushes:

1. `manager` — Git Credential Manager, first. It holds the working credential in
   the OS store and resolves it non-interactively.
2. `!D:/Dev/Agent1/scripts/git_credential_helper.cmd` — fallback only. It reads
   `GITHUB_TOKEN` from the gitignored `.env`.

Also set: `credential.https://github.com.username=holgerkpedersen`,
`credential.interactive=never`.

`.git/config` is machine-local, so a fresh clone does NOT inherit this order.
Re-apply it once per clone:

```bash
python scripts/setup_git_auth.py           # write the config (idempotent)
python scripts/setup_git_auth.py --check    # verify only; exit 1 when wrong
```

`scripts/setup_git_auth.py` clears the helper list before re-adding it, so a
stray empty entry cannot clear `manager` again. `tests/test_setup_git_auth.py`
drives it against real throwaway `git init` repos, so the ORDER is pinned by a
failing test, not by this paragraph.

### Why `manager` must come first
Windows Credential Manager holds TWO accounts for `https://github.com`
(`holgerkpedersen`, and a stale `1609665`). With several accounts GCM prompts the
user to pick one, so it fails under `credential.interactive=never` unless the
username is pinned. Pinning the username removes the prompt.

The `.env` `GITHUB_TOKEN` is a separate, weaker credential. When it is expired or
revoked, GitHub answers `HTTP 401 {"message": "Bad credentials"}`. That is a dead
token, NOT a helper bug — do not rewrite the helper to chase it.

### Diagnose a failed push
- `git config --local --get-all credential.helper` — check order; an empty entry
  CLEARS all earlier helpers, and ordering below `manager` disables it.
- `git ls-remote --heads origin master` — non-mutating auth check.
- `python -c "..."` a `GET https://api.github.com/user` with the token to tell a
  dead token (401) from a wiring fault. Never print the token itself.
- `GCM_TRACE=1 GCM_INTERACTIVE=never` shows which accounts the store holds.
