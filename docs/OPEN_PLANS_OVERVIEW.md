# Overview of Proposed Plans That Are Not Executed

_Generated from a read-only survey of `.docs/` on 2026-12-10._
_Claims re-verified against the source on 2026-12-18, then again on 2026-12-26._
_The 2026-12-26 pass corrected the counts in sections 1, 5 and 6, the file
size of `tool_loop.py`, and moved one plan to the covered list (section 3)._
_The 2026-12-29 pass re-ranked section 2 after two plans shipped: the
`propose` mode (row 1 of the old ranking) and the inter-session mailbox
storage half are now in section 3. Row numbers below moved up by one, so
cross references to section 2 rows were updated. `send_to_session` stays open
as the tool half of the mailbox (section 2.1)._

## 1. How the count was made

Every plan-mode turn writes `.docs/<timestamp>/plan_proposed.md`.
A plan that runs moves to another file name in the same folder:
`plan_executing.md`, `plan_executed*.md`, `plan_obsolete.md` or
`plan_execution_report.md`.

Survey result:

| Measure | Count |
|---|---|
| Plan folders in `.docs/` | 186 timestamped, plus `.docs/freemind/` (9 mind-map files, no plan) |
| Folders with `plan_proposed.md` | 116 |
| Folders with `plan_proposed.md` **and** an execution record | 0 |
| Folders with an execution record only | 13 |
| Folders with neither | 57 |

The newest executed folder is `2026-12-24_09-18-48`.

The two groups do not overlap. So all 116 `plan_proposed.md` files are
candidates. But "not executed by the executor" does not mean "the feature
is absent". Many plans were applied by hand. Section 3 lists the plans
that the code already covers.

To list the candidates again:

```powershell
Get-ChildItem .docs -Recurse -Filter plan_proposed.md | Select-Object FullName
```

## 2. The most beneficial un-executed plans

Ranked by leverage, then by risk reduction. Every "still open" claim below
was checked against the current source, not against the plan text.

| # | Benefit | Plan | Evidence that it is still open |
|---|---|---|---|
| 1 | Enforces your "local LLM only" rule | `.docs/2026-10-11_18-15-46` — one airtight data-flow boundary | No `egress`, `offline_only` or `allow_network` symbol exists in the source. |
| 2 | Adds a capability that is fully absent | `.docs/2026-10-11_17-57-31` — Gmail OAuth, read-only scope first | No file under `agent_core/` contains `gmail`. Email does not exist today. |
| 3 | Cuts VRAM and context cost per session | `.docs/2026-11-17_09-16-59` — centroid KV-cache indexer for sessions | `agent_core/session/kv_cache_indexer.py` does not exist. |
| 4 | Reduces the largest source files | No plan exists — see section 4 | `agent_core/commands/implement_cmd.py` is 210 KB. `fix_cmd.py` is 164 KB. `tests/test_tool_loop_nlp.py` is 134 KB. |
| 5 | Turns recorded experience into better prompts | `.docs/2026-09-10_12-21-45` — closing the memory loop | No code in `agent_core/` calls `search_experiences`, `list_experiences` or `get_experience`. The tools do exist in `mcp_servers/memory.py` and are exposed to the LLM through `mcp.json` (`memory`, `expose_to_llm: true`). `agent_core/memory/evolution.py` and `agent_core/memory/recorder.py` do not exist. |
| 6 | Expose the session mailbox to the running agent | open issue `iss-general-kanban_73877d2ffd26406ea6ca0edacd48958e` — inter-session communication | The mailbox exists (section 3), but `send_to_session` is in neither `NLP_TOOL_NAMES` (`agent_core/tool_schemas.py`) nor `_nlp_tool_handlers` (`agent_core/handlers/nlp_tools.py:580`), so the live agent cannot call it. `register_tools` (`agent_core/session/messaging.py:536`) has no production caller. |

**Implementation status (2026-12-29):** T1 (`MODE_PROPOSE` in `agent_core/modes.py`), T2 (`send_to_session` in `agent_core/session/messaging.py`) and T7 (per-provider catalog split in `agent_core/commands/model_cmd_catalog.py` plus `tests/test_model_cmd_catalog.py`) are implemented. T3-T6 (egress policy, Gmail read-only OAuth, KV-cache indexer, memory evolution) remain open.

### 2.1 Inter-session communication (the remaining half)

The storage half shipped on 2026-12-29: the append-only mailbox in
`agent_core/session/messaging.py` (`send`, `list_inbox`, `mark_read`,
`broadcast`, `send_to_session`) with 48 tests. What is still open is the
wiring: the tool is registered only on the legacy `tool_router`
(`agent_core/session/messaging.py:536`), which the conversational loop never
calls. Until it enters `NLP_TOOL_SCHEMAS` / `NLP_TOOL_NAMES` and
`_nlp_tool_handlers`, a running session cannot message another one.

### 2.2 Local-only data-flow boundary

You set the rule "local LLM only". The plan makes that rule one boundary in
the code. Today no symbol enforces it, so the rule depends on each call site.
This is the cheapest item on the list and it protects a rule you already
declared.

### 2.3 Gmail, read-only OAuth first

Email is not present in the workspace at all. The plan keeps the scope
read-only and terminal-first, with no auto-send. Treat it as new work, not
as a repair.

### 2.4 Centroid KV-cache indexing per session

The plan adds `agent_core/session/kv_cache_indexer.py` and stores compressed
context in `.sessions/<id>/kv_cache.db`. The research base is in
`.docs/2026-11-17_09-09-40`, `09-13-33` and `09-14-44`. This item has the
highest effort and the least certain payoff, so keep it last.

### 2.5 Closing the memory loop

The plan has two halves. Check each half before you start.

| Half | State |
|---|---|
| Write: record one `experiences` row per LLM decision | Done. `tests/test_experience_recording.py` pins `_record_llm_experience` and the `chat_turn` row. Weights persist through `agent_core/llm/learning.py` (`save_weights`). |
| Read: consult those rows while the agent decides | Partly open. No `agent_core/` code calls `search_experiences`, `list_experiences` or `get_experience`. The tools are reachable only as MCP tools from `mcp_servers/memory.py` (`memory` server, `expose_to_llm: true` in `mcp.json`), so the agent can call them but nothing in the prompt path reads them on its own. |

So the remaining work is the read side: a retrieval step in the prompt path,
plus the periodic evolution job in `agent_core/memory/evolution.py`.
Do not re-implement the write side.

Related but different: `agent_core/prompts/context_blocks.py:264` already
ranks indexed workspace memories with `semantic_search_memories` and injects
the top-5. That reads `.semantic_memory`, not the SQLite `experiences`
table. It does not close this loop.

## 3. Plans the code already covers — do not re-run

| Plan | Verified by |
|---|---|
| `2026-12-10_19-34-56` chat back link | `static/chat.html:485` has `<a class="back" href="/">Dashboard (home)</a>`. `tests/test_chat_home_link.py` pins it. |
| `2026-11-21_01-31-55` chat streaming + command availability | `agent_core/monitoring/dashboard_api.py:486` serves `/api/chat/stream`. `:126` serves `/api/chat/commands`. `static/chat.html` calls the stream route. |
| `2026-09-19_14-08-04` decision-ledger health audit | `agent_core/commands/decide_cmd.py:482` calls `ledger_health(ws, decisions)`. Line `:483` reads `report["stale"]`. |
| `2026-09-24_00-34-18` remove `_implement_raw.py` | `agent_core/commands/_implement_raw.py` does not exist. |
| `2026-08-29_17-03-55` step-through replay for `reconstruct` | `agent_core/commands/reconstruct_cmd.py` contains both `step` and `replay`. |
| `2026-09-02_16-59-03` external `model_catalog.json` | `model_catalog.json` exists at the repo root. |
| `2026-10-20_15-57-23` and `2026-10-21_16-29-04` `agent.py` refactor | `agent.py` is a 52-line shim, marked refactor step r08. |
| `2026-11-17_09-46-23` semantic-memory loop (writer, index, weighted ranking) | `agent_core/memory/distill.py` (`record_turn`, called from `agent_core/turn_loop.py` in `_finish_turn`), `agent_core/memory/scoring.py:246` (`rank_memories`), wired at `agent_core/prompts/context_blocks.py:280-288`. Pinned by `tests/test_semantic_memory_ledger_writer.py` (11), `tests/test_semantic_search_wiring.py` (12) and `tests/test_memory_decay_and_pruning.py` (6) — 29 passed on 2026-12-26. Commit `0f22fe2`. |
| `2026-08-30_18-06-16` first-class `propose` mode | `agent_core/modes.py` has `MODE_PROPOSE` and `PROPOSE_MODE_TOOLS` (12 tools); `filter_tool_schemas` and `check_tool_allowed` reject every mutating call in that mode; `mode propose` switches to it (`agent_core/commands/mode_cmd.py`). Pinned by `tests/test_propose_mode.py` (46) and `tests/test_mode_resolution.py` (20) — 66 passed on 2026-12-29. |
| `2026-11-03_22-59-26` inter-session mailbox (storage half) | `agent_core/session/messaging.py` — atomic per-message files, exclusive-create sequence tokens, `send`, `list_inbox`, `mark_read`, `broadcast`, `send_to_session`; re-exported from `agent_core/session/__init__.py`. Pinned by `tests/test_session_messaging.py` (48) — 48 passed on 2026-12-29. The agent-side wiring is still open (section 2.2). |

Partially covered:

| Plan | What exists | What is missing |
|---|---|---|
| `2026-11-03_22-59-26` inter-session mailbox (tool half) | the mailbox module and its tool wrapper | `send_to_session` is not in `NLP_TOOL_NAMES` or `_nlp_tool_handlers`, so the live agent cannot call it |
| `2026-09-27_21-11-46` NeuroLink habits loop | `agent_core/habits.py` rule layer | no trained model; no `pkl`, no `sklearn` |
| `2026-10-07_14-39-09` Kanban to `.issues.json` sync | `harnessfix/kanban_bridge.py` (63 KB) with `read_queue`, `process_inbound` | confirm the remaining steps before a new run |

Plans for other workspaces. Do not run them here:
`2026-11-01_17-15-06` and `2026-08-29_18-46-17` target
`C:/Dev/Kanban`. `2026-10-12_23-48-10` targets `C:/Dev/POP3`.
`2026-09-29_23-47-04` targets `C:/Dev/Hangman`.
`2026-08-30_19-08-04` targets `D:/Dev/MindCraft`, which is not on disk.

## 4. Beneficial work that has no plan yet

No `plan_proposed.md` covers these items:

1. Split the Python files above 100 KB. Six Python files exceed the limit:
   `implement_cmd.py` (189555 B, 185.1 KiB, down from 210 KB after the
   error-analysis split into `implement_error_analysis.py`),
   `fix_cmd.py` (168407 B, 164.5 KiB), `tests/test_tool_loop_nlp.py`
   (137451 B, 134.2 KiB), `tests/test_optimize_cmd.py` (121002 B,
   118.2 KiB), `optimize_cmd.py` (120219 B, 117.4 KiB) and
   `tool_loop.py` (113489 B, 110.8 KiB, down from 162 KB after the
   compaction and display module splits).
   `model_cmd.py` is now 91520 B (89.4 KiB) after the per-provider catalog
   split into `agent_core/commands/model_cmd_catalog.py` (12154 B,
   11.9 KiB); its grandfather cap is gone.
   A gate now measures file size: `tests/test_python_file_size_ratchet.py`
   fails on any shipped `.py` over 100 KiB that is not grandfathered, and
   each grandfathered file carries an exact byte cap that may only go DOWN.
   Other files also pass 100 KB, and they are not refactor targets:
   `static/chat.html` (101 KB), the theme CSS (`style.css` 315 KB,
   `remixicon.css` 138 KB, `bootstrap.min.css` 227 KB, which is vendored)
   and the theme fonts (`remixicon.eot` 513 KB, `remixicon.ttf` 513 KB,
   `remixicon.woff` 219 KB, `remixicon.woff2` 159 KB, `Poppins-*.ttf`
   150–155 KB). The size count above excludes `build/`, `dist/` and
   `backups/`: `build/lib/` holds stale copies of the same modules and
   `backups/` holds two copies over 100 KB (`agent.py_20260906_202612.py`
   140 KB, `agent_core_commands_fix_cmd.py_20260906_202612.py` 139 KB).
2. Open issue `iss-general-kanban_1128d74b6e714a69a68265f8f0c663da` —
   "Make a clone of Github, Gitserver". The issue has a
   `suggested_approach` and no plan.
3. Open issue `iss-general-kanban_card_123` — "Test Issue from Kanban". Its
   evidence is a placeholder, so do not start it.

## 5. Backlog outside `.docs/`

`.decisions.json` holds 575 decisions. 550 of them have
`resolved_by: null`. Status split: 509 `active`, 24 `superseded`,
38 `void`, 4 `archived`. This is a second, larger backlog. The plan files
cover only part of it.

## 6. Full triage of all 116 proposed plans

Method: each `plan_proposed.md` was scanned for its most descriptive heading
and for file paths that the plan marks `(new)`. A declared-new file that
exists today means the plan was probably applied by hand. A declared-new
file that is still absent is a candidate open gap.

| Triage result | Plans |
|---|---|
| Other workspace — do not run here | 9 |
| Likely applied (every declared-new file exists) | 9 |
| OPEN: a declared-new file is absent | 6 |
| No code work — an answer, not a plan | 2 |
| No declared-new file — check by hand | 90 |

9 + 9 + 6 + 2 = 26 classified rows. With the 90 "check by hand" rows, the
total is 116.

The 9th "likely applied" row is `2026-11-17_09-46-23`, added on 2026-12-26
after the semantic-memory loop landed in commit `0f22fe2` (see section 3).

Do not read "OPEN" as proof of absent work. Section 6.1 corrects five of the
six OPEN rows after a check against the tree.

### 6.1 Corrections to the OPEN rows

| Plan | Declared-new file | Verified state |
|---|---|---|
| `2026-08-27_21-35-47` | `tests/conftest.py` | Covered. The repo has `conftest.py` at the root, not under `tests/`. |
| `2026-09-02_00-36-31` | `tests/test_prompt_cache_stats.py` | Covered. Hit-rate code is in `agent_core/llm/prompt_cache.py:39-44` and `metrics_tracker.py:29-82`. `tests/test_llm_prompt_cache.py` pins it. |
| `2026-09-03_18-53-30` | `tests/test_pricing.py` | Covered. `agent_core/llm/pricing.py` exists, plus `tests/test_llm_pricing.py` and `tests/test_pricing_discovery.py`. |
| `2026-09-14_23-42-46` | `tests/test_skills.py` | Covered. `agent_core/skills.py` exists, plus `tests/test_skills_characterization.py`, `test_vendored_skills.py` and `test_skill_hint_matching.py`. |
| `2026-08-27_14-45-49` | `agent_core/llm/openai_compat.py` | Avoid. No such module, and the plan predates the current provider layout. OpenAI-compatible HTTP lives in `provider.py`, `lmstudio.py` and `openrouter_provider.py`. |
| `2026-09-10_12-21-45` | `agent_core/memory/evolution.py` | Real gap. See row 5 of section 2. |

Also covered, though no declared-new file was named:

| Plan | Verified state |
|---|---|
| `2026-09-18_13-03-51` memory attribution | `agent_core/memory/attribution.py` exists and is imported at `agent_core/commands/memory_cmd.py:31` and `agent_core/memory/persistence.py:466`. The test is `tests/test_llm_decision_attribution.py`, not `tests/test_memory_attribution.py`. |

### 6.2 Absent symbols, re-verified

Searched in `agent_core/`, `harnessfix/` and `static/` on 2026-12-29:

| Symbol | Hits | Consequence |
|---|---|---|
| `MODE_PROPOSE` | 7 (`agent_core/agent.py` 4, `agent_core/modes.py` 3) | Present since 2026-12-29 — the `propose` mode plan is covered (section 3). |
| `egress`, `offline_only`, `allow_network`, `local_only` | 0 | No boundary enforces the local-LLM rule (section 2.2). |
| `send_to_session` | 13, all in `agent_core/session/messaging.py` | The mailbox exists, but none of the hits is in `agent_core/tool_schemas.py`, `agent_core/handlers/nlp_tools.py` or `agent_core/agent.py`, so the live agent cannot call it (section 2.1). |

### 6.3 The full list

| Plan folder | Topic from the plan | Status check |
|---|---|---|
| `2026-08-12_12-00-00` | Steering Plan (2026-08-12) | check by hand |
| `2026-08-25_13-16-35` | Plan to Create Subagents | check by hand |
| `2026-08-25_18-25-35` | Implementation plan (for mode build) | check by hand |
| `2026-08-26_00-17-57` | Final answer to the original question | check by hand |
| `2026-08-26_16-27-12` | LLM failover — ordered provider list + FailoverProvider wrapper | check by hand |
| `2026-08-26_20-08-30` | Implementation Plan: LLM Failover (decision #013) | likely applied |
| `2026-08-27_11-45-52` | Explicit provider choice when selecting a model | check by hand |
| `2026-08-27_14-45-49` | Plan (Approach A — proper new provider) | OPEN: absent agent_core/llm/openai_compat.py, tests/test_openai_compat_provider.py |
| `2026-08-27_15-09-42` | Plan: Expose llama.cpp models to Agent1 | likely applied |
| `2026-08-27_21-35-47` | Track 5 — CI / Test Hardening: real-llama-server integrati | OPEN: absent tests/conftest.py |
| `2026-08-29_15-03-01` | Edit 1 — agent_core/llm/tool_loop.py: add asyncio import | check by hand |
| `2026-08-29_16-12-33` | harnessfix episode corpus (episodes.py, retrieval.py) and prompt wiring | likely applied |
| `2026-08-29_16-22-00` | Corrected strategy (the fixes) | likely applied |
| `2026-08-29_17-03-55` | Plan: Step-through replay for reconstruct (time-travel aud | check by hand |
| `2026-08-29_18-11-50` | Implementation plan (closes #13, completes the #14 handoff | check by hand |
| `2026-08-29_18-46-17` | Plan — Multi-board support (any-folder file picker) | check by hand |
| `2026-08-29_19-03-45` | Multi-board refactor (store, registry, /api/boards) — blocked, no build turn | check by hand |
| `2026-08-29_21-26-38` | Implementation plan (read-only — for your approval) | check by hand |
| `2026-08-29_23-46-34` | Final plan: Surface prompt-cache hit % per command in the  | check by hand |
| `2026-08-30_00-17-19` | Plan — free port 8080 and let agent.py --dashboard work | check by hand |
| `2026-08-30_18-06-16` | PLAN: First-class propose mode — agent emits a reviewed di | check by hand |
| `2026-08-30_18-57-42` | MindCraft clone — implementation plan (ready to apply) | other workspace |
| `2026-08-30_19-08-04` | MindCraft clone — implementation plan for D:\Dev\MindCraft | other workspace |
| `2026-08-31_11-54-18` | Implementation plan (file-by-file) | likely applied |
| `2026-08-31_12-11-03` | File-by-file implementation plan | likely applied |
| `2026-08-31_12-30-19` | File-by-file implementation plan | likely applied |
| `2026-08-31_15-22-02` | Final implementation plan (apply in mode build) | check by hand |
| `2026-08-31_19-25-22` | 0. Environment / bootstrap | check by hand |
| `2026-09-01_12-08-12` | Implementation Plan: Prompt-cache hit-rate panel in the pe | check by hand |
| `2026-09-01_12-19-24` | PLAN (read-only) mode | check by hand |
| `2026-09-01_16-53-34` | Plan: Fix conftest revert to not break stuck_repeat tests | check by hand |
| `2026-09-01_20-24-06` | Hardcoded model names to .env settings (hy3-free fallback list) | check by hand |
| `2026-09-01_20-46-35` | Hardcoded model names survey — 4 names, 5 deepseek-v4-flash sites | check by hand |
| `2026-09-02_00-03-39` | Context compaction (decision #B-5-compact applied to LLMAg | check by hand |
| `2026-09-02_00-31-05` | Pre-read on provider cache-hit metrics (truncated turn, no plan) | check by hand |
| `2026-09-02_00-36-31` | Research Findings & Implementation Plan: Prompt Cache Hit- | OPEN: absent tests/test_prompt_cache_stats.py |
| `2026-09-02_16-59-03` | Plan: Replace Hardcoded KNOWN_MODELS with External model_c | check by hand |
| `2026-09-03_13-08-04` | Plan: Add get_current_datetime Tool | check by hand |
| `2026-09-03_13-09-19` | No clock access — follow-up to the get_current_datetime plan | check by hand |
| `2026-09-03_13-20-01` | Plan: Make get_current_datetime a first-class, user-friend | check by hand |
| `2026-09-03_13-48-43` | everything is already in the correct state | check by hand |
| `2026-09-03_15-16-08` | Plan: 10 Changes to Improve harnessfix Repair System | check by hand |
| `2026-09-03_18-30-49` | Plan: Cost-Aware Failover + Test Mocking Cleanup | check by hand |
| `2026-09-03_18-53-30` | Plan: discover & store cloud LLM prices (read-only researc | OPEN: absent tests/test_pricing.py |
| `2026-09-06_11-41-49` | Shell confirmation: cmd.exe on Windows (no plan content) | check by hand |
| `2026-09-06_11-44-36` | Svaret: Jeg opdager det ikke selv — det står i mine instru | check by hand |
| `2026-09-06_11-53-43` | Fix (1 fil: tests/unit/test_llm_metrics.py) | check by hand |
| `2026-09-06_15-18-10` | Open Plans (from .decisions.json — all marked "resolved_by | check by hand |
| `2026-09-06_19-11-52` | Decision 028 read-only tool fan-out, verified complete (7/7 tests) | check by hand |
| `2026-09-08_10-26-17` | 1. Implement New NLP Tools in agent.py | check by hand |
| `2026-09-09_23-47-05` | Plan: Simple MCP Calculator Server | check by hand |
| `2026-09-10_11-37-34` | Plan: No action needed | check by hand |
| `2026-09-10_12-21-45` | Plan: Closing the Memory Loop | OPEN: absent agent_core/memory/evolution.py |
| `2026-09-13_14-11-53` | Create separate tracks: track 0 = metadata, track 1 = RH,  | check by hand |
| `2026-09-14_23-42-46` | Skills for Agent1 — analysis & implementation plan | OPEN: absent tests/test_skills.py |
| `2026-09-17_11-08-12` | Implementation Plan: Philips Hue Integration | check by hand |
| `2026-09-17_11-36-52` | Implementation Plan: hue_control NLP Tool | check by hand |
| `2026-09-18_13-03-51` | PLAN: Enhance Memory Collection with LLM Decision Attribut | check by hand |
| `2026-09-18_16-15-11` | Review of shipped increment + loop-result tuple contract | check by hand |
| `2026-09-19_12-58-48` | Implementation Plan: decide list Enhancement with Filterin | check by hand |
| `2026-09-19_14-08-04` | Implementation Plan: Decision-Ledger Health & Staleness Au | check by hand |
| `2026-09-20_09-59-05` | Plan: Integrating TypeSafe Jev into Agent1 | check by hand |
| `2026-09-20_10-04-30` | No such thing as "Jev AI" — typo or private product | check by hand |
| `2026-09-20_10-05-09` | "Jev AI" does not exist | check by hand |
| `2026-09-20_10-05-53` | 8 different web searches | check by hand |
| `2026-09-20_23-10-25` | Implementation plan (ready to execute, file by file) | check by hand |
| `2026-09-23_13-45-40` | Research complete — here is the implementation plan (read- | check by hand |
| `2026-09-24_00-34-18` | Plan: Remove the dead module agent_core/commands/_implemen | check by hand |
| `2026-09-24_01-12-32` | 1. Deep Dive into NanoJev Architecture | check by hand |
| `2026-09-24_20-38-33` | Workspace context re-established, no plan (project overview) | check by hand |
| `2026-09-26_14-34-51` | Decision-Making Optimization Implementation Plan | likely applied |
| `2026-09-27_20-18-55` | 1. Identify where preferences should live | check by hand |
| `2026-09-27_20-36-59` | 1. Define what “habits” we want to learn | check by hand |
| `2026-09-27_21-11-46` | 1. Core Architecture: The "NeuroLink" Stack | check by hand |
| `2026-09-29_22-36-23` | Hangman: scoreboard inside the game-over overlay | other workspace |
| `2026-09-29_23-47-04` | Plan: per-position letter scoring in C:\Dev\Hangman | other workspace |
| `2026-10-07_14-39-09` | Integration Plan: Kanban ↔ Agent1 .issues.json Sync | other workspace |
| `2026-10-08_18-28-23` | Kanban sync is half-wired — make Agent1 drain inbound | check by hand |
| `2026-10-08_23-06-59` | Kanban sync: per-board sync toggle plus inbound/outbound gating | other workspace |
| `2026-10-11_17-05-41` | Ground truth in this repo (verified this turn) | check by hand |
| `2026-10-11_17-24-45` | Direct answer: how Agent1 attends urgent emails | check by hand |
| `2026-10-11_17-57-31` | The decision: Gmail OAuth, read-only scope first | check by hand |
| `2026-10-11_18-15-46` | Your new rule, made concrete: "local LLM only" = one airti | check by hand |
| `2026-10-11_23-22-10` | My recommendation: yes to App + Integrator, with three ref | check by hand |
| `2026-10-11_23-57-28` | In Agent1 specifically | check by hand |
| `2026-10-12_23-48-10` | Plan: Python 3.12+ POP3 service in C:\Dev\POP3 | other workspace |
| `2026-10-19_20-52-09` | Final report — "do the full tests tool" (plan mode) | check by hand |
| `2026-10-20_15-57-23` | Final plan — next steps for the agent.py → agent_core/ ref | check by hand |
| `2026-10-21_14-28-47` | What DeepInfer actually is (verified via web_search; treat | check by hand |
| `2026-10-21_16-29-04` | Research summary (current repo state) | check by hand |
| `2026-10-22_16-29-04` | Supermemory evaluated against the existing memory subsystem | check by hand |
| `2026-10-29_11-42-45` | Plan (implementation phase) | check by hand |
| `2026-10-31_16-53-10` | r09 cleanup state (deliberation failed — LM Studio unreachable) | check by hand |
| `2026-10-31_18-58-58` | Plan: reproduce plan_proposed.md (fix the broken enumerati | check by hand |
| `2026-11-01_17-15-06` | Verified current state | check by hand |
| `2026-11-03_22-59-26` | Plan-mode deliverable | check by hand |
| `2026-11-17_08-59-23` | Board JSON true/True fix, plus JSON-snapshot context idea | other workspace |
| `2026-11-17_09-02-16` | Fixed "is_reserved": true → "is_reserved": True in the fil | other workspace |
| `2026-11-17_09-04-31` | Session storage architecture findings (store.py, models.py) | check by hand |
| `2026-11-17_09-09-40` | Context indexing: KV-cache pruning versus centroid retrieval | check by hand |
| `2026-11-17_09-13-33` | Centroid KV-cache indexing chosen — add context_indexer.py | check by hand |
| `2026-11-17_09-14-44` | Centroid KV indexing with arXiv sources — context_indexer.py | check by hand |
| `2026-11-17_09-16-59` | Per-session kv_cache.db indexer (final revision of the set) | check by hand |
| `2026-11-17_09-23-11` | Empty output — task completed, no plan text | check by hand |
| `2026-11-17_09-46-23` | Next steps (in order, after switching to build mode) | likely applied — see section 3 (semantic-memory loop, `0f22fe2`) |
| `2026-11-21_01-31-55` | Plan: Dashboard chat streaming and command availability | check by hand |
| `2026-11-24_00-04-31` | What I can confirm from the files | check by hand |
| `2026-11-24_00-10-42` | Ctrl-F5 chat clear: no key binding, overlay already no-store | check by hand |
| `2026-11-24_00-27-33` | Plan: Ctrl-F5 clearing the dashboard chat | check by hand |
| `2026-11-24_00-39-03` | Answer only, no plan: 12-hour clock (a.m./p.m., 0:36 → 12:36 a.m.) | no code work |
| `2026-11-24_00-39-35` | Answer only, no plan: 12-hour clock (midnight/noon, 0:00 → midnight) | no code work |
| `2026-11-24_11-53-50` | Chat prompt-recall gap — Ctrl+Up only, no history arrows | check by hand |
| `2026-11-24_12-07-28` | Failures and open issues | check by hand |
| `2026-11-25_16-33-02` | Commit-readiness check; diff tool compared the wrong file | check by hand |
| `2026-11-25_18-06-39` | What I could verify read-only | check by hand |
| `2026-12-10_19-34-56` | What I found (verified from reads) | check by hand |
