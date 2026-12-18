# Overview of Proposed Plans That Are Not Executed

_Generated from a read-only survey of `.docs/` on 2026-12-10._
_Claims re-verified against the source on 2026-12-18._

## 1. How the count was made

Every plan-mode turn writes `.docs/<timestamp>/plan_proposed.md`.
A plan that runs moves to another file name in the same folder:
`plan_executing.md`, `plan_executed*.md`, `plan_obsolete.md` or
`plan_execution_report.md`.

Survey result:

| Measure | Count |
|---|---|
| Plan folders in `.docs/` | 186 |
| Folders with `plan_proposed.md` | 116 |
| Folders with `plan_proposed.md` **and** an execution record | 0 |
| Folders with an execution record only | 12 |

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
| 1 | Safety net for every plan-mode turn | `.docs/2026-08-30_18-06-16` — first-class `propose` mode | `agent_core/modes.py` has only `MODE_BUILD` and `MODE_PLAN`. `propose` is a command in `agent_core/commands/catalog.py:136`, not a mode. |
| 2 | Parallel sessions can cooperate | open issue `iss-general-kanban_73877d2ffd26406ea6ca0edacd48958e` — inter-session communication | `agent_core/session/` has no messaging module. No `send_to_session` or `inter_session` symbol exists. |
| 3 | Enforces your "local LLM only" rule | `.docs/2026-10-11_18-15-46` — one airtight data-flow boundary | No `egress`, `offline_only` or `allow_network` symbol exists in the source. |
| 4 | Adds a capability that is fully absent | `.docs/2026-10-11_17-57-31` — Gmail OAuth, read-only scope first | No file under `agent_core/` contains `gmail`. Email does not exist today. |
| 5 | Cuts VRAM and context cost per session | `.docs/2026-11-17_09-16-59` — centroid KV-cache indexer for sessions | `agent_core/session/kv_cache_indexer.py` does not exist. |
| 6 | Reduces the largest source files | No plan exists — see section 4 | `agent_core/commands/implement_cmd.py` is 210 KB. `fix_cmd.py` is 164 KB. `tool_loop.py` is 162 KB. |

### 2.1 First-class `propose` mode

The plan makes the agent emit a reviewed diff bundle and never write files.
This gives every plan-mode turn a safe path to a change.

Reason for the rank: the command half already exists
(`agent_core/commands/propose_cmd.py`, 47 lines, and the `propose` entry in
the command catalog). Only the mode half is missing. The effort is small
against the safety gain.

### 2.2 Inter-session communication

The session package already isolates state in `.sessions/<id>/` and locks a
session (`agent_core/session/lock.py`, `store.py`, `context.py`). It has no
channel between sessions. Several open plan files and one open issue ask
for this channel (`.docs/2026-08-29_18-46-17`,
`.docs/2026-11-03_22-59-26`).

### 2.3 Local-only data-flow boundary

You set the rule "local LLM only". The plan makes that rule one boundary in
the code. Today no symbol enforces it, so the rule depends on each call site.
This is the cheapest item on the list and it protects a rule you already
declared.

### 2.4 Gmail, read-only OAuth first

Email is not present in the workspace at all. The plan keeps the scope
read-only and terminal-first, with no auto-send. Treat it as new work, not
as a repair.

### 2.5 Centroid KV-cache indexing per session

The plan adds `agent_core/session/kv_cache_indexer.py` and stores compressed
context in `.sessions/<id>/kv_cache.db`. The research base is in
`.docs/2026-11-17_09-09-40`, `09-13-33` and `09-14-44`. This item has the
highest effort and the least certain payoff, so keep it last.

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

Partially covered:

| Plan | What exists | What is missing |
|---|---|---|
| `2026-08-30_18-06-16` `propose` | command | mode |
| `2026-09-27_21-11-46` NeuroLink habits loop | `agent_core/habits.py` rule layer | no trained model; no `pkl`, no `sklearn` |
| `2026-10-07_14-39-09` Kanban to `.issues.json` sync | `harnessfix/kanban_bridge.py` (63 KB) with `read_queue`, `process_inbound` | confirm the remaining steps before a new run |

Plans for other workspaces. Do not run them here:
`2026-11-01_17-15-06` and `2026-08-29_18-46-17` target
`C:/Dev/Kanban`. `2026-10-12_23-48-10` targets `C:/Dev/POP3`.
`2026-09-29_23-47-04` targets `C:/Dev/Hangman`.
`2026-08-30_19-08-04` targets `D:/Dev/MindCraft`, which is not on disk.

## 4. Beneficial work that has no plan yet

No `plan_proposed.md` covers these items:

1. Split the files above 100 KB. Six files pass the limit:
   `implement_cmd.py` (210 KB), `fix_cmd.py` (164 KB), `tool_loop.py`
   (162 KB), `tests/test_tool_loop_nlp.py` (134 KB),
   `tests/test_optimize_cmd.py` (118 KB) and `optimize_cmd.py` (117 KB).
   `model_cmd.py` is 99.5 KB, so it is below the limit.
   No test or gate measures file size today.
2. Open issue `iss-general-kanban_1128d74b6e714a69a68265f8f0c663da` —
   "Make a clone of Github, Gitserver". The issue has a
   `suggested_approach` and no plan.
3. Open issue `iss-general-kanban_card_123` — "Test Issue from Kanban". Its
   evidence is a placeholder, so do not start it.

## 5. Backlog outside `.docs/`

`.decisions.json` holds 491 decisions. 466 of them have
`resolved_by: null`. Status split: 429 `active`, 24 `superseded`,
38 `void`. This is a second, larger backlog. The plan files cover only part
of it.
