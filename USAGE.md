# Agent1 — User Manual

Run: `python agent.py`

| Command                      | Purpose                             |
| ---------------------------- | ----------------------------------- |
| `read <path>`                | Read a file                         |
| `write <path> <text>`        | Write content to a file             |
| `search <text>`              | Search files for a string           |
| `analyze <target>`           | AI analysis of code                 |
| `plan <analysis> <plan>`     | Generate coding plan                |
| `entities <analysis> <plan>` | Extract shared entities             |
| `taskplan <analysis> <plan>` | Generate task list                  |
| `workflow <target>`          | Full pipeline (analyze → implement) |
| `implement <taskplan>`       | Implement files from task plan      |
| `fix <traceback>`            | Auto-fix from error traceback       |
| `fix <file> --desc "..."`    | Describe an issue, LLM fixes it     |
| `model <name>`               | Switch LLM model                    |
| `model list`                 | List available models               |
| `models`                     | List models per provider and pick one (same catalogue as `model list`; the dashboard renders it) |
| `display [mode]`             | Show/set output verbosity (see below) |
| `clear`                      | View and clear memory               |
| `cleanup`                    | Find orphaned files                 |
| `optimize <file>`            | Find speed/memory/quality issues    |
| `perf`                       | Command performance dashboard       |
| `speculate "question"`       | Speculative branches, judge-scored, COMMIT/REFUSE |
| `session <subcommand>`       | Manage isolated chat sessions       |
| `quit` / `exit` / `q`        | Exit the REPL                       |

Any text not matching a command is sent to the LLM as **natural language** with full conversation history. The conversation **persists across sessions** in `chat_history.json` (project root, git-ignored), so a new REPL run continues where the last one left off — use `clear` to reset it.

### Line editing, recall and TAB completion

The prompt uses the standard `readline` module, so the usual keys work:

| Key       | Effect                                                    |
| --------- | --------------------------------------------------------- |
| Up / Down | Recall the previous / next typed line                     |
| Left/Right| Move the cursor inside the line                           |
| `Ctrl+A` / `Ctrl+E` | Jump to the start / end of the line              |
| `Ctrl+R`  | Reverse-search the recall history                         |
| TAB       | Complete a command name (first word) or a path (arguments) |

TAB completion works in two positions: as the **first word** it completes the
command names, and as an **argument** it completes workspace paths relative to
the workspace root — `read agent_core/li` completes to
`read agent_core/line_editing.py`. A directory keeps the word open with a
separator so a second TAB descends into it; files end the word with a space.
Dotfiles are offered only when the prefix starts with a dot.

Recall history is stored in `<workspace>/.agent_history` (git-ignored, capped at
1000 entries). On Windows `readline` is normally missing, so the REPL degrades
to plain `input()`: no arrow keys, no TAB completion, but everything else keeps
working.

### Named sessions

A session isolates conversation history, agent memory, turn log, model/provider
choice and session mode. The repository files the agent reads and writes
(`.decisions.json`, `.issues.json`, reports, source) stay shared: two sessions on
the same workspace see the same code, and a write in one is immediately visible
to the other (last write wins; Agent1 prints a warning when another live session
shares the workspace).

```
python agent.py --session feature-auth      # start or resume a named session
python agent.py --new-session feature-auth  # create it explicitly (fails if it exists)
python agent.py --list-sessions             # list known sessions and live peers
python agent.py --session other             # switch at startup

> session                    show the active session
> session new scratch        create and switch to a new session
> session use feature-auth   save the current session and switch to it
> session peers              show other live Agent1 processes on this workspace
> session rename old new     rename a non-active session
> session delete scratch     delete a non-active, unlocked session
```

The legacy repo-root `chat_history.json`, `agent_memory.json` and
`turn_log.jsonl` are the `default` session, so existing installations need no
migration. Named sessions live under `.sessions/<id>/` (git-ignored). A named
session remembers its own model and provider in its `session.json`; `default`
keeps the historical global `model.json` / `.env` behavior. `clear` only clears
the active session. The `session` command is read-only in plan mode except for
`list`, `current`, `info` and `peers`. A session holds an exclusive lock, so
the same session cannot be opened by two processes at once.

### Session-scoped workspace grants (strict mode)

Under `AGENT_RUN_SANDBOX=strict` every shell segment must start with an
allow-listed binary. That governs *which program* runs, and it used to say
nothing about *where* it runs — so `python -m pytest C:\Dev\Kanban\tests` was
accepted while `cd C:\Dev\Kanban` was refused with a message about binaries
that never named the real problem. Strict mode now also checks the workspace:

```
> run python -m pytest C:\Dev\Kanban\tests
  [refused] that command reaches outside the working root (C:\Dev\Agent1).
            To allow it for the current session, run:
              workspace grant C:\Dev\Kanban

> workspace grant C:\Dev\Kanban     # the human types this, once
> workspace grants                  # what is in force right now
> workspace revoke C:\Dev\Kanban    # withdraw it again
```

The grant list is stored in `.sessions/<id>/workspace_grants.json`, so a grant
dies with the session that made it — never with the process, never with the
repository. Only the `workspace` command writes it: no tool exposes REPL
commands, so nothing the model emits can widen its own scope, and every refusal
carries the exact command to run. The prompt lists the grants in force, so the
model asks once instead of on every call. If the grant file is missing or
corrupt, the check fails **closed** to "no grants"; a broken internal path in
the check itself fails **open** so a bug cannot wedge the `run` tool.

The agent uses **native tool calling** — it receives schemas for `search`, `read`, `list_files`, `write`, `edit`, `run`, `git`, `diff`, `tests`, `fix`, and `analyze`, and must call a tool to act:

```
> Make a brainstorm on this repo
  [tool] list_files(path=.)
  [result] ...
  [tool] read(path=README.md)
  [result] ...
  [tool] read(path=agent_core/commands)
  [result] ...
Agent1 is a Python AI agent framework with 14 commands...

> What safety guards does implement use?
  [tool] read(path=agent_core/commands/implement_cmd.py)
  [result] ...
The implement command guards against stdlib shadowing, class-name
collisions, and unwired modules (see implement_cmd.py).
```

- **Actions, not descriptions**: the model cannot answer "I'll read the file..." without actually calling the tool — the API forces a structured tool call or a text answer.
- **Visible execution**: every call is printed as `[tool] name(args)` with its result `[result] ...`.
- **Verified writes**: `write`/`edit` append a `py_compile` verification summary so the model reports verified changes.
- **Error recovery**: a failed tool returns its error to the model, which can retry differently.
- **Tool schemas live in `agent_core/tool_schemas.py`** — the exact set the dispatcher can execute (`NLP_TOOL_NAMES`).

---

## Display modes — seeing what the LLM is trying to do

By default you see each call as `[tool] name(args)` *after* the model decided
it. That tells you **what** happened, not **why**. Use `display` to change how
much of the model's intent is shown:

```
> display                 show the current mode
> display normal          opencode-style chat: thoughts, actions and evidence only
> display intent          the model's intent + planned calls, before they run
> display clean           one reason line per call, summarized results
> display verbose         every call + full result (default)
> display quiet           no tool lines; the model narrates a plan + summary
```

The choice is written to `AGENT_DISPLAY_MODE` in `.env`, so it survives a REPL
restart. You can also set that variable by hand (see `.env.example`).

### `normal` — the chat transcript (thoughts + evidence, no tool noise)

`normal` is the mode to leave on while you work. It reads like an opencode
chat: a short thinking note per round, the round's actions in plain words, and
one evidence line per result. Tool names, argument dumps and raw output never
reach the screen:

```
> Why does display clean lose the previous proof?

  I need to see how CLEAN derives its reason line and where the previous
  result is captured. Reading the loop and the config enum.
    · reading agent_core/llm/tool_loop.py from line 1400
    · searching for "prev_proof"

    ✓ agent_core/llm/tool_loop.py — 260 lines, more available
    ✓ "prev_proof" — 4 match(es) in 1 file(s); first agent_core/llm/tool_loop.py:1415: prev_proof = prev_result

  The captured value was overwritten after the call ran, so the reason line
  cited the new result instead of the earlier proof. `display clean` now
  captures it before execution.
```

What the mode shows:

| Row | What it tells you |
| --- | --------------- |
| thinking note | the model's own short narration for this round (what it is checking and why) |
| `· reading …` | the action in plain words — the subject (file/query/command), never a tool name or argument dump |
| `✓ …` | the evidence that action established — line/match counts, first hit location, test summary, syntax check |
| `✗ …` | negative evidence: a missing file, a failed command, a refused run |
| `✓ done · 12.4s · 9 steps · 2 files changed` | the turn footer: duration, executed steps and changed files |

The model still receives every full tool payload — `normal` only changes what
the human sees. A system-prompt suffix asks the model to narrate each round
and to close with a conclusive answer that cites its evidence. Failed/negative
results stay visible (marked `✗`) because "the file does not exist" is proof
too.

### `quiet` — no tool lines, so the model narrates a plan

`quiet` prints no `[tool]`/`[result]` lines at all: during a turn the only
thing you see is the model's own prose. To keep that useful, while `quiet` is
on the system prompt asks the model to structure its prose:

1. an **OVERALL PLAN** in plain words — what it will do and why, explained
   like to a 12-year-old (no file paths, no code);
2. a numbered **TASK PLAN** of small steps, each with a short **HOW** line;
3. after the work, a tidy Markdown **summary** of what changed plus a
   **WHAT NEXT** conclusion.

The plan is emitted before implementation starts and the summary closes the
turn, so a headless/piped session still shows the shape of the work. Tool
calls themselves stay hidden — that is the contract of `quiet`.

### `intent` — the model explains itself before acting

In `intent` mode the agent prints one `[intent N]` block per LLM round, **before
any tool in that round runs**:

```
> What does the ToolRouter class do?

  [intent 1]
    I need to find where ToolRouter is defined before I can explain it.
    intent: to locate 'ToolRouter' in the workspace
      why: to locate 'ToolRouter' in the workspace
  [result] Found 14 matches in 6 files

  [intent 2]
    proof: Found 14 matches in 6 files
    intent: to inspect agent_core/llm/tool_router.py
      why: to inspect agent_core/llm/tool_router.py — because the last step showed: Found 14 matches in 6 files
  [result] ...

The ToolRouter class routes natural language prompts to registered tools...
```

Each block has up to four parts, and each answers a different question:

| Line | Answers | Where it comes from |
| ---- | ------- | ------------------- |
| narration | *What is the model trying to achieve?* | The model's own sentence, printed in full |
| `proof:` | *What did the last call establish?* | A one-line summary of the previous tool result |
| `intent:` | *What is the round trying to achieve?* | A plain-language purpose phrase from the planned calls |
| `why:` | *Why this call, given that proof?* | The purpose phrase, extended with the evidence it reasons from |

Tool names and argument payloads are deliberately **not** part of this display:
`intent` mode is human language only, so you read the agent's intent rather
than a transcript of which tool it called. The end user sees *what* the agent
intends to do and *why*, never the implementation detail.

Two design points make the intent trustworthy rather than decorative:

- **The `why:` reasons from evidence.** Round 2's `why:` is derived from the
  `proof:` line of round 1's result, so you can follow the chain of reasoning
  call by call instead of seeing isolated actions.
- **No bare calls.** Models often emit tool calls with no narration at all.
  When that happens the display falls back to a short heuristic `why:` (for
  example `to inspect a.py`), so no planned call is ever left unexplained.

The mode also nudges the model: while `intent` is on, the system prompt asks it
to write one short sentence (about 20 words) before each tool call. The
narration is therefore usually the model's real intent — not text reconstructed
after the fact. Narration is printed in **full** (never truncated), and tool
*results* are summarized, so the intent stays more visible than the output. The
model still receives every full result payload — only the console display is
shortened.

---

## Quick Examples

### Reading and writing files

```
> read tests/test_tool_router.py
# --- contents of test_tool_router.py ---

> read agent_core/entities.py:85-100
# Lines 85-100 of entities.py

> write notes.txt Started working on the memory module today.
Writing to file: notes.txt
```

### Searching code

```
> search ToolRouter
Found 14 matches in 6 files
agent_core/tool_dispatcher.py:23:    router: ToolRouter
tests/test_tool_router.py:10:    from tool_router import ToolRouter
tool_router.py:129: class ToolRouter:
...
```

### Analyzing code

```
> analyze agent_core/commands/fix_cmd.py
[Sending to LLM for analysis...]
## Analysis: fix_cmd.py
The fix command handles two modes: traceback parsing and
description-based fixes. The dependency tracing via imports
is thorough but could be optimized by caching the import graph...
```

With a specific question:

```
> analyze agent.py --desc "How does the fix command work?"
[LLM reads agent.py, follows imports to fix_cmd.py, answers with full analysis]

> analyze agent_core/commands/implement_cmd.py --desc "What safety guards prevent file collisions?"
[LLM answers about _is_dangerous_filename, auto-repair, etc.]
```

Analyze pasted text (no file needed):

```
> analyze --stdin --desc "What approach works best?"
Paste text to analyze. Type --- on its own line when done:
[Paste any multi-line content with as many blank lines as you want]
---
[LLM analyzes the pasted text with your question]
```

Deep analysis (follows imports without a question):

```
> analyze agent.py --deep
# Reads agent.py + all local imports, sends combined analysis
```

### Natural language

```
> What does the ToolRouter class do?

[LLM responds based on project files it has read]

> Show me all places where ConfigurationError is raised

[LLM searches the project and answers]
```

---

## Subagents (role-based delegation)

The main agent can fan work out to role subagents — each runs in its own
context with a restricted toolset, so the main conversation stays small.

Roles: `planner`, `implementer`, `tester`, `debugger`, `reviewer`,
`integrator`, `researcher`, `security`, `documenter`.

```
> subagent roles                          list roles + their tools
> subagent route TypeError in parser.py   suggest a role for an issue
Suggested role: debugger (Debugger/Fixer) — score 1
> subagent create fix1 --role debugger    create a named subagent
> subagent run fix1 Fix the TypeError in parse_line()
> subagent summary fix1                   what the child did so far
> subagent reset fix1                     clear its history for a new task
```

In natural language turns the model can delegate on its own via the
`delegate` and `delegate_batch` tools (up to 3 children run concurrently,
600s timeout per child). A plan-mode session caps every child to read-only,
so delegation can never mutate files while researching. Results come back
as compact summaries; a child that hits its turn cap or times out reports
`stopped early: <reason>` instead of holding the turn.

---

## Speculative deliberation (`speculate`)

`speculate` asks several independent, parallel branches the same question, has
a judge score each answer 0.0-1.0, and **COMMITs** the best only when it meets
the threshold — otherwise it **REFUSEs** instead of committing a weak answer.

Each branch runs **as the agent** (it carries the live system prompt, so it
knows the persona and environment) and may use the **read-only** tools
(`search`, `read`, `list_files`, `definitions`, `references`, `web_search`,
`arxiv`) to
ground its answer from the workspace. Mutating tools are refused, so parallel
branches can never change files.

```
> speculate "Is the retry policy shared between providers?"
  [speculate] 3 branch(es), threshold=0.7
  [speculate] COMMIT score=0.92 threshold=0.7
  ... committed answer ...

> speculate "Should we refactor tool_loop.py?" --branches 5 --threshold 0.8
> speculate "…" --timeout 300      # branch-dispatch wait (default 300s; host latency)
```

`--timeout` bounds only the branch dispatch; the judge and commit run after the
branches finish.

---

## MCP services (Model Context Protocol)

Agent1 can consume external MCP servers: browse their tools/resources and
invoke tools, from the REPL, a web page, or (opt-in) from the LLM itself.

```
> mcp                                          status of configured servers
> mcp add files stdio npx -y @modelcontextprotocol/server-filesystem C:\Dev\Agent1
> mcp add gh http https://api.example.com/mcp --header "Authorization=secret:gh_token"
> mcp connect files | all                      spawn + handshake
> mcp tools [server]                           list tools + input schemas
> mcp call files read_file '{"path": "a.py"}'  invoke a tool
> mcp resources files                          list resources
> mcp read files fake://note                   read one resource
> mcp expose files on|off                      opt server into the LLM bridge
> mcp remove files                             delete config entry
```

Web UI: start the dashboard (`--dashboard` or `--serve`) and open
`http://localhost:<port>/mcp` - browse connected servers, fill tool argument
templates from their schemas, invoke, and see capped results. The page can
never edit configuration; `mcp.json` is written only by the REPL.

LLM bridge: after `mcp expose <name> on`, the model gains two tools -
`mcp_tools` (list what is available) and `mcp_call` (invoke with schema-
validated arguments). The gate is re-checked at every call, so `expose off`
takes effect immediately. Plan mode blocks both tools.

Configuration lives in `mcp.json` at the repo root (gitignored). Secrets are
never stored in plaintext: header/env values may reference the OS keyring via
`secret:<name>` or an environment variable via `${VAR}`. Every request is
wall-clock capped (default 30s per server, max 600); tool results are capped
at 20k characters before reaching the terminal, the web page, or the model.

---

## The Workflow Pipeline

### 1. Analyze existing codebase

```
> workflow .
[analyze] Scanning py files...
Workspace: C:\Dev\Agent1
38 Python files found
[analyze] Written to project_analysis.md

Next: implement project_tasks.md ... --workspace C:/Dev/Agent1 --keep
```

All workflow-generated files (analysis, plan, entities, taskplan) are **automatically stripped of LLM reasoning tokens** — chain-of-thought text, self-correction notes, "[Output Generation]" markers, and checkmark emoji markers are removed before writing to disk. This keeps the output files clean and parseable by the implementation pipeline.

Add `--brainstorm` for a 6th dimension (bold creative features):

```
> workflow . --brainstorm
```

### 2. Greenfield: build from a specification

```
> workflow . --from spec.md
[spec] Loaded from spec.md
[analyze] Analyzing spec...    ← NEW: scope, assumptions, risks, dependencies
[analyze] Written
[plan] Creating plan...        ← now uses spec + analysis as context
[plan] Written
[entities] Written             ← uses spec + analysis + plan
[taskplan] Written             ← uses spec + analysis + plan + entities

Next: implement project_tasks.md ... --workspace C:/Dev/Agent1 --force
```

Inline specification with `--desc`:

```
> workflow . --desc "A CLI tool that converts CSV to JSON with streaming support"
```
Specs are saved to `project_spec.md` (not temp files) for traceability.

Or paste a multi-line spec with `--stdin`:

```
> workflow . --stdin --brainstorm --force
Paste spec or description. Type --- on its own line when done:
Build me a CLI tool that converts CSV to JSON
with streaming support and chunked file handling.
It should handle files up to 10GB.
---
[stdin] 120 chars
[plan] Creating plan...
```

### 3. Brownfield: add features to existing code

```
> workflow . --features features.md
[features] Loaded from features.md
[analyze] Scanning existing py files...
[analyze] Written  (existing issues + new feature gaps)
[plan] Appended to project_plan.md
[entities] Appended
[taskplan] Appended

Next: implement project_tasks.md ... --workspace C:/Dev/Agent1 --keep
```

Inline features:

```
> workflow . --features "Add a caching layer for file reads, add rate limiting to LLM calls"
```

### 4. Implement from task plan

```
> implement project_tasks.md --force
[File list from LLM...]
Found 6 files to implement: agent_core/cache.py, ...
[Generating...]
Compiled OK: agent_core/cache.py
Compiled OK: ...
Implementation complete: 6/6 files
```

Flags:
| Flag | Effect |
|---|---|
| `--force` | Overwrite existing files |
| `--keep` | Skip files that already compile OK |
| `--fix` | Retry compilation errors with the LLM |
| `--retry` | Re-generate only files missing from disk (uses cached file list) |
| `--review` | After generation, review new files for bugs + DRY violations |
| `--propose` | Generate + validate in memory, emit a bundle, **never write the tree** |
| `--validate` | With `--propose`: run pytest/security gates and record results in the bundle |
| `--out <dir>` | With `--propose`: write the bundle to `<dir>` (default `reports/proposals/<ts>/`) |
| `--workspace <path>` | Target a different workspace |

Example with supporting documents:

```
> implement project_tasks.md project_analysis.md project_plan.md project_entities.md --workspace /c/Dev/MyProject --force --review
```

The `--review` flag performs a post-generation audit:

```
  [review] Reviewing 8 new file(s): fixcommand/...
  [review] Duplicate functions across files:
    parse_tool_calls() in: parser/__init__.py, parser/structured.py

  Reviewing fixcommand/core/tools/definitions.py (1200 bytes)...
  Invalid API schema: missing "type":"object" and "required" fields
```

Safety: implement now has 6 layers of protection:

1. **Workflow stdlib shadowing warnings** — taskplan LLM is warned against stdlib-module directory names (`logging/`, `json/`, `types/`)
2. **Analysis verification** — generated plans are checked for stdlib-shadowed paths; violations are flagged as `[UNVERIFIED]` before implementation
3. **Auto-redirect** — during implementation, shadowed paths are redirected to safe alternatives (`logging` → `logging_utils`)
4. **Collision warnings** — taskplan LLM sees existing names per directory before generating
5. **Post-write rejection** — files with class-name conflicts are auto-deleted immediately
6. **Auto-review + `--review`** — offers to delete dangerous files (y/N) + LLM deep analysis

File discovery parses the taskplan directly — no LLM invents wrong filenames. Path rules adapt to any workspace by detecting existing `__init__.py` directories — no hardcoded prefixes.

### 4b. Propose mode (read-only tree)

`propose` (alias for `implement --propose`) generates code, validates it
**in memory**, and emits a self-contained bundle — it never writes the working
tree. This is strictly safer than the autonomous driver's `git stash`
checkpoint: there is no dirty-tree window and no `stash pop` to corrupt state.
The checkpoint becomes *the artifact* (a diff + rationale + test result) that a
human or CI merges with `git apply`.

```
> propose project_tasks.md --validate
[Generating...]
PROPOSAL emitted (tree NOT modified): reports/proposals/20260830_181556
  proposal.md    (human-readable bundle)
  proposal.patch (git apply-compatible unified diff)
  accepted=6 rejected=0 skipped=0
```

The bundle records the git `HEAD` and working-tree status so CI can assert the
base matches before applying:

```bash
git apply reports/proposals/<ts>/proposal.patch
```

`fix --mypy --propose` does the same for error fixes — it captures the
candidate `[PATCH:]`/`[FILE:]` blocks and emits them as a bundle instead of
applying them.

---

## Fixing errors

### From a traceback (paste it)

```
> fix
Paste the full traceback, then press Enter on an empty line:
Traceback (most recent call last):
  File "C:\Dev\Agent1\agent.py", line 528, in run_interactive
    registry.register(ImplementCommand())
TypeError: Can't instantiate abstract class ImplementCommand
                  [press Enter on empty line]

Parsing traceback...
Error in agent.py:528
  TypeError: Can't instantiate abstract class ImplementCommand...
Context (lines 525-531):
    525: registry.register(ReadCommand())
    526: registry.register(WriteCommand())
>>> 528: registry.register(ImplementCommand())

Sending to LLM for fix...
Fixed: agent.py (480 bytes)
Compiled OK!
```

Inline traceback:

```
> fix "Traceback (most recent call last):
  File \"test.py\", line 3, in <module>
    import nonexistent_module
ModuleNotFoundError: No module named 'nonexistent_module'"
```

### Cascade import chains

```
> fix
[Paste traceback...]

Parsing traceback...
Cascade detected! 6 files in trace:
  1. <frozen runpy>:15 -> ROOT
  2. types.py:1
  3. typing.py:27
  4. contextlib.py:7
  5. functools.py:22

  Root cause is in types.py:1, not in functools.py
  Fixing types.py instead...

Shadow warning: local file is conflicting with stdlib module 'types'
The local file C:\Dev\Agent1\types.py shadows 'types' from the Python stdlib.
Fix: rename or move it (e.g. types_defs.py or put it inside a package).
Skipping LLM fix — this is a naming conflict, not a code error.
```

**Stdlib shadowing detection** runs across the entire pipeline:
- `workflow` prompts warn the LLM to avoid directory names matching stdlib modules
- `analysis_verifier` flags shadowed paths in `## Verification Report` before implementation
- `implement` auto-redirects shadowed paths (e.g. `logging/` → `logging_utils/`)
- `fix` catches shadowed local files during traceback cascade analysis

### From a description (on-demand)

```
> fix agent_core/config.py --desc "The ConfigManager.load() method doesn't validate YAML files"
```

On-demand mode (default): sends only the top 5 most relevant files by keyword match, plus signatures for the rest. The LLM can request additional files with `[READ: path.py]` and iterates up to 6 rounds before a synthesis-ultimatum retry.

**Patch-based fixing**: The LLM prefers `[PATCH:]` format — minimal diffs showing only changed lines. Shows the diff with +/- markers, asks `Apply this patch? (y/N)` before writing. Falls back to `[FILE:]` for new files or full rewrites.

```
  On-demand: 5 full files + 12 candidate sigs + 86 other sigs (48KB)
  Full source: config.py, fix_cmd.py, implement_cmd.py, workflow_cmd.py, model_cmd.py
  Round 1 (48KB)...
    Read: agent_core/constants.py, agent_core/exceptions.py
  Round 2 (65KB)...
  Fixed: agent_core/config.py (2340 bytes)
```

Use `--full` for the legacy "send everything" mode:

```
> fix agent.py --desc "..." --full
```

---

## Model management

```
> model
# Shows all models from LM Studio API with loaded status, sizes, and VRAM usage

  VRAM: 15.8 GB — 1 model(s) loaded

    1. laguna-s-2.1          8B-MoE     4.2 GB   [loaded, current]
    2. qwen3.6-27b-mtp       27B        15.8 GB
    3. google/gemma-4-31b    31B        18.1 GB

  Current model: laguna-s-2.1  (Laguna S 2.1 MoE A8B — agentic coding, thinking)
  3 models available from LM Studio API
```

```
> model list
# Same table without interactive prompt

> model 27b
  Loading qwen3.6-27b-mtp ...
  loaded (9.1s) — qwen3.6-27b-mtp
  Switched: laguna-s-2.1 -> qwen3.6-27b-mtp  (Qwen 3.6 27B — chat, codegen, large context)
```

```
> model load google/gemma-4-31b
  Loading: google/gemma-4-31b ...
  loaded (12.3s) — google/gemma-4-31b
  Switched to: google/gemma-4-31b
```

```
> model unload qwen
  Unloading: qwen3.6-27b-mtp
  unloaded qwen3.6-27b-mtp

> model unload --all
  Unloading all (2 model(s)) ...
    unloaded google/gemma-4-31b
```

```
> model reload
  Agent: laguna-s-2.1  |  LM Studio has: qwen3.6-27b-mtp
  Syncing agent to match LM Studio...
  Done: qwen3.6-27b-mtp
```

Fuzzy matching works with partial names: `model 27b`, `model gemma`, `model laguna`.

### Magnitude (local, agent-first server)

`model list` shows one block per provider that answers. A running
[Magnitude](https://magnitude.ai) server contributes a `[magnitude]` block read
from its live `GET /models`, and its ids carry the `magnitude/` namespace so
routing and persistence can tell them from LM Studio ids:

```
> model list
  [magnitude]
    1. magnitude/local:qwen4-35b-a3b-q8_0:0d7649e60240

> model qwen4-35b          # fuzzy match, prefix added for you
  Switched: laguna-s-2.1 -> magnitude/local:qwen4-35b-a3b-q8_0:0d7649e60240  (provider=magnitude)

> model provider magnitude # switch, taking the first listed model
```

If the server is not running the block is simply absent (the listing never
raises), and `model provider magnitude` reports the way out:
`magnitude status`, or `AGENT_MAGNITUDE_MODEL` to name a default. The base URL
is `model_catalog.json` data (`_defaults.magnitude_base_url`), overridable with
`MAGNITUDE_API_URL`.


**Auto-sync**: Running `model` without args automatically detects if the agent's configured model isn't loaded and switches to what LM Studio actually has in VRAM.

**VRAM-aware**: `model load` tries to load directly. If LM Studio returns a space/memory error, it automatically unloads the current model and retries — no manual unload needed.

---

## Memory management

```
> kg add fact deployment "single-host docker compose"
  [kg] added facts/deployment

> kg add file agent_core/agent.py "agent core — read this first for any task"
  [kg] added files/agent_core/agent.py

> kg show facts
  facts (2):
    deployment: single-host docker compose [2026-10-31T14:22:01]

> kg diagram
knowledge graph  (4 sections, 39 entries)

► facts  (19)
├── kg-command
│   ├── kg (kg_cmd.py) adds/shows/removes _knowledge_graph entries
│   └── · 2026-11-30T23:12:51+00:00

> kg diagram tags
► tags  (3)
├── memory-subsystem
│   └── Memory: persistence.py, memory_store.py, types.py

> kg remove facts deployment
  [kg] removed facts/deployment

> clear
Agent Memory Status
  Chat history: 12 messages
  Files read: 7 (1 stale)
  Working memory: 3 items
  Semantic index: 142 entries
  Knowledge graph: 8 entries in 3 sections
Clear all? (y/N): n
Not cleared.

> clear stats
# Same output, but skips the confirmation prompt

> clear --force
# Clears everything without asking
```

The knowledge-graph line counts **entries** across its sections, not just
sections. A fresh workspace starts with an empty graph — the counter shows 0
and `clear` prints a hint on how to populate it: add entries with `kg add
fact <key> <value>` (see above) or seed the curated starter set with
`python scripts/seed_kg.py`. The working-memory and semantic-index lines are
only shown when they hold data.

`kg show` prints a flat `key: value [timestamp]` list, which stops being
readable once the graph holds a few dozen entries. `kg diagram` draws the same
entries as a UTF-8 box-drawing tree grouped by section, and
`kg diagram <section>` draws one section. Both the REPL command and the
standalone `python scripts/kg_diagram.py` CLI render through
`agent_core/kg_diagram.py`, so the two layouts cannot disagree; the CLI wraps
long values at `--width` columns (default 72), `--compact` clips each value to
one line, and `--out <file>` writes the diagram as UTF-8 instead of printing
it.

`--check <file>` compares the live graph with a stored snapshot instead of
printing, and exits non-zero when they differ, so a stale committed diagram
fails a check rather than waiting to be noticed:

```
python scripts/kg_diagram.py --width 68 --check docs/kg-diagram.txt
python scripts/kg_diagram.py --width 68 --compact --check docs/kg-diagram-compact.txt
```

The comparison ignores line endings and the machine-specific `source:` line,
so a snapshot committed from one checkout verifies in another. Reproduce the
authoring flags exactly: the width cannot be read back from a snapshot. A
stale report names the first differing line and prints the command that
regenerates the file with `--out`.

Knowledge-graph entries are stored in `agent_memory.json` under the
`knowledge_graph` key with schema `{section: {key: {"value", "ts"}}}` —
the four sections are `facts`, `files`, `tags`, and `symbols`. Every `kg`
mutation saves memory immediately, so entries survive the session and show
up in `clear`'s count. The graph is curated by hand; a starter set of
Agent1 facts ships in `scripts/seed_kg.py`:

```
python scripts/seed_kg.py                   # add missing curated entries
python scripts/seed_kg.py --dry-run         # preview, write nothing
python scripts/seed_kg.py --force           # overwrite edited entries
python scripts/seed_kg.py --force --prune   # also drop keys the seed dropped
python scripts/seed_kg.py --budget          # check the prompt budget
```

The rendered graph is pasted into the system prompt on every turn, so it is
capped at 40 entries / 6000 chars (200 chars per entry). `--budget` exits
non-zero when the seed no longer fits, and a value past 200 chars is cut off
mid-sentence — keep entries short. Merging never deletes, so a renamed key
leaves an orphan behind that still costs a prompt line; `--prune` drops every
key in the four seeded sections that the seed does not define, hand-added ones
included, which is why it is opt-in.

Seeding rewrites `agent_memory.json`, so run it while Agent1 is NOT running:
the agent keeps the graph in memory and writes the whole `knowledge_graph`
key back at the end of every turn, overwriting an external seed. A running
REPL picks the new graph up when it switches session (`session <name>` and
back), because switching a session reloads memory from disk.

### YouTube transcripts as memory

`transcript` turns a YouTube video into ranked, citable memory lines. The
`youtube_transcript` package could already download and transcribe a video, but
the text died in a folder; the command closes the loop by distilling it into
the semantic ledger, so `SEMANTIC MEMORY` cites the line that matches the
question — with the video id and word offset to point back at.

```
> transcript https://www.youtube.com/watch?v=SJmD7LmDd1E
Transcript: 4124 words, source: captions, language: en
[transcript] Indexed video SJmD7LmDd1E: 12 memory lines (12 new)

> transcript SJmD7LmDd1E --text        # also print the full text
> transcript SJmD7LmDd1E --refresh     # ignore the cache, fetch again
> transcript SJmD7LmDd1E --lang de     # caption/recognition language
> transcript SJmD7LmDd1E --engine local   # captions | local | google | auto
> transcript SJmD7LmDd1E --no-index    # cache the text, write no memory
> transcript list                      # videos indexed in this workspace
> transcript show SJmD7LmDd1E          # the stored memory lines
```

The cache is the point. Captions cost one HTTP request, but a local Whisper
run cost 403 s on the reference video, so a repeat call reads
`youtube_transcript_out/<id>.txt` and prints `Using cached transcript:` instead
of paying that again. `--refresh` is the explicit opt-out. The text is
transcribed once and chunked locally — no LLM sits between the transcript and
the memory, so re-ingesting is free after the download.

A transcript is far too long for a system prompt, so ingestion is bounded: the
text is split into sentence chunks, scored by information density, and only the
top `MAX_ENTRIES_PER_VIDEO` (12) chunks become ledger entries, emitted in
transcript order so the injected block reads as a summary rather than a
shuffle. Entries are written with `kind="transcript"` and an importance above
`note`/`file` (0.5) but below `decision`/`error`. The knowledge graph gets
exactly ONE entry for the whole collection — `facts/transcript_index`, holding
every indexed video id and title on one bounded line — because the prompt block
renders at most `MAX_KG_BLOCK_LINES` graph entries and drops the rest, so a
fact per video would evict the curated `symbols/*` steering after roughly forty
videos. `--max <n>` raises the per-video
cap when a video deserves more lines.

---

## Finding unused files

```
> cleanup
Scanning workspace...
Reference graph from project_*.md: 24 referenced files
Unreferenced .py files (candidates for deletion):
  old_module.py
  temp_script.py
  _backup_.py
```

---

## Common patterns

### Full greenfield project

```
> workflow . --desc "A REST API client for GitHub issues with caching"
# generates analysis, plan, entities, taskplan

> implement project_tasks.md --force
# generates all source files
```

### Fix a bug end-to-end

```
> fix
[Paste traceback]
# LLM analyzes, finds root cause, fixes the file

> python agent.py
# Verify the fix works
```

### Add a feature to an existing project

```
> workflow . --features "Add database persistence layer using SQLite"
# analyzes existing code + new feature requirements

> implement project_tasks.md --keep
# generates new files, skips existing ones that compile OK
```

### Explore and understand code

```
> read agent_core/commands/workflow_cmd.py:25-60

> search "from agent_core import"

> What is the relationship between ToolRouter and ToolDispatcher?
# Natural language — LLM reads relevant files and answers

> analyze src/agent1/graph/dependency_visualizer.py
# Full AI analysis of a specific file

> analyze agent.py --desc "How does the fix command work?"
# LLM reads agent.py and answers the specific question
```

---

## Optimizing code

```
> optimize agent_core/commands/fix_cmd.py
  Static analysis found 12 issue(s) in 1 file(s):

  fix_cmd.py:
      line   21: [silent_except] Replace 'pass' with a print/log warning — do NOT re-raise
      line  134: [regex_in_loop] Move re.compile() to module level

  Processing 1 file(s) in 1 batch(es)...

  Batch 1: fix_cmd.py
    Estimated tokens: 3240
    Got fixes for 1 file(s)

  Applying fixes...

  [PATCH: fix_cmd.py]
   19 | import os                                     19 | import os
   20 | import sys                                    20 | import sys
   21 |     pass                                 <    21 |     logger.exception("Unhandled exception")
   ...
   (5 lines removed, 3 lines added)

  Apply fix_cmd.py? (12400 → 12380 bytes) (y/N): y
  Applied: fix_cmd.py (12380 bytes)

  Done. Applied 1/1 fix(es).

> optimize agent_core/ --apply
  # Analyzes all .py files, batches them, shows diff before applying

> optimize agent.py --apply --yes
  # Analyzes and applies all suggestions without asking
```

The optimizer uses a two-layer patch system:
1. **Strict** — applies hunks by `@@` line numbers with content verification. Rejects mismatches.
2. **Anchored fallback** — when `@@` numbers are wrong (LLMs commonly get these off), searches a ±60-line window for matching content. Also strips `N |` numbered-context artifacts that models sometimes copy into hunk bodies.

Pure-removal hunks (unused imports, dead assignments) are now accepted — no replacement line required.

`regex_in_loop` findings are fixed mechanically (no LLM needed): the static pattern is
hoisted above the loop into a named compile constant derived from its content, e.g.

```
> optimize agent_core/patterns.py --apply
    Fixed line 77 [regex_in_loop] (mechanical, 25 -> 24 remaining)
  +    _FOR_WHILE_RE = re.compile(r"^\s*(for|while)\s")
  -    if re.match(r"^\s*(for|while)\s", line):
  +    if _FOR_WHILE_RE.match(line):
```

Naming rules:
- The constant name comes from the pattern's words (`(for|while)` → `_FOR_WHILE_RE`, `type(...) == ...` → `_TYPE_EQ_RE`), so the code stays readable.
- An existing identical `re.compile()` in the same scope is **reused** — no duplicate compile line is added.
- A visible name collision gets a numeric suffix (`_FOR_WHILE_RE_2`); patterns with no usable words fall back to `_RE_1`-style names.
- Detectors and mechanical fixers skip docstring lines, so `--apply` never rewrites docstring prose that merely looks like code.
- LLM-reviewed findings that would break real logic (e.g. `while changed:` fixed-point guards) are rejected and left untouched.

## Dashboard chat page (`/chat`)

The dashboard (`--dashboard` or `--serve`) also serves a browser chat surface:
open `http://localhost:<port>/chat` (or `/chat.html`).

It is a **second view of the same conversation**, not a second agent. The page
posts to `/api/chat/send`, which runs the REPL's own turn pipeline
(`AgentTurnRunner` -> `Agent.chat_nlp`), so tools, the tool loop, plan mode,
history trimming and memory behave exactly as in the terminal. When the process
already hosts a live REPL agent, the browser and the terminal share ONE
conversation instead of forking it. `/api/chat/history` reads the transcript,
`/api/chat/reset` clears it, and `/api/chat/models` + `/api/chat/models/select`
back the model picker.

A leading-slash message is resolved **without the model**: `/model`, `/models`,
`/help`, `/kg`, `/memory`, `/session`, `/clear` and the read-only reports —
`/display` (show current verbosity), `/perf` (summary / `--detail`), `/read`,
`/search`, `/habits list`, `/subagent roles|list|summary|route`, bare `/cleanup`
(unreferenced-files report), `/issue list|show|autonomy` and bare `/mode` — are
answered from the command registry and the shared catalogue, so a slash command
never reaches the LLM and cannot be invented by it. Commands outside that
allowlist fall through to the normal turn pipeline. Subcommands or flags that
change agent state - `kg add`/`remove`, `session new`/`use`/`rename`/`delete`,
setting display verbosity, `perf --reset`/`--html`, habits pinning/forgetting/
mining/toggling, subagent create/run/reset, switching plan/build mode, deleting
unreferenced files (`cleanup --delete`) and writing to the issue ledger
(`issue add`/`resolve`/`note`/`update`/`promote`) - are
refused from the browser, because the page is a convenience surface, not a second
way to edit memory behind the terminal's back; they still work in the REPL. A
command that would prompt on stdin is refused with an explanation rather than
blocking an HTTP request.

The endpoints reuse the MCP loopback-Origin/Host guard and a 64 KB body cap,
which is why tools can run from the page at all: the server binds loopback only.

## Performance dashboard

Every command is automatically timed. View stats anytime:

```
> perf
  Commands: 23  |  Runtime: 342.1s  |  Input: 824 chars  |  LLM calls: ~12
  ────────────────────────────────────────────────────────────────────────
  command      calls    total      avg      max      last
  workflow        2    228.5s    114.3s   198.2s    30.3s
  implement       1     98.4s     98.4s    98.4s    98.4s
  analyze         8      8.2s      1.0s     3.2s     0.8s

> perf --detail
  # Shows every individual command execution with timestamp

> perf --reset
  # Clears all collected stats

> perf --html
  # Exports self-contained HTML dashboard
```

---

## Decision Tracking

Every `implement` and `fix` run auto-extracts design decisions and suggests recording them. Decisions are stored in `.decisions.json` and are enforced as constraints on future changes.

### Recording decisions

```
> decide "Use composition over inheritance for security" --why "Injected via __init__" --what "Chose composition to avoid fragile base class issues" --tags architecture,security --files agent_core/security/allowlist.py
  
  Recorded decision #001: Use composition over inheritance for security
```

### Searching decisions

```
> decide list --tag security

  1 decision(s):
  ------------------------------------------------------------
    #001  2026-08-11  Use composition over inheritance for security
           files: agent_core/security/allowlist.py
           tags:  architecture, security

> decide list --search "logging"

> decide list --file agent_core/config.py

> decide show 001
    id: 001
    date: 2026-08-11
    title: Use composition over inheritance for security
    ...
```

### Auto-extraction from workflow/implement/fix

After `workflow` runs, the analysis is scanned for decision candidates:

```
[decide] Extracted 3 decision candidates:
  1. "Resolve module-vs-package conflict in agent_core/config"
  2. "Add deterministic termination to refinement loop"
  3. "Sandbox shell execution via allowlist"

  Record? (1,2/all/N, press Enter to skip): 1,3
  Recorded #002
  Recorded #003
```

After `implement` or `fix` runs, file changes are analyzed for design choices:

```
[decide] Extracted 2 decision candidates from this run:
  1. "Use path_utils.normalize_path for all file operations"
  2. "Inject dependencies via __init__ instead of module globals"

  Record? (1,2/all/N, press Enter to skip): 
```

Press Enter to skip — decisions are optional. They accumulate in `.decisions.json` as you go.

### Contradiction detection

Before recording a new decision, check if it conflicts:

```
> decide check --text "Move schema.py back under agent_core/config/"

  Tag/file overlap detected with: #002

  Checking for contradictions (LLM)...
  CONTRADICTION with Decision #002:
  #002 deleted agent_core/config/ because schema.py was dead code and
  config.py shadows the directory package. Moving schema.py back would
  recreate the module-vs-package conflict. Consider agent_core/schemas/
  as an alternative non-shadowing location.
```

### Enforcement: decisions as constraints

Past decisions are injected as **hard constraints** into every `implement` and `fix` LLM prompt:

```
CRITICAL DESIGN CONSTRAINTS — past decisions that MUST be respected:
  Decision #001 (Use composition over inheritance):
    Chose: Inject via __init__ instead of extending base classes
    Why: Avoids fragile base class issues and circular imports
```

The LLM cannot accidentally undo deliberate choices. To override a decision, use:

```
> decide resolve 001 --text "We now need inheritance because..."
```

### The full lifecycle

```
implement/fix runs ──► decisions auto-extracted ──► .decisions.json
        ▲                                              │
        │                                              ▼
        └──── future runs read as hard constraints ────┘
```

---

## Tips

- **`quit`** or `Ctrl+C` to exit anytime.
- **`analyze --desc`** gives targeted answers — skip the generic review and ask exactly what you want to know.
- **`analyze --stdin`** analyzes any pasted text — feed LLM output back for critique.
- **`fix --desc`** is now on-demand — sends only relevant files, uses `[READ:]` to fetch more as needed.
- **`workflow --stdin`** accepts multi-line specs pasted directly.
- **Use natural language** for exploration — ask questions about the codebase without memorizing command syntax.
- **The workflow pipeline** handles everything: `workflow . --brainstorm` → review `project_analysis.md` → `implement ...`.
- **Paste full tracebacks** into `fix` — it finds the root cause across import chains, even when the error manifests deep in stdlib.
- **`--keep`** avoids overwriting files that already compile OK — safe for brownfield work.
- **`--force`** regenerates everything — use for greenfield or when you want a clean slate.
- **`--retry`** with implement re-generates only files missing from disk after a previous run.
- **`--review`** with implement audits generated code for bugs, duplicates, and DRY violations.
