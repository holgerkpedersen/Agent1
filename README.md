# Agent1

A REPL-based AI coding agent. Ask questions in natural language or use explicit commands — the agent reads, writes, searches, and edits your code with verified tool calls.

```
> What does the ToolRouter class do?

  [tool] read(path=agent_core/llm/tool_router.py)
  [result] ... (file contents)

The ToolRouter class routes natural language prompts to registered tools
using a two-phase strategy: regex patterns for argument extraction, then
intent keyword matching as fallback.
```

---

## Quick Start

### 1. Install

```bash
git clone <repo-url> && cd Agent1
pip install -e ".[dev]"
```

Requires **Python 3.12+**.

### 2. Choose a provider

You need one LLM backend. Pick whichever is convenient:

| Provider | Setup | Best for |
|---|---|---|
| **Cloud (zero-install)** | Get a free API key from [opencode.ai](https://opencode.ai) — no server needed | Fastest start, no local GPU |
| **OpenRouter** | Get a key from [openrouter.ai](https://openrouter.ai) — choose from hundreds of models | Model variety |
| **LM Studio (local)** | Install [LM Studio](https://lmstudio.ai), download a model, start the server on port 1234 | Privacy, offline use |

### 3. Configure

**Recommended — guided wizard:**

```bash
python agent.py --setup
```

The wizard checks your Python version, creates `.env` from the example (never
overwriting an existing one), lets you pick a provider and enter its key via
hidden input, probes connectivity, installs the git hooks (`core.hooksPath`)
and finishes with an optional smoke test. It is re-runnable; use
`--setup --yes [--provider X]` for non-interactive/CI runs, `doctor` inside
the REPL for a read-only status check at any time.

**Manual path:** copy the example config and fill in your chosen provider:

```bash
cp .env.example .env
git config core.hooksPath .githooks   # one-time, inside the checkout
```

For the **cloud option** (easiest), edit `.env` and set just one key:

```
OPENCODE_API_KEY=sk-your-key-here
```

For **LM Studio**, no `.env` changes are needed — just start LM Studio with a model loaded on `http://localhost:1234`.

### 4. Run

```bash
python agent.py
```

You'll get an interactive prompt. Try asking something:

```
> hello — what can you do?
> read agent.py
> search ToolRouter
```

Type `quit` or `exit` to leave.

---

## What the Agent Can Do

**Talk to it naturally** — anything that doesn't match a command goes to the LLM with full tool access:

```
> Find all places where ConfigurationError is raised
> How does the implement command prevent file collisions?
> Add a docstring to the _handle_execute method
```

**Use commands** for direct operations:

| Command | What it does |
|---|---|
| `read <path>` | Read a file |
| `write <path> <text>` | Write content to a file |
| `search <query>` | Search all files for a string |
| `analyze <file>` | AI code review with import following |
| `fix <traceback>` | Paste an error → get an auto-fix |
| `fix <file> --desc "issue"` | Describe a problem → agent fixes it |
| `workflow <target>` | Full pipeline: analyze → plan → implement |
| `implement <taskplan>` | Generate files from a task plan |
| `model list` | Show available LLM models |
| `model <name>` | Switch model |
| `mode plan` | Read-only research mode (no writes) |
| `mode propose` | Read-only proposal mode (diff bundle, no writes) |
| `mode build` | Full access mode (default) |
| `display normal` | Opencode-style chat: thoughts, plain actions and evidence only |
| `display intent` | Show the model's plain-language intent before each call runs |
| `display verbose\|clean\|quiet` | Adjust how much tool activity is printed |
| `kg add <fact\|file\|tag\|symbol> <key> [value...]` | Add a knowledge-graph entry (persisted) |
| `kg show [section [key]]` | Print the knowledge graph, one section, or one key |
| `kg diagram [section]` | Draw the knowledge graph as a UTF-8 tree diagram |
| `kg remove <section> <key>` | Delete one knowledge-graph entry |
| `transcript <url> [--text]` | Fetch a YouTube transcript and index it into semantic memory |
| `transcript list` | List the videos indexed in this workspace |
| `transcript show <url\|id>` | Show the stored memory lines for one video |
| `workspace` | Show the root the agent works on, plus its alias |
| `workspace <path>` | Switch to another root for the rest of the session |
| `workspace reset` | Return to the resolved default root |
| `workspace alias` | List every `name -> root` alias, marking the current root |
| `workspace alias <name> <path>` | Name a root, so a request saying that name resolves to it |
| `workspace alias rm <name>` | Forget one alias |
| `workspace grant <path>` | Allow strict-mode `run` to reach that path, for this session only |
| `workspace grants` | List the grants in force for the current session |
| `workspace revoke <path>` | Withdraw one grant |
| `clear` | View and clear memory — includes a `Knowledge graph: N entries` line |

Run `help` inside the REPL for the full list.

---

## Provider Details

The agent supports multiple LLM providers with automatic failover. The provider is selected by model name prefix, `.env` setting, or the last `model` command.

### Cloud (opencode-go)

```
OPENCODE_API_KEY=sk-...
```

Default model: `opencode-go/deepseek-v4-flash`. Set `AGENT_LLM_PROVIDER=opencode` and the agent uses the keyed opencode-go gateway.

### Zen free tier (not recommended)

`opencode-zen/<model>-free` is the keyless tier. It does **not** work for a third-party harness like this one:

- the quota is **account-wide**, so every `-free` model returns the same HTTP 429 `FreeUsageLimitError` at the same moment — rotating between free models cannot help;
- the tier is gated to the OpenCode app, so the 429 will not clear on retry.

The provider therefore remembers an observed exhaustion (`agent_core/llm/quota_guard.py`) and answers from that memory instead of spending a request, and the keyless `model list` shows only ids that are actually callable. Prefer `opencode-go/...` (keyed) or a local model. Zen stays available as an opt-in for OpenCode Go subscribers.

### OpenRouter

```
OPENROUTER_API_KEY=sk-or-...
```

Use any model: `openrouter/anthropic/claude-3.5-haiku`, `openrouter/meta-llama/llama-3.1-8b-instruct:free`, etc.

### LM Studio (local)

Start LM Studio, load any model, and ensure the local server runs on `http://localhost:1234`. Default model: `laguna-s-2.1`.

### llama.cpp (local)

Point to your llama-server instance:

```
AGENT_LLM_PROVIDER=llama
```

Default endpoint: `http://localhost:8080/v1`.

### Magnitude (local, agent-first)

[Magnitude](https://magnitude.ai) is an Apache-2.0 local inference server built
for agent workloads. It exposes the standard OpenAI `/chat/completions`
surface, so the agent talks to it like LM Studio or Lemonade — only the base
URL differs.

```
AGENT_LLM_PROVIDER=magnitude
```

Default endpoint: `http://127.0.0.1:10100/inference/v1` (the port is measured,
not assumed — the default lives in `model_catalog.json` as
`_defaults.magnitude_base_url`, and `MAGNITUDE_API_URL` overrides it). Model ids
are namespaced `magnitude/<id>`, e.g.
`magnitude/local:qwen4-35b-a3b-q8_0:0d7649e60240`; the prefix is agent-side
only and is stripped at the HTTP boundary. `model list` shows a
`[magnitude]` block from the server's live catalog, and `model provider
magnitude` switches to the first listed model.

Set `AGENT_MAGNITUDE_MODEL` when the server is not running yet and the default
must come from config instead of the live catalog.

| Variable | Default | Meaning |
|---|---|---|
| `MAGNITUDE_API_URL` | `http://127.0.0.1:10100/inference/v1` | Server base URL |
| `AGENT_MAGNITUDE_MODEL` | *(empty)* | Model used when none is named |
| `MAGNITUDE_TIMEOUT` | 600 s | Per-request timeout — a cold model load measured 113 s |
| `MAGNITUDE_MAX_RETRIES` | 3 | Retries on 429/5xx |
| `MAGNITUDE_CTX_SIZE` | *(from server)* | Context window to use when the catalog is unreachable |

Two behaviours worth knowing: `max_tokens` is capped at the model's real
context window (read from `/models`), which prevents "max length" errors; and a
reasoning model that spends its whole budget in `reasoning_content` and returns
`content: null` has that reasoning recovered as the answer instead of ending
the turn with `(no output)`.

### Failover chain

The agent automatically retries on a different provider when the active one is unreachable. Configure the chain in `.env`:

```
AGENT_LLM_PROVIDERS=opencode:opencode-go/deepseek-v4-flash,lmstudio,llama
```

When a failover actually happens, the agent prints one line naming the model that answered and what was skipped, so you are never silently answered by a different model than the one you selected:

```
  [failover] answered by opencode-go/deepseek-v4-flash after lmstudio unreachable
    skipped [Error: LM Studio unreachable at attempt 0]
```

The line appears only for the turn that triggered the failover, and is suppressed in `display quiet` mode.

---

## Working with the Agent

### Natural language

The agent uses native OpenAI-format tool calling — the LLM must emit a structured tool call or a text answer. It cannot just *say* "I'll read the file":

```
> What safety guards does the implement command use?

  [tool] read(path=agent_core/commands/implement_cmd.py)
  [result] ... (1487 lines returned)

The implement command includes 6 layers of file safety: stdlib shadowing
detection, class-name collision prevention, post-write rejection...
```

- **Verified writes** — after every `write`/`edit`, a `py_compile` check confirms the file is valid Python.
- **Error recovery** — tool errors feed back to the model, which can retry with a different approach.
- **Conversation history** — follow-up questions build on previous answers.

### Seeing the intent behind each call

`display intent` prints the model's reasoning *before* it acts, so you can tell
what it is trying to do and why — not just what it did:

```
> display intent
Display mode set to 'intent' (persisted to .env).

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
```

Every round shows the model's narration, a `proof:` line summarizing what the
previous call established, and one `intent:` sentence per planned action. Tool
names and argument payloads are never printed in this mode — the `why:` line
carries the reasoning, citing the earlier evidence in words. When the model
writes no narration, a short heuristic purpose phrase still explains the call,
so nothing is ever a silent action. Use `display verbose` to see the raw calls.
Modes: `verbose` (default), `clean`, `quiet`, `intent` — see
[USAGE.md](USAGE.md#display-modes--seeing-what-the-llm-is-trying-to-do).

### Read-only research mode

Switch to plan mode to prevent any file modifications while exploring a codebase:

```
> mode plan
Plan mode — read-only tools active (search, read, list_files, diff, web_search, arxiv)

> How would you add retry logic to the provider?
  [tool] search(query="retry")
  ... (agent researches without touching files)

> mode build
Build mode — full toolset restored.
```

### Read-only proposal mode

`mode propose` keeps the same read-only toolset as `plan`, but the deliverable
is the change itself: the agent ends the turn with a `## Proposed changes`
section of `### <path>` headings, each followed by a `diff` fenced unified
diff. Nothing is written — you review the bundle and apply it after
`mode build`.

### Named sessions

Run several Agent1 instances side by side without sharing conversation or
memory:

```bash
python agent.py --session feature-auth
python agent.py --session bugfix-123
python agent.py --list-sessions
```

Each session keeps its own chat history, memory, turn log, model/provider and
mode under `.sessions/<id>/` (git-ignored). The workspace itself stays shared:
both sessions see the same files and edits, with a warning when another live
session is using the workspace. The repo-root state files remain the `default`
session, so existing setups need no migration. Inside the REPL use
`session list`, `session new <id>`, `session use <id>`, `session peers` and
`session info`.

---

## Web Dashboard

Start the live metrics dashboard alongside the REPL:

```bash
python agent.py --dashboard     # REPL + dashboard on http://localhost:8081
python agent.py --serve         # dashboard only
```

Seed it with demo data (no LLM needed):

```
> demo_data                 # 5 activities → all views populated
> demo_data --count 20      # more data
> demo_data --clear         # wipe
```

---

## Development

### Project layout

```
agent.py                      # REPL + entry point
agent_core/
  llm/
    lmstudio.py               # LM Studio provider
    opencode_provider.py      # Cloud opencode-go provider
    openrouter_provider.py    # OpenRouter provider
    llama_provider.py         # llama.cpp provider
    provider.py               # Provider protocol + failover
    tool_loop.py              # Agentic tool loop runner
    model_profiles.py         # Temperature/max-tokens presets
  tool_schemas.py             # Tool schemas sent to the LLM (single source of truth)
  tool_dispatcher.py          # Schema-based tool dispatch
  commands/                   # All REPL commands (read, write, search, workflow, ...)
  constants.py                # Model catalog, defaults, settings
harnessfix/                   # Self-improvement loop (traces, diagnostics, repairs)
tests/                        # ~4280 tests (pytest)
```

### Testing

```bash
pytest tests/ -v              # full suite
pytest tests/ -x -q --no-cov  # fast, stop on first failure
python -m pytest agent_core/tests -q --no-cov  # entry-point package tests
```

### Configuration

All config lives in `.env` (see `.env.example` for the full annotated list) and `model.json` (persisted model/provider selection). Key variables:

```
AGENT_LLM_PROVIDER=opencode        # Provider: opencode | lmstudio | openrouter | llama
OPENCODE_API_KEY=sk-...            # Cloud API key (or use LM Studio locally)
AGENT_DISPLAY_MODE=normal          # Tool output: verbose | normal | clean | quiet | intent
AGENT_WORKSPACE_ROOT=C:\Dev\MyApp  # Directory the agent works on (see below)
LOG_LEVEL=INFO                     # Logging: DEBUG | INFO | WARNING | ERROR
```

### Choosing the workspace

The workspace is the root every tool resolves relative paths against. One
precedence chain decides it (`agent_core/workspace.py`):

1. `--workspace PATH` on the command line
2. `AGENT_WORKSPACE_ROOT` from the environment or from a `.env` file — the
   nearest one walking up from the launch directory, falling back to this
   checkout's own `.env`, so the setting works even when Agent1 is started from
   somewhere else (a double-clicked launcher, `C:\Users\<me>`)
3. the current directory, when it is a project (`.git/` or `pyproject.toml`)
4. this repository's root — the fallback that keeps existing setups working

```bash
python agent.py --workspace ../Strata      # start on another checkout
python agent.py --session feature-auth     # a session returns to its own root
```

Inside the REPL, `workspace` shows the root in force, `workspace <path>`
switches it (the system prompt is rebuilt, so the model is told immediately),
and `workspace reset` goes back to the default. The model always receives the
absolute root plus the rule that relative paths resolve against it, so it does
not have to infer the checkout from tool output.

### Named workspaces (aliases)

A path alone does not tell the model *whose* checkout it is, and a sentence
saying "the Kanban board" carries no directory at all — which is how edits
meant for `C:\Dev\Kanban` end up in `C:\Dev\Agent1`. Aliases close that gap.

```bash
workspace alias                          # list every name -> root
workspace alias kanban C:\Dev\Kanban     # teach a new name (saved for later runs)
workspace alias rm kanban                # forget one
```

The alias registry is merged from three sources, later winning: built-in
defaults (`agent1`/`agent`, `kanban`, `strata`), the `AGENT_WORKSPACE_ALIASES`
environment variable (`name=path;name=path`), and the per-user file
`~/.agent/workspaces.json` (override with `AGENT_WORKSPACE_ALIAS_FILE`), which
is what the command above writes.

Two things follow from the table:

- The system prompt names the root by alias, so the model sees
  `Workspace alias: kanban (C:\Dev\Kanban)` instead of a bare path.
- When a request names a workspace other than the one in force, the prompt
  says so and points at `workspace <path>`, so a mismatched request is a visible
  warning instead of a silent edit in the wrong checkout.

An alias never moves the working root — naming and switching stay separate
commands. Aliases pointing at a directory this machine does not have are
ignored, and a corrupt alias file is logged and treated as absent rather than
breaking a chat turn.

---

## YouTube transcript pipeline

A standalone tool that returns a video's spoken text. It tries the cheapest
source first, so the common case needs no credentials and no compute:

1. **Captions** — yt-dlp fetches the video's own subtitles (a few seconds).
2. **Local speech recognition** — if there are no captions, it downloads the
   audio and transcribes it with `faster-whisper` on your own machine.
3. **Google Cloud Speech-to-Text** — opt-in via `--engine google`.

```bash
python -m youtube_transcript https://www.youtube.com/watch?v=FD6i0htqLew
# -> [source: captions] 4124 words, written to youtube_transcript_out/transcript.txt

python -m youtube_transcript <url> --engine captions        # never transcribe
python -m youtube_transcript <url> --model small            # local ASR model size
```

Install with `pip install -e .[youtube-transcript]` (plus `ffmpeg` on PATH);
the local-ASR fallback additionally needs `pip install -e .[youtube-transcript-local]`.

The cloud path needs your own Google OAuth client, supplied either as the
`GOOGLE_OAUTH_CLIENT_ID` / `GOOGLE_OAUTH_CLIENT_SECRET` environment variables
or as `~/.youtube_transcript/config.json`
(`{"client_id": ..., "client_secret": ...}`). The first `--engine google` run
opens a browser for a one-time Google login; the access/refresh tokens are
cached in `~/.youtube_transcript/google_token.json`, so every later run reuses
them silently — you never log in again. See `docs/youtube_transcript.md` for
the one-time OAuth setup.

### Three gotchas this package works around

**yt-dlp returns HTTP 403 without a JavaScript runtime.** YouTube now requires
one to solve its signature parameters. The tool always passes
`--js-runtimes node --remote-components ejs:github`, so a bare
`yt-dlp -x <url>` fails while this package succeeds. If you call yt-dlp by hand,
add those flags.

**YouTube answers HTTP 429 unless the request looks like a browser.** The tool
adds `--impersonate chrome`, which needs the `curl_cffi` package (declared in
the `youtube-transcript` extra). When that package is absent the flag is omitted
rather than passed, because yt-dlp fails hard if `--impersonate` was requested
and no target is available. A 429 that does arrive is a throttle, not a
refusal: the download waits 2 s, 5 s, then 12 s and retries, and a caption
request that is still rate-limited falls through to local ASR instead of
aborting the run. Every other failure (403, dead URL) is reported at once.

**`faster-whisper` aborts the process with `OMP: Error #15`.** Loading both
torch and ctranslate2 in one process trips a duplicate-OpenMP-runtime check that
kills the interpreter. Recognition therefore runs in a child process with
`KMP_DUPLICATE_LIB_OK=TRUE`, and the parent never imports `faster-whisper`.

---

## License

MIT
