# Agent1 Setup Readiness Plan

**Goal:** a freshly cloned repo on any new machine should reach a working,
configured Agent1 with minimal friction — and ideally without leaving the
terminal.

---

## 0. Answer to the core question: app vs `--serve` setup page?

**Neither, primarily.** The right answer is a **CLI-first setup wizard**
(`python agent.py --setup`), with an optional browser page later served by the
existing `--serve` infrastructure.

Why not a standalone app first:

- Agent1 already ships everything needed in-process: `.env.example`, the
  provider failover chain, `model.json` persistence, and console scripts
  (`agent`, `agent-dashboard`) in `pyproject.toml`. A separate installer app
  would duplicate that logic and drift from it.
- The repo is used headless (CI runners, remote shells). An app cannot serve
  those; a CLI flag can.

Why not *only* the `--serve` setup page:

- `--serve` currently starts **metrics only** — `agent_core.cli.interactive.main()`
  calls `mod.run_dashboard_server()` and returns before any session/workspace
  is resolved (`interactive.py`, `"--serve" in sys.argv` branch). A setup page
  needs config *writing* (`.env`, model choice), which today has **no HTTP
  endpoint at all**: the dashboard API explicitly refuses to write
  configuration ("there is NO endpoint that can read or write mcp.json").
- Secrets entered into a browser form must be handled carefully; CLI input
  (`getpass`) avoids that problem entirely for v1.

**Decision:** build the wizard as a CLI command first (phases 1–2). Then, if a
GUI is still wanted, add `GET /setup` + `POST /api/setup/apply` to
`DashboardAPIHandler` behind the existing localhost-only bind and CSRF guard —
the page becomes a thin frontend over the *same* wizard module (phase 3).

---

## 1. Current state (verified against code)

What already exists and helps:

| Asset | State |
|---|---|
| `.env.example` | Tracked, annotated, complete (222 lines) |
| `pip install -e ".[dev]"` | Works; extras mirror lazy imports |
| Console scripts | `agent`, `agent-dashboard`, `agent-bench` defined |
| Provider failover | Ordered chain + quota guard, automatic |
| CI | ruff (blocking), mypy (advisory), full pytest on Ubuntu+Windows, wheel build job |
| Local hooks | `.githooks/pre-commit` (ruff) + `commit-msg`, but **not auto-installed** |
| Dashboard | localhost-only bind, CSRF guard on POSTs — safe base for a future setup page |

What is missing on a fresh clone:

1. No `.env` — nothing tells the user *which* variable they must set.
2. `git config core.hooksPath .githooks` is manual (README/AGENTS.md only).
3. No check that Python ≥ 3.12 / deps installed before first run.
4. No provider connectivity probe — a wrong key fails at first chat turn, not
   at setup time.
5. `.env.example` ships `AGENT_WORKSPACE_ROOT=/path/to/agent/workspace`, which
   is an invalid absolute path if copied verbatim; the README's "copy and set
   one key" flow still leaves that line broken.

---

## 2. Phases

### Phase 1 — `--setup` wizard (needed, ~1 day)

New module `agent_core/setup_wizard.py`, wired as `--setup` in
`build_arg_parser()` (`agent_core/session/cli.py`) and handled at the top of
`main()`. Non-interactive flags for CI/scripting: `--setup --yes [--provider X]`.

Steps (each idempotent, re-runnable):

1. **Environment check** — Python ≥ 3.12; package importable
   (`pydantic`, `httpx`, `openai`); report missing extras with the exact
   `pip install -e ".[dev]"` / extra command.
2. **`.env` creation** — copy `.env.example` → `.env` only if absent; never
   overwrite an existing one (offer `--force-env` for explicit reset). Fix the
   shipped placeholder: on first copy, rewrite `AGENT_WORKSPACE_ROOT` to the
   repo root (or comment it out) so a verbatim copy is valid.
3. **Provider pick** — menu: opencode-go key / OpenRouter key / LM Studio
   local / llama.cpp. Keys read via `getpass`, written into `.env`. Detect an
   existing key in env or opencode's auth store and skip re-entry.
4. **Connectivity probe** — one cheap `/models` (or minimal chat) call per
   configured provider; print a pass/fail table. Failures are warnings, not
   hard errors (failover chain may still cover).
5. **Git hooks** — run `git config core.hooksPath .githooks` when inside a git
   checkout.
6. **Smoke test** — optional one-turn "ping" through the configured provider;
   then print the next-step hint (`python agent.py`).

Deliverables: module + `--setup` flag + tests in `tests/test_setup_wizard.py`
(tmp_path repo fixture, monkeypatched probes, no network).

### Phase 2 — first-run UX (~half day)

- On REPL start with **no `.env` and no provider reachable**, print a 3-line
  hint instead of failing deeper: "Run `python agent.py --setup`".
- Add a `doctor` REPL command (thin alias for the wizard's check step, read
  only): environment + providers + hooks status.
- README: replace manual steps with "run `--setup`, or follow the manual list"
  so both paths stay documented.

### Phase 3 — browser setup page via `--serve` (nice-to-have)

Only after phases 1–2 prove the wizard module. Design constraints from existing
code:

- Serve `GET /setup` from `DashboardAPIHandler._do_get`; form posts to a new
  `POST /api/setup/apply` added to `_CHAT_POST_PATHS`-style guarded paths
  (localhost-only bind + CSRF guard already exist — reuse them).
- The endpoint calls the **same** `agent_core.setup_wizard` functions as the
  CLI; no duplicated config logic.
- Secret fields are write-only: POST stores them, GET never returns them.
- Show a readiness checklist on `/setup`: env ✓/✗, provider probe results,
  hooks installed?, last smoke test.

### Phase 4 — GitHub-side polish (nice-to-have)

- CI job "fresh clone" smoke test: checkout → `pip install -e ".[dev]"` →
  `python agent.py --setup --yes --provider lmstudio` with a stubbed probe,
  proving the wizard works from a bare clone on both OSes.
- Add `make setup` / `scripts/setup.ps1` one-liners wrapping the wizard for
  people who prefer scripts over flags.

---

## 3. Priority summary

| # | Item | Type | Effort |
|---|---|---|---|
| 1 | `--setup` CLI wizard (env, provider, probe, hooks) | **Needed** | ~1 day |
| 2 | Fix `.env.example` workspace placeholder on copy | **Needed** | trivial |
| 3 | First-run hint + `doctor` command | Needed | half day |
| 4 | README quick-start points at `--setup` | Needed | trivial |
| 5 | `/setup` page on `--serve` reusing wizard module | Nice-to-have | ~1 day |
| 6 | CI fresh-clone smoke job | Nice-to-have | half day |

**Bottom line:** no separate app. One new flag (`--setup`) plus a small
wizard module covers the "fresh clone needs setup" problem for every machine;
the existing `--serve` dashboard can later host an optional browser page over
that same module, respecting its localhost-only and CSRF guarantees.