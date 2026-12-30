"""REPL / CLI layer extracted from agent.py (refactor step r07).

The interactive loop, the command-registry builders, the shutdown reminder,
the chat prompt, and the two turn-quality heuristics.  ``Agent`` is imported
lazily inside :func:`run_interactive` (agent.py imports this module, so a
module-level import would be circular).  agent.py re-exports every public
name so ``python -m agent``, the banner and the monkeypatch tests keep
working.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from datetime import datetime
from typing import TYPE_CHECKING, Any

from agent_core.bootstrap import (
    AnalyzeCommand,
    CleanupCommand,
    ClearCommand,
    CommandRegistry,
    DecideCommand,
    DemoDataCommand,
    DisplayCommand,
    EntitiesCommand,
    FixCommand,
    FlowStopped,
    GitCommand,
    ImplementCommand,
    ModelCommand,
    MultiLlmCommand,
    OptimizeCommand,
    PasteCommand,
    PasteImageCommand,
    PerfCommand,
    PerfTracker,
    PlanCommand,
    ReadCommand,
    ReconstructCommand,
    ReviewCommand,
    RunCommand,
    SearchCommand,
    SelfHealCommand,
    TaskplanCommand,
    WorkflowCommand,
    WriteCommand,
    chat_stoppable,
    clear_stop,
    save_meta_policy_weights,
)
from agent_core.monitoring.metrics_bridge import record_command_metrics
from agent_core.colors import blue, cyan, gray, green, yellow
from agent_core.line_editing import (
    enable as _enable_line_editing,
    save_history as _save_line_history,
)
from agent_core.llm.prompt_cache import set_current_command
from agent_core.signal_handlers import (
    current_git_branch as _current_git_branch,
    install as _install_signal_handlers,
    interruptible_input as _interruptible_input,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from agent import Agent

logger = logging.getLogger(__name__)


def _escape_hint_enabled() -> bool:
    """True when Escape-to-stop can work: a real terminal is attached.

    A piped/redirected stdin (``--serve``-style runs, CI, tests) has no
    keyboard to poll, so the monitor is bypassed and the turn is awaited
    exactly as before.  ``AGENT_REPL_ESCAPE=0`` disables the feature too.
    """
    if os.environ.get("AGENT_REPL_ESCAPE", "").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    try:
        return bool(sys.stdin.isatty())
    except Exception:
        return False


def _first_run_hint() -> None:
    """Phase 2 first-run UX: no .env and no reachable provider.

    Print a 3-line hint instead of failing deeper.
    """
    try:
        if _env_file_exists():
            return
        from agent_core.setup_wizard import probe_provider

        reachable, _detail = probe_provider()
        if reachable:
            return
        print(yellow("First run: no .env file and no provider reachable."))
        print(yellow("Run `python agent.py --setup` to configure the provider."))
        print(yellow("Then restart this session."))
    except Exception:  # a broken hint must never stop the REPL
        pass


def _env_file_exists() -> bool:
    """True if a .env file exists, searching upward from the cwd.

    Same search as ``agent_core.config._load_env_file``: walk up from
    the current directory looking for a ``.env`` file.
    """
    search_dir = Path.cwd()
    while True:
        if (search_dir / ".env").is_file():
            return True
        parent = search_dir.parent
        if parent == search_dir:
            return False
        search_dir = parent


def _agent_mod() -> Any:
    """The ``agent`` module, resolved lazily (agent.py imports this module).

    ``main`` and the entrypoint helpers resolve their collaborators through it
    so the dispatch tests' monkeypatches on the ``agent`` module keep working.
    """
    import agent as _agent_mod

    return _agent_mod


def _start_line_editing(agent: Any = None, commands: Any = ()) -> bool:
    """Turn on terminal line editing (arrow keys, command recall, TAB).

    Without ``readline`` the terminal stays in canonical mode: the up arrow
    does not recall the previous command and the raw escape bytes end up in
    the command text.  The history is stored in ``<workspace>/.agent_history``.

    ``commands`` feeds TAB completion: the first word completes against the
    REPL command names, later words against workspace paths.

    Returns True when line editing is active.
    """
    workspace = getattr(agent, "workspace", None)
    try:
        if commands:
            from agent_core.line_editing import set_command_names

            set_command_names(commands)
        return _enable_line_editing(workspace=workspace)
    except Exception:  # pragma: no cover - readline must never break the REPL
        logger.debug("line editing unavailable", exc_info=True)
        return False


_INCOMPLETE_MARKERS = (
    "budget",
    "tool budget",
    "not finished",
    "could not",
    "couldn't",
    "would need",
    "needs one more",
    "needs 1 more",
    "needs 2 more",
    "remaining",
    "unfinished",
    "incomplete",
    "exhausted",
    "ran out",
    "out of tool",
    "more tool call",
    "cannot complete",
    "still needs",
    "not covered",
    "follow-up",
)
_COMPLETE_MARKERS = (
    "all done",
    "is done",
    "done.",
    "completed",
    "finished",
    "is complete",
    "fully resolved",
    "all fixed",
    "task is complete",
)
_ACTION_VERB_RE = re.compile("\\b(commit|push|stage)\\b", re.I)
_QUESTION_LEAD_RE = re.compile(
    "^\\s*(what|why|how|when|where|who|which|is|are|was|were|does|did|do|can|could|should|would|will|has|have|am|explain|tell|show)\\b",
    re.I,
)
CHAT_INPUT_PROMPT = "> "


def _looks_incomplete(text: str) -> bool:
    """Heuristic: did the model's final answer signal unfinished work?

    Strong completion signals (``all done``, ``is complete``, ...) override
    weak markers — "The remaining issue is fixed — all done." is finished even
    though it contains the word "remaining".
    """
    low = text.lower()
    if any((marker in low for marker in _COMPLETE_MARKERS)):
        return False
    return any((marker in low for marker in _INCOMPLETE_MARKERS))


def _unverified_action_claim(user_input: str, tool_calls_made: int) -> bool:
    """Did the model assert a repository action it never actually performed?

    A turn that used no tool at all cannot know the state of the repository, so
    any answer claiming that work was committed, staged or pushed is a guess.
    The 2026-09-28 failure is the canonical case: the user typed ``git status``
    (a registry command whose output goes to stdout and never into the chat
    history) and then "commit changes", and the model answered "Everything is
    already committed and pushed" without a single tool call.

    Returns ``True`` only for an *imperative* request — a question such as
    "is my work already committed?" is asking for an explanation and is left
    alone, because the loop cannot verify the answer to an open question.
    """
    text = (user_input or "").strip()
    if not text or tool_calls_made > 0:
        return False
    if not _ACTION_VERB_RE.search(text):
        return False
    if "?" in text or _QUESTION_LEAD_RE.match(text):
        return False
    return True


def _register_commands(registry: CommandRegistry) -> None:
    """Instantiate every REPL command into *registry* (single registration
    point — the banner listing and dispatch both read from it)."""
    registry.register(ReadCommand())
    registry.register(WriteCommand())
    registry.register(SearchCommand())
    registry.register(ClearCommand())
    registry.register(ModelCommand())
    registry.register(AnalyzeCommand())
    registry.register(PlanCommand())
    registry.register(EntitiesCommand())
    registry.register(TaskplanCommand())
    registry.register(CleanupCommand())
    registry.register(GitCommand())
    registry.register(ImplementCommand())
    registry.register(FixCommand())
    registry.register(WorkflowCommand())
    registry.register(OptimizeCommand())
    registry.register(PerfCommand())
    from agent_core.commands.habits_cmd import HabitsCommand

    registry.register(HabitsCommand())
    registry.register(PasteCommand())
    registry.register(PasteImageCommand())
    registry.register(DisplayCommand())
    registry.register(DecideCommand())
    registry.register(ReviewCommand())
    from agent_core.commands.issue_cmd import IssueCommand

    registry.register(IssueCommand())
    from agent_core.commands.kanban_cmd import KanbanCommand

    registry.register(KanbanCommand())
    registry.register(RunCommand())
    registry.register(SelfHealCommand())
    registry.register(ReconstructCommand())
    registry.register(MultiLlmCommand())
    registry.register(DemoDataCommand())
    from agent_core.commands.mode_cmd import ModeCommand

    registry.register(ModeCommand())
    from agent_core.commands.subagent_cmd import SubAgentCommand

    registry.register(SubAgentCommand())
    from agent_core.commands.mcp_cmd import MCPCommand

    registry.register(MCPCommand())
    from agent_core.commands.propose_cmd import ProposeCommand

    registry.register(ProposeCommand())
    from agent_core.commands.speculate_cmd import SpeculateCommand

    registry.register(SpeculateCommand())
    from agent_core.commands.jev_cmd import JevCommand

    registry.register(JevCommand())
    from agent_core.commands.memory_cmd import MemoryCommand

    registry.register(MemoryCommand())
    from agent_core.commands.kg_cmd import KGCommand

    registry.register(KGCommand())
    from agent_core.commands.workspace_cmd import WorkspaceCommand

    registry.register(WorkspaceCommand())
    from agent_core.commands.help_cmd import HelpCommand

    registry.register(HelpCommand())
    from agent_core.commands.session_cmd import SessionCommand

    registry.register(SessionCommand())
    from agent_core.commands.model_catalog import ModelsCommand

    registry.register(ModelsCommand())
    from agent_core.commands.prompts_cmd import PromptsCommand

    registry.register(PromptsCommand())
    from agent_core.commands.doctor_cmd import DoctorCommand

    registry.register(DoctorCommand())
    from agent_core.commands.transcript_cmd import TranscriptCommand

    registry.register(TranscriptCommand())


def _build_registry() -> CommandRegistry:
    """Return a fresh CommandRegistry with every command registered."""
    registry = CommandRegistry()
    _register_commands(registry)
    return registry


def resolve_repl_command(token: str, names: Any) -> str:
    """The registry name a typed first token dispatches to.

    The dashboard chat page takes commands as ``/model list`` and the REPL takes
    them as ``model list``.  A user who has just come from the page routinely
    types the slash form, and before this the token ``/help`` simply was not a
    registered name: the line fell through to the LLM as a chat message, so the
    command menu never appeared and the model got asked to role-play a
    terminal.  Dropping ONE leading slash recovers the command.

    Only a slash whose stripped form is actually registered is dropped, so an
    ordinary message that happens to start with a path (``/tmp/x.md is empty``)
    still reaches the model instead of being swallowed as an unknown command.
    """
    name = (token or "").lower()
    if name in names:
        return name
    stripped = name.lstrip("/")
    # ``/`` and ``//`` alone carry no command; a bare ``/`` stays the
    # dashboard's autocomplete affordance, not a dispatch.
    if stripped and stripped in names:
        return stripped
    return name


def _commands_hint(count: int) -> str:
    """One-line banner entry point for the command list.

    The startup banner used to print every registered command (43 lines of
    synopsis before the first prompt), which pushed the workspace/model header
    off the screen.  It now names the count and the entry points; ``help``
    renders the full grouped list on demand.
    """
    return (
        f"  {count} commands available - "
        f"{cyan('help')} {gray('lists them by group,')} "
        f"{cyan('help <command>')} {gray('shows one in full')}"
    )


def _persist_session_state(agent: "Agent") -> None:
    """Persist the active session's metadata/history on every exit path."""
    try:
        getattr(agent, "_snapshot_session_meta", lambda **_: None)()
    except Exception:
        logger.debug("Session metadata snapshot failed", exc_info=True)
    try:
        agent._save_chat_history()
    except Exception:
        logger.debug("Chat history save failed", exc_info=True)


def _warn_uncommitted(agent: "Agent") -> None:
    """Print a reminder when the session leaves uncommitted changes.

    AGENTS.md invariant #4: "Commit after every session. Uncommitted work is
    unrecoverable" — the deleted-agent.py incident (decision #058) lost
    written files because they were never committed.  This runs on every
    REPL shutdown path (quit / stdin end / EOF) as a last-line reminder.
    Best-effort and silent outside a git repo; never blocks exit.
    """
    try:
        r = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=agent.workspace,
            timeout=10,
        )
        if r.returncode != 0:
            return
        lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
        if not lines:
            return
        print(
            yellow(
                f"\n  [git] {len(lines)} uncommitted change(s) in the workspace "
                f"— commit them now (AGENTS.md invariant #4: uncommitted work is "
                f"unrecoverable). Top offenders:"
            )
        )
        for ln in lines[:5]:
            print(f"    {ln}")
        if len(lines) > 5:
            print(gray(f"    ... and {len(lines) - 5} more"))
    except Exception as e:
        logger.debug("Uncommitted-changes check skipped: %s", e)


def _shutdown(agent: "Agent") -> None:
    """Persist everything the session owns, then remind about uncommitted work.

    ONE owner for the REPL exit sequence.  The loop has three ways out
    (Ctrl+C / stdin end at the prompt, ``quit``/``exit``/``q``, and EOF) and
    they used to repeat these five calls inline, so adding a step to one exit
    silently skipped the others.  Order matters: state is written before the
    uncommitted reminder, because ``_warn_uncommitted`` reports what git sees
    at the very end and a save must never be lost to it.
    """
    _persist_session_state(agent)
    agent._save_memory()
    save_meta_policy_weights()
    _save_line_history(workspace=getattr(agent, "workspace", None))
    _warn_uncommitted(agent)


def _build_chat_prompt(agent: "Agent", branch: str, now: datetime) -> str:
    """Build the interactive chat prompt, colored by session mode.

    The prompt reads ``[build]`` in green (full mutating toolset) or
    ``[plan]`` in blue (read-only research mode), so the active mode is
    unmistakable at a glance.  Falls back to green/build styling when the
    agent has no ``is_plan_mode`` (defensive — the prompt must always render).

    The single detector's token (``shell_utils.detect_shell``) is shown as
    ``[shell: <token>]`` before the mode tag, so the shell that run commands
    execute in is visible at use time — not only inside prompts (card
    "Communicating current shell").
    """
    from agent_core.shell_utils import detect_shell
    from agent_core.modes import resolve_agent_mode

    mode = resolve_agent_mode(agent)
    read_only = mode in ("plan", "propose")
    mode_tag = f"[{mode}] " if mode in ("plan", "propose") else "[build] "
    prompt_color = blue if read_only else green
    shell = detect_shell()
    return (
        f"\n[{now:%Y-%m-%d %H:%M}] {branch} [shell: {shell}] "
        f"{prompt_color(mode_tag.rstrip())}"
    )


#: The startup session's effective workspace (set by :func:`main` before
#: :func:`run_interactive` runs).  A session bound to its own git worktree
#: lands there instead of the default workspace; empty keeps the default.
_STARTUP_WORKSPACE: str = ""


def publish_shared_agent(agent: Any) -> None:
    """Expose *agent* as this process's live session on the ``agent`` module.

    ``agent_core.signal_handlers`` already reads ``agent._shared_agent`` at
    shutdown.  The dashboard chat resolves the same binding, so a browser turn
    runs on THIS live agent instead of building a second one with its own
    history — terminal and dashboard share one conversation.
    """
    try:
        import agent as agent_module

        agent_module._shared_agent = agent
    except Exception:  # a broken root import must not kill the REPL
        pass


async def run_interactive() -> None:
    """Interactive mode - allows user to input commands."""
    from agent import Agent

    workspace = _STARTUP_WORKSPACE or Agent.DEFAULT_WORKSPACE
    agent = Agent(workspace=workspace)
    publish_shared_agent(agent)
    banner = blue("=" * 50)
    print(banner)
    print(blue("Agent Interactive Mode with LM Studio"))
    print(f"Workspace: {cyan(agent.workspace)}")
    _first_run_hint()
    try:
        from agent_core.workspace import describe_workspace_mismatch

        _mismatch = describe_workspace_mismatch(agent.workspace)
        if _mismatch:
            print(yellow(_mismatch))
    except Exception:  # a broken hint must never stop the REPL
        pass
    print(f"Session:   {cyan(agent.session_id)}")
    try:
        from agent_core.session.context import peers

        _peers = peers()
    except Exception:
        _peers = []
    if _peers:
        names = ", ".join(str(p.get("session") or "?") for p in _peers)
        print(
            yellow(
                f"[session] {len(_peers)} other live session(s) on this "
                f"workspace: {names}"
            )
        )
        print(
            yellow(
                "[session] File edits are shared across sessions; last write wins."
            )
        )
    model_label = agent.llm.model_name
    profile_part = (
        f"  |  Profile: {agent.llm._profile_name}" if agent.llm._profile_name else ""
    )
    print(f"Model: {cyan(model_label)}{gray(profile_part)}")
    try:
        from agent_core.llm.lmstudio import get_models_status

        models = get_models_status()
        loaded = [m for m in models if m.get("loaded")]
        status = (
            f"LM Studio: online ({len(loaded)}/{len(models)} models loaded)"
            if models
            else "LM Studio: online"
        )
        print(green(status) if models else yellow(status))
    except Exception:
        print(yellow("LM Studio: offline"))
    if _escape_hint_enabled():
        # Escape stops one turn (the dashboard page's rule); Ctrl+C stops the
        # whole loop.  Only shown when a keyboard can actually be polled.
        from agent_core.repl_escape import hint_line as _escape_hint_line

        print(_escape_hint_line())
    print(blue("=" * 50))
    registry = _build_registry()
    print(_commands_hint(len(registry.names())))
    print(gray("  Tip: `help <command>` shows one command in full."))
    print(
        gray(
            "  Tip: `propose <taskplan.md>` (or `implement --propose` / "
            "`fix --mypy --propose`) generates a reviewed diff bundle; "
            "it never writes the working tree."
        )
    )
    print(f"  {cyan('quit')} - {gray('Exit')}")
    print(blue("=" * 50))
    from agent_core.commands.freshness import (
        diff_snapshots,
        format_stale_warning,
        loaded_module_fingerprints,
    )

    _code_snapshot = loaded_module_fingerprints(__file__)
    _install_signal_handlers(agent)
    _start_line_editing(agent, registry.names())
    while True:
        try:
            branch = _current_git_branch() or "?"
            print(_build_chat_prompt(agent, branch, datetime.now()))
            user_input = _interruptible_input(CHAT_INPUT_PROMPT)
            if user_input is None:
                _shutdown(agent)
                break
            if not user_input or not user_input.strip():
                continue
            if user_input.lower() in ["quit", "exit", "q"]:
                _shutdown(agent)
                print(green("Goodbye!"))
                break
            _stale_files = diff_snapshots(_code_snapshot)
            if _stale_files:
                print(yellow(format_stale_warning(_stale_files)))
                _code_snapshot = loaded_module_fingerprints(__file__)
            try:
                # posix=False is deliberate: posix=True eats the backslashes in
                # a Windows path.  It keeps the quote characters instead, so
                # CommandRegistry.execute() drops one quote pair per argument
                # before dispatching (a command can opt out — see
                # Command.preserve_arg_quotes).
                parts = shlex.split(user_input, posix=False)
            except ValueError:
                parts = user_input.split(maxsplit=20)
            command = resolve_repl_command(parts[0], registry.names())
            if command in registry.names():
                import time as _time

                _start = _time.perf_counter()
                print(f"  [cmd] {cyan(command)} running...")
                clear_stop()
                _prev_cache_cmd = set_current_command(command)
                _llm = getattr(agent, "llm", None)
                _chat = getattr(_llm, "chat", None)
                if _llm is not None and _chat is not None:
                    _llm.chat = chat_stoppable(_chat)
                try:
                    try:
                        await registry.execute(command, parts[1:], agent)
                    except FlowStopped:
                        print(yellow("  Flow stopped by user."))
                finally:
                    if _llm is not None and _chat is not None:
                        _llm.chat = _chat
                    set_current_command(_prev_cache_cmd)
                elapsed = _time.perf_counter() - _start
                print(f"  [cmd] {cyan(command)} done in {green(f'{elapsed:.2f}s')}")
                PerfTracker.record(command, elapsed, user_input)
                record_command_metrics(command, elapsed)
                continue
            else:
                # A bare Escape stops THIS turn only (the dashboard page has
                # the same rule when nothing is open); the session stays live.
                # Ctrl+C keeps its old meaning: stop the whole loop.
                from agent_core.repl_escape import run_with_escape

                await run_with_escape(
                    agent.chat_nlp(user_input),
                    listen=_escape_hint_enabled(),
                )
        except KeyboardInterrupt:
            print(
                yellow(
                    "\nInterrupted — the current run was stopped. Use 'quit' to exit."
                )
            )
        except EOFError:
            if not sys.stdin.isatty():
                print(yellow("\n[stdin] Input stream ended — shutting down."))
            _shutdown(agent)
            break


async def main() -> None:
    """Main entry point - runs interactive mode or the web dashboard."""
    global _STARTUP_WORKSPACE
    mod = _agent_mod()
    mod._start_kanban_inbound()
    if "--setup" in sys.argv:
        # Fresh-clone wizard (docs/SETUP_READINESS_PLAN.md phase 1). Runs and
        # exits before any session/workspace resolution — setup must work on a
        # bare clone where nothing else is configured yet.  Strip the flag from
        # argv so build_setup_parser() does not choke on it ("unrecognized
        # arguments: --setup"); its own options (--provider, --yes, ...) pass
        # through untouched.
        import sys as _sys

        from agent_core.setup_wizard import main as _setup_main

        _rest = [a for a in _sys.argv[1:] if a != "--setup"]
        raise SystemExit(_setup_main(_rest))
    if "--serve" in sys.argv:
        mod.run_dashboard_server()
        return
    from agent_core.session.cli import parse_and_activate
    from agent_core.session.context import deactivate_session
    from agent_core.workspace import startup_workspace

    # Hand session startup the *default* only when nothing else is configured:
    # an explicit path outranks AGENT_WORKSPACE_ROOT in ``resolve_workspace``,
    # so forwarding ``DEFAULT_WORKSPACE`` unconditionally made the documented
    # setting unreachable (it reported Agent1's checkout for every value).
    selection = parse_and_activate(
        sys.argv[1:], workspace=startup_workspace(mod.Agent.DEFAULT_WORKSPACE)
    )
    if selection.should_exit:
        return
    # The session's own worktree (when bound) wins over the default.
    _STARTUP_WORKSPACE = selection.workspace
    try:
        if "--dashboard" in sys.argv:
            mod.start_dashboard_thread(mod._dashboard_port())
        await mod.run_interactive()
    finally:
        deactivate_session()


def cli() -> None:
    """Synchronous console-script entry point (``[project.scripts] agent``).

    ``setuptools`` console scripts call a plain callable; :func:`main` is a
    coroutine, so this wrapper owns the event loop exactly like the
    ``python agent.py`` shim does (KeyboardInterrupt -> clean exit).
    """
    import asyncio

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
