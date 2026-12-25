"""Run utilities: process management, kanban bridge, trace, and stream helpers.

Extracted from agent.py as the t00 run-concern block (step t01).
Contains helpers that cross-cut the run loop and tool execution.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from agent_core.config import AgentDisplayMode

from agent_core.language import LANGUAGE_MARKER
from agent_core.llm.provider import provider_supports_streaming

logger = logging.getLogger(__name__)

# ── Kanban inbound ───────────────────────────────────────────────────────────


def _start_kanban_inbound() -> None:
    """Start the Kanban -> Agent1 inbound poller for this process, if enabled.

    Best-effort by contract: the import is lazy (harnessfix is optional for
    some entry points) and every failure is logged rather than raised, because
    an optional integration must never stop the agent from starting.

    Also arms ``card_work`` execution when the operator opted in.  Draining the
    queue without it meant a Work request was claimed, reported and consumed
    while no turn ever ran: the poller was live but nothing could execute.
    """
    try:
        from harnessfix.kanban_bridge import start_inbound_processor
    except ImportError as exc:  # pragma: no cover - harnessfix always present
        logger.warning("Kanban sync unavailable (import failed): %s", exc)
        return
    # Before the poller starts: a message drained in the first poll must
    # already find an executor, otherwise that Work request is lost.
    try:
        from harnessfix.kanban_work_exec import (
            install_default_executor_if_enabled,
        )

        install_default_executor_if_enabled()
    except Exception as exc:  # noqa: BLE001 - sync must not break boot
        logger.error("Kanban card work executor failed to install: %s", exc)
    try:
        start_inbound_processor()
    except Exception as exc:  # noqa: BLE001 - never crash boot on sync failure
        logger.error("Kanban inbound processor failed to start: %s", exc)


# ── Process tree ─────────────────────────────────────────────────────────────


def kill_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Kill a process and all its children, cross-platform."""
    try:
        if sys.platform == "win32":
            # On Windows, terminate the process tree using taskkill
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=10,
            )
        else:
            # On POSIX, kill the whole process group, but only when the child
            # leads its own group. Otherwise getpgid() returns the agent's own
            # group and killpg would signal the agent itself.
            try:
                pgid = os.getpgid(proc.pid)
                if pgid == proc.pid:
                    os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except Exception as exc:
                logger.debug("killpg failed: %s", exc)
            # Always finish with a direct kill of the child: Popen.kill() is
            # a no-op on an exited child, and covers every branch above.
            try:
                proc.kill()
            except ProcessLookupError:
                pass
    except Exception as exc:
        logger.debug("kill_process_tree failed: %s", exc)


# ── Stream / display helpers ─────────────────────────────────────────────────


async def _stream_via_llm(llm: Any, messages: list[dict[str, Any]]) -> str:
    """Await the LLM's ``chat_stream`` and return the complete text."""
    return await llm.chat_stream(messages)


def resolve_stream_fn(
    stream: bool | Any,
    display_mode: "AgentDisplayMode" | None = None,
    *,
    llm: Any | None = None,
) -> Callable[..., Any] | None:
    """Return the streaming function for this LLM/configuration, or None.

    Supports two calling conventions:
    * ``resolve_stream_fn(stream: bool, display_mode, llm=llm)`` — explicit
      boolean gate; the LLM must be supplied as a keyword argument.
    * ``resolve_stream_fn(llm)`` — legacy API preserved while call sites and
      tests migrate: checks ``settings.stream_final_answer`` and the LLM
      provider's real streaming capability.

    Returns ``None`` when streaming is disabled, the provider does not really
    print tokens as they arrive, or no LLM is available.
    """
    # Legacy single-argument LLM call: not a bool and no display_mode supplied.
    if display_mode is None and not isinstance(stream, bool):
        llm = stream
        try:
            # Access via module attribute so tests/monkeypatches can replace it.
            from agent_core import config as _config_module

            settings = _config_module.load_agent_settings()
            if not getattr(settings, "stream_final_answer", False):
                return None
        except Exception:
            return None
        provider = getattr(llm, "_provider", None)
        if not provider_supports_streaming(provider):
            return None
        from functools import partial

        return partial(_stream_via_llm, llm)
    if stream and llm is not None:
        provider = getattr(llm, "_provider", None)
        if not provider_supports_streaming(provider):
            return None
        from functools import partial

        return partial(_stream_via_llm, llm)
    return None


def resolve_display_mode() -> "AgentDisplayMode":
    """Return the agent's display mode from settings/env (default: verbose).

    Reads ``AGENT_DISPLAY_MODE`` via :func:`load_agent_settings` (process env
    wins, then the ``.env`` found from the cwd upward — so ``display intent``
    in the REPL takes effect on the next turn), falling back to a direct env
    parse when settings are unavailable, and finally ``VERBOSE``.

    Always returns a real ``AgentDisplayMode`` member.  The t00 extraction
    shipped a ``getattr(settings, "display_mode", AgentDisplayMode.ANSI)``
    whose default referenced a nonexistent member: arguments evaluate before
    ``getattr`` runs, so every call raised ``AttributeError``, was swallowed,
    and returned ``0`` — which ``ToolLoopRunner`` mapped to VERBOSE, silently
    killing intent/quiet/clean while every test kept passing (they patch the
    resolver instead of calling it).
    """
    from agent_core.config import (
        AgentDisplayMode,
        _parse_display_mode,
        load_agent_settings,
    )

    try:
        return load_agent_settings().display_mode
    except Exception:
        logger.debug(
            "load_agent_settings failed in resolve_display_mode", exc_info=True
        )
    return _parse_display_mode(
        os.environ.get("AGENT_DISPLAY_MODE"), AgentDisplayMode.VERBOSE
    )


#: Appended to the system prompt when the session display mode is INTENT so
#: the model narrates its intent (a one-line what/why) with EVERY tool-call
#: round.  Models rarely volunteer narration with tool_calls — the display
#: falls back to heuristic per-call explanations when a round arrives bare —
#: but the prompt nudge gets a real narration most of the time.
_INTENT_SYSTEM_SUFFIX = (
    "\n\nINTENT DISPLAY MODE is ON. Before every tool call, write ONE short "
    "sentence (at most ~20 words) saying what you are about to do and why. "
    "Keep it to a single line and put it in the message content alongside "
    "the tool calls. Do not repeat the tool arguments — they are shown "
    "separately."
)

_QUIET_MODE_SYSTEM_SUFFIX = (
    "\n\nQUIET DISPLAY MODE is ON. The user sees almost no tool activity, so "
    "you must narrate your work as a plan instead. Before you start "
    "implementing, write an OVERALL PLAN at a 12-year-old level: what you "
    "will do and why, in plain words (no program details, no file paths, no "
    "code). Then break it into a numbered TASK PLAN of small steps. For each "
    "step, add a short 'HOW' line saying how that step will be carried out. "
    "After you finish, close with a tidy Markdown summary of what was done "
    "and a 'WHAT NEXT' conclusion telling the user the recommended next "
    "action. Keep every section short."
)

#: Appended to the system prompt when the session display mode is NORMAL.
#: NORMAL shows the user a clean, opencode-style transcript: a short thinking
#: note per round, plain-language action rows and one evidence line per
#: result.  The model must supply the thinking note (otherwise the transcript
#: falls back to derived action phrases) and a conclusive final answer that
#: names the evidence it rests on.
_NORMAL_MODE_SYSTEM_SUFFIX = (
    "\n\nNORMAL DISPLAY MODE is ON. The user sees a clean, high-level chat "
    "transcript: your short thinking notes, the actions in plain words, and "
    "one evidence line per result. Tool names, arguments and raw output are "
    "hidden. Before every round of tool calls, write ONE or TWO short "
    "sentences (at most ~40 words) saying what you are checking and why. "
    "When you finish, give a concise, conclusive answer in Markdown and cite "
    "the concrete evidence your conclusion rests on (file:line, test result, "
    "command output) — no tool-call narration."
)


def intent_mode_system_suffix() -> str:
    """Appended to the system prompt when the session display mode is INTENT.

    Empty string in every other mode.  ``agent._refresh_system_message``
    rebuilds the dynamic blocks each turn, so a mid-session
    ``display intent`` starts steering on the next turn.
    """
    try:
        from agent_core.config import AgentDisplayMode

        if resolve_display_mode() is AgentDisplayMode.INTENT:
            return _INTENT_SYSTEM_SUFFIX
    except Exception:
        pass
    return ""


def normal_mode_system_suffix() -> str:
    """Appended to the system prompt when the session display mode is NORMAL.

    Empty string in every other mode.  NORMAL hides tool names and raw results
    from the transcript, so the model's own thinking notes are the only thing
    that explains the actions; this suffix asks for them (one or two short
    sentences per round) and for a closing answer that cites the evidence the
    conclusion rests on.
    """
    try:
        from agent_core.config import AgentDisplayMode

        if resolve_display_mode() is AgentDisplayMode.NORMAL:
            return _NORMAL_MODE_SYSTEM_SUFFIX
    except Exception:
        pass
    return ""


def quiet_mode_system_suffix() -> str:
    """Appended to the system prompt when the session display mode is QUIET.

    Empty string in every other mode.  ``agent._refresh_system_message``
    rebuilds the dynamic blocks each turn, so a mid-session
    ``display quiet`` starts steering on the next turn.

    QUIET hides tool activity, so the model's own prose is the only thing the
    user sees during a turn: the suffix makes that prose a plan (upfront
    overall plan + numbered task plan with per-step HOW) and a closing
    Markdown summary, so the turn stays narratable without any tool lines.
    """
    try:
        from agent_core.config import AgentDisplayMode

        if resolve_display_mode() is AgentDisplayMode.QUIET:
            return _QUIET_MODE_SYSTEM_SUFFIX
    except Exception:
        pass
    return ""


def final_answer_fallback(loop: Any = None) -> str:
    """Return the fallback text when no final answer is available.

    When given a ``ToolLoopRunner`` (or anything with the same attributes),
    report the work the loop *did* do -- tool-call count, per-tool tally, the
    last call, iterations used and the termination reason -- so the user sees
    a concrete status instead of a bare "(no answer produced)".
    """
    if loop is None:
        return "(no answer produced)"
    calls = getattr(loop, "tool_calls_made", 0)
    if not calls:
        return "(no answer produced)"
    tools_used: dict[str, int] = dict(getattr(loop, "tools_used", {}) or {})
    tally = ", ".join(f"{name}x{count}" for name, count in sorted(tools_used.items()))
    parts = [
        f"No final answer was produced, but the loop did real work: "
        f"{calls} tool call(s) over {getattr(loop, 'iterations_used', 0)} iteration(s)"
    ]
    if tally:
        parts.append(f"tools used: {tally}")
    last = getattr(loop, "last_tool_call", None)
    if last:
        parts.append(f"Last action: {last}")
    reason = getattr(loop, "termination_reason", None)
    if reason:
        parts.append(f"stopped: {reason}")
    return "; ".join(parts) + "."


# ── Turn quality ─────────────────────────────────────────────────────────────


def turn_quality_score(
    llm_error: str | None,
    mutated_files: list[str],
) -> float | None:
    """B3: per-turn quality score in [0,1] for the shared metrics log.

    With harnessfix tracing enabled and a turn armed via ``begin_turn()``
    (the tool-loop caller arms it once per turn), the turn's own trace
    events are drained and scored with ``score_run`` -- one turn is never
    scored from another turn's events.  A provider error always scores
    0.0, whatever the trace recorded.  Otherwise the cheap proxy:
    ``llm_error`` -> 0.0, mutated files -> 0.8, clean turn -> 0.7.
    Never raises; returns ``None`` only if the check itself fails
    (nothing is recorded then).

    Sets :func:`last_quality_reason` so a 0.0 result carries its triage tag
    to the caller that writes the shared metric event.
    """
    global _LAST_QUALITY_REASON
    _LAST_QUALITY_REASON = None
    try:
        from harnessfix.tracing import trace_enabled

        if trace_enabled():
            import harnessfix.tracing as _tr

            events: list[dict[str, Any]] | None = None
            for _name in (
                "take_turn_events",
                "drain_turn_events",
                "current_turn_events",
                "turn_events",
            ):
                _getter = getattr(_tr, _name, None)
                if callable(_getter):
                    events = _getter()
                    if events:
                        break
            if llm_error:
                _LAST_QUALITY_REASON = "llm_error"
                return 0.0
            if events:
                from harnessfix.evolution_metrics import score_run

                score = float(score_run(events))
                if score == 0.0:
                    _LAST_QUALITY_REASON = _zero_reason(None, events)
                return score
        if llm_error:
            _LAST_QUALITY_REASON = "llm_error"
            return 0.0
        if mutated_files:
            return 0.8
        return 0.7
    except Exception:  # noqa: BLE001 - observability must not break turns
        return None


#: Triage tag for the most recent :func:`turn_quality_score` call (research
#: Finding 4: 172 ``turn/quality`` events score exactly 0.0, and the aggregate
#: cannot say why).  ``None`` for any non-zero score.
_LAST_QUALITY_REASON: str | None = None


def last_quality_reason() -> str | None:
    """Triage tag for the last :func:`turn_quality_score` result.

    ``None`` unless that result was exactly 0.0.  Tags: ``llm_error`` (the
    provider call failed), ``trace:error`` (the trace's ``loop_end`` outcome
    was ``error``), ``trace:<outcome>:no_final_answer`` (a loop guard stopped
    the run without a substantive answer), ``trace:interrupted`` (no
    ``loop_end`` event), ``zero_quality`` (0.0 with no other evidence).
    """
    return _LAST_QUALITY_REASON


def _zero_reason(
    llm_error: str | None,
    events: list[dict[str, Any]] | None,
) -> str:
    """Tag explaining a 0.0 quality score from the same inputs as the score."""
    if llm_error:
        return "llm_error"
    if events:
        outcome: str | None = None
        for ev in events:
            if ev.get("kind") == "loop_end":
                outcome = str(ev.get("outcome", "completed"))
        if outcome is None:
            return "trace:interrupted"
        if outcome == "error":
            return "trace:error"
        return f"trace:{outcome}:no_final_answer"
    return "zero_quality"


# ── Trace helpers ───────────────────────────────────────────────────────────


def begin_trace_turn(turn_id: str | None = None) -> None:
    """Arm turn-scoped trace-event collection for the coming turn.

    Plan item #4 residual: the turn's own trace events are buffered in
    memory (``harnessfix.tracing``) so :func:`turn_quality_score` can feed
    them to ``score_run`` at turn end.  Degrades to a no-op when harnessfix
    (or the API) is unavailable; never raises.
    """
    try:
        import harnessfix.tracing as _tr

        starter = getattr(_tr, "begin_turn", None) or getattr(_tr, "start_turn", None)
        if callable(starter):
            starter()
    except Exception:  # noqa: BLE001 - observability must not break turns
        logger.debug("Could not arm trace turn (no-op)", exc_info=True)


def append_turn_log(record: dict[str, Any]) -> None:
    """Append one turn-outcome line to ``turn_log.jsonl`` (bounded, atomic-ish).

    Harness-layer observability only (decision #014): the log feeds habit
    mining and is rewritten to its newest 500 lines whenever it grows past
    that bound, so it can never bloat the state dir.  Never raises - a broken
    or missing state dir must not break a finished turn.

    The destination is the ACTIVE session's log when a session is engaged,
    otherwise the module-level ``TURN_LOG_PATH``.  The "otherwise" read goes
    through the agent shim on purpose: this module moved out of ``agent.py``,
    so a bare read of its own (frozen) global ignored every caller that
    redirects ``agent.TURN_LOG_PATH`` - the test suite and the ``conftest``
    autouse fixture - and wrote fixture turns into the developer's live log.
    """
    try:
        import json
        import os
        from agent_core.runtime_globals import live
        from agent_core.session.context import active_paths, current_paths

        if active_paths() is not None:
            path = current_paths().turn_log_path
        else:
            path = live("TURN_LOG_PATH") or current_paths().turn_log_path
        # Session paths arrive as ``Path`` objects, the legacy override as a
        # string; normalise so the ``path + ".tmp"`` / ``dirname`` calls below
        # work for both.  Without this the session branch raised TypeError into
        # the catch-all and silently wrote nothing.
        path = os.fspath(path)
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        lines: list[str] = []
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                lines = [ln for ln in fh.read().splitlines() if ln.strip()]
        lines.append(json.dumps(record, ensure_ascii=False, default=str))
        if len(lines) > 500:
            lines = lines[-500:]
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        os.replace(tmp, path)
    except Exception:  # noqa: BLE001 - observability must not break turns
        logger.debug("Could not append turn log (no-op)", exc_info=True)


# ── Dynamic system blocks ─────────────────────────────────────────────────────

#: Marker that marks the knowledge-graph block.  Single source of truth: the
#: builder in ``prompts/context_blocks.py`` prefixes it, and
#: :func:`strip_dynamic_system_blocks` cuts at it so exactly one copy exists
#: per rebuild (same contract as ``agent_core.language.LANGUAGE_MARKER``).
KNOWLEDGE_GRAPH_MARKER = "\n\nKNOWLEDGE GRAPH"

#: Marker that marks the workspace block.  Single source of truth: the builder
#: in ``prompts/context_blocks.py`` prefixes it and the stripper below cuts at
#: it, so exactly one copy survives a rebuild (same contract as
#: ``KNOWLEDGE_GRAPH_MARKER``).
WORKSPACE_MARKER = "\n\nWORKSPACE"

#: Marker for the workspace-identity block (alias of the root in force plus a
#: warning when the request names a *different* checkout).  Kept as its own
#: marker, placed BEFORE :data:`WORKSPACE_MARKER`, so the identity lines still
#: reach the model for the default workspace — where the workspace block is
#: deliberately empty.
WORKSPACE_IDENTITY_MARKER = "\n\nWORKSPACE IDENTITY"

#: Marker for the workspace-GRANTS block: the workspaces the user has allowed
#: for this session in strict mode (see :mod:`agent_core.workspace_grant`).
#: Without it the model re-asks for a grant the user already gave, because the
#: grant lives on disk and nowhere in the prompt.
WORKSPACE_GRANTS_MARKER = "\n\nWORKSPACE GRANTS"

#: Hard cap on the rendered workspace block (system-prompt budget).  The block
#: is a few fixed lines; the cap only guards a pathological path length.
MAX_WORKSPACE_BLOCK_CHARS = 900

#: Most entries rendered in the knowledge-graph block (the graph is a curated
#: store; overflow points at ``kg show`` instead of bloating the prompt).
MAX_KG_BLOCK_LINES = 40

#: Longest one entry may occupy in the block.
MAX_KG_ENTRY_CHARS = 200

#: Hard cap on the rendered knowledge-graph block (system-prompt budget).
MAX_KG_BLOCK_CHARS = 6000


def strip_dynamic_system_blocks(text: str) -> str:
    """Remove previously injected dynamic blocks from a system prompt.

    ``chat_nlp`` rebuilds the constraints block (decision ledger), original
    goal, skill index, habits, semantic memory, file history, and plan-mode
    suffix on every turn; without stripping, a long-lived session would
    accumulate one stale copy of each block per turn.  The BASE prompt -
    everything before the first dynamic marker - is what survives.
    """
    markers = (
        "\n\nCRITICAL DESIGN CONSTRAINTS",
        "\n\nSESSION MODE: PLAN",
        "\n\nINTENT DISPLAY MODE",
        "\n\nNORMAL DISPLAY MODE",
        "\n\nQUIET DISPLAY MODE",
        "\n\nORIGINAL TASK",
        "\n\nSKILLS (on-demand procedural knowledge)",
        "\n\nUSER HABITS",
        "\n\nSEMANTIC MEMORY",
        "\n\nRECENT FILE NOTES",
        "\n\n[habits]",
        "\n\n[file history]",
        "\n\n[semantic memory]",
        # Knowledge-graph content + `kg add` steering (single source: here).
        KNOWLEDGE_GRAPH_MARKER,
        # Alias of the root in force + foreign-workspace warning.  Must be cut
        # BEFORE WORKSPACE_MARKER, which it precedes in the prompt.
        WORKSPACE_IDENTITY_MARKER,
        # Workspaces the user allowed for this session (strict mode).
        WORKSPACE_GRANTS_MARKER,
        # Absolute working root told to the model (single source: here).
        WORKSPACE_MARKER,
        # Per-turn language reminder (single source: agent_core.language).
        LANGUAGE_MARKER,
    )
    cut = len(text)
    for marker in markers:
        pos = text.find(marker)
        if pos != -1:
            cut = min(cut, pos)
    return text[:cut]


# ── Action claim helper ──────────────────────────────────────────────────────


def unverified_action_claim(user_input: str, tool_calls_made: int) -> bool:
    """Return True if the user's input looks like an unverified action claim.

    Guard: warn when a user says "done / fixed / done, all tests pass" without
    the agent having run any tools (decision #090).
    """
    claim_words = {"done", "fixed", "all", "tests", "pass", "complete", "finished"}
    input_words = set(user_input.lower().split())
    matched = claim_words & input_words
    return bool(matched) and tool_calls_made == 0
