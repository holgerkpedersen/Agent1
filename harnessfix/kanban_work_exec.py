"""Execute a Kanban "Work" request on Agent1's own turn loop.

The bridge used to stop at the claim.  ``kanban_bridge._apply_card_work``
claimed the card's issue, reported ``in-progress`` and consumed the message
while nothing ran the work — its docstring said "Executing the issue is left to
the caller that checks the claim", and no such caller existed.  The Work button
therefore queued, the card moved to ``On-going``, and no Agent1 turn happened.

This module is that missing caller, kept out of ``kanban_bridge`` on purpose:
the bridge is queue plumbing with no LLM dependency, and the inbound processor
must stay importable and testable without building an agent.

Two responsibilities:

* a registry holding the executor — the seam the bridge calls, and the seam
  tests substitute instead of reaching for a real model;
* :func:`agent_turn_worker`, the production executor, which runs ONE turn on
  the live session's agent with the card's own description as the prompt.

Failures are values, never exceptions: a Work request that cannot run reports
``{"ok": False, "error": ...}`` so the bridge can record it on the issue and
consume the message.  A raised exception would be retried three times and
dead-lettered, which is how a model hiccup becomes a lost request.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

#: Executor signature: ``(issue) -> {"ok": bool, "reply"|"error": str}``.
CardWorkExecutor = Callable[[Dict[str, Any]], Dict[str, Any]]

#: Module-level registry seam.  ``None`` means "not configured": the bridge then
#: keeps its claim-and-report behaviour instead of failing the request.
_EXECUTOR: Optional[CardWorkExecutor] = None


def register_card_work_executor(executor: Optional[CardWorkExecutor]) -> None:
    """Install *executor* as the handler for every ``card_work`` message."""
    global _EXECUTOR
    _EXECUTOR = executor
    logger.debug("card_work executor set to %r", executor)


def reset_card_work_executor() -> None:
    """Drop the registered executor (the unconfigured, claim-only state)."""
    register_card_work_executor(None)


def get_card_work_executor() -> Optional[CardWorkExecutor]:
    """Return the registered executor, or ``None`` when unconfigured."""
    return _EXECUTOR


def run_card_work(issue: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Run the registered executor for *issue*; ``None`` when unconfigured.

    ``None`` is the "execution is off" signal the bridge branches on, so an
    operator who never opted in keeps the old claim-and-report behaviour.
    A raising executor is converted to an ``ok: False`` result, because the
    bridge records outcomes as values and a raise would be retried.
    """
    executor = _EXECUTOR
    if executor is None:
        return None
    try:
        result = executor(issue)
    except Exception as exc:  # noqa: BLE001 - an outcome, never a retry storm
        logger.warning("card_work executor raised for %s: %s", issue.get("id"), exc)
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    if not isinstance(result, dict):
        return {
            "ok": False,
            "error": f"executor returned {type(result).__name__}, expected a dict",
        }
    return result


def _outcome_note(result: Dict[str, Any]) -> str:
    """One ``[work]`` evidence line describing how the run ended."""
    if result.get("ok"):
        reply = " ".join(str(result.get("reply") or "").split())
        if len(reply) > 400:
            reply = reply[:397] + "..."
        return f"[work] Agent1 ran the card: {reply or 'finished without a summary'}"
    error = " ".join(str(result.get("error") or "unknown error").split())
    if len(error) > 400:
        error = error[:397] + "..."
    return f"[work] Agent1 could not finish the card: {error}"


def execute_claimed_card(issue_id: str) -> Optional[Dict[str, Any]]:
    """Run the card's work and record the outcome on the issue.

    Called by the bridge once the claim is held, so the caller has already
    established that this session owns the card.  Returns ``None`` when
    execution is unconfigured.  The answer goes into ``evidence`` through
    ``issues.update_issue``, which also enqueues the outbound ``issue_update``,
    so the board's card shows what the run did.
    """
    from . import issues as issue_store

    issues = issue_store.load_issues()
    issue = issue_store.find_by_id(issues, issue_id)
    if issue is None:
        logger.warning("card_work: issue %s vanished before execution", issue_id)
        return None
    result = run_card_work(dict(issue))
    if result is None:
        return None
    try:
        ok, message = issue_store.update_issue(
            issues, issue_id, note=_outcome_note(result)
        )
        if ok:
            issue_store.save_issues(issues)
        logger.info("card_work %s: %s", issue_id, message)
    except Exception as exc:  # noqa: BLE001 - recording is not the primary op
        logger.warning("card_work: outcome record failed for %s: %s", issue_id, exc)
    return result


def _run_coro(coro: Any) -> Any:
    """Run *coro* from a synchronous caller, whatever thread owns the loop.

    Mirrors ``agent_core.monitoring.chat_api._run_coro``: ``asyncio.run`` raises
    when the calling thread already runs a loop, so in that case the coroutine
    is handed to a short-lived worker thread.  The inbound processor polls on a
    plain thread, but a test or a CLI drain may call from inside a loop.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    outcome: Dict[str, Any] = {}

    def _worker() -> None:
        try:
            outcome["value"] = asyncio.run(coro)
        except BaseException as exc:  # pragma: no cover - re-raised in caller
            outcome["error"] = exc

    thread = threading.Thread(target=_worker, name="card-work-turn", daemon=True)
    thread.start()
    thread.join()
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


def _shared_agent() -> Optional[Any]:
    """Return the live REPL agent of this process, if it published one."""
    try:
        import agent as agent_module
    except Exception:  # pragma: no cover - root import must not break a work item
        return None
    return getattr(agent_module, "_shared_agent", None)


def _issue_files(issue: Dict[str, Any]) -> list[str]:
    """Repo paths this issue points at, ignoring card/URL locations."""
    from .kanban_bridge import resolve_working_dir

    root = Path(resolve_working_dir())
    out: list[str] = []
    for raw in issue.get("locations") or []:
        if not isinstance(raw, str) or raw.startswith("kanban:"):
            continue
        try:
            p = Path(raw)
            target = p if p.is_absolute() else root / p
            shown = target.resolve().relative_to(root.resolve())
        except Exception:
            continue
        out.append(str(shown).replace("\\", "/"))
    return out


def build_work_prompt(issue: Dict[str, Any]) -> str:
    """Compose the single-turn prompt for *issue* from the card's own content.

    The card description is the requirement: ``evidence`` carries the body and
    ``suggested_approach`` the approach section, both filled by the bridge from
    the card text.  Repeating the card title and what Agent1 already recorded
    keeps the turn self-contained — the agent must not have to go and find out
    which card it was asked to work.
    """
    title = str(issue.get("title") or "").strip() or "(untitled card)"
    parts = [
        f'Kanban card "{title}" was sent to Agent1 with the Work button, and '
        "its card claim is now held by this session.",
        "Carry out the work the card describes, then report what you did.",
    ]
    evidence = str(issue.get("evidence") or "").strip()
    if evidence:
        parts.append(f"Card description:\n{evidence}")
    approach = str(issue.get("suggested_approach") or "").strip()
    if approach:
        parts.append(f"Approach on the card:\n{approach}")
    files = _issue_files(issue)
    if files:
        parts.append("Referenced files:\n" + "\n".join(f"- {f}" for f in files))
    parts.append(f"Issue: {issue.get('id', '')}")
    return "\n\n".join(parts)


def agent_turn_worker(
    issue: Dict[str, Any],
    *,
    agent: Optional[Any] = None,
) -> Dict[str, Any]:
    """Production executor: run ONE agent turn for *issue*.

    Returns ``{"ok": True, "reply": ...}`` or ``{"ok": False, "error": ...}``.
    Never raises: the bridge treats the result as the run's outcome.
    """
    target = agent if agent is not None else _shared_agent()
    if target is None:
        return {
            "ok": False,
            "error": (
                "no live agent session is available to run this card "
                "(start Agent1 with sync enabled so it can take Work requests)"
            ),
        }
    prompt = build_work_prompt(issue)
    # A turn that dies before _finish_turn must not return the PREVIOUS turn's
    # answer as this card's result, so clear the outcome first.
    for attr, empty in (("_last_turn_answer", ""), ("_last_turn_error", None)):
        try:
            setattr(target, attr, empty)
        except Exception:  # noqa: BLE001 - a read-only stub is not fatal
            pass
    try:
        _run_coro(target.chat_nlp(prompt))
    except Exception as exc:  # noqa: BLE001 - report, never crash the drain
        logger.warning("card_work turn failed for %s: %s", issue.get("id"), exc)
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    error = getattr(target, "_last_turn_error", None)
    if error:
        return {"ok": False, "error": str(error)}
    reply = str(getattr(target, "_last_turn_answer", "") or "").strip()
    if not reply:
        return {"ok": False, "error": "the turn produced no answer"}
    return {"ok": True, "reply": reply}


def default_executor() -> CardWorkExecutor:
    """The executor a sync-enabled boot registers for ``card_work``."""
    return agent_turn_worker


def install_default_executor_if_enabled() -> bool:
    """Register the production executor when card work is switched on.

    Two gates, both fail-closed and both opt-in: sync must be enabled and
    ``KANBAN_CARD_WORK_EXECUTE`` must be truthy.  Executing a card spends model
    time and edits the workspace, so it is never on by accident — an operator
    turns it on for the session that should take Work requests.

    Both switches are read through ``kanban_bridge.env_flag_enabled``, never a
    bare ``os.environ``: nothing bridges ``.env`` into ``os.environ``, so an
    ``os.environ``-only read made the documented ``KANBAN_CARD_WORK_EXECUTE=1``
    a dead switch — opting in and restarting still only claimed and logged the
    card.
    """
    from .kanban_bridge import env_flag_enabled, sync_enabled

    if not sync_enabled():
        return False
    if not env_flag_enabled("KANBAN_CARD_WORK_EXECUTE"):
        return False
    register_card_work_executor(default_executor())
    logger.info("Kanban card_work execution enabled for this session")
    return True


__all__ = [
    "CardWorkExecutor",
    "agent_turn_worker",
    "build_work_prompt",
    "default_executor",
    "get_card_work_executor",
    "install_default_executor_if_enabled",
    "register_card_work_executor",
    "reset_card_work_executor",
]
