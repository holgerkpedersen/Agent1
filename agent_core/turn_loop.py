"""Turn-loop core extracted from Agent (refactor step r04).

Each former ``Agent`` method is a plain module-level function that takes the
owning :class:`Agent` instance as its first parameter.  Agent-instance
methods are forwarded via ``getattr(agent, name)`` at call time so
monkeypatching and subclass overrides keep working; module-level names that
still live in ``agent.py`` are resolved lazily from the ``agent`` module
(circular-import safe).
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from datetime import datetime
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from agent_core.bootstrap import (
    CORRELATION_ID_CTX,
    CorrelationIdContext,
    get_last_metrics,
)
from agent_core.colors import gray, green, magenta, red, yellow
from agent_core.config import AgentDisplayMode
from agent_core.history_compaction import _trim_chat_history
from agent_core.llm.context_budget import provider_context_limit
from agent_core.llm.provider import is_provider_error
from agent_core.llm.tool_reply import parse_tool_reply
from agent_core.modes import filter_tool_schemas
from agent_core.run_utils import (
    append_turn_log as _append_turn_log,
    final_answer_fallback as _final_answer_fallback,
    last_quality_reason as _last_quality_reason,
    resolve_stream_fn as _resolve_stream_fn,
    turn_quality_score as _turn_quality_score,
)
from agent_core.tool_schemas import NLP_TOOL_SCHEMAS

if TYPE_CHECKING:  # pragma: no cover - typing only
    from agent import Agent
    from agent_core.llm.tool_loop import ToolLoopRunner

logger = logging.getLogger(__name__)

_SUMMARY_SYSTEM = (
    "You summarize an AI assistant's hidden chain-of-thought for a terminal "
    "UI. Return exactly one short sentence (at most 20 words), in the same "
    "language as the reasoning. Do not use tags, quotes, or preamble. "
    "Capture what the assistant is doing and why, not every detail."
)
_SUMMARY_USER = "Visible narration:\n{visible}\n\nHidden reasoning:\n{reasoning}"
_SUMMARY_INPUT_CAP = 12_000

#: Jev delivery-check (Kanban 2026-11-07, silent-ending: the model promised
#: follow-up work, emitted a tool call, then the loop ended with no clear
#: final summary — termination "answer", heuristics missed it).  A confident
#: "not delivered" verdict triggers ONE synthesis retry; UNKNOWN/error/low
#: confidence is fail-open (never worse than the status quo).  p(no) must
#: clear this bar — the Jev 1.5B model can be wrong (a trivial sanity check
#: returned FALSE at ~0.51), so we only intervene on a clear signal.
_JEV_DELIVERY_NO_THRESHOLD = 0.65
_JEV_DELIVERY_TIMEOUT_S = 25.0
_JEV_DELIVERY_SAMPLES = 3
_JEV_DELIVERY_TEXT_CAP = 3500

_JEV_DELIVERY_NOTE = (
    "You ended the turn without a clear final summary of what was "
    "accomplished. Give a concise final answer NOW (tools are not needed): "
    "state what you did, any failures or open issues, and the concrete next "
    "steps — do not promise follow-up work you have not done."
)

#: Words that assert the work is FINISHED.  Deliberately narrower than
#: :func:`_looks_incomplete`'s markers and only ever combined with the
#: evidence check below — a plain "done" in an answer is not a claim.
_COMPLETION_CLAIM_MARKERS = (
    "task complete",
    "task is complete",
    "all done",
    "is done",
    "completed",
    "finished",
    "all fixed",
    "successfully",
    "commit verified",
)

#: Sent when a run's every tool call failed but the answer claims success
#: (2026-11-16: the model called ``run(pytest)``, the full-suite gate refused
#: it, and the next answer was "Task complete ... Commit hash verified" —
#: inverting a refusal into a fabricated completion).
_EVIDENCE_NOTE = (
    "You called tools this turn but none of them succeeded — every result was "
    "an error, a refusal or empty. You cannot have completed the work, so do "
    "not say it is done. Report exactly what failed (quote the tool result), "
    "what is still unverified, and the next concrete step. If a different, "
    "valid call would make progress, make it now instead of explaining."
)

#: Same guard, zero-call variant: the answer claims the work is finished
#: without a single tool call in an imperative turn.
_NO_WORK_NOTE = (
    "You answered without calling a single tool this turn, so nothing was "
    "done and you cannot know the outcome. Do not claim the work is complete. "
    "Either take the action with a tool now, or state plainly that you did "
    "nothing and what remains."
)


#: How an answer admits that a tool did not work.  A turn whose every call
#: failed is fine when the text says so — the guard only intervenes when the
#: answer hides the failure (or claims success over it).
_FAILURE_ACK_MARKERS = (
    "refus",
    "error",
    "failed",
    "could not",
    "couldn't",
    "unable",
    "not run",
    "did not",
    "didn't",
    "blocked",
    "no changes",
    "nothing was",
    "not verified",
)


def _acknowledges_failure(text: str) -> bool:
    """True when *text* reports that something did not work."""
    low = (text or "").lower()
    return any(marker in low for marker in _FAILURE_ACK_MARKERS)


def _claims_completion(text: str) -> bool:
    """True when *text* asserts that the work is finished."""
    low = (text or "").lower()
    return any(marker in low for marker in _COMPLETION_CLAIM_MARKERS)


#: Imperative openers that ask the agent to CHANGE workspace state.  Used only
#: together with the all-calls-failed evidence check: a question ("how do I
#: run the tests?") is never treated as a work order.
_ACTION_REQUEST_RE = re.compile(
    r"\b(run|execute|create|write|add|implement|fix|repair|refactor|update|"
    r"change|edit|delete|remove|install|build|test|commit|push|merge|"
    r"migrate|debug|verify|continue)\b",
    re.I,
)


def _is_action_request(user_input: str) -> bool:
    """True when the user asked the agent to DO something (not a question)."""
    text = (user_input or "").strip()
    if not text or "?" in text:
        return False
    return bool(_ACTION_REQUEST_RE.search(text))


def _action_request_without_evidence(user_input: str, loop: Any) -> bool:
    """True when an imperative request produced ONLY failed tool calls.

    The 2026-11-16 turn: "continue with the current work" -> the model called
    ``run(pytest)``, the full-suite gate refused it, and the turn ended with
    "Task complete" after 161s.  One attempt, zero evidence, request unserved.
    Such a turn must not be allowed to end silently: continue once (the caller
    marks the post-answer nudge as spent) so the model either makes a valid
    call or reports the refusal honestly.  Questions are excluded, so an
    explanatory answer is never chained.
    """
    if not _is_action_request(user_input):
        return False
    made = int(getattr(loop, "tool_calls_made", 0) or 0)
    failed = int(getattr(loop, "tool_calls_failed", 0) or 0)
    return made > 0 and failed >= made


async def _jev_answer_delivered(
    user_input: str, final_text: str, *, workspace: str | None = None
) -> bool | None:
    """Jev yes/no: did *final_text* deliver the request?

    Returns ``True`` (delivered / don't intervene), ``False`` (confidently
    NOT delivered — trigger one synthesis retry), or ``None`` (could not
    judge: unavailable, timeout, abstained, or ambiguous — fail-open).
    Never raises: a broken Jev path must never block or degrade the turn.
    """
    text = (final_text or "").strip()
    if not text:
        # Empty final answer never delivered - but under the test/opt-out
        # kill-switch, fail-open (no forced retry) to keep scripted tests
        # deterministic.  Live runs (kill-switch off) catch this.
        return None if os.getenv("AGENT_NO_JEV_DELIVERY_CHECK") else False
    # Kill-switch disables the *LLM* judgment.
    if os.getenv("AGENT_NO_JEV_DELIVERY_CHECK"):
        return None
    try:
        from agent_core.jev_engine import KIND_YESNO, JevQuestion, build_jev_engine

        question = (
            "Given the user's request and the assistant's final message, did "
            "the assistant clearly report what was accomplished (and any "
            "failures or next steps) as a finished response — rather than "
            "stopping mid-task or leaving promised follow-up work undone?\n\n"
            f"USER REQUEST (truncated):\n{(user_input or '')[:1200]}\n\n"
            f"ASSISTANT FINAL MESSAGE (truncated):\n{text[:_JEV_DELIVERY_TEXT_CAP]}"
        )
        eng = build_jev_engine(
            source="delivery-check",
            mechanism="vote",
            samples=_JEV_DELIVERY_SAMPLES,
            timeout=_JEV_DELIVERY_TIMEOUT_S,
            log_workspace=workspace,
        )
        res = await asyncio.wait_for(
            eng.decide(JevQuestion(kind=KIND_YESNO, text=question)),
            timeout=_JEV_DELIVERY_TIMEOUT_S + 10.0,
        )
        if res.abstentions >= res.n or res.error:
            return None
        p_no = float((res.probabilities or {}).get("no", 0.0))
        if p_no >= _JEV_DELIVERY_NO_THRESHOLD:
            return False
        return True
    except Exception:  # noqa: BLE001 - Jev is advisory; fail-open
        return None


def _agent_mod() -> Any:
    """The ``agent`` module, resolved lazily (agent.py imports this module)."""
    import agent as _agent_mod

    return _agent_mod


def _intent_summary_fn(agent: "Agent") -> Callable[[str], Awaitable[str]] | None:
    """The cached ``command -> intent sentence`` callback for *agent*, or ``None``.

    The summariser is built ONCE per agent and reused for every turn: it holds
    the small-model provider and a per-command cache, and rebuilding either per
    round would cost a provider construction each time.  ``None`` means "no
    summariser" (no Jev model configured, provider unbuildable) — the display
    then keeps its heuristic phrase.
    """
    cached = getattr(agent, "_intent_summary_fn_cache", None)
    if cached is not None:
        return cached
    try:
        from agent_core.llm.intent_summary import build_intent_summary_fn

        fn = build_intent_summary_fn()
    except Exception:  # noqa: BLE001 - display helper, never fatal
        fn = None
    setattr(agent, "_intent_summary_fn_cache", fn)
    return fn


async def _run_chained_tool_loop(
    agent: "Agent",
    user_input: str,
    messages: list[dict[str, Any]],
    display_mode: AgentDisplayMode,
    seen_calls: dict[tuple[str, str], int],
) -> tuple[str, list[dict[str, Any]], str | None, ToolLoopRunner]:
    """Run :class:`ToolLoopRunner`, auto-continuing unfinished tasks.

    Returns ``(final_text, final_messages, llm_error, loop)``.  *llm_error*
    carries a provider-level failure (reasoning-budget exhaustion, HTTP
    error, unreachable server, ...) — such a failure must never be mistaken
    for a model answer, fed into auto-continue chaining, or printed as the
    green final answer.  *loop* exposes observability stats for the
    final-answer fallback.

    Auto-continue rules: a "cap" verdict (budget ran out while
    progressing), an "answer" that signals unfinished work, or a
    "no_progress" verdict whose forced answer STILL signals unfinished
    work justify another run (up to ``_MAX_CHAINED_RUNS``).  Plain
    "stuck"/"no_progress" verdicts mean the model is not making progress —
    continuing would only re-enter the same loop.  A byte-identical
    repeated answer stops chaining: the model is stuck, not working.
    """
    mod = _agent_mod()
    llm_error: list[str] = []

    async def llm_chat_fn(
        msgs: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> tuple[str, list[dict[str, Any]]]:
        """Call the LLM with tools; normalize the reply into an assistant
        message (structured ``tool_calls`` or recovered text-form calls) so
        ToolLoopRunner can execute them."""
        raw = await agent.llm.chat(
            msgs, tools=tools,
            disable_thinking=not getattr(agent, "_thinking_enabled", False),
        )
        if raw.startswith("[Error") or raw.startswith("[LM Studio"):
            if not llm_error:
                llm_error.append(raw)
            return (raw, msgs)
        return parse_tool_reply(
            raw, msgs, repair_arguments=mod._repair_tool_arguments
        )

    async def summarize_reasoning(reasoning: str, visible: str) -> str:
        """One extra LLM call to condense leaked ``<think>`` reasoning."""
        payload = _SUMMARY_USER.format(
            visible=visible[:2_000],
            reasoning=reasoning[:_SUMMARY_INPUT_CAP],
        )
        raw = await agent.llm.chat(
            [
                {"role": "system", "content": _SUMMARY_SYSTEM},
                {"role": "user", "content": payload},
            ],
            tools=None,
            max_tokens=192,
            disable_thinking=True,
        )
        if not isinstance(raw, str) or is_provider_error(raw):
            return ""
        return raw

    final_text = ""
    final_messages = messages
    continuations = 0
    last_answer = ""
    jev_delivery_checked = False
    with CorrelationIdContext() as turn_cid:
        agent._turn_run_id = turn_cid
        mod._begin_trace_turn()
        while True:
            trace_writer = (
                mod.TraceWriter(
                    meta={
                        "model": agent.model_name,
                        "profile": getattr(agent.llm, "_profile_name", None) or "",
                        "session": getattr(agent, "session_id", ""),
                    }
                )
                if mod.trace_enabled() and mod.TraceWriter is not None
                else None
            )
            if trace_writer is not None:
                trace_writer.emit_task_begin(user_input)
            agent._active_trace_writer = trace_writer
            agent._pending_effects = [] if trace_writer is not None else None
            # Extract the model's REAL context window (providers opt in via a
            # `context_limit` attribute — LM Studio from the native /models
            # catalog, Lemonade from its /models) so in-loop compaction
            # bounds the prompt to what this model can actually accept.
            _ctx_tokens = provider_context_limit(getattr(agent.llm, "_provider", None))
            # Mid-run steering: hand the loop this agent's inbox so a message
            # typed while the run is in flight reaches the model at the next
            # safe checkpoint.  ``drain`` clears the queue, so it is passed as
            # a bound method (never called during construction).
            # Resolved with getattr: an agent-like object without the accessor
            # (test doubles, minimal harnesses) runs unsteered instead of
            # raising AttributeError mid-turn.
            _steer_fn = getattr(agent, "steering_queue", None)
            _steer = _steer_fn() if callable(_steer_fn) else None
            loop = mod.ToolLoopRunner(
                max_iterations=150,
                display_mode=display_mode,
                trace=trace_writer,
                context_limit_tokens=_ctx_tokens,
                emit_thinking=getattr(agent, "_emit_thinking", None),
                emit_tool=getattr(agent, "_emit_tool", None),
                steering_source=getattr(_steer, "drain", None),
            )
            final_text, final_messages = await loop.run(
                messages=final_messages,
                llm_chat_fn=llm_chat_fn,
                execute_tool_fn=getattr(agent, "_execute_tool_call"),
                tools=filter_tool_schemas(NLP_TOOL_SCHEMAS, agent.mode),
                seen_calls=seen_calls,
                effects_fn=getattr(agent, "_take_trace_effects"),
                stream_fn=_resolve_stream_fn(agent.llm),
                reasoning_summary_fn=summarize_reasoning,
                command_summary_fn=_intent_summary_fn(agent),
            )
            agent._pending_effects = None
            agent._active_trace_writer = None
            if trace_writer is not None:
                trace_writer.close()
            reason = loop.termination_reason
            _run_outcome = 1.0 if not llm_error else 0.0
            _run_success = bool(not llm_error and reason in ("answer", "cap"))
            _metrics = get_last_metrics(getattr(agent.llm, "_provider", None))
            getattr(agent, "_record_llm_experience")(
                action="llm_decision",
                outcome=_run_outcome,
                context={
                    "model": agent.model_name,
                    "profile": getattr(agent.llm, "_profile_name", None) or "",
                    "verdict": reason,
                    "continuations": continuations,
                    "final_text_len": len(final_text),
                },
                success=_run_success,
                decision_prompt=final_messages,
                run_id=agent._turn_run_id or CORRELATION_ID_CTX.get() or None,
                latency_ms=getattr(_metrics, "latency_ms", None),
                token_usage=getattr(_metrics, "total_tokens", None),
            )
            if llm_error:
                break
            unverified = reason in (
                "answer",
                "no_progress",
            ) and mod._unverified_action_claim(
                user_input, getattr(loop, "tool_calls_made", 0) or 0
            )
            needs_more = (
                reason == "cap"
                or unverified
                or (
                    reason in ("answer", "no_progress")
                    and mod._looks_incomplete(final_text)
                )
            )
            # Claim-vs-evidence guard (deterministic, one shot): a run whose
            # EVERY tool call failed cannot have finished the task.  Fires when
            # the answer claims success, or when the user asked for an ACTION
            # and nothing worked — the model either fabricates a result (2026-
            # 11-16: "Task complete ... commit verified" after the pytest gate
            # refused its only call) or stops after one refusal.  Needs no model
            # call; the Jev verdict missed this case (p(no)=0.33).
            _made = int(getattr(loop, "tool_calls_made", 0) or 0)
            _failed = int(getattr(loop, "tool_calls_failed", 0) or 0)
            _imperative = _is_action_request(user_input)
            _claims = _claims_completion(final_text)
            no_tool_evidence = _made > 0 and _failed >= _made
            # Zero calls + an imperative request + a completion claim is the
            # same lie one level earlier: "done" without doing anything.
            no_work_claim = _made == 0 and _imperative and _claims
            fabricated_completion = (
                not needs_more
                and reason == "answer"
                and not llm_error
                and not jev_delivery_checked
                and (no_tool_evidence or no_work_claim)
                and not _acknowledges_failure(final_text)
                and (
                    _claims
                    or _action_request_without_evidence(user_input, loop)
                )
            )
            if fabricated_completion:
                jev_delivery_checked = True  # share the one post-answer nudge
                if continuations < mod._MAX_CHAINED_RUNS:
                    if display_mode == AgentDisplayMode.NORMAL:
                        print(
                            gray(
                                "  · nothing this turn actually worked — asking "
                                "for an honest next step"
                            )
                        )
                    elif display_mode != AgentDisplayMode.QUIET:
                        print(
                            magenta("\n  [evidence-check] ")
                            + yellow(
                                "every tool call this turn failed or was "
                                "refused — requesting an honest report and a "
                                "different approach.\n"
                            )
                        )
                    continuations += 1
                    final_messages = list(final_messages) + [
                        {
                            "role": "user",
                            "content": (
                                _NO_WORK_NOTE if _made == 0 else _EVIDENCE_NOTE
                            ),
                            mod._CONTINUE_NOTE_TAG_KEY: mod._CONTINUE_NOTE_TAG,
                        }
                    ]
                    continue
            # Jev delivery-check (one-shot, fail-open): catches the silent-ending
            # case heuristics miss — the loop ended with reason "answer" after real
            # tool work, but the model never delivered a clear final summary (it
            # stopped on dangling narration / promised follow-up).  Only intervene
            # on a CONFIDENT "not delivered" verdict; UNKNOWN/error -> no change.
            if (
                not needs_more
                and reason == "answer"
                and not llm_error
                and not jev_delivery_checked
                and (
                    getattr(loop, "tool_calls_made", 0) > 0
                    or not (final_text or "").strip()
                )
            ):
                jev_delivery_checked = True
                delivered = await _jev_answer_delivered(
                    user_input,
                    final_text,
                    workspace=str(getattr(agent, "workspace", "") or ""),
                )
                if delivered is False and continuations < mod._MAX_CHAINED_RUNS:
                    if display_mode == AgentDisplayMode.NORMAL:
                        print(
                            gray(
                                "  · the answer looked unfinished — asking for a "
                                "clear summary"
                            )
                        )
                    elif display_mode != AgentDisplayMode.QUIET:
                        print(
                            magenta("\n  [delivery-check] ")
                            + yellow(
                                "final answer looks unfinished"
                                " — requesting a clear summary.\n"
                            )
                        )
                    continuations += 1
                    final_messages = list(final_messages) + [
                        {
                            "role": "user",
                            "content": _JEV_DELIVERY_NOTE,
                            mod._CONTINUE_NOTE_TAG_KEY: mod._CONTINUE_NOTE_TAG,
                        }
                    ]
                    continue
            if needs_more and continuations < mod._MAX_CHAINED_RUNS:
                if final_text and final_text == last_answer:
                    if display_mode == AgentDisplayMode.NORMAL:
                        print(
                            gray(
                                "  · stopped — the model repeated the same answer"
                            )
                        )
                    elif display_mode != AgentDisplayMode.QUIET:
                        print(
                            magenta("\n  [stopped] The model repeated the same answer ")
                            + yellow("twice — ending the turn. ")
                            + gray(
                                "Rephrase or ask something more specific to continue.\n"
                            )
                        )
                    break
                last_answer = final_text
                continuations += 1
                note = mod._VERIFY_NOTE if unverified else mod._CONTINUE_NOTE
                if display_mode == AgentDisplayMode.NORMAL:
                    print(
                        gray(
                            "  · not finished yet — continuing automatically"
                        )
                    )
                elif display_mode != AgentDisplayMode.QUIET:
                    why = {
                        "cap": "iteration budget exhausted",
                        "answer": "answer signals unfinished work",
                        "no_progress": "the final answer signals unfinished work",
                    }.get(reason, reason)
                    if unverified:
                        why = "answer claimed repo state without calling git"
                    print(
                        magenta(f"\n  [auto-continue] Run {continuations}: ")
                        + yellow(f"{why} — continuing automatically.\n")
                    )
                final_messages = list(final_messages) + [
                    {
                        "role": "user",
                        "content": note,
                        mod._CONTINUE_NOTE_TAG_KEY: mod._CONTINUE_NOTE_TAG,
                    }
                ]
                continue
            if (
                reason in ("stuck", "no_progress")
                and display_mode != AgentDisplayMode.QUIET
            ):
                if display_mode == AgentDisplayMode.NORMAL:
                    print(
                        gray(
                            "  · stopped — no new progress; the answer above is "
                            "the best it produced"
                        )
                    )
                else:
                    print(
                        magenta("\n  [stopped] The model stopped making progress ")
                        + yellow(
                            "stuck on repeated calls"
                            if reason == "stuck"
                            else "too many calls without making new progress"
                        )
                        + gray(
                            "The answer above is the best it produced — rephrase "
                            "or ask something more specific to continue.\n"
                        )
                    )
            break
    final_messages = [
        m
        for m in final_messages
        if m.get(mod._CONTINUE_NOTE_TAG_KEY) != mod._CONTINUE_NOTE_TAG
    ]
    return (final_text, final_messages, llm_error[0] if llm_error else None, loop)


def _reset_failover_notice(agent: "Agent") -> None:
    """Drop any pending failover notice on the wrapped provider.

    Called once at turn start so a failover that happened in an EARLIER
    turn is never reported again (the record would otherwise be stale
    forever).  No-op when the provider is not a failover chain.
    """
    reset = getattr(
        getattr(agent.llm, "_provider", None), "reset_failover_notice", None
    )
    if callable(reset):
        try:
            reset()
        except Exception:
            logger.debug("failover notice reset failed (no-op)", exc_info=True)


def _report_failover(agent: "Agent") -> None:
    """Print which LLM answered when a failover happened this turn.

    Failover is currently invisible to the user: the switch is only a
    ``logger.warning`` in :class:`FailoverProvider`, so the REPL silently
    answers from a different model than the one the user selected — which
    looks like a hallucination when the answer style changes.  This prints
    one line naming the model that answered and what was skipped.

    Honours the display-mode contract: suppressed in QUIET, which promises
    only the final answer.  Never raises — reporting must not kill a turn.
    """
    try:
        notice = getattr(getattr(agent.llm, "_provider", None), "last_failover", None)
        if not notice:
            return
        mode = _agent_mod()._resolve_display_mode()
        if mode == AgentDisplayMode.QUIET:
            return
        answered = (
            notice.get("answered_model")
            or notice.get("answered_provider")
            or "next provider"
        )
        attempted = notice.get("attempted") or []
        if mode == AgentDisplayMode.NORMAL:
            print(gray(f"  · answered by {answered}"))
            return
        skipped = ", ".join(
            (str(a.get("model") or a.get("provider") or "?") for a in attempted)
        )
        print(
            magenta(
                f"\n  [failover] answered by {answered}"
                + (f" after {skipped} unreachable" if skipped else "")
            )
        )
        for entry in attempted:
            err = str(entry.get("error") or "").strip()
            if err:
                print(gray(f"    skipped {err[:160]}"))
    except Exception:
        logger.debug("failover report failed (no-op)", exc_info=True)


def _finish_turn(
    agent: "Agent",
    final_text: str,
    llm_error: str | None,
    loop: ToolLoopRunner,
    display_mode: AgentDisplayMode,
) -> None:
    """Bound + persist the conversation and print the turn outcome.

    The final answer is ALWAYS printed — in every display mode, including
    QUIET (which only hides intermediate tool output, per the display-mode
    contract: "only the final answer is printed").
    """
    # Phase 3 of the autonomous-decision plan: the turn's own messages must be
    # read BEFORE ``_trim_chat_history`` can drop them — the collector needs the
    # user's text as its "was this asked for?" reference.
    try:
        _turn_messages = list(agent._chat_messages_since_turn_start())
    except Exception:
        logger.debug("turn message capture failed (no-op)", exc_info=True)
        _turn_messages = []
    agent._chat_history = _trim_chat_history(agent._chat_history, agent._original_goal)
    mutated_files = getattr(agent, "_mutating_files_this_turn")()
    duration: float | None = None
    try:
        started = getattr(agent, "_turn_started_at", None)
        duration = (
            round((datetime.now() - started).total_seconds(), 3) if started else None
        )
        tail = str(getattr(agent, "_last_user_input", "") or "")[-200:]
        record = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "session": getattr(agent, "session_id", ""),
            "user_input_tail": tail,
            "mutated_files": list(mutated_files or []),
            "llm_error": bool(llm_error),
            "duration": duration,
        }
        _append_turn_log(record)
        getattr(agent, "_record_llm_experience")(
            action="chat_turn",
            outcome=0.0 if llm_error else 1.0 if mutated_files else 0.7,
            context={
                "plan_mode": bool(agent.is_plan_mode()),
                "files": list(mutated_files or []),
            },
            decision_prompt=str(getattr(agent, "_last_user_input", "") or "") or None,
            run_id=agent._turn_run_id or CORRELATION_ID_CTX.get() or None,
        )
        _quality = _turn_quality_score(llm_error, mutated_files)
        _agent_mod().record_turn_outcome(
            str(getattr(agent, "_last_user_input", "") or ""),
            profile_name=getattr(agent.llm, "_profile_name", None),
            success=not llm_error,
            latency_seconds=duration,
            provider=getattr(agent.llm, "_provider", None),
            mutated_files=list(mutated_files or []),
            quality=_quality,
        )
        if _quality is not None:
            from agent_core.monitoring.metrics_file import append_event

            # Research Finding 4: a 0.0 score is a distinct failure mode, not
            # a low gradient — carry its triage tag so the 172 zero-quality
            # events can be explained without replaying the traces.
            _reason = _last_quality_reason() if _quality == 0.0 else None
            if _reason:
                append_event("turn", "quality", float(_quality), reason=_reason)
            else:
                append_event("turn", "quality", float(_quality))
    except Exception:
        logger.debug("Turn-outcome hooks failed (no-op)", exc_info=True)
    # Phase 3 of the autonomous-decision plan: summarise what this turn decided
    # on its own, from the calls and discrepancies buffered at the tool hook.
    # Its own guard: collection is review bookkeeping and must never fail a
    # finished turn.  Promotion already happened per call (Phase 1), so this
    # cannot duplicate a ledger entry.
    try:
        _collect = getattr(agent, "_collect_autonomous_decisions_from_turn", None)
        if callable(_collect):
            _collect(_turn_messages)
    except Exception:
        logger.debug("turn decision collection failed (no-op)", exc_info=True)
    # Distil this turn into the workspace's semantic-memory ledger: the
    # ``SEMANTIC MEMORY`` prompt block had a reader, a ranker and a renderer
    # but no writer, so it was permanently empty.  ``_turn_messages`` are read
    # here on purpose — ``_trim_chat_history`` above dropped the oldest ones
    # from history, and ``mutated_files`` is what makes a turn worth
    # remembering.  Heuristic only (no LLM, no VRAM) and its own guard:
    # remembering must never fail a finished turn.
    try:
        if _turn_messages or mutated_files:
            from agent_core.memory.distill import record_turn

            record_turn(
                agent._effective_ws_dir(),
                _turn_messages,
                mutated_files,
                goal=getattr(agent, "_original_goal", None) or None,
            )
    except Exception:
        logger.debug("semantic memory distillation failed (no-op)", exc_info=True)
    getattr(agent, "_snapshot_session_meta", lambda **_: None)(turn=True)
    getattr(agent, "_save_chat_history")()
    getattr(agent, "_save_memory")()
    clean = re.sub("</?tool_call>", "", final_text)
    clean = re.sub("</?function_call>", "", clean)
    # Expose the turn outcome on the instance: a caller that does not read this
    # terminal (the dashboard chat runs the SAME pipeline) needs the answer and
    # the error as data instead of scraping stdout.
    agent._last_turn_answer = clean.strip()
    agent._last_turn_error = llm_error
    if llm_error:
        err = llm_error.strip()
        print(yellow("\n  [llm-error] The model did not produce a usable response:"))
        print(red(f"  {err[:400]}"))
        if "reasoning" in err.lower():
            print(
                yellow("  The reasoning model exhausted its thinking budget. ")
                + gray(
                    "Switch to a non-reasoning model "
                    "(model <name>) or retry the request.\n"
                )
            )
        agent._nlp_workspace = None
        return
    if display_mode == AgentDisplayMode.CLEAN:
        _NARRATION_PREFIX = re.compile(
            "^\\s*(i\\s+(will|'ll|going\\sto|am\\ngoing)|let\\s+me)\\b", re.I
        )
        if _NARRATION_PREFIX.match(clean):
            clean = "Plan: " + clean.strip()
    if display_mode == AgentDisplayMode.NORMAL and not getattr(
        loop, "final_answer_streamed", False
    ):
        # One blank line separates the turn's thinking/evidence from the answer.
        # A streamed answer already started on its own line live.
        print()
    if clean.strip():
        if not getattr(loop, "final_answer_streamed", False):
            try:
                from agent_core.rich_render import render_markdown

                render_markdown(clean)
            except Exception:
                print(green(clean))
    else:
        print(yellow(_final_answer_fallback()))
    if agent.is_plan_mode() and clean.strip():
        getattr(agent, "_persist_plan_answer")(clean)
    if display_mode == AgentDisplayMode.NORMAL:
        # Opencode-style turn footer: how long it took, how many steps ran and
        # which files changed — the only metadata a normal chat needs.
        footer = _normal_turn_footer(duration, loop, mutated_files)
        if footer:
            print()
            print(gray(footer))
            shown = ", ".join(_relative_path(agent, f) for f in mutated_files[:5])
            more = (
                f" (+{len(mutated_files) - 5} more)"
                if len(mutated_files) > 5
                else ""
            )
            if shown:
                print(gray(f"    {shown}{more}"))
    elif mutated_files and clean.strip():
        getattr(agent, "_print_self_review_note")(mutated_files)
    agent._nlp_workspace = None


def _relpath_for_display(path: str, workspace: str) -> str:
    """Workspace-relative, forward-slash path for display (never raises).

    Paths arrive in either Windows (``C:\\Dev\\Agent1\\src\\main.py``) or POSIX
    (``/home/user/project/src/main.py``) form, independent of the host running
    the code.  On POSIX a backslash is an ordinary filename character, so
    ``os.path.relpath`` on a Windows-style path resolves it against the CWD and
    returns a garbage ``../C:/Dev/Agent1/src/main.py`` (ubuntu CI failure).
    Normalizing the separators up front makes both forms work on both hosts.
    """
    norm_ws = workspace.replace("\\", "/")
    norm_path = path.replace("\\", "/")
    try:
        rel = os.path.relpath(norm_path, norm_ws)
    except (ValueError, AttributeError):
        # Cross-drive on Windows, or a non-string workspace: report the
        # absolute path in display form rather than exploding.
        return norm_path
    return rel.replace("\\", "/")


def _relative_path(agent: "Agent", path: str) -> str:
    """Workspace-relative, forward-slash path for display (never raises)."""
    try:
        return _relpath_for_display(path, agent.workspace)
    except (ValueError, AttributeError):
        return str(path)


def _normal_turn_footer(
    duration: float | None, loop: Any, mutated_files: list[str] | None
) -> str:
    """One dim metadata line closing a NORMAL turn.

    Reports only what a chat user cares about — duration, executed steps and
    changed files.  Tool names, token counts and exit codes stay out: they are
    implementation detail, not part of the story.
    """
    parts: list[str] = []
    if duration is not None:
        parts.append(f"{duration:.1f}s")
    steps = int(getattr(loop, "tool_calls_made", 0) or 0)
    if steps:
        parts.append(f"{steps} step" + ("s" if steps != 1 else ""))
    files = list(mutated_files or [])
    if files:
        parts.append(
            f"{len(files)} file"
            + ("s" if len(files) != 1 else "")
            + " changed"
        )
    if not parts:
        return ""
    # A run that stopped on the cap/stuck/no-progress guard must not claim
    # success in the footer — the "stopped" note above says otherwise.
    reason = str(getattr(loop, "termination_reason", "answer") or "answer")
    marker = "  ✓ done · " if reason == "answer" else "  ! ended early · "
    return marker + " · ".join(parts)


def _mutating_files_this_turn(agent: "Agent") -> list[str]:
    """Files written/edited by this turn (plan item B-#6).

    The NLP write/edit handlers append a ``[verify] py_compile ✓`` line to
    their result — that line is the per-file mutation marker.  Scanning it
    keeps this zero-cost while the loop runs; no extra bookkeeping.

    Only messages from the CURRENT turn (at or after ``_turn_start_index``,
    set at the top of :meth:`chat_nlp`) are scanned.  A session restored
    from chat_history.json contains tool results from previous sessions;
    without this boundary the self-review note would list stale files
    after every restart.
    """
    marker = "[verify] py_compile"
    files: list[str] = []
    history = agent._chat_history
    start = max(0, min(agent._turn_start_index, len(history)))
    for idx in range(start, len(history)):
        m = history[idx]
        if m.get("role") != "tool":
            continue
        content = str(m.get("content") or "")
        if marker not in content:
            continue
        first_line = content.splitlines()[0] if content else ""
        for prefix in ("Written ", "Edited ", "Skipped "):
            if first_line.startswith(prefix):
                path = first_line[len(prefix) :]
                if path.endswith(")"):
                    path = path.rsplit("(", 1)[0].strip()
                if path and path not in files:
                    files.append(path)
                break
    return files


def _print_self_review_note(agent: "Agent", mutated_files: list[str]) -> None:
    """Post-mutation self-review reminder (plan item B-#6).

    py_compile proves a file PARSES — not that it does what was asked.
    This prints one short nudge listing the changed files so the user
    knows exactly what to double-check (or ask the agent to re-verify).
    """

    def _short(f: str) -> str:
        try:
            return _relpath_for_display(f, agent.workspace)
        except (ValueError, AttributeError):
            return f

    shown = ", ".join((_short(f) for f in mutated_files[:6]))
    more = f" (+{len(mutated_files) - 6} more)" if len(mutated_files) > 6 else ""
    print(
        magenta(
            f"\n  [self-review] This turn changed {len(mutated_files)} "
            f"file(s): {shown}{more}. py_compile verified syntax "
            f"only — run 'tests' or 'git diff' to confirm behaviour."
        )
    )


def check_stale_files(agent: "Agent") -> list[str]:
    """Return files whose mtime has changed since last read."""
    stale = []
    for path in list(agent._file_mtimes):
        try:
            if os.path.getmtime(path) != agent._file_mtimes[path]:
                stale.append(path)
        except FileNotFoundError:
            stale.append(path)
        except OSError as e:
            logger.warning("Could not stat %s: %s", path, e)
    return stale


def invalidate_stale(agent: "Agent") -> int:
    """Remove stale entries from memory. Returns count of invalidated files."""
    stale = check_stale_files(agent)
    for path in stale:
        agent._file_mtimes.pop(path, None)
        agent._files_read.discard(path)
    if stale:
        agent._semantic_index.clear()
    return len(stale)
