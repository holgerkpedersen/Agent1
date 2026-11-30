"""Phase 0 - JSONL trace capture for ToolLoopRunner runs.

One JSONL trace per task at reports/traces/{task_id}.jsonl.  Every event is
tagged with a harness layer facet and the active correlation id (single
canonical source: agent_core.context_management.CORRELATION_ID_CTX).

Tracing is opt-OUT: AGENT_NO_TRACE=1 disables it.  When no TraceWriter is
attached to a run, byte-identical behaviour is preserved (zero change to the
LLM request payloads).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Protocol

from agent_core.context_management import CORRELATION_ID_CTX

logger = logging.getLogger(__name__)

TRACE_DIR = Path("reports") / "traces"

#: HarnessFix layer facets - every event carries exactly one.
LAYER_EXECUTION = "execution_environment"
LAYER_TOOL_INTERFACE = "tool_interface"
LAYER_CONTEXT = "context"
LAYER_LIFECYCLE = "lifecycle"
LAYER_OBSERVABILITY = "observability"
LAYER_VERIFICATION = "verification"
LAYER_GOVERNANCE = "governance"
LAYERS: frozenset[str] = frozenset(
    {
        LAYER_EXECUTION,
        LAYER_TOOL_INTERFACE,
        LAYER_CONTEXT,
        LAYER_LIFECYCLE,
        LAYER_OBSERVABILITY,
        LAYER_VERIFICATION,
        LAYER_GOVERNANCE,
    }
)

#: Event kinds emitted by the instrumented tool loop (spec section 3.1).
KIND_STEP_START = "step_start"
KIND_LLM_RESPONSE = "llm_response"
KIND_TOOL_CALL = "tool_call"
KIND_TOOL_RESULT = "tool_result"
KIND_TOOL_ERROR = "tool_error"
KIND_GUARD_TRIGGERED = "guard_triggered"
KIND_LOOP_END = "loop_end"
#: Emitted once per task (by the caller, before the loop starts): carries
#: the user prompt, model and profile so a trace is self-describing for the
#: human review gate and cross-model corpus comparison (decision #050).
KIND_TASK_BEGIN = "task_begin"
#: Emitted once per run by the tool loop when the attached provider reports
#: real usage counts (plan ARCH item 14).  Token facts, never estimates: no
#: event is written when the provider omits usage.
KIND_TOKEN_USAGE = "token_usage"
KINDS: frozenset[str] = frozenset(
    {
        KIND_STEP_START,
        KIND_LLM_RESPONSE,
        KIND_TOOL_CALL,
        KIND_TOOL_RESULT,
        KIND_TOOL_ERROR,
        KIND_GUARD_TRIGGERED,
        KIND_LOOP_END,
        KIND_TASK_BEGIN,
        KIND_TOKEN_USAGE,
    }
)

#: Guards whose firing must be recorded together with the injected note text.
GUARD_DEADLINE = "deadline"
GUARD_STUCK = "stuck"
GUARD_NO_MUTATION = "no_mutation"
GUARD_BUDGET = "budget_exhausted"
#: Mid-run user steering injected by the tool loop (agent_core.steering).
#: Not a guard in the stopping sense — it records that the user's words landed.
GUARD_STEERING = "steering"

#: Caps on what is persisted.  The model ALWAYS receives the full payload;
#: these bounds only keep trace files small (spec: "result truncated to a cap").
RESULT_CAP = 2000
TEXT_CAP = 1000
#: Cap for the user prompt stored in the task_begin event — prompts can be
#: pasted documents; the trace only needs enough to identify the task.
PROMPT_CAP = 500


class TraceSink(Protocol):
    """Minimal contract the tool loop uses to emit trace events."""

    def emit(self, event: dict[str, Any]) -> None: ...


def trace_enabled() -> bool:
    """Opt-out toggle: AGENT_NO_TRACE=1 (or true/yes/on) disables tracing."""
    raw = os.environ.get("AGENT_NO_TRACE", "").strip().lower()
    return raw not in ("1", "true", "yes", "on")


def truncate(text: str, cap: int) -> str:
    """Bound a payload field for the trace file (full text still reaches LLM)."""
    if len(text) <= cap:
        return text
    return text[:cap] + f"...[truncated {len(text) - cap} chars]"


#: Cap on the in-memory turn buffer: the NEWEST ``TURN_EVENTS_CAP`` records of
#: an armed turn are kept (``loop_end`` carries the outcome, so the tail is
#: exactly what a per-turn scorer needs).
TURN_EVENTS_CAP = 2000

_TURN_LOCK = threading.Lock()
_TURN_EVENTS: list[dict[str, Any]] = []
_TURN_ARMED = False


def _buffer_event(record: dict[str, Any]) -> None:
    """Append one written record to the turn buffer when a turn is armed.

    In-memory twin of the JSONL write.  Events emitted OUTSIDE an armed turn
    are only traced to disk, never buffered — so tooling and tests that use
    TraceWriter directly can never pollute a turn's score.
    """
    with _TURN_LOCK:
        if not _TURN_ARMED:
            return
        _TURN_EVENTS.append(record)
        if len(_TURN_EVENTS) > TURN_EVENTS_CAP:
            del _TURN_EVENTS[:-TURN_EVENTS_CAP]


def begin_turn() -> None:
    """Arm turn-scoped event collection for a new turn (plan item #4).

    Clears any buffered leftovers (a previous turn that crashed before its
    score was taken) and starts buffering every record ``TraceWriter.emit``
    writes.  The tool-loop caller invokes this once per turn, before the
    first run starts.
    """
    global _TURN_ARMED
    with _TURN_LOCK:
        _TURN_EVENTS.clear()
        _TURN_ARMED = True


def current_turn_events() -> list[dict[str, Any]]:
    """Return a copy of the current turn's buffered records (peek, no drain)."""
    with _TURN_LOCK:
        return list(_TURN_EVENTS)


def take_turn_events() -> list[dict[str, Any]]:
    """Drain the current turn's buffered records and disarm collection.

    The caller scores exactly ONE turn's events: collection only happens
    between :func:`begin_turn` and this call, so one turn can never score
    another turn's events.
    """
    global _TURN_ARMED
    with _TURN_LOCK:
        events = list(_TURN_EVENTS)
        _TURN_EVENTS.clear()
        _TURN_ARMED = False
        return events


def drain_turn_events() -> list[dict[str, Any]]:
    """Alias of :func:`take_turn_events` (both names are probed by agent.py)."""
    return take_turn_events()


class TraceWriter:
    """Appends JSONL events for one task to reports/traces/{task_id}.jsonl.

    emit() never raises: trace capture must not change loop behaviour.

    ``meta`` is stamped onto EVERY record (model, profile, ...) so a trace
    is self-describing; the caller emits a task_begin event carrying the
    user prompt via ``emit_task_begin``.
    """

    def __init__(
        self,
        task_id: str | None = None,
        directory: Path | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.task_id = task_id or uuid.uuid4().hex
        self.directory = directory or TRACE_DIR
        self.path = self.directory / f"{self.task_id}.jsonl"
        self._meta = dict(meta or {})
        self._closed = False

    def emit_task_begin(self, user_input: str) -> None:
        """Record the task prompt (model/profile arrive via ``meta``)."""
        self.emit(
            {
                "kind": KIND_TASK_BEGIN,
                "layer": LAYER_CONTEXT,
                "user_input": truncate(user_input, PROMPT_CAP),
            }
        )

    def emit(self, event: dict[str, Any]) -> None:
        if self._closed:
            return
        record: dict[str, Any] = {
            "task_id": self.task_id,
            "ts": time.time(),
            "correlation_id": CORRELATION_ID_CTX.get(),
            **self._meta,
            **event,
        }
        #: In-memory twin of the JSONL write: when a turn is armed
        #: (begin_turn), the record also lands in the turn buffer so the
        #: turn's quality can be scored from its own events.
        try:
            _buffer_event(record)
        except Exception:  # noqa: BLE001 - buffering must never break emit
            logger.debug("turn buffering failed (no-op)", exc_info=True)
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except OSError as exc:
            logger.warning("trace write failed for %s: %s", self.task_id, exc)

    def close(self) -> None:
        self._closed = True
