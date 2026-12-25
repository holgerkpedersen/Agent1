"""Shared JSONL event log for cross-process dashboard metrics.

Every agent session appends one line per metric write to a repo-root-anchored
file; the dashboard server tails that file on each API request and replays
new events into its own in-memory collector (skipping lines written by its
own process).  This lets a standalone ``--serve`` dashboard show activity
from any other session in this workspace instead of an always-empty view.

Design notes:
- Append-only, one JSON object per line: crash-safe and multi-process safe.
- No failure is fatal: metrics must never break the agent or serving.  A failed
  write is logged at WARNING (with its traceback) rather than swallowed, so a
  broken write path is visible instead of looking like "there was no activity".
- Lines carry ``pid`` so combined REPL+dashboard processes don't double-count
  their own writes (they already went into the in-process collector).
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict

logger = logging.getLogger(__name__)

#: Shared event file lives at the repository root so every session — however
#: it is launched — reads and writes the same log regardless of cwd.
EVENTS_FILENAME = ".metrics_events.jsonl"

#: Upper bound on lines kept in the shared event file.  Once the file grows
#: past this, :func:`append_event` trims it to the newest *EVENTS_MAX_LINES*
#: lines (atomic rewrite via :func:`agent_core.monitoring.data_rotation.
#: rotate_jsonl`).  The bound keeps the first dashboard poll cheap and stops
#: the log from growing for the lifetime of the workspace.
EVENTS_MAX_LINES = 5000


def default_events_path() -> Path:
    """Repo-root-anchored path of the shared metrics event file."""
    return Path(__file__).resolve().parent.parent.parent / EVENTS_FILENAME


def append_event(
    kind: str,
    name: str,
    value: float,
    *,
    reason: str | None = None,
) -> None:
    """Best-effort append of one metric event line. Never raises.

    Args:
        kind: "counter" (``value`` is the delta), "gauge" or "histogram"
            (``value`` is the sample).
        name: Metric name as written to the collector.
        value: Delta/sample associated with the write.
        reason: Optional short triage tag stored next to the sample.  Only
            written when given, so existing readers of three-key lines keep
            working; a zero-valued sample uses it to explain itself
            (research Finding 4: 172 ``turn/quality`` events score exactly
            0.0 and cannot be triaged from the aggregate alone).
    """
    try:
        path = default_events_path()
        record: Dict[str, Any] = {
            "kind": kind,
            "name": name,
            "value": value,
            "pid": os.getpid(),
        }
        if reason:
            record["reason"] = reason
        line = json.dumps(record) + "\n"
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
        # Bound the file: trim to the newest EVENTS_MAX_LINES once it grows
        # past the bound.  rotate_jsonl never raises, so this cannot break
        # the append contract above.
        try:
            if path.exists() and sum(1 for _ in open(path, "rb")) > EVENTS_MAX_LINES:
                from agent_core.monitoring.data_rotation import rotate_jsonl

                rotate_jsonl(path, EVENTS_MAX_LINES)
        except Exception:  # noqa: BLE001 — rotation is best-effort
            pass
    except Exception:  # metrics must never break the agent
        # Swallowing this is what makes a broken write path invisible: the
        # caller cannot tell "appended" from "discarded", and the dashboard
        # then looks like a quiet workspace rather than a broken beacon.
        # Keep the no-raise contract, but leave a trace.
        logger.warning(
            "metrics event dropped (kind=%s name=%s): could not append to %s",
            kind,
            name,
            default_events_path(),
            exc_info=True,
        )


def replay_new_events(collector: Any, path: Path, offset: int) -> int:
    """Replay complete event lines from byte *offset* into *collector*.

    Returns the new byte offset.  An incomplete trailing line (another
    process mid-write) is left for the next call.  Events written by this
    process are skipped so combined REPL+dashboard mode doesn't double-count.
    """
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read()
    except OSError:
        return offset
    if not data:
        return offset
    end = data.rfind(b"\n")
    if end == -1:
        return offset  # no complete line yet
    complete = data[: end + 1]
    own_pid = os.getpid()
    for raw in complete.splitlines():
        try:
            ev = json.loads(raw.decode("utf-8", errors="replace"))
        except Exception:
            continue
        if not isinstance(ev, Dict):
            continue
        if ev.get("pid") == own_pid:
            continue
        name = ev.get("name")
        kind = ev.get("kind")
        value = ev.get("value")
        if not isinstance(name, str) or not isinstance(value, (int, float)):
            continue
        try:
            if kind == "counter":
                collector.increment_counter(name, float(value))
            elif kind == "gauge":
                collector.set_gauge(name, float(value))
            elif kind == "histogram":
                collector.record_histogram(name, float(value))
        except Exception:  # one bad event must not stop the replay
            # A broken collector method is NOT the same thing as a malformed
            # line: this is the seam failing, so it gets a trace instead of a
            # silent skip that would look like "that metric never arrived".
            logger.warning(
                "metrics event not replayed (kind=%s name=%s)",
                kind,
                name,
                exc_info=True,
            )
            continue
    return offset + len(complete)


def make_event_tailer(path: Path | None = None) -> Callable[[Any], None]:
    """Return a thread-safe refresh callback suitable for DashboardAPIServer.

    The returned callable receives the server's collector, tails new events
    from the shared file (byte 0 on first call → full history on first poll),
    and never raises.  A failure is logged at WARNING instead of being
    swallowed, so a dead tailer does not pass for a quiet workspace.
    """
    target = Path(path) if path is not None else default_events_path()
    state = {"offset": 0}
    lock = threading.Lock()

    def tail(collector: Any) -> None:
        try:
            with lock:
                state["offset"] = replay_new_events(collector, target, state["offset"])
        except Exception:  # metrics must never break request handling
            logger.warning(
                "metrics tailer failed for %s; dashboard may miss events",
                target,
                exc_info=True,
            )

    return tail


__all__ = [
    "EVENTS_FILENAME",
    "default_events_path",
    "append_event",
    "replay_new_events",
    "make_event_tailer",
]
