"""Bidirectional Kanban ↔ Agent1 sync — disk-backed JSONL enqueueing.

When a change occurs in Agent1 (issue created, updated, resolved), it is
immediately appended to the target Kanban queue on disk. A background reader
processes queued messages when Agent1 runs.  This makes the integration
tolerant of restarts and partial outages — no message is lost as long as
the filesystem survives.

Usage::

    KANBAN_SYNC_ENABLED=1 python agent.py        # auto-process on boot

``agent.py`` calls :func:`start_inbound_processor` at startup when
``KANBAN_SYNC_ENABLED=1``, so the REPL process both enqueues outbound
messages and drains the inbound queue.

or manually::

    python -m harnessfix.kanban_bridge --process-in         # one-shot poll

Queue layout (one directory SHARED with the Kanban app, so both processes see
the same files)::

    <KANBAN_WORKING_DIR>/
        queue-kanban-to-agent1/   ← Kanban writes here (Agent1 reads)
        │   ├── messages.jsonl
        │   └── offset.txt        ← reader cursor only (see enqueue())
        queue-agent1-to-kanban/   ← Agent1 writes here (Kanban reads)
            ├── messages.jsonl
            └── offset.txt
        .card_id_map.json          ← bidirectional issue↔card ID mapping

``KANBAN_WORKING_DIR`` defaults to the sibling Kanban checkout's ``data/``
directory and must resolve to the same path on both sides.

Message format (one JSON object per line)::

    {seq, ts, op, source_id, target_ref, payload, retry_count, processed}
"""

from __future__ import annotations

import atexit
import errno
import json
from contextlib import contextmanager
import logging
import os
import shutil
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

from agent_core.retry_permission import (
    IDEMPOTENT,
    KEYED,
    NON_IDEMPOTENT,
    RetryLedger,
    RetryPermission,
    check_retry_permission,
)

logger = logging.getLogger(__name__)

#: Transient OS error codes worth retrying inside a guarded atomic write.
#: ``ERROR_SHARING_VIOLATION`` (32) is the recurring Windows failure where an
#: atomic rename onto a destination that is momentarily held by another handle
#: raises ``PermissionError: [WinError 32]``.
_TRANSIENT_ERRNOS = frozenset({errno.EACCES, errno.EAGAIN, 32, 33})

#: Retry policy for transient failures inside the guarded writes above.
_ATOMIC_WRITE_ATTEMPTS = 5
_ATOMIC_WRITE_BACKOFF_SECONDS = 0.05


def _is_transient_os_error(exc: BaseException) -> bool:
    """True for transient Windows sharing / lock violations (retryable)."""
    if not isinstance(exc, OSError):
        return False
    codes = {getattr(exc, "errno", None), getattr(exc, "winerror", None)}
    return any(
        code is not None and int(code) in _TRANSIENT_ERRNOS for code in codes
    )

REPO_ROOT = Path(__file__).resolve().parent.parent

#: Repo-root ``.env`` consulted for the sync master switch.  Module-level (not
#: a constant inlined into the functions) so tests can redirect it and stay
#: independent of the developer's real ``.env``.
ENV_FILE_PATH = REPO_ROOT / ".env"


def _read_env_file_value(key: str) -> str | None:
    """Value of *key* in the repo ``.env``, or ``None`` if absent/unreadable.

    Same dialect as the rest of the repo (``agent_core.config._load_env_file``,
    ``agent._read_env_value``, ``conftest._load_env``): ``#`` comments skipped,
    surrounding quotes and whitespace stripped.
    """
    try:
        text = ENV_FILE_PATH.read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        env_key, _, value = stripped.partition("=")
        if env_key.strip() == key:
            return value.strip().strip("\"'")
    return None


#: Spellings that mean "on".  The two Kanban switches disagreed: the master
#: switch accepted ONLY "1" while the execute gate accepted these, so the same
#: documented value could enable one gate and leave the other off.
_TRUTHY_FLAG_VALUES = frozenset({"1", "true", "yes", "on"})


def env_flag_enabled(key: str) -> bool:
    """True when boolean switch *key* is on: process env, else repo ``.env``.

    ONE resolver for every Kanban switch, so a value means the same thing to all
    of them.  An explicit process-env export wins; the repo ``.env`` is the
    fallback, because nothing bridges ``.env`` into ``os.environ`` (see
    :func:`sync_enabled`).  Anything unrecognised — including a typo or an empty
    value — is OFF, so these gates keep failing closed.
    """
    value = os.environ.get(key)
    if value is None:
        value = _read_env_file_value(key)
    return (value or "").strip().lower() in _TRUTHY_FLAG_VALUES


def sync_enabled() -> bool:
    """True when Kanban sync is switched on — process env, else the repo ``.env``.

    ``.env.example`` documents ``KANBAN_SYNC_ENABLED`` as an ``.env`` setting
    and tells the operator to set it to ``1``, but nothing in this repo bridges
    ``.env`` into ``os.environ`` (``agent_core.config._load_env_file`` returns a
    dict consumed only inside ``load_agent_settings()``; no module calls
    ``load_dotenv``/``putenv``/``os.environ.update``).  Reading ``os.environ``
    alone therefore made the documented master switch silently dead: editing
    ``.env`` did nothing unless the variable was also exported in the shell.

    Resolved the way every other ``.env`` value in this repo is: an explicit
    process-env export wins, the file is the fallback.  Delegates to
    :func:`env_flag_enabled` so this switch and ``KANBAN_CARD_WORK_EXECUTE``
    accept the same spellings — they were different before, so one value could
    enable the execute gate while leaving the master switch off.
    """
    return env_flag_enabled("KANBAN_SYNC_ENABLED")


def active_board_allows_agent1(working_dir: str | Path | None = None) -> bool:
    """Fail-closed check: does the Kanban app's ACTIVE board allow agent1 sync?

    Reads ``<data>/active.json`` (shape ``{"active": "<catalog_id>"}``), then
    that board's working copy ``board-<catalog_id>.json`` and its top-level
    ``"sync"`` map. The Kanban app persists the same map from its UI toggle,
    so both sides of the sync link agree without a restart or shared process
    state — this function just re-reads what the user last saved.

    Missing files, malformed JSON, non-dict payloads, path-like catalog ids,
    or an absent/falsy ``agent1`` entry all count as NOT allowed: per-board
    opt-in is fail-closed by design (sync stays off until explicitly enabled).
    """
    root = Path(working_dir) if working_dir else DATA_DIR
    try:
        registry = json.loads((root / "active.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    active_id = registry.get("active") if isinstance(registry, dict) else None
    if not isinstance(active_id, str) or not active_id:
        return False
    # Catalog ids are generated tokens / safe slugs; refuse anything that could
    # escape the data directory (fail closed).
    if "/" in active_id or "\\" in active_id or ".." in Path(active_id).parts:
        return False
    try:
        board = json.loads(
            (root / f"board-{active_id}.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return False
    sync_map = board.get("sync") if isinstance(board, dict) else None
    if not isinstance(sync_map, dict):
        return False
    return bool(sync_map.get("agent1"))


#: Default queue root: the sibling Kanban checkout's ``data/`` directory (the
#: two repos live side by side under a common parent).
DEFAULT_WORKING_DIR = str(REPO_ROOT.parent / "Kanban" / "data")


def resolve_working_dir() -> str:
    """Queue root: process env, else the repo ``.env``, else the sibling checkout.

    ``.env.example`` documents ``KANBAN_WORKING_DIR`` as an ``.env`` setting,
    and nothing in this repo bridges ``.env`` into ``os.environ`` — so an
    ``os.environ``-only read made the documented setting silently dead.  The
    master switch already resolved it this way (see :func:`sync_enabled`); the
    queue root must too, because the operator who sets it in ``.env`` and
    turns sync on gets a bridge pointed at a directory the Kanban app never
    writes to: messages pile up in two disjoint trees and nothing syncs.
    """
    value = os.environ.get("KANBAN_WORKING_DIR")
    if value is None:
        value = _read_env_file_value("KANBAN_WORKING_DIR")
    return (value or "").strip() or DEFAULT_WORKING_DIR


def _data_dir() -> Path:
    """The queue root as a Path, from the ``.env``-aware resolver."""
    return Path(resolve_working_dir())


def reload_queue_paths() -> None:
    """Recompute the queue-root globals from :func:`resolve_working_dir`.

    The paths are module constants because the Kanban app and this repo must
    agree on one physical directory, and callers reference them as globals at
    call time.  Recomputing them keeps those constants (tests patch them)
    while making their VALUE respect the ``.env`` setting.
    """
    global DATA_DIR, CARD_ID_MAP_PATH, QUEUE_AGENT1_TO_KANBAN, QUEUE_KANBAN_TO_AGENT1

    DATA_DIR = _data_dir()
    CARD_ID_MAP_PATH = DATA_DIR / ".card_id_map.json"
    # Names describe the DIRECTION of travel, not the side that owns the file.
    # The original "in"/"out" naming was a defect in itself: "queue-kanban-out"
    # meant Agent1→Kanban on this side but Kanban→Agent1 on the other, so even
    # with a shared root the two sides read and wrote different queues.
    QUEUE_AGENT1_TO_KANBAN = DATA_DIR / "queue-agent1-to-kanban"  # Agent1 writes
    QUEUE_KANBAN_TO_AGENT1 = DATA_DIR / "queue-kanban-to-agent1"  # Agent1 reads


# The queue root is SHARED with the Kanban app.  Both sides must resolve the
# same physical directory or messages pile up in two disjoint trees that never
# meet.  ``KANBAN_WORKING_DIR`` is the single source of truth.
reload_queue_paths()

# A message that fails this many times is moved to <queue_dir>/dead_letters/.
# Patchable at module level so tests can redirect the dead-letter directory.
MAX_RETRIES = 3
DEAD_LETTER_DIR: Path | None = None

# --- Locking -------------------------------------------------------------------

# Per-queue locks for offset updates and file writes.  A single global lock
# caused hangs when enqueue() and read_queue()/process_inbound() ran
# concurrently: enqueue() held SEQ_LOCK while reading the offset, and
# process_inbound() (running in the QueueProcessor thread) also read the
# offset file.  Per-queue locks avoid cross-queue contention and eliminate
# the deadlock because each queue now has exactly one lock governing both
# its write (enqueue) and its read (read_queue/advance_offset).
_QUEUE_LOCKS: Dict[str, threading.Lock] = {}
_locks_lock = threading.Lock()


HANDLER_LOCK_FILENAME = "handler.lock"

#: Queue directories whose handler lock THIS process already owns, mapped to a
#: nesting depth.  ``msvcrt``/``flock`` locks are per file HANDLE, so a second
#: open+lock of the same file from the same process conflicts with the first —
#: a nested ``handling_lock()`` call would therefore report "busy" against
#: itself.  Tracking the depth makes the guard re-entrant inside one process
#: while staying exclusive across processes, which is the whole point.
_HELD_HANDLER_LOCKS: Dict[str, int] = {}
_HELD_HANDLER_GUARD = threading.Lock()

#: Sidecar next to the lock that names the owning PID/start time.  The lock
#: file itself must stay byte-stable (locking a region of it), so the metadata
#: lives in its own file — same split as ``agent_core/session/lock.py``.
HANDLER_OWNER_FILENAME = "handler.lock.owner.json"


class QueueBusy(RuntimeError):
    """Raised when a caller demands the queue but another handler owns it."""


def _lock_fd(fd: int) -> None:
    """Take a non-blocking exclusive OS lock on *fd* (raises OSError if held)."""
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # type: ignore[attr-defined]


def _unlock_fd(fd: int) -> None:
    """Release the OS lock held on *fd*."""
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)  # type: ignore[attr-defined]


def handler_lock_owner(queue_dir: Path | str) -> Optional[Dict[str, Any]]:
    """Owner metadata of the process that holds the queue's handler lock."""
    try:
        path = Path(queue_dir).resolve() / HANDLER_OWNER_FILENAME
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


@contextmanager
def handling_lock(queue_dir: Path | str, timeout: float = 0.0) -> Iterator[bool]:
    """Serialise queue handling ACROSS processes; yields whether it was taken.

    Why this exists: ``threading.Lock`` in ``_lock_for`` only serialises threads
    of ONE interpreter, yet the queue is a shared directory that several
    processes handle — the agent's boot poller, a second REPL, the manual
    ``--process-in`` CLI, and any scheduled task.  Nothing stopped two of them
    from entering :func:`process_inbound` together: both read the same cursor,
    both applied the same lines, and the slower one then wrote its stale cursor
    back over the faster one's.  The visible result was the one in the live
    data — every message applied two to four times and ``retry_count`` climbing
    together, because each handler re-queued the same failing message too.

    So: the queue directory itself carries the mutex (``handler.lock``).  This
    is OS-held, so a crashed handler releases it instead of wedging the queue.
    Callers must treat a ``False`` yield as "somebody else is draining this
    queue right now, leave it alone" — NOT as an error to retry in a loop.

    Re-entrant within one process (see ``_HELD_HANDLER_LOCKS``): a nested call
    yields ``True`` without touching the OS lock.
    """
    qdir = Path(queue_dir).resolve()
    key = str(qdir)
    with _HELD_HANDLER_GUARD:
        depth = _HELD_HANDLER_LOCKS.get(key, 0)
        if depth:
            _HELD_HANDLER_LOCKS[key] = depth + 1
    if depth:
        try:
            yield True
        finally:
            with _HELD_HANDLER_GUARD:
                _HELD_HANDLER_LOCKS[key] -= 1
        return

    # ``is_dir`` rather than ``mkdir``: creating a queue directory that the
    # caller never asked for would turn every poll of a mistyped path into a
    # silent new empty queue.
    if not qdir.is_dir():
        yield False
        return

    lock_path = qdir / HANDLER_LOCK_FILENAME
    fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o600)
    acquired = False
    try:
        if os.fstat(fd).st_size == 0:
            os.write(fd, b"\0")
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            try:
                _lock_fd(fd)
                acquired = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.05)
        if acquired:
            with _HELD_HANDLER_GUARD:
                _HELD_HANDLER_LOCKS[key] = 1
            _write_handler_owner(qdir)
        yield acquired
    finally:
        if acquired:
            _clear_handler_owner(qdir)
            try:
                _unlock_fd(fd)
            except OSError as exc:  # noqa: BLE001 - unlock is best effort
                logger.debug("Releasing handler lock failed: %s", exc)
            with _HELD_HANDLER_GUARD:
                _HELD_HANDLER_LOCKS.pop(key, None)
        os.close(fd)


def _write_handler_owner(queue_dir: Path) -> None:
    """Best-effort sidecar naming the lock owner (for operator diagnosis)."""
    payload = {
        "pid": os.getpid(),
        "since": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": os.environ.get("COMPUTERNAME") or os.environ.get("HOSTNAME") or "",
    }
    try:
        (queue_dir / HANDLER_OWNER_FILENAME).write_text(
            json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    except OSError:
        pass


def _clear_handler_owner(queue_dir: Path) -> None:
    """Remove the owner sidecar; a stale one is harmless but misleading."""
    try:
        (queue_dir / HANDLER_OWNER_FILENAME).unlink()
    except OSError:
        pass


def _read_int(path: Path) -> int:
    """Read an integer from a counter file, tolerating a missing/garbled file."""
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (ValueError, OSError):
        return 0


def _next_seq(queue_dir: Path) -> int:
    """Next sequence number for a line appended to ``messages.jsonl``.

    ``seq`` is the line's 1-based position.  ``seq.txt`` is only a cache: when
    it is missing or stale (e.g. a queue written by an older build or a
    hand-edit) the line count is the truth, so take the larger of the two.
    Must be called under the per-queue lock.
    """
    msg_file = queue_dir / "messages.jsonl"
    lines = 0
    if msg_file.exists():
        with open(msg_file, "r", encoding="utf-8", errors="replace") as f:
            lines = sum(1 for line in f if line.strip())
    return max(_read_int(queue_dir / "seq.txt"), lines) + 1


def _lock_for(queue_dir: Path) -> threading.Lock:
    """Get the per-queue lock, creating it lazily."""
    key = str(queue_dir.resolve())
    with _locks_lock:
        if key not in _QUEUE_LOCKS:
            _QUEUE_LOCKS[key] = threading.Lock()
        return _QUEUE_LOCKS[key]


def enqueue(message: dict[str, Any], queue_dir: Path | None = None) -> int:
    """Append a single message to the target queue's messages.jsonl.

    Returns the sequence number assigned to this message.  The append is
    atomic at the line level (open in append mode).
    """
    if queue_dir is None:
        queue_dir = QUEUE_AGENT1_TO_KANBAN
    elif isinstance(queue_dir, dict):
        # This should not happen with correct usage but handles erroneous patching
        raise TypeError("enqueue() argument 'queue_dir' must be Path, not dict")

    if not isinstance(queue_dir, Path):
        queue_dir = Path(queue_dir)

    queue_dir.mkdir(parents=True, exist_ok=True)
    msg_file = queue_dir / "messages.jsonl"

    message["ts"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _lock_for(queue_dir):
        # The writer's sequence counter lives in its OWN file (seq.txt).  It
        # must NOT be offset.txt: that file is the *reader's* cursor, and the
        # reader is a different process.  Sharing one file between "next seq"
        # and "lines consumed" meant every enqueue advanced the counterpart's
        # cursor past the line it had just written, so no message was ever
        # delivered.  Read and update both happen under the per-queue lock, so
        # concurrent enqueue() calls stay serialized without deadlock.
        seq = _next_seq(queue_dir)
        message["seq"] = seq
        message.setdefault("retry_count", 0)
        message.setdefault("processed", False)
        line = json.dumps(message, ensure_ascii=False) + "\n"
        with open(msg_file, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

        (queue_dir / "seq.txt").write_text(str(seq), encoding="utf-8")

    logger.info("Enqueued [%s] seq=%d to %s", message.get("op"), seq, msg_file)
    return seq


# --- ID mapping ----------------------------------------------------------------


def _load_id_map() -> dict[str, str]:
    """Load the issue↔card bidirectional mapping."""
    if CARD_ID_MAP_PATH.exists():
        try:
            data = json.loads(CARD_ID_MAP_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def _save_id_map(mapping: dict[str, str]) -> None:
    """Atomically save the issue↔card bidirectional mapping."""
    tmp = CARD_ID_MAP_PATH.with_name(f"{CARD_ID_MAP_PATH.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(
        json.dumps(mapping, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    last_exc: Optional[BaseException] | None = None
    for attempt in range(_ATOMIC_WRITE_ATTEMPTS):
        try:
            tmp.replace(CARD_ID_MAP_PATH)
            return
        except OSError as exc:
            last_exc = exc
            if not _is_transient_os_error(exc) or attempt == _ATOMIC_WRITE_ATTEMPTS - 1:
                break
            time.sleep(_ATOMIC_WRITE_BACKOFF_SECONDS * (2**attempt))
    # Retries exhausted (or a permanent error): fall back to a direct copy of
    # the sidecar before surfacing the failure.
    shutil.copy2(str(tmp), str(CARD_ID_MAP_PATH))
    if last_exc is not None and _is_transient_os_error(last_exc):
        raise last_exc
    return


def link_ids(
    source_id: str, target_id: str, mapping: dict[str, str] | None = None
) -> dict[str, str]:
    """Record a bidirectional ID pair and save it."""
    if mapping is None:
        mapping = _load_id_map()
    mapping[source_id] = target_id
    mapping[target_id] = source_id  # reverse lookup
    _save_id_map(mapping)
    return mapping


def unlink_ids(
    source_id: str,
    target_id: str | None = None,
    mapping: dict[str, str] | None = None,
) -> dict[str, str]:
    """Drop a stale bidirectional ID pair and save it.

    The counterpart of :func:`link_ids`.  Used when a card's mapped issue is
    no longer in the ledger: the map is the only thing keeping the stale
    pointer alive, so it has to be removed or every future delete/move/update
    for that card retries forever and dead-letters.  Missing keys are ignored
    (idempotent), and a missing *target_id* is resolved from the map.
    """
    if mapping is None:
        mapping = _load_id_map()
    if target_id is None:
        target_id = mapping.get(source_id)
    mapping.pop(source_id, None)
    if target_id is not None:
        mapping.pop(target_id, None)
    _save_id_map(mapping)
    return mapping


def resolve_id(source_id: str, mapping: dict[str, str] | None = None) -> str | None:
    """Look up the counterpart ID for a known source ID."""
    if mapping is None:
        mapping = _load_id_map()
    return mapping.get(source_id)


# --- Message conversion --------------------------------------------------------


def issue_to_card_data(issue: dict[str, Any]) -> dict[str, Any]:
    """Convert an Agent1 issue dict into Kanban card payload data."""
    # Split evidence and suggested_approach using a delimiter that won't
    # appear in normal text.  The card's `text` field holds both.
    parts: list[str] = []
    if issue.get("evidence"):
        parts.append(issue["evidence"])
    if issue.get("suggested_approach"):
        parts.append(f"Approach:\n{issue['suggested_approach']}")

    text = "\n\n---\n".join(parts)

    # Build tags from category and severity
    tags: list[str] = [
        f"[{issue.get('category', 'general')}]",
        f"[severity:{issue.get('severity', 'low')}]",
        f"[status:{issue.get('status', 'open')}]",
    ]

    return {
        "title": issue["title"],
        "text": text,
        "tags": tags,
        # The authoring system is Agent1, NOT "harnessfix".  "harnessfix" is the
        # name of this Python package; stamping it here labelled every mirrored
        # issue as a foreign system and made the cards indistinguishable from
        # Agent1's own echo noise, which the card purge now discards outright
        # (see harnessfix.kanban_purge.ALWAYS_DROP_SYSTEMS).  A card we want to
        # keep must say who really made it.
        "system": "Agent1",
        # Carried so Kanban can nest the resulting card under a parent card
        # (e.g. a "work done" child card under the card Agent1 resolved).
        "parent_id": issue.get("parent_card_id") or issue.get("parent_id", "") or "",
    }


def _with_evidence_note(evidence: str, note: str, *, limit: int = 50) -> str:
    """``evidence`` with ``note`` appended as a ``[note]`` line, at most once.

    The card→issue direction is a *sync*, not an event stream: Kanban re-sends
    the whole card on every edit, so the same body arrives again and again.
    Appending unconditionally (the old behaviour) grew the trail quadratically
    — three edits of one ``---``-split card turned a single observation into
    ``observed failure`` plus three ``[note] observed failure`` lines, because
    the split body is re-applied as a note on every UPDATE.

    Appending is therefore reserved for text that is genuinely new: a note
    already present — as its own ``[note]`` line or as the body itself (the
    CREATE path stores it there) — is skipped, and the number of note lines a
    card may add is capped so even *different* bodies cannot grow a record
    without bound.
    """
    base = str(evidence or "").strip()
    text = str(note or "").strip()
    if not text:
        return base
    lines = base.splitlines()
    if text == base or f"[note] {text}" in lines:
        return base
    if sum(1 for line in lines if line.startswith("[note] ")) >= limit:
        logger.info(
            "card_update: evidence already holds %d notes — not appending %r",
            limit,
            text[:60],
        )
        return base
    return f"{base}\n[note] {text}".strip()


def card_to_issue_data(card: dict[str, Any]) -> dict[str, Any]:
    """Convert a Kanban card dict into Agent1 issue payload data.

    ``status`` is ``None`` when the card carries no ``[status:...]`` tag.  The
    Kanban side builds these payloads from ``Card.to_dict()``
    (``Kanban/src/agent1/models.py``), which has NO status field, so a
    status-less card is the NORMAL case, not an edge case.  Defaulting it to
    ``"open"`` (the old behaviour) made every card edit rewrite the issue
    status to open — a resolved issue reopened the moment someone retitled
    its card.  Callers that want a status for a NEW record use
    ``data.get("status") or "open"``; callers updating an existing record must
    treat ``None`` as "no status supplied" and leave the field alone.
    """
    # Split card text back into evidence and suggested_approach
    text = card.get("text", "")
    evidence = ""
    suggested_approach = ""
    if "\n\n---\n" in text:
        evidence, _, suggested_approach = text.partition("\n\n---\n")
        suggested_approach = suggested_approach.lstrip()

    # Parse tags for category, severity and (optionally) status
    category = "general"
    severity = "low"
    status: str | None = None
    for tag in card.get("tags", []):
        if tag.startswith("[severity:"):
            severity = tag[len("[severity:") : -1]
        elif tag.startswith("[status:"):
            status = tag[len("[status:") : -1]
        elif tag.startswith("[") and tag.endswith("]") and ":" not in tag:
            category = tag[1:-1]

    return {
        "title": card["title"],
        "category": category,
        "severity": severity,
        "evidence": evidence,
        "suggested_approach": suggested_approach,
        # The card's raw description, untagged.  ``evidence`` /
        # ``suggested_approach`` only get text when the author used the
        # ``---`` split, so a plain description used to be dropped here —
        # kanban→agent1 moved a title and no body.  Callers use it as the
        # fallback body for issues whose tagged fields are empty.
        "description": str(text).strip(),
        "status": status,
        "tags": card.get("tags", []),
        # Durable parent link so Agent1 can echo it back when mirroring.
        "parent_id": str(card.get("parent_id") or ""),
    }


# --- Frame → Issue status mapping ----------------------------------------------

FRAME_TO_STATUS = {
    "Issues": "open",
    "Planned": "planned",
    "On-going": "in-progress",
    "Quality & Assurance": "reviewing",
    "Finished": "resolved",
}


# --- Apply functions (Agent1 processes Kanban inbound messages) ----------------


def _find_issue_by_card_location(
    issues: list[dict[str, Any]], card_id: str
) -> dict[str, Any] | None:
    """Find the issue whose ``locations`` carry ``kanban:<card_id>``.

    ``_apply_card_create`` always records the originating card this way, so
    the ledger holds the card↔issue link independently of
    ``.card_id_map.json``.  The map is a *cache* of that link and it does get
    lost: in the live data it holds 357 keys, 280 of them card guids, and only
    32 of those name a card that is still on the board (248 are stale); and
    ``f01a7cb8…`` has an issue in the ledger with no map entry at all.
    Falling back to the location lets such a card move again instead of being
    classified as never-bridged.
    """
    wanted = f"kanban:{card_id}"
    for issue in issues:
        for location in issue.get("locations") or []:
            if isinstance(location, str) and location == wanted:
                return issue
    return None


def _lookup_issue_for(
    source_id: str,
) -> tuple[dict[str, Any] | None, str | None, list[dict[str, Any]]]:
    """Resolve an inbound card message's ``source_id`` against the ledger.

    Returns ``(existing, resolved_id, issues)``.  ``resolved_id`` is ``None``
    when neither ``.card_id_map.json`` nor the ledger's ``kanban:<card_id>``
    locations link the card to an issue: it was created directly on the Kanban
    board and never bridged to an Agent1 issue, so a follow-up
    update/move/delete can never resolve to anything.  That is a *permanent*
    condition — no retry can add a mapping that will never arrive — so callers
    consume such messages as quiet no-ops instead of churning them through
    retries toward dead-letter.  A resolved id the ledger does not have is the
    real anomaly: mapped-but-missing means broken state, worth a warning and a
    retry (the persisted-create fix makes that rare).

    A hit through the location fallback also **heals** ``.card_id_map.json``:
    the pair was recoverable, so it is written back.  Without that the next
    message for the same card would pay for the same full-ledger scan, and the
    map would keep drifting from the ledger it mirrors.
    """
    from . import issues as issue_store  # lazy import to avoid cycles

    resolved = resolve_id(source_id, _load_id_map())
    issues = issue_store.load_issues()
    existing = issue_store.find_by_id(
        issues, resolved if resolved is not None else source_id
    )
    if existing is None:
        recovered = _find_issue_by_card_location(issues, source_id)
        if recovered is not None:
            logger.info(
                "Recovered lost card↔issue link %s → %s from issue locations",
                source_id,
                recovered["id"],
            )
            link_ids(recovered["id"], source_id)
            return recovered, recovered["id"], issues
    return existing, resolved, issues


def _apply_card_create(payload: dict[str, Any]) -> bool:
    """Create an Agent1 issue from a Kanban card CREATE message."""
    from . import issues as issue_store  # lazy import to avoid cycles

    data = card_to_issue_data(payload)
    locations = [f"kanban:{payload.get('id', 'unknown')}"]
    # The card body: tagged text lands in evidence/suggested_approach; a plain
    # (untagged) description would be dropped, so it fills the first empty
    # field. Kanban→Agent1 then moves the whole card, not just its title.
    evidence = data["evidence"]
    suggested = data["suggested_approach"]
    desc = str(data.get("description") or "").strip()
    if desc:
        if not suggested.strip():
            suggested = desc
        elif not evidence.strip():
            evidence = desc
    issue = issue_store.make_issue(
        category=data["category"],
        title=data["title"],
        locations=locations,
        severity=data["severity"],
        evidence=evidence,
        suggested_approach=suggested,
        autonomy_level=1,  # Kanban cards default to auto-safe
    )
    # Remember the originating card so Agent1 can spawn child cards (work-done
    # records) under it when it resolves the issue.
    card_id = payload.get("id", "")
    if card_id:
        issue["parent_card_id"] = card_id
    if data.get("parent_id"):
        issue["parent_card_id"] = data["parent_id"]

    # Persist the issue before recording the mapping.  ``make_issue`` only
    # *builds* the dict — it does not write the ledger (the repo-scan collector
    # does the upsert).  Linking without saving left a phantom pair in the id
    # map: later card_update/card_move messages resolved to an issue id that
    # existed nowhere, so every follow-up logged "no matching issue" and the
    # card could never be updated or resolved.
    issues = issue_store.load_issues()
    if issue_store.upsert(issues, issue):
        issue_store.save_issues(issues)

    # Record the ID mapping
    card_id = payload.get("id", "")
    if card_id:
        link_ids(issue["id"], card_id)

    return True


def _apply_card_update(payload: dict[str, Any]) -> bool:
    """Update an existing Agent1 issue from a Kanban card UPDATE message."""
    from . import issues as issue_store  # lazy import

    source_id = payload.get("source_id", "")

    if not source_id:
        return False

    # Resolve the issue ID via the card's source_id (Kanban card id)
    existing, resolved, issues = _lookup_issue_for(source_id)
    issue_id = resolved if resolved is not None else source_id

    if not existing:
        if resolved is None:
            logger.info(
                "card_update: %s is not tracked by the bridge — nothing to apply",
                source_id,
            )
            return True
        logger.warning(
            "card_update: mapped to issue %s that is absent from the ledger "
            "(source=%s) — unlinking the stale mapping",
            issue_id,
            source_id,
        )
        try:
            unlink_ids(source_id, issue_id)
        except Exception as exc:  # noqa: BLE001 - never block an update on map I/O
            logger.debug("could not unlink stale mapping for %s: %s", source_id, exc)
        return True

    data = card_to_issue_data(payload.get("payload", payload))
    updated = False

    if "title" in data and data["title"]:
        existing["title"] = data["title"]
        updated = True
    if "evidence" in data and data["evidence"]:
        merged_evidence = _with_evidence_note(
            str(existing.get("evidence") or ""), str(data["evidence"])
        )
        if merged_evidence != str(existing.get("evidence") or ""):
            existing["evidence"] = merged_evidence
            updated = True
    if "suggested_approach" in data and data["suggested_approach"]:
        existing["suggested_approach"] = data["suggested_approach"]
        updated = True

    # Untagged card description: the board author typed a body, the tagged
    # fields are empty, so the description IS the content.  Fill the first
    # empty field and stop — never overwrite text the bridge or a human put
    # there, and never copy a body that is already on the record: repeated
    # edits of one card used to land the same paragraph in every free field.
    desc = str(data.get("description") or "").strip()
    if desc:
        carried = any(
            desc == str(existing.get(_field) or "").strip()
            for _field in ("suggested_approach", "evidence")
        )
        if not carried:
            for _field in ("suggested_approach", "evidence"):
                if not str(existing.get(_field) or "").strip():
                    existing[_field] = desc
                    updated = True
                    break

    # Status travels as a `[status:...]` tag.  A card WITHOUT that tag supplies
    # no status at all (Kanban's Card.to_dict() has no status field), so it
    # must leave the issue status alone: applying the old "open" default on
    # every edit reopened resolved issues.  Column moves are the Kanban
    # side's status signal, and they arrive as card_move.
    new_status = data.get("status")
    if new_status and new_status != existing.get("status"):
        old_status = existing.get("status", "")
        existing["status"] = new_status
        # Mirror _apply_card_move: resolving must stamp resolved_at exactly
        # once, so a re-resolve never moves the original stamp.
        if (
            new_status in ("resolved", "wontfix")
            and old_status not in ("resolved", "wontfix")
        ):
            existing["resolved_at"] = issue_store._now()
        updated = True

    if updated:
        issue_store.save_issues(issues)
        logger.info("Applied card_update to issue %s", issue_id)

    return True


def _resolve_frame_status(payload: dict[str, Any]) -> str | None:
    """Map a card_move payload to an issue status, or ``None`` for no opinion.

    The Kanban side sends the column *title* ("Finished") alongside the opaque
    frame id.  ``FRAME_TO_STATUS`` is keyed by title, so resolving the id alone
    could never hit: every move fell back to a status and silently rewrote the
    issue.  The id is still accepted for messages that were enqueued before
    the title was added.

    ``None`` is the answer for a column that is not in the table (renamed or
    custom column, or a pre-fix message carrying only an opaque ``frame_id``).
    Returning ``"open"`` there — the old behaviour — meant a move to an unknown
    column reopened a resolved issue, so "Finished" followed by anything
    unrecognised silently undid the resolution.  Callers must treat ``None`` as
    "the move carries no status" and leave the record alone.
    """
    inner = payload.get("payload", payload) or {}
    for key in ("frame_title", "frame_id"):
        value = inner.get(key, "")
        if value and value in FRAME_TO_STATUS:
            return FRAME_TO_STATUS[value]
    logger.info(
        "card_move: payload names no known column (%r) — carrying no status",
        inner.get("frame_title") or inner.get("frame_id") or "",
    )
    return None


def _apply_card_move(payload: dict[str, Any]) -> bool:
    """Move a Kanban card → update Agent1 issue status."""
    from . import issues as issue_store  # lazy import

    source_id = payload.get("source_id", "")

    if not source_id:
        return False

    existing, resolved, issues = _lookup_issue_for(source_id)
    issue_id = resolved if resolved is not None else source_id
    status = _resolve_frame_status(payload)

    if not existing:
        if resolved is None:
            logger.info(
                "card_move: %s is not tracked by the bridge — nothing to apply",
                source_id,
            )
            return True
        logger.warning(
            "card_move: mapped to issue %s that is absent from the ledger "
            "(source=%s) — unlinking the stale mapping",
            issue_id,
            source_id,
        )
        try:
            unlink_ids(source_id, issue_id)
        except Exception as exc:  # noqa: BLE001 - never block a move on map I/O
            logger.debug("could not unlink stale mapping for %s: %s", source_id, exc)
        return True

    if status is None:
        # The column is unknown, so the move supplies no status.  Consume it:
        # there was no issue-level change to apply, and failing here would
        # dead-letter a message whose only problem is a column title the table
        # does not know.
        logger.info(
            "card_move: %s names no known column — status of %s left unchanged",
            source_id,
            issue_id,
        )
        return True

    # ``.get`` rather than ``[``: a ledger record written before the status
    # field existed (or by the flags="repair" path) has no ``status`` key, and
    # subscripting raised KeyError — which surfaced as a retry and then a dead
    # letter instead of an applied move.
    old_status = existing.get("status", "open")
    existing["status"] = status
    if status in ("resolved", "wontfix") and old_status not in ("resolved", "wontfix"):
        existing["resolved_at"] = issue_store._now()

    issue_store.save_issues(issues)
    logger.info("Applied card_move: %s → %s (was %s)", issue_id, status, old_status)
    return True


def _apply_card_delete(payload: dict[str, Any]) -> bool:
    """Delete/wontfix an Agent1 issue from a Kanban card DELETE message."""
    from . import issues as issue_store  # lazy import

    source_id = payload.get("source_id", "")

    if not source_id:
        return False

    existing, resolved, issues = _lookup_issue_for(source_id)
    issue_id = resolved if resolved is not None else source_id

    if not existing:
        if resolved is None:
            logger.info(
                "card_delete: %s is not tracked by the bridge — nothing to apply",
                source_id,
            )
            return True
        logger.warning(
            "card_delete: mapped to issue %s that is absent from the ledger "
            "(source=%s) — unlinking the stale mapping",
            issue_id,
            source_id,
        )
        try:
            unlink_ids(source_id, issue_id)
        except Exception as exc:  # noqa: BLE001 - never block a delete on map I/O
            logger.debug("could not unlink stale mapping for %s: %s", source_id, exc)
        return True

    # Mark as wontfix rather than hard-delete to preserve history
    issue_store.resolve(
        issues, issue_id, disposition="wontfix", note="Card deleted from Kanban"
    )
    logger.info("Applied card_delete: marked %s as wontfix", issue_id)
    return True


def _apply_card_work(payload: dict[str, Any]) -> bool:
    """Handle a Kanban "Work" request: claim the card's issue before work starts.

    The Kanban side sends ``card_work`` when a user asks Agent1 to take a card.
    The request is consumed in every outcome, so a refusal is never retried:

    * untracked card (no issue in the ledger): nothing to work on, no-op;
    * foreign live claim: ``claim_card_for_work`` refuses, so work must not start;
    * claim acquired: this session owns the card and may start work.

    Only the claim is applied here. Executing the issue is left to the caller
    that checks the claim.
    """
    from . import issues as issue_store  # lazy import to avoid cycles

    source_id = payload.get("source_id", "")
    if not source_id:
        return False

    existing, resolved, _issues = _lookup_issue_for(source_id)
    if existing is None:
        logger.info(
            "card_work: %s is not tracked by the bridge — nothing to work on",
            source_id,
        )
        return True

    issue_id = resolved if resolved is not None else existing["id"]
    acquired, message = issue_store.claim_card_for_work(issue_id)
    if not acquired:
        logger.warning("card_work refused for %s: %s", source_id, message)
        return True

    # Report the status transition, so the card's *column* follows the work.
    # Status and frame are two registrations of one workflow state, and the
    # issue status is the only one this side may write: the Kanban reader
    # derives the frame from it (``_sync_card_to_issue_status`` →
    # ``ISSUE_TO_FRAME``). Claiming without this left a card the user had
    # asked Agent1 to work on sitting in its old column, looking untouched.
    # Best-effort: a reporting failure must never undo a successful claim.
    try:
        issues = issue_store.load_issues()
        ok, status_message = issue_store.start_work(
            issues, issue_id, note="Agent1 started work"
        )
        if ok:
            issue_store.save_issues(issues)
        logger.info("card_work %s: %s", issue_id, status_message)
    except Exception as exc:  # noqa: BLE001 — reporting is not the primary op
        logger.warning("card_work: status report failed for %s: %s", issue_id, exc)

    logger.info("card_work accepted for %s: %s", source_id, message)

    # Executing was the missing half.  Claiming alone moved the card to
    # ``On-going`` and stopped there, so the Work button looked like it worked
    # while no Agent1 turn ever ran.  ``execute_claimed_card`` runs the
    # registered executor and records its outcome on the issue; it returns
    # ``None`` when execution is not configured, which keeps this path a pure
    # claim-and-report for sessions that never opted in.
    #
    # Best-effort and last: the claim is already held and reported, so an
    # execution failure must not turn a delivered request into a retry.  The
    # outcome is evidence on the issue, which is what the board shows.
    try:
        from . import kanban_work_exec  # lazy: keeps the bridge LLM-free

        kanban_work_exec.execute_claimed_card(issue_id)
    except Exception as exc:  # noqa: BLE001 - never retry a claimed card
        logger.warning("card_work: execution failed for %s: %s", issue_id, exc)

    return True


# --- Inbound processor ---------------------------------------------------------


def _process_single_message(msg: dict[str, Any]) -> bool:
    """Apply a single inbound message. Returns True on success."""
    op = msg.get("op", "")
    payload = msg.get("payload", {})

    if op == "card_create":
        return _apply_card_create(payload)
    elif op == "card_update":
        return _apply_card_update(msg)
    elif op == "card_move":
        return _apply_card_move(msg)
    elif op == "card_delete":
        return _apply_card_delete(msg)
    elif op == "card_work":
        return _apply_card_work(msg)  # reads the top-level source_id
    else:
        logger.warning("Unknown inbound op: %s", op)
        return False


def _quarantine_malformed(queue_dir: Path, idx: int, line: str, exc: Exception) -> None:
    """Preserve an unparseable queue line instead of losing it to the log.

    A line that is not JSON can never be retried into success, so re-reading it
    forever is pointless — but silently dropping it destroys the only copy of
    whatever the sender wrote.  Quarantining satisfies both: the offset moves
    past the bad line and the raw bytes survive for inspection.
    """
    try:
        dl_dir = _dead_letter_dir(queue_dir)
        dl_dir.mkdir(parents=True, exist_ok=True)
        dl_file = dl_dir / f"malformed_line_{idx}.jsonl"
        dl_file.write_text(
            json.dumps(
                {"seq": idx + 1, "error": str(exc), "raw": line},
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        logger.error(
            "Quarantined malformed JSON from queue line %d to %s: %s",
            idx,
            dl_file,
            exc,
        )
    except OSError as write_exc:  # noqa: BLE001 — never break the read loop
        logger.error(
            "Could not quarantine malformed queue line %d (%s); line dropped",
            idx,
            write_exc,
        )


def _read_queue_lines(msg_file: Path) -> list[str] | None:
    """Read the queue file as text lines, tolerating non-UTF-8 content.

    Returns ``None`` when the file cannot be read at all.  A queue shared with
    another process can be written with a partial line, a stray BOM, or bytes
    from a crashed writer; one undecodable byte must not make the whole inbound
    queue unreadable.  ``errors="replace"`` turns such bytes into U+FFFD, which
    fails JSON parsing and is quarantined by the caller — the byte-level
    salvage is lossy, so the quarantine record says the line was undecodable.
    """
    try:
        return msg_file.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        logger.error("Failed to read queue file %s: %s", msg_file, exc)
        return None


def read_queue(queue_dir: Path) -> tuple[list[dict[str, Any]], int]:
    """Read new lines from the queue's messages.jsonl starting at offset.txt.

    Returns (new_messages, next_offset).  A line that is not valid JSON, or
    that cannot be decoded as UTF-8, can never be retried into success, so it
    is quarantined to the dead-letter directory and the offset advances past
    it.  Re-reading such a line forever was the old behaviour: one bad byte
    re-logged an error on every poll for the life of the queue.  A
    ``UnicodeDecodeError`` was worse than a ``JSONDecodeError`` — it is raised
    by ``read_text()`` for the WHOLE file, so it escaped the loop, out of
    ``process_inbound``, and pinned the cursor: the queue stalled completely.

    A cursor that points past the end of the file is clamped to the line count,
    so a queue whose file was compacted or restored shorter repairs itself
    instead of reporting "0 messages" on every tick while new appends pile up
    behind the stale offset.  The clamped lines are NOT re-delivered: they are
    history of unknown provenance, and replaying ``card_move``/``card_delete``
    on stale payloads would mutate real cards.
    """
    queue_dir = queue_dir.resolve()
    msg_file = queue_dir / "messages.jsonl"
    if not msg_file.exists():
        return [], 0

    try:
        current_offset = int(
            (queue_dir / "offset.txt").read_text(encoding="utf-8").strip()
        )
    except (ValueError, OSError):
        current_offset = 0

    lines = _read_queue_lines(msg_file)
    if lines is None:
        return [], current_offset

    # A cursor that addresses no line at all is stale, not authoritative: it
    # happens when the file is compacted or restored from a shorter backup
    # under a cursor that counted the longer file (a 463-line queue reduced to
    # 20 lines leaves offset.txt at 174).  Offsets are LINE COUNTS, so reading
    # went ``idx < current_offset`` for every line, ``next_offset`` never
    # exceeded the stale cursor, and the drain reported "Processed 0" forever
    # while pending cards sat in the file.  Clamping to the line count means
    # "resume at the end of what exists" — never "skip the whole queue".
    if current_offset > len(lines):
        logger.warning(
            "Queue %s has cursor %d past its %d lines — clamping to the end",
            queue_dir,
            current_offset,
            len(lines),
        )
        current_offset = len(lines)

    new_messages: list[dict[str, Any]] = []
    next_offset = current_offset

    for idx, line in enumerate(lines):
        if idx < current_offset:
            continue  # already processed
        next_offset = idx + 1

        line = line.strip()
        if not line:
            continue

        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            _quarantine_malformed(queue_dir, idx, line, exc)
            continue
        if not isinstance(msg, dict):
            # A JSON scalar/array is well-formed but is not a message, and it
            # can never become one on retry — same class as unparseable.
            _quarantine_malformed(
                queue_dir,
                idx,
                line,
                TypeError(f"expected a JSON object, got {type(msg).__name__}"),
            )
            continue
        new_messages.append(msg)

    return new_messages, next_offset


def advance_offset(queue_dir: Path, offset: int) -> None:
    """Update the queue's offset.txt to mark messages as processed."""
    queue_dir = queue_dir.resolve()
    with _lock_for(queue_dir):
        (queue_dir / "offset.txt").write_text(str(offset), encoding="utf-8")


def _dead_letter_dir(queue_dir: Path) -> Path:
    """Directory that quarantines permanently failing messages."""
    return (
        DEAD_LETTER_DIR if DEAD_LETTER_DIR is not None else queue_dir / "dead_letters"
    )


#: Declared effect class per inbound op (see agent_core.retry_permission).
#: The class sits next to the handlers because they are what knows what the op
#: does to the world: creating an issue can DUPLICATE, so a retry needs proof
#: the first attempt did nothing; update/move/delete set a field, so re-applying
#: them converges on the same state; a work claim is keyed by the card id.
_INBOUND_OP_EFFECT_CLASS: Dict[str, str] = {
    "card_create": NON_IDEMPOTENT,
    "card_update": IDEMPOTENT,
    "card_move": IDEMPOTENT,
    "card_delete": IDEMPOTENT,
    "card_work": KEYED,
}

#: Retry decisions for the current process, for auditing what was retried and
#: on which justification (a card asks: was the retry permitted, or lucky?).
INBOUND_RETRY_LEDGER = RetryLedger()


def _write_dead_letter(
    queue_dir: Path, msg: dict[str, Any], reason: str | None = None
) -> Path:
    """Persist a message to the dead-letter directory. Returns the file path."""
    dl_dir = _dead_letter_dir(queue_dir)
    dl_dir.mkdir(parents=True, exist_ok=True)
    dl_file = dl_dir / f"seq_{msg.get('seq', '?')}.jsonl"
    record = dict(msg)
    if reason:
        record["dead_letter_reason"] = reason
    dl_file.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    return dl_file


def _record_failure(
    queue_dir: Path, msg: dict[str, Any], *, proven_not_executed: bool = False
) -> None:
    """Persist an incremented retry_count so retries can actually accumulate.

    The queue is an append-only JSONL log, so a failed message is rewritten at
    the tail with ``retry_count + 1``; that keeps the failure durable across
    process restarts, which is what makes dead-lettering reachable at all.
    (Indexing ``messages.jsonl`` by line number instead would be wrong: ``seq``
    is ``offset + 1``, so ``idx == seq`` never matches the right line.)

    The re-queued line is a NEW line at a new position, so it gets a NEW
    ``seq`` from the queue's writer counter: the message format documents
    ``seq`` as the line's position, and reusing the old value left the tail
    line disagreeing with it (e.g. line 2 carrying ``seq: 1``).  Appending
    under the per-queue lock — as ``enqueue()`` does — keeps that counter
    monotonic when a poller and a writer run concurrently.
    """
    retry_count = int(msg.get("retry_count", 0)) + 1
    msg["retry_count"] = retry_count
    op = str(msg.get("op") or "")

    # Retry permission (agent_core.retry_permission): the retry class is declared
    # per op.  A handler that returned False proved it did nothing — every
    # handler returns False only from its up-front validation, before any
    # write — so the retry is permitted; an UNKNOWN op has no declared class
    # and therefore gets no permission, only the bounded retry budget below.
    # Without this gate a non-idempotent op was retried on the bare fact that a
    # handler said "no", with nothing recording WHY the repeat was safe.
    effect_class = _INBOUND_OP_EFFECT_CLASS.get(op)
    if effect_class is not None:
        permission: RetryPermission | None = check_retry_permission(
            effect_class=effect_class,
            previous_key=msg.get("source_id"),
            idempotency_key=msg.get("source_id"),
            proven_not_executed=proven_not_executed,
        )
    else:
        permission = None
        logger.warning(
            "No retry permission for op=%r (no declared effect class); "
            "attempt %d/%d uses the bounded budget only",
            op,
            retry_count,
            MAX_RETRIES,
        )
    msg["_retry_permission"] = (
        permission.as_evidence()
        if permission is not None
        else "[retry] permission refused: unknown_effect_class"
    )
    if permission is not None:
        INBOUND_RETRY_LEDGER.record(
            key=str(msg.get("source_id") or msg.get("seq")),
            permission=permission,
            attempt=retry_count,
        )

    if retry_count >= MAX_RETRIES:
        dl_file = _write_dead_letter(queue_dir, msg)
        logger.error(
            "Dead-lettered seq=%s after %d attempts to %s",
            msg.get("seq"),
            retry_count,
            dl_file,
        )
        return

    msg["processed"] = False
    queue_dir = queue_dir.resolve()
    with _lock_for(queue_dir):
        seq = _next_seq(queue_dir)
        msg["seq"] = seq
        with open(queue_dir / "messages.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(msg, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        (queue_dir / "seq.txt").write_text(str(seq), encoding="utf-8")


def process_inbound(queue_dir: Path | None = None, timeout: float = 0.0) -> int:
    """Read and apply all pending inbound messages. Returns count applied.

    This is the ONLY function that handles the queue, and it holds
    :func:`handling_lock` for the whole drain, so two processes can never apply
    the same lines.  When another process already owns the queue this returns
    ``0`` without reading anything: the work is not lost, it is simply that
    handler's to do.  ``timeout`` > 0 waits that long for the lock instead of
    giving up immediately (the manual ``--process-in`` CLI uses it).

    Every message consumed advances the offset — including failures, which are
    re-queued at the tail with a higher ``retry_count``. Without that, a single
    poison message would pin the offset and stall the whole queue forever.
    """
    if queue_dir is None:
        queue_dir = QUEUE_KANBAN_TO_AGENT1

    queue_dir = Path(queue_dir).resolve()
    with handling_lock(queue_dir, timeout=timeout) as owned:
        if not owned:
            owner = handler_lock_owner(queue_dir) or {}
            logger.info(
                "Queue %s is handled by another process (pid=%s) — leaving it alone",
                queue_dir,
                owner.get("pid", "?"),
            )
            return 0
        return _drain_inbound(queue_dir)


def _drain_inbound(queue_dir: Path) -> int:
    """Apply every pending message in *queue_dir*; caller must hold the lock."""
    current_offset = _read_int(queue_dir / "offset.txt")
    new_messages, next_offset = read_queue(queue_dir)
    applied = 0

    for msg in new_messages:
        op = msg.get("op", "")

        # Skip already-processed messages (defensive)
        if msg.get("processed"):
            continue

        proven_not_executed = False
        try:
            success = _process_single_message(msg)
            if not success:
                # Every handler returns False only from its up-front
                # validation, before any write, so the retry is proven safe.
                # An exception, by contrast, proves nothing.
                proven_not_executed = True
                raise RuntimeError(f"_process_{op} returned False")
            applied += 1
        except Exception:
            logger.exception("Failed processing op=%s: %r", op, msg)
            _record_failure(
                queue_dir, msg, proven_not_executed=proven_not_executed
            )

    # Advance whenever the cursor actually needs to move — not merely when a
    # *parsed* message was seen.  A queue holding only a malformed line returns
    # no messages but a higher next_offset; guarding on `new_messages` left the
    # cursor at 0, so that unparseable line was re-read (and re-quarantined) on
    # every poll for the life of the queue.
    #
    # ``!=`` rather than ``>``: ``read_queue`` clamps a cursor that points past
    # EOF down to the line count, so the repaired value is LOWER than the stored
    # one.  Comparing with ``>`` kept the stale 174 in offset.txt while the
    # reader re-delivered the same 20 lines on every tick — a queue that neither
    # drained nor stayed quiet.
    if next_offset != current_offset:
        advance_offset(queue_dir, next_offset)
        logger.info(
            "Processed %d/%d messages from %s (offset now %d)",
            applied,
            len(new_messages),
            queue_dir,
            next_offset,
        )

    return applied


# --- Background processor thread -----------------------------------------------


class QueueProcessor:
    """Background thread that polls an inbound queue and processes messages."""

    def __init__(self, queue_dir: Path | None = None, poll_interval: float = 5.0):
        if queue_dir is None:
            queue_dir = QUEUE_KANBAN_TO_AGENT1
        self.queue_dir = queue_dir
        self.poll_interval = poll_interval
        self._stop_event = threading.Event()

    def run_once(self) -> int:
        """Process one batch of pending messages. Returns count applied."""
        try:
            return process_inbound(self.queue_dir)
        except Exception as exc:
            logger.error("QueueProcessor error: %s", exc, exc_info=True)
            return 0

    def run_forever(self) -> None:
        """Poll the queue continuously until stopped."""
        while not self._stop_event.is_set():
            try:
                self.run_once()
            except Exception as exc:
                logger.error("QueueProcessor fatal error: %s", exc, exc_info=True)

            # Sleep in small increments so we can stop quickly
            for _ in range(int(self.poll_interval * 10)):
                if self._stop_event.is_set():
                    break
                time.sleep(0.1)

    def stop(self) -> None:
        """Signal the processor thread to exit."""
        self._stop_event.set()


# --- Boot integration ----------------------------------------------------------

# One processor per process, mirroring the Kanban side's module-level
# ``_SYNC_HANDLES`` sentinel.  Every extra poller on the same queue directory
# widens the window where an interpreter exit lands ``messages.jsonl``
# mid-append, and the reader then advances past the torn line.  The sentinel
# starts as ``[]`` ("no processor yet") and is falsy, so a truthiness test —
# not ``is None`` — is what lets the first sync-enabled boot win.
_BOOT_HANDLES: list["QueueProcessor"] = []


def start_inbound_processor(
    queue_dir: Path | None = None,
    poll_interval: float = 5.0,
) -> "QueueProcessor | None":
    """Start the inbound poller on a daemon thread; return it (None if reused).

    This is the production boot path for Kanban → Agent1 messages.  Without a
    caller, ``QueueProcessor`` was constructed nowhere outside tests: Agent1
    enqueued ``issue_create``/``issue_resolve`` outbound while every inbound
    card move/update/delete sat unread in ``queue-kanban-to-agent1`` forever.
    That is the half-wired state this function closes.

    Gated on ``KANBAN_SYNC_ENABLED=1`` and idempotent per process.  Sync
    failure is swallowed (logged, not raised): a broken queue must never
    prevent the agent from booting.
    """
    if not sync_enabled():
        return None
    if _BOOT_HANDLES:
        # Reuse the process's first processor — the poller is queue-dir based
        # and stateless between polls, so a second one adds nothing but a
        # wider mid-append kill window on the same files.
        logger.debug("Reusing the process's inbound Kanban processor")
        return None
    try:
        proc = QueueProcessor(queue_dir=queue_dir, poll_interval=poll_interval)
        # Registered before start() so a failure to spawn the thread still
        # leaves stop() reachable; stop() is idempotent and only sets a flag.
        atexit.register(proc.stop)
        threading.Thread(
            target=proc.run_forever,
            name="kanban-inbound",
            daemon=True,
        ).start()
        _BOOT_HANDLES.append(proc)
        logger.info("Kanban inbound processor started (queue=%s)", proc.queue_dir)
        return proc
    except Exception as exc:  # noqa: BLE001 — never crash boot on sync failure
        logger.error("Failed to start Kanban inbound processor: %s", exc)
        return None


def inbound_processor_running() -> bool:
    """True when this process already owns a started inbound processor."""
    return bool(_BOOT_HANDLES)


# --- CLI entry point -----------------------------------------------------------


def main() -> int:
    """CLI entry point for manual queue processing."""
    import argparse

    parser = argparse.ArgumentParser(description="Process Kanban sync queues")
    parser.add_argument(
        "--process-in", action="store_true", help="Process inbound (Kanban -> Agent1)"
    )
    # Documented as ``--process`` in this module's docstring for a long time;
    # kept as a hidden alias so the old invocation in operator notes still
    # works instead of exiting with "unrecognized arguments".
    parser.add_argument(
        "--process", dest="process_in", action="store_true", help=argparse.SUPPRESS
    )
    parser.add_argument("--queue-dir", type=str, help="Queue directory to process")
    # A one-shot drain is usually run BY A SCHEDULER, and the interactive
    # agent's boot poller may be draining the same directory at that very
    # moment.  With the old hard-coded ``timeout=0`` the scheduled run then
    # reported "Processed 0 messages" and did nothing at all: correct (the
    # other handler owns the queue) but useless as a timer, because a busy
    # queue silently fails to drain.  Waiting a bounded time turns "somebody
    # else has it" into "wait my turn", while still never running two
    # handlers at once.
    parser.add_argument(
        "--timeout",
        type=float,
        default=0.0,
        help="Seconds to wait for the queue handler lock (default: 0 = do not wait)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    if args.process_in:
        qdir = Path(args.queue_dir) if args.queue_dir else QUEUE_KANBAN_TO_AGENT1
        count = process_inbound(qdir, timeout=args.timeout)
        print(f"Processed {count} messages from {qdir}")
        return 0
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
