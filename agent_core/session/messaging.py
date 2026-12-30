"""Inter-session messaging — one append-only file mailbox per session.

Every session owns an inbox at ``.sessions/<id>/inbox/``.  A message is a
single JSON file named ``<message_id>.json``: writes are atomic (tmp file +
``os.replace``) and the inbox is append-only — a delivery creates a new
file, ``mark_read`` drops a marker beside it — so two processes can deliver
to the same session without a shared index and without rewriting a growing
file.

Delivery is best-effort by design.  A target session that does not exist,
is locked by a live process, or whose inbox cannot be written never raises
into the caller: :func:`send` records the failure (in the sender's own
``.sessions/<from_id>/outbox/delivery-failures.jsonl`` and in
:data:`delivery_failures`) and returns ``None``.  An *unparseable* session
id — one that would escape the session root, e.g. ``../../etc`` — is a
caller error and raises :class:`SessionError` instead: it is refused, never
silently delivered.

Message ids are ``uuid4`` hex by default.  A caller that needs at-most-once
delivery passes an explicit ``message_id``: delivering the same id twice is
a no-op that returns the already-stored message unchanged.

The module also exposes the ``send_to_session`` tool: a thin wrapper around
:func:`send` (see :func:`send_to_session`, :func:`tool_definition` and
:func:`register_tools`) so a running session can message another.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable

from agent_core.session.models import DEFAULT_SESSION_ID, utc_now
from agent_core.session.store import SessionError, session_root, slugify

#: Directory names inside a session folder.
INBOX_DIRNAME = "inbox"
OUTBOX_DIRNAME = "outbox"
#: Directory (inside the inbox) that holds read markers — never a message.
READ_DIRNAME = ".read"
#: Directory (inside the inbox) of exclusive-create sequence tokens.  One token
#: per delivery, so ordering never depends on a clock.
SEQ_DIRNAME = ".seq"
#: Extension of each read-marker file (``<message_id>.read``).
READ_MARKER_EXTENSION = "read"
#: Name of the sender-side append-only failure log.
FAILURE_LOG = "delivery-failures.jsonl"
#: Name the tool is registered under.
TOOL_NAME = "send_to_session"

_UNSAFE_ID_CHARS = ("/", "\\", "\x00", "\n", "\r")


@dataclass(frozen=True)
class Message:
    """One delivered message (one JSON file in the target's inbox)."""

    id: str
    from_id: str
    to_id: str
    subject: str = ""
    body: str = ""
    kind: str = "message"
    created_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Message":
        return cls(**{f.name: str(data.get(f.name, "")) for f in fields(cls)})


@dataclass(frozen=True)
class DeliveryFailure:
    """A delivery that could not be completed (recorded, never raised)."""

    from_id: str
    to_id: str
    subject: str
    reason: str
    at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


#: Failures recorded by this process (in order).  Cleared by :func:`clear_failures`.
delivery_failures: list[DeliveryFailure] = []


# ---------------------------------------------------------------------------
# Paths and id validation
# ---------------------------------------------------------------------------


def normalize_session_id(session_id: str) -> str:
    """Return the canonical session id, refusing anything path-shaped.

    Separators, ``.``/``..`` and empty ids are rejected before any path is
    built, so a crafted id can never walk out of the session root.
    """
    raw = str(session_id or "").strip()
    if not raw:
        raise SessionError("Session id must not be empty.")
    if any(ch in raw for ch in _UNSAFE_ID_CHARS):
        raise SessionError(
            f"Invalid session id: {raw!r} (path separators are refused)."
        )
    if raw in (".", ".."):
        raise SessionError(f"Invalid session id: {raw!r}.")
    if raw == DEFAULT_SESSION_ID:
        return raw
    return slugify(raw)


def inbox_dir(session_id: str, root: str | Path | None = None) -> Path:
    """Return the inbox directory of *session_id* (validated, inside root)."""
    sid = normalize_session_id(session_id)
    root_path = session_root(root)
    inbox = (root_path / sid / INBOX_DIRNAME).resolve()
    try:
        inbox.relative_to(root_path.resolve())
    except ValueError:  # pragma: no cover - defensive
        raise SessionError(
            f"Session id {session_id!r} resolves outside the session root."
        ) from None
    return inbox


def outbox_dir(session_id: str, root: str | Path | None = None) -> Path:
    """Return the sender-side outbox directory of *session_id*."""
    sid = normalize_session_id(session_id)
    return session_root(root) / sid / OUTBOX_DIRNAME


def read_marker_path(
    session_id: str, message_id: str, root: str | Path | None = None
) -> Path:
    return (
        inbox_dir(session_id, root)
        / READ_DIRNAME
        / f"{normalize_message_id(message_id)}.{READ_MARKER_EXTENSION}"
    )


def normalize_message_id(message_id: str) -> str:
    raw = str(message_id or "").strip()
    if not raw:
        raise SessionError("Message id must not be empty.")
    if any(ch in raw for ch in _UNSAFE_ID_CHARS) or raw.startswith("."):
        raise SessionError(f"Invalid message id: {raw!r}.")
    return raw


def _session_is_locked(session_dir: Path) -> bool:
    """True when the session's lock file exists (a live process owns it)."""
    return (session_dir / ".lock").exists()


def _write_atomic(path: Path, payload: str) -> None:
    """Write *payload* to *path* atomically (unique tmp file + ``os.replace``)."""
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(payload)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Delivery
# ---------------------------------------------------------------------------


def _allocate_sequence(inbox: Path, message_id: str) -> int:
    """Reserve the next delivery sequence number for *message_id* in *inbox*.

    Ordering must not depend on the clock: ``created_at`` has seconds
    precision and the filesystem's own timestamps are coarse (on NTFS the
    value steps in ~11 ms buckets, so two back-to-back deliveries inside one
    bucket carry an IDENTICAL ``st_ctime_ns``).  A mailbox that falls back to
    the uuid for ordering therefore shuffles a same-second burst at random.

    A token file is created with ``O_CREAT | O_EXCL``, so the kernel hands
    out exactly one winner per number even when several processes deliver at
    once — no read-modify-write, no lock, no shared index to corrupt.  The
    token is created BEFORE the message it numbers, so a crash in between
    leaves an unused number (a gap) rather than an unnumbered message.
    """
    seq_dir = inbox / SEQ_DIRNAME
    seq_dir.mkdir(parents=True, exist_ok=True)
    candidate = 1
    for existing in seq_dir.iterdir():
        digits = existing.name.split("-", 1)[0]
        if digits.isdigit():
            candidate = max(candidate, int(digits) + 1)
    while True:
        token = seq_dir / f"{candidate:012d}-{message_id}"
        try:
            fd = os.open(token, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:  # another process took this number first
            candidate += 1
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(str(candidate))
        return candidate


def _sequence_map(inbox: Path) -> dict[str, int]:
    """Return ``message id -> delivery sequence`` for *inbox*.

    Tokens are read as a plain directory scan (never a glob) so a message id
    containing ``*`` or ``?`` — both legal in an explicit ``message_id`` —
    cannot be mistaken for a pattern.  An id with no token (a message written
    before sequence tokens existed) is simply absent from the map and sorts
    as 0, i.e. before every numbered delivery.
    """
    seq_dir = inbox / SEQ_DIRNAME
    sequences: dict[str, int] = {}
    if not seq_dir.is_dir():
        return sequences
    for token in seq_dir.iterdir():
        digits, _, message_id = token.name.partition("-")
        if digits.isdigit() and message_id:
            sequences[message_id] = int(digits)
    return sequences


def _record_failure(message: Message, reason: str, *, root: str | Path | None) -> None:
    failure = DeliveryFailure(
        from_id=message.from_id,
        to_id=message.to_id,
        subject=message.subject,
        reason=reason,
        at=utc_now(),
    )
    delivery_failures.append(failure)
    try:
        outbox = outbox_dir(message.from_id, root)
        outbox.mkdir(parents=True, exist_ok=True)
        with open(outbox / FAILURE_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(failure.to_dict(), ensure_ascii=False) + "\n")
    except OSError:  # pragma: no cover - best effort logging
        pass


def send(
    from_id: str,
    to_id: str,
    subject: str,
    body: str,
    *,
    kind: str = "message",
    message_id: str | None = None,
    root: str | Path | None = None,
    create_target: bool = False,
) -> Message | None:
    """Deliver one message to *to_id*'s inbox.

    Returns the stored :class:`Message`, or ``None`` when the target session
    is missing, locked, or the write failed — in every such case the failure
    is recorded and nothing is raised.  A malformed/path-traversal id raises
    :class:`SessionError` (a caller error, not a delivery outcome).
    """
    sender = normalize_session_id(from_id)
    target = normalize_session_id(to_id)
    message = Message(
        id=normalize_message_id(message_id) if message_id else uuid.uuid4().hex,
        from_id=sender,
        to_id=target,
        subject=str(subject or ""),
        body=str(body or ""),
        kind=str(kind or "message"),
        created_at=utc_now(),
    )
    inbox = inbox_dir(target, root)
    session_dir = inbox.parent
    if not create_target and not session_dir.is_dir():
        _record_failure(message, "missing-session", root=root)
        return None
    if _session_is_locked(session_dir):
        _record_failure(message, "locked-session", root=root)
        return None
    try:
        inbox.mkdir(parents=True, exist_ok=True)
        target_path = inbox / f"{message.id}.json"
        if target_path.exists():
            return message  # idempotent: this id was already delivered
        _allocate_sequence(inbox, message.id)
        _write_atomic(
            target_path,
            json.dumps(message.to_dict(), ensure_ascii=False, indent=2),
        )
    except OSError as exc:
        _record_failure(message, f"write-failed: {exc}", root=root)
        return None
    return message


def broadcast(
    from_id: str,
    target_ids: Iterable[str],
    subject: str,
    body: str,
    *,
    kind: str = "message",
    root: str | Path | None = None,
    create_target: bool = False,
) -> list[Message]:
    """Fan *subject/body* out to every id in *target_ids*.

    Each target gets its own message (own id).  A target that fails is
    recorded and skipped; the remaining targets are still delivered.
    """
    delivered: list[Message] = []
    for target in target_ids:
        message = send(
            from_id,
            target,
            subject,
            body,
            kind=kind,
            root=root,
            create_target=create_target,
        )
        if message is not None:
            delivered.append(message)
    return delivered


# ---------------------------------------------------------------------------
# Reading and read-markers
# ---------------------------------------------------------------------------


def list_inbox(
    session_id: str, *, unread_only: bool = False, root: str | Path | None = None
) -> list[Message]:
    """Return the messages in *session_id*'s inbox, oldest first.

    Order is delivery (append) order, established by the sequence token
    written beside each message (see :func:`_allocate_sequence`).  Neither
    clock is usable for this: ``created_at`` has seconds precision and
    ``st_ctime_ns`` ticks in ~11 ms buckets on NTFS, so both tie within a
    burst and would hand the order to the random uuid.  ``created_at`` and
    the id remain as outer tie-breakers for a token-less (pre-sequence)
    inbox, where the whole set sorts ahead of numbered deliveries.

    A missing inbox is an empty inbox: this returns ``[]``, it does not raise.
    """
    inbox = inbox_dir(session_id, root)
    if not inbox.is_dir():
        return []
    read_ids = _read_marker_ids(inbox)
    sequences = _sequence_map(inbox)
    entries: list[tuple[int, str, str, Message]] = []
    for path in inbox.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue  # a torn/foreign file is skipped, never fatal
        if not isinstance(data, dict):
            continue
        message = Message.from_dict(data)
        if unread_only and message.id in read_ids:
            continue
        entries.append(
            (sequences.get(message.id, 0), message.created_at, message.id, message)
        )
    entries.sort(key=lambda e: (e[0], e[1], e[2]))
    return [entry[3] for entry in entries]


def _read_marker_ids(inbox: Path) -> set[str]:
    """Ids of the read markers in *inbox* (suffix stripped, no ``.read``)."""
    markers = inbox / READ_DIRNAME
    if not markers.is_dir():
        return set()
    suffix = f".{READ_MARKER_EXTENSION}"
    return {p.name[: -len(suffix)] for p in markers.glob(f"*.{READ_MARKER_EXTENSION}")}


def is_read(
    session_id: str, message_id: str, *, root: str | Path | None = None
) -> bool:
    return read_marker_path(session_id, message_id, root).exists()


def mark_read(
    session_id: str, message_id: str, *, root: str | Path | None = None
) -> bool:
    """Mark one message as read.  Returns True when the marker was written.

    Never raises: an unknown message id, a missing inbox or an I/O error
    simply returns ``False``.  A session with no inbox is never created by
    this call — marking a message that was never delivered is a no-op.
    """
    try:
        inbox = inbox_dir(session_id, root)
        if not inbox.is_dir():
            return False
        marker = read_marker_path(session_id, message_id, root)
        marker.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(
            marker,
            json.dumps(
                {
                    "id": marker.name[: -len(READ_MARKER_EXTENSION) - 1],
                    "read_at": utc_now(),
                }
            ),
        )
    except (SessionError, OSError):
        return False
    return True


def failures() -> list[DeliveryFailure]:
    """Return the failures recorded by this process (copy, oldest first)."""
    return list(delivery_failures)


def clear_failures() -> None:
    """Forget this process's recorded delivery failures (mainly for tests)."""
    delivery_failures.clear()


# ---------------------------------------------------------------------------
# The ``send_to_session`` tool
# ---------------------------------------------------------------------------

TOOL_DESCRIPTION = (
    "Sends a message to another Agent1 session's inbox (inter-session mailbox "
    "under .sessions/<id>/inbox/). Use it to hand a note, a result or a "
    "question to a named session; delivery is best-effort and never blocks."
)

TOOL_PARAMETERS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "to_id": {
            "type": "string",
            "description": "Target session id (a name, not a path), e.g. 'worker-1'.",
        },
        "subject": {"type": "string", "description": "Short subject line."},
        "body": {"type": "string", "description": "Message body."},
        "from_id": {
            "type": "string",
            "description": "Sender session id. Defaults to the 'default' session.",
            "default": "",
        },
        "kind": {
            "type": "string",
            "description": "Message kind, e.g. 'message', 'task', 'question'.",
            "default": "message",
        },
    },
    "required": ["to_id", "subject", "body"],
    "additionalProperties": False,
}

TOOL_INTENTS = [
    "message",
    "send",
    "notify",
    "tell",
    "inbox",
    "message_session",
    "notify_session",
    "handoff",
]


def send_to_session(
    to_id: str,
    subject: str,
    body: str,
    *,
    from_id: str = DEFAULT_SESSION_ID,
    kind: str = "message",
    root: str | Path | None = None,
) -> str:
    """Thin wrapper over :func:`send` that returns a human-readable status."""
    try:
        message = send(from_id, to_id, subject, body, kind=kind, root=root)
    except SessionError as exc:
        return f"send_to_session refused: {exc}"
    if message is None:
        return (
            f"send_to_session: undelivered to '{to_id}' "
            f"(recorded in '{normalize_session_id(from_id)}' outbox)"
        )
    return f"send_to_session: delivered message {message.id} to '{message.to_id}'"


async def tool_handler(args: dict[str, Any]) -> str:
    """Dispatcher handler for the ``send_to_session`` tool."""
    args = dict(args or {})
    return send_to_session(
        args.get("to_id", ""),
        args.get("subject", ""),
        args.get("body", ""),
        from_id=args.get("from_id") or DEFAULT_SESSION_ID,
        kind=args.get("kind") or "message",
    )


def _args_model() -> Any:
    from pydantic import BaseModel, Field

    class SendToSessionArgs(BaseModel):
        from_id: str = Field(DEFAULT_SESSION_ID, description="Sender session id.")
        to_id: str = Field(..., description="Target session id (a name, not a path).")
        subject: str = Field("", description="Short subject line.")
        body: str = Field("", description="Message body.")
        kind: str = Field("message", description="Message kind.")

    return SendToSessionArgs


def tool_definition() -> Any:
    """Return the ``ToolRouter`` definition for this tool (imports lazily)."""
    import tool_router

    return tool_router.ToolDefinition(
        name=TOOL_NAME,
        description=TOOL_DESCRIPTION,
        parameters_schema=TOOL_PARAMETERS_SCHEMA,
        intents=list(TOOL_INTENTS),
    )


def register_tools(router: Any) -> None:
    """Register the ``send_to_session`` tool (and its validation model) on *router*."""
    import tool_router

    model = _args_model()
    tool_router._VALIDATION_REGISTRY.setdefault(TOOL_NAME, model)
    router.register_tool(tool_definition())
    router.register_handler(
        TOOL_NAME, lambda args: send_to_session(**args.model_dump())
    )


__all__ = [
    "DEFAULT_SESSION_ID",
    "INBOX_DIRNAME",
    "OUTBOX_DIRNAME",
    "READ_DIRNAME",
    "SEQ_DIRNAME",
    "TOOL_DESCRIPTION",
    "TOOL_INTENTS",
    "TOOL_NAME",
    "TOOL_PARAMETERS_SCHEMA",
    "DeliveryFailure",
    "Message",
    "broadcast",
    "clear_failures",
    "delivery_failures",
    "failures",
    "inbox_dir",
    "is_read",
    "list_inbox",
    "mark_read",
    "normalize_message_id",
    "normalize_session_id",
    "outbox_dir",
    "read_marker_path",
    "register_tools",
    "send",
    "send_to_session",
    "tool_definition",
    "tool_handler",
]
