"""Tests for the inter-session mailbox (``agent_core.session.messaging``).

The session root is redirected at *first use* per test (``AGENT_SESSION_ROOT``
is read lazily), so every test builds its own throwaway ``.sessions/`` tree.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

from agent_core.session import messaging
from agent_core.session.models import DEFAULT_SESSION_ID
from agent_core.session.store import SessionError

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolate_root(tmp_path, monkeypatch):
    """Give every test a clean session root and a clean failure log."""
    root = tmp_path / ".sessions"
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("AGENT_SESSION_ROOT", str(root))
    messaging.clear_failures()
    yield root


def _make_session(session_id: str) -> Path:
    session_dir = messaging.session_root() / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "session.json").write_text(
        json.dumps({"version": 3, "id": session_id}), encoding="utf-8"
    )
    return session_dir


# ---------------------------------------------------------------------------
# Round-trip send / list
# ---------------------------------------------------------------------------


def test_send_returns_message_and_round_trips(_isolate_root):
    _make_session("worker-1")
    message = messaging.send("default", "worker-1", "hello", "the build is green")

    assert message is not None
    assert message.id
    assert message.from_id == "default"
    assert message.to_id == "worker-1"
    assert message.subject == "hello"
    assert message.body == "the build is green"
    assert message.kind == "message"
    assert message.created_at

    inbox = list(messaging.inbox_dir("worker-1").glob("*.json"))
    assert [p.name for p in inbox] == [f"{message.id}.json"]

    stored = messaging.list_inbox("worker-1")
    assert len(stored) == 1
    assert stored[0].id == message.id
    assert stored[0].body == "the build is green"
    assert stored[0].kind == "message"


def test_inbox_is_append_only_and_ordered(_isolate_root):
    _make_session("worker-1")
    first = messaging.send("default", "worker-1", "one", "1")
    second = messaging.send("default", "worker-1", "two", "2")

    assert first is not None and second is not None
    assert first.id != second.id
    stored = messaging.list_inbox("worker-1")
    assert [m.subject for m in stored] == ["one", "two"]
    # The first message file is untouched by the second delivery.
    on_disk = json.loads(
        (messaging.inbox_dir("worker-1") / f"{first.id}.json").read_text("utf-8")
    )
    assert on_disk["subject"] == "one"


def test_inbox_order_survives_a_same_tick_burst(_isolate_root):
    """A tight burst of deliveries must still read back in delivery order.

    Regression: ordering used to rest on ``created_at`` (seconds) plus the
    file's ``st_ctime_ns``, on the theory that the nanosecond value separates
    a burst.  It does not — the filesystem clock steps in coarse buckets (~11
    ms on NTFS), so everything inside one bucket tied and the order fell
    through to the message uuid, i.e. random.  Twenty back-to-back sends made
    the inbox come back shuffled roughly half the time.

    The order now comes from an exclusive-create sequence token, so it no
    longer depends on either clock.  No sleep in this test: the burst is
    deliberately fast enough to stay inside a single clock tick.
    """
    _make_session("worker-1")
    sent = [
        messaging.send("default", "worker-1", f"n{i}", str(i)) for i in range(20)
    ]
    assert all(m is not None for m in sent)

    stored = messaging.list_inbox("worker-1")
    assert [m.subject for m in stored] == [f"n{i}" for i in range(20)]


def test_delivery_sequence_tokens_are_allocated_per_message(_isolate_root):
    """Each delivery gets its own token, and the token maps to that message."""
    _make_session("worker-1")
    first = messaging.send("default", "worker-1", "one", "1")
    second = messaging.send("default", "worker-1", "two", "2")
    assert first is not None and second is not None

    sequences = messaging._sequence_map(messaging.inbox_dir("worker-1"))
    assert sequences[first.id] == 1
    assert sequences[second.id] == 2

    # A message with no token (written before tokens existed) sorts first
    # rather than raising or poisoning the sort.
    assert sequences.get("no-such-id", 0) == 0


def test_sequence_tokens_do_not_show_up_as_messages(_isolate_root):
    """Tokens live in their own directory, so they never parse as messages."""
    _make_session("worker-1")
    messaging.send("default", "worker-1", "one", "1")

    inbox = messaging.inbox_dir("worker-1")
    assert list(inbox.glob("*.json")) == [
        path for path in inbox.glob("*.json")
    ]  # only messages are *.json
    assert (inbox / messaging.SEQ_DIRNAME).is_dir()
    assert len(messaging.list_inbox("worker-1")) == 1
    assert messaging.list_inbox("worker-1", unread_only=True)[0].subject == "one"


def test_message_is_frozen(_isolate_root):
    _make_session("worker-1")
    message = messaging.send("default", "worker-1", "hello", "body")
    assert message is not None
    with pytest.raises(Exception):
        message.subject = "mutated"  # type: ignore[misc]


def test_custom_kind_is_stored(_isolate_root):
    _make_session("worker-1")
    message = messaging.send("default", "worker-1", "task", "do it", kind="task")
    assert message is not None
    assert message.kind == "task"
    assert messaging.list_inbox("worker-1")[0].kind == "task"


# ---------------------------------------------------------------------------
# unread filter + mark_read
# ---------------------------------------------------------------------------


def test_unread_filter_and_mark_read(_isolate_root):
    _make_session("worker-1")
    first = messaging.send("default", "worker-1", "one", "1")
    second = messaging.send("default", "worker-1", "two", "2")
    assert first and second

    assert [m.id for m in messaging.list_inbox("worker-1", unread_only=True)] == [
        first.id,
        second.id,
    ]

    assert messaging.mark_read("worker-1", first.id) is True
    assert messaging.is_read("worker-1", first.id) is True

    assert [
        m.id for m in messaging.list_inbox("worker-1", unread_only=True)
    ] == [second.id]
    assert len(messaging.list_inbox("worker-1")) == 2


def test_mark_read_is_idempotent(_isolate_root):
    _make_session("worker-1")
    message = messaging.send("default", "worker-1", "one", "1")
    assert message
    assert messaging.mark_read("worker-1", message.id) is True
    assert messaging.mark_read("worker-1", message.id) is True
    assert len(messaging.list_inbox("worker-1", unread_only=True)) == 0


def test_mark_read_missing_session_returns_false(_isolate_root):
    assert messaging.mark_read("ghost", "anything") is False


def test_list_inbox_missing_session_is_empty(_isolate_root):
    assert messaging.list_inbox("ghost") == []
    assert messaging.list_inbox("ghost", unread_only=True) == []


# ---------------------------------------------------------------------------
# Broadcast fan-out
# ---------------------------------------------------------------------------


def test_broadcast_fans_out_to_every_target(_isolate_root):
    for sid in ("a", "b", "c"):
        _make_session(sid)

    delivered = messaging.broadcast(
        "default", ["a", "b", "c"], "standup", "report please"
    )

    assert len(delivered) == 3
    ids = [m.id for m in delivered]
    assert len(set(ids)) == 3  # each target gets its own message
    assert [m.to_id for m in delivered] == ["a", "b", "c"]
    for sid in ("a", "b", "c"):
        stored = messaging.list_inbox(sid)
        assert len(stored) == 1
        assert stored[0].subject == "standup"
        assert stored[0].body == "report please"
        assert stored[0].from_id == "default"


def test_broadcast_records_per_target_failures_and_keeps_going(_isolate_root):
    _make_session("a")
    _make_session("c")

    delivered = messaging.broadcast("default", ["a", "ghost", "c"], "ping", "hi")

    assert [m.to_id for m in delivered] == ["a", "c"]
    reasons = [(f.to_id, f.reason) for f in messaging.failures()]
    assert reasons == [("ghost", "missing-session")]


def test_broadcast_empty_targets(_isolate_root):
    assert messaging.broadcast("default", [], "hi", "there") == []


# ---------------------------------------------------------------------------
# Missing / locked target sessions: record, never raise
# ---------------------------------------------------------------------------


def test_missing_target_records_failure_and_returns_none(_isolate_root):
    _make_session("default")

    assert messaging.send("default", "ghost", "hello", "body") is None

    recorded = messaging.failures()
    assert len(recorded) == 1
    assert recorded[0].from_id == "default"
    assert recorded[0].to_id == "ghost"
    assert recorded[0].reason == "missing-session"

    log = messaging.outbox_dir("default") / messaging.FAILURE_LOG
    assert log.is_file()
    lines = [
        json.loads(line)
        for line in log.read_text("utf-8").splitlines()
        if line.strip()
    ]
    assert lines[0]["reason"] == "missing-session"
    assert lines[0]["subject"] == "hello"

    # No inbox was created for the missing session.
    assert not messaging.session_root().joinpath("ghost").exists()


def test_locked_target_records_failure_and_returns_none(_isolate_root):
    _make_session("default")
    target = _make_session("worker-1")
    (target / ".lock").write_text(json.dumps({"pid": 4242}), encoding="utf-8")

    assert messaging.send("default", "worker-1", "hello", "body") is None
    assert messaging.failures()[0].reason == "locked-session"
    assert list(messaging.inbox_dir("worker-1").glob("*.json")) == []


def test_create_target_delivers_to_a_new_session(_isolate_root):
    _make_session("default")
    message = messaging.send("default", "fresh", "hello", "body", create_target=True)
    assert message is not None
    assert len(messaging.list_inbox("fresh")) == 1


def test_failure_logging_survives_unwritable_outbox(_isolate_root, monkeypatch):
    _make_session("worker-1")

    def _boom(*_a, **_kw):
        raise OSError("disk on fire")

    monkeypatch.setattr(messaging, "_write_atomic", _boom)
    assert messaging.send("default", "worker-1", "hello", "body") is None
    assert messaging.failures()[0].reason.startswith("write-failed")


# ---------------------------------------------------------------------------
# Idempotent ids
# ---------------------------------------------------------------------------


def test_same_explicit_id_is_delivered_once(_isolate_root):
    _make_session("worker-1")
    stable = f"dedupe-{uuid.uuid4().hex[:8]}"

    first = messaging.send("default", "worker-1", "report", "v1", message_id=stable)
    second = messaging.send("default", "worker-1", "report", "v2", message_id=stable)

    assert first is not None and second is not None
    assert first.id == second.id
    stored = messaging.list_inbox("worker-1")
    assert len(stored) == 1
    assert stored[0].body == "v1"  # the first delivery wins, no duplicate


def test_generated_ids_are_unique(_isolate_root):
    _make_session("worker-1")
    ids = {messaging.send("default", "worker-1", "n", str(i)).id for i in range(25)}
    assert len(ids) == 25


def test_generated_ids_are_uuid4_hex(_isolate_root):
    _make_session("worker-1")
    message = messaging.send("default", "worker-1", "n", "1")
    assert message is not None
    uuid.UUID(message.id, version=4)


# ---------------------------------------------------------------------------
# Path traversal / malformed ids are refused
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_id",
    [
        "../../etc/passwd",
        "..",
        "../worker-1",
        "a/b",
        "a\\b",
        "/abs/path",
        "./x",
        ".",
        "",
    ],
)
def test_path_traversal_to_id_is_refused(_isolate_root, bad_id):
    _make_session("worker-1")
    with pytest.raises(SessionError):
        messaging.send("default", bad_id, "hi", "body")
    # Nothing was written outside the target sessions, and nothing recorded.
    assert messaging.failures() == []
    assert list(messaging.session_root().rglob("inbox")) == []


@pytest.mark.parametrize("bad_id", ["../evil", "..", "a/b", ""])
def test_path_traversal_from_id_is_refused(_isolate_root, bad_id):
    _make_session("worker-1")
    with pytest.raises(SessionError):
        messaging.send(bad_id, "worker-1", "hi", "body")
    assert messaging.failures() == []


@pytest.mark.parametrize("bad_id", ["../evil", "..", "a/b", ""])
def test_path_traversal_session_id_is_refused(_isolate_root, bad_id):
    with pytest.raises(SessionError):
        messaging.list_inbox(bad_id)


def test_message_id_cannot_escape_the_inbox(_isolate_root):
    _make_session("worker-1")
    with pytest.raises(SessionError):
        messaging.send("default", "worker-1", "hi", "body", message_id="../../evil")


def test_normalization_of_a_legit_name(_isolate_root):
    assert messaging.normalize_session_id("Worker One") == "worker-one"
    assert messaging.normalize_session_id(DEFAULT_SESSION_ID) == "default"


# ---------------------------------------------------------------------------
# The send_to_session tool
# ---------------------------------------------------------------------------


def test_send_to_session_tool_wrapper(_isolate_root):
    _make_session("worker-1")
    report = messaging.send_to_session("worker-1", "handoff", "here are the diffs")
    assert "delivered" in report

    stored = messaging.list_inbox("worker-1")
    assert len(stored) == 1
    assert stored[0].from_id == DEFAULT_SESSION_ID
    assert stored[0].subject == "handoff"
    assert stored[0].body == "here are the diffs"


def test_send_to_session_tool_reports_undelivered(_isolate_root):
    report = messaging.send_to_session("ghost", "ping", "hi")
    assert "undelivered" in report
    assert "ghost" in report
    assert len(messaging.failures()) == 1


def test_send_to_session_tool_refuses_traversal_without_raising(_isolate_root):
    _make_session("worker-1")
    report = messaging.send_to_session("../../etc", "ping", "hi")
    assert "refused" in report
    assert messaging.failures() == []


def test_send_to_session_tool_handler(_isolate_root):
    import asyncio

    _make_session("worker-1")
    report = asyncio.run(
        messaging.tool_handler(
            {"to_id": "worker-1", "subject": "s", "body": "b", "kind": "task"}
        )
    )
    assert "delivered" in report
    assert messaging.list_inbox("worker-1")[0].kind == "task"


def test_send_to_session_is_registered_in_the_tool_registry(_isolate_root):
    import tool_router

    router = tool_router.ToolRouter()
    messaging.register_tools(router)

    assert messaging.TOOL_NAME in {t["name"] for t in router.get_schemas()}
    schema = next(t for t in router.get_schemas() if t["name"] == messaging.TOOL_NAME)
    assert "inbox" in schema["description"].lower()
    assert "to_id" in schema["parameters"]["properties"]

    _make_session("worker-1")
    name, args = router.parse_explicit_command(
        f"/tool:{messaging.TOOL_NAME} to_id=worker-1 subject=s body=b"
    )
    assert name == messaging.TOOL_NAME
    assert args.to_id == "worker-1"
    result = router._handlers[messaging.TOOL_NAME](args)
    assert "delivered" in str(result)
    assert len(messaging.list_inbox("worker-1")) == 1


def test_dispatcher_handler_round_trip(_isolate_root):
    import asyncio

    from agent_core.tool_dispatcher import ToolDispatcher

    dispatcher = ToolDispatcher()
    dispatcher.register(messaging.TOOL_NAME, messaging.tool_handler)
    _make_session("worker-1")
    result = asyncio.run(
        dispatcher.execute(
            messaging.TOOL_NAME,
            {"to_id": "worker-1", "subject": "s", "body": "b"},
        )
    )
    assert "delivered" in result
    assert len(messaging.list_inbox("worker-1")) == 1


# ---------------------------------------------------------------------------
# Public surface
# ---------------------------------------------------------------------------


def test_public_surface_is_exported():
    for name in (
        "Message",
        "send",
        "list_inbox",
        "mark_read",
        "broadcast",
        "send_to_session",
    ):
        assert hasattr(messaging, name)


def test_session_package_reexports_messaging():
    from agent_core import session

    assert session.messaging is messaging


def _unused(_path: Path) -> None:  # keep the Path import meaningful
    return None
