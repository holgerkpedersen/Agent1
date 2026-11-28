"""Regression: Agent1 reports WHERE a card is while it works on it.

Kanban card ``0c58c433…`` — "Setting the Frame column of the Kanban Card,
during Agent1 work": the card notes the *double registration* of status and
frame.  Status is the only half Agent1 may write; the Kanban reader derives
the column from it (``_sync_card_to_issue_status`` → ``ISSUE_TO_FRAME``).

Before this, the Work path claimed the card and stopped: the issue kept
``open``, so no status transition was emitted and the card sat in its old
column, looking untouched while Agent1 worked on it.

Drives the real ``kanban_bridge._apply_card_work`` path (and the real
``issues.start_work``) against a temp queue and a temp ledger.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

AGENT1_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT1_ROOT))

from harnessfix import issues as issue_store  # noqa: E402
from harnessfix import kanban_bridge as kb  # noqa: E402


@pytest.fixture()
def data(tmp_path, monkeypatch):
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setattr(kb, "DATA_DIR", root)
    monkeypatch.setattr(kb, "QUEUE_AGENT1_TO_KANBAN", root / "queue-agent1-to-kanban")
    monkeypatch.setattr(kb, "QUEUE_KANBAN_TO_AGENT1", root / "queue-kanban-to-agent1")
    monkeypatch.setattr(kb, "CARD_ID_MAP_PATH", root / ".card_id_map.json")
    monkeypatch.setattr(kb, "DEAD_LETTER_DIR", root / "dead-letter")
    (root / "active.json").write_text(
        json.dumps({"active": "test-board"}), encoding="utf-8"
    )
    (root / "board-test-board.json").write_text(
        json.dumps({"frames": [], "cards": [], "sync": {"agent1": True}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(issue_store, "ISSUES_PATH", tmp_path / "issues.json")
    return root


def _linked_issue(card_id: str, status_file: Path, *, status: str = "open") -> str:
    """Create a ledger issue attributed to ``card_id`` and persist it."""
    issue = issue_store.make_issue(
        "bug", "boom", [f"kanban:{card_id}"], parent_card_id=card_id
    )
    covered = issue_store.load_issues()
    issue_store.upsert(covered, issue)
    if status != "open":
        issue_store.find_by_id(covered, issue["id"])["status"] = status
    issue_store.save_issues(covered)
    kb.link_ids(issue["id"], card_id)
    return issue["id"]


def _status_of(issue_id: str) -> str:
    found = issue_store.find_by_id(issue_store.load_issues(), issue_id)
    assert found is not None, f"{issue_id} vanished from the ledger"
    return str(found.get("status"))


def _outbound(root: Path) -> list[dict]:
    """Every message Agent1 has queued for Kanban, oldest first."""
    qdir = root / "queue-agent1-to-kanban"
    if not qdir.exists():
        return []
    out: list[dict] = []
    for msg_file in sorted(qdir.glob("*.jsonl")):
        for line in msg_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# ── start_work (the transition itself) ────────────────────────────────────


def test_start_work_transitions_open_to_in_progress(data):
    issue_id = _linked_issue("card-s1", data)
    issues = issue_store.load_issues()

    ok, message = issue_store.start_work(issues, issue_id)

    assert ok, message
    assert issue_store.find_by_id(issues, issue_id)["status"] == "in-progress"
    assert "→ in-progress" in message


def test_start_work_is_idempotent(data):
    issue_id = _linked_issue("card-s2", data)
    issues = issue_store.load_issues()
    issue_store.start_work(issues, issue_id)

    ok, message = issue_store.start_work(issues, issue_id)

    assert ok, "a repeat report must not be an error"
    assert "already" in message
    assert issue_store.find_by_id(issues, issue_id)["status"] == "in-progress"


@pytest.mark.parametrize("terminal", ["resolved", "wontfix"])
def test_start_work_refuses_to_reopen_finished_work(data, terminal):
    issue_id = _linked_issue("card-s3-" + terminal, data, status=terminal)
    issues = issue_store.load_issues()

    ok, message = issue_store.start_work(issues, issue_id)

    assert not ok
    assert terminal in message
    assert issue_store.find_by_id(issues, issue_id)["status"] == terminal


def test_start_work_unknown_issue_is_refused(data):
    issues = issue_store.load_issues()
    ok, message = issue_store.start_work(issues, "iss-does-not-exist")
    assert not ok
    assert "no such issue" in message


def test_start_work_emits_issue_update_to_outbox(data, monkeypatch):
    """The column can only move if the status transition reaches Kanban."""
    monkeypatch.setenv("KANBAN_SYNC_ENABLED", "1")
    issue_id = _linked_issue("card-s4", data)
    issues = issue_store.load_issues()

    ok, message = issue_store.start_work(issues, issue_id)
    assert ok, message

    updates = [m for m in _outbound(data) if m.get("op") == "issue_update"]
    assert len(updates) == 1, f"expected one issue_update, got {updates}"
    assert updates[0]["source_id"] == issue_id
    assert updates[0]["payload"]["status"] == "in-progress"


def test_start_work_idempotent_report_emits_nothing_twice(data, monkeypatch):
    """A repeated Work request must not flood the outbox with status echoes."""
    monkeypatch.setenv("KANBAN_SYNC_ENABLED", "1")
    issue_id = _linked_issue("card-s5", data)
    issues = issue_store.load_issues()
    issue_store.start_work(issues, issue_id)

    issue_store.start_work(issues, issue_id)

    updates = [m for m in _outbound(data) if m.get("op") == "issue_update"]
    assert len(updates) == 1, f"status echo was re-sent: {updates}"


# ── the real Work path ────────────────────────────────────────────────────


def test_card_work_moves_issue_to_in_progress(data, monkeypatch):
    """End-to-end: a Work request leaves the issue in the working status."""
    issue_id = _linked_issue("card-s6", data)
    monkeypatch.setattr(
        issue_store, "claim_card_for_work", lambda iid: (True, "claimed")
    )

    applied = kb_process_work({"source_id": "card-s6", "payload": {}})

    assert applied is True
    assert _status_of(issue_id) == "in-progress"


def test_card_work_does_not_touch_untracked_card_status(data, monkeypatch):
    called: list[str] = []
    monkeypatch.setattr(
        issue_store,
        "start_work",
        lambda *a, **k: called.append("start") or (True, "ok"),
    )

    applied = kb_process_work({"source_id": "never-bridged", "payload": {}})

    assert applied is True
    assert called == [], "an untracked card has no issue to report on"


def test_card_work_survives_a_failing_status_report(data, monkeypatch):
    """A reporting failure must never undo a successful claim."""
    issue_id = _linked_issue("card-s7", data)
    monkeypatch.setattr(
        issue_store, "claim_card_for_work", lambda iid: (True, "claimed")
    )

    def explode(*args, **kwargs):
        raise RuntimeError("ledger write failed")

    monkeypatch.setattr(issue_store, "start_work", explode)

    applied = kb_process_work({"source_id": "card-s7", "payload": {}})

    assert applied is True, "the Work request must still be consumed"
    assert _status_of(issue_id) == "open", "a failed report leaves the ledger alone"


def kb_process_work(payload: dict) -> bool:
    """Invoke the bridge's card_work handler directly (no queue needed)."""
    return kb._apply_card_work(payload)


# ── kanban start (the agent-initiated half) ───────────────────────────────


def test_start_card_work_reports_in_progress_for_a_card_key(data, monkeypatch):
    """``kanban start <card-id>`` resolves the card and reports the status."""
    from harnessfix import kanban_inspect as ki

    issue_id = _linked_issue("card-s8", data)
    monkeypatch.setattr(ki.issue_store, "ISSUES_PATH", issue_store.ISSUES_PATH)

    report = ki.start_card_work("card-s8")

    assert report["started"] is True, report["reason"]
    assert report["issue_id"] == issue_id
    assert report["card_id"] == "card-s8"
    assert _status_of(issue_id) == "in-progress"


def test_start_card_work_refuses_when_already_finished(data, monkeypatch):
    from harnessfix import kanban_inspect as ki

    issue_id = _linked_issue("card-s9", data, status="resolved")
    monkeypatch.setattr(ki.issue_store, "ISSUES_PATH", issue_store.ISSUES_PATH)

    report = ki.start_card_work("card-s9")

    assert report["started"] is False
    assert "reopen" in report["reason"]
    assert _status_of(issue_id) == "resolved"


def test_start_card_work_without_a_link_reports_and_writes_nothing(data, monkeypatch):
    """A card the bridge never linked must not get an invented issue."""
    from harnessfix import kanban_inspect as ki

    monkeypatch.setattr(ki.issue_store, "ISSUES_PATH", issue_store.ISSUES_PATH)
    before = issue_store.load_issues()

    report = ki.start_card_work("card-never-bridged")

    assert report["started"] is False
    assert "backfill-links" in report["reason"]
    assert len(issue_store.load_issues()) == len(before)


# ── the REPL surface (`kanban start`) ─────────────────────────────────────


class _Agent:
    """Only what the ``kanban`` command reads off the agent."""

    def __init__(self, mode: str = "build") -> None:
        self.mode = mode


def _repl(args: list[str], mode: str = "build") -> None:
    import asyncio

    from agent_core.commands.kanban_cmd import KanbanCommand

    asyncio.run(KanbanCommand().execute(args, _Agent(mode)))


def test_repl_start_moves_the_linked_issue(data, capsys):
    """The REPL is how an agent picks a card up, so it must be wired."""
    issue_id = _linked_issue("card-s10", data)
    capsys.readouterr()

    _repl(["start", "card-s10"])

    out = capsys.readouterr().out
    assert '"started": true' in out
    assert _status_of(issue_id) == "in-progress"


def test_repl_start_is_blocked_in_plan_mode(data, capsys):
    """Read-only sessions must not write, matching sync-descriptions."""
    issue_id = _linked_issue("card-s11", data)
    capsys.readouterr()

    _repl(["start", "card-s11"], mode="plan")

    assert "plan mode" in capsys.readouterr().out
    assert _status_of(issue_id) == "open"


def test_repl_start_without_a_key_prints_usage(data, capsys):
    capsys.readouterr()

    _repl(["start"])

    assert "Usage: kanban start" in capsys.readouterr().out
