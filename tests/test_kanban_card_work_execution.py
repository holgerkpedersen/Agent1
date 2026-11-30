"""Regression: a Kanban "Work" request must actually reach Agent1's turn loop.

Before this, the bridge stopped at the claim.  ``_apply_card_work`` claimed the
issue, reported ``in-progress`` and returned ``True`` (message consumed) while
nothing ever ran the work: its docstring said "Executing the issue is left to
the caller that checks the claim", and no such caller existed —
``harnessfix/issues.py:open_issues`` had zero call sites.  Net effect: the Work
button queued, the card moved to ``On-going``, and no Agent1 turn happened.

These tests drive the real ``kanban_bridge.process_inbound`` path and assert on
the registered executor callable, never on a copy of its logic.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

AGENT1_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT1_ROOT))

from harnessfix import issues as issue_store  # noqa: E402
from harnessfix import kanban_bridge as kb  # noqa: E402
from harnessfix import kanban_work_exec as exec_mod  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_executor_registry():
    """Every test starts and ends with no registered executor.

    The registry is a module-level global, so a test that registers one would
    otherwise leak into the next (and the "unconfigured" assertions would see
    a stranger's worker).
    """
    exec_mod.reset_card_work_executor()
    yield
    exec_mod.reset_card_work_executor()


@pytest.fixture(autouse=True)
def _isolated_env_file(tmp_path, monkeypatch):
    """Point the switch resolver at a non-existent ``.env``.

    The opt-in gate resolves "process env, else the repo ``.env``", so without
    this a developer whose real ``.env`` sets ``KANBAN_CARD_WORK_EXECUTE=1``
    would see the "stays off" tests flip to ON — the assertions are about the
    gate, not about the machine the suite runs on.  Mirrors
    ``test_kanban_env_flag.py``.
    """
    monkeypatch.setattr(kb, "ENV_FILE_PATH", tmp_path / "absent.env")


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
    # The claim ledger lives in the session metadata store, outside tmp_path, so
    # a claim written by one run would block the next.  These tests cover the
    # EXECUTION seam (the claim protocol has its own suite in
    # tests/test_kanban_card_work.py), so neutralize identity: no claim record
    # is read or written and every run is hermetic.
    monkeypatch.setattr(issue_store, "_agent_identity", lambda: None)
    exec_mod.reset_card_work_executor()
    yield root
    exec_mod.reset_card_work_executor()


def _drain(root: Path, msg: dict) -> int:
    kb.enqueue(msg, root / "queue-kanban-to-agent1")
    return kb.process_inbound(root / "queue-kanban-to-agent1")


def _remaining(root: Path) -> list:
    messages, _offset = kb.read_queue(root / "queue-kanban-to-agent1")
    return messages


def _linked_issue(card_id: str, title: str = "Work button") -> str:
    issue = issue_store.make_issue(
        "general", title, [f"kanban:{card_id}"], parent_card_id=card_id
    )
    issues = issue_store.load_issues()
    issue_store.upsert(issues, issue)
    issue_store.save_issues(issues)
    kb.link_ids(issue["id"], card_id)
    return issue["id"]


def _issue(issue_id: str) -> dict:
    found = issue_store.find_by_id(issue_store.load_issues(), issue_id)
    assert found is not None, f"issue {issue_id} vanished from the ledger"
    return found


def _work_msg(card_id: str) -> dict:
    return {"op": "card_work", "source_id": card_id, "payload": {"title": "Work"}}


# ── the executor actually runs ───────────────────────────────────────────────


def test_card_work_runs_the_registered_executor(data):
    """The whole point: Work must invoke work, not only claim it."""
    seen: list[str] = []

    def worker(issue: dict) -> dict:
        seen.append(issue["id"])
        return {"ok": True, "reply": "implemented the button"}

    exec_mod.register_card_work_executor(worker)
    issue_id = _linked_issue("card-x1", "Work button")

    assert _drain(data, _work_msg("card-x1")) == 1

    assert seen == [issue_id], "the Work request never reached the executor"
    assert _remaining(data) == [], "a worked request must still be consumed"


def test_executor_outcome_is_recorded_on_the_issue(data):
    """The board trail must say what the run did, not just that it started."""
    exec_mod.register_card_work_executor(
        lambda issue: {"ok": True, "reply": "patched routes_cards.py"}
    )
    issue_id = _linked_issue("card-x2")

    _drain(data, _work_msg("card-x2"))

    evidence = _issue(issue_id)["evidence"]
    assert "patched routes_cards.py" in evidence
    assert _issue(issue_id)["status"] == "in-progress"


def test_executor_failure_is_recorded_not_raised(data):
    """A crashed run must not become a retry storm; the board still learns."""

    def boom(issue: dict) -> dict:
        raise RuntimeError("model offline")

    exec_mod.register_card_work_executor(boom)
    issue_id = _linked_issue("card-x3")

    assert _drain(data, _work_msg("card-x3")) == 1, "a failed run is not retried"

    assert "model offline" in _issue(issue_id)["evidence"]
    assert _remaining(data) == []


def test_executor_refusal_is_recorded(data):
    """``ok: False`` is a verdict, not an exception: record why and move on."""
    exec_mod.register_card_work_executor(
        lambda issue: {"ok": False, "error": "needs a human decision"}
    )
    issue_id = _linked_issue("card-x4")

    _drain(data, _work_msg("card-x4"))

    assert "needs a human decision" in _issue(issue_id)["evidence"]
    assert _issue(issue_id)["status"] == "in-progress"


def test_untracked_card_does_not_run_the_executor(data):
    """Nothing to work on: no issue, so no turn (quiet no-op, all consumed)."""
    seen: list[str] = []
    exec_mod.register_card_work_executor(
        lambda issue: seen.append(issue["id"]) or {"ok": True}
    )

    assert _drain(data, _work_msg("card-unknown")) == 1
    assert seen == []


def test_foreign_claim_does_not_run_the_executor(data, monkeypatch):
    """A refused claim is a hard block: the worker must never start."""
    seen: list[str] = []

    def fake_claim(issue_id):
        return False, "card claimed by another live session"

    monkeypatch.setattr(issue_store, "claim_card_for_work", fake_claim)
    exec_mod.register_card_work_executor(
        lambda issue: seen.append(issue["id"]) or {"ok": True}
    )
    issue_id = _linked_issue("card-x5")

    assert _drain(data, _work_msg("card-x5")) == 1
    assert seen == [], f"{issue_id} ran despite a foreign live claim"


def test_no_executor_keeps_the_claim_only_path(data):
    """No registered executor: stay on the old claim-and-report behaviour."""
    issue_id = _linked_issue("card-x6")

    assert _drain(data, _work_msg("card-x6")) == 1
    assert _issue(issue_id)["status"] == "in-progress"


# ── the single bridge entry point and its opt-in gate ───────────────────────


def test_run_card_work_returns_none_when_unconfigured():
    """``None`` is the "not configured" signal that keeps the claim-only path."""
    assert exec_mod.run_card_work({"id": "iss-x", "title": "t"}) is None


def test_run_card_work_uses_the_registered_executor():
    exec_mod.register_card_work_executor(lambda issue: {"ok": True, "reply": "ran"})

    assert exec_mod.run_card_work({"id": "iss-x"}) == {"ok": True, "reply": "ran"}


def test_execution_stays_off_without_the_opt_in_flag(monkeypatch):
    """Syncing and EXECUTING are separate switches: sync alone must not run work."""
    monkeypatch.setattr(kb, "sync_enabled", lambda: True)
    monkeypatch.delenv("KANBAN_CARD_WORK_EXECUTE", raising=False)

    assert exec_mod.install_default_executor_if_enabled() is False
    assert exec_mod.get_card_work_executor() is None


def test_execution_stays_off_when_sync_is_disabled(monkeypatch):
    monkeypatch.setattr(kb, "sync_enabled", lambda: False)
    monkeypatch.setenv("KANBAN_CARD_WORK_EXECUTE", "1")

    assert exec_mod.install_default_executor_if_enabled() is False


def test_opt_in_flag_installs_the_agent_turn_worker(monkeypatch):
    monkeypatch.setattr(kb, "sync_enabled", lambda: True)
    monkeypatch.setenv("KANBAN_CARD_WORK_EXECUTE", "1")

    assert exec_mod.install_default_executor_if_enabled() is True
    assert exec_mod.get_card_work_executor() is exec_mod.agent_turn_worker


def test_opted_in_boot_executes_the_card_end_to_end(data, monkeypatch):
    """With sync on and the flag set, a Work request runs without extra wiring.

    The REAL boot helper is exercised (``_start_kanban_inbound``), never
    ``install_default_executor_if_enabled`` directly: the point is that a
    sync-enabled boot leaves the bridge able to execute, with no manual step.
    """
    import agent as agent_module

    monkeypatch.setattr(kb, "sync_enabled", lambda: True)
    monkeypatch.setattr(kb, "start_inbound_processor", lambda *a, **k: None)
    monkeypatch.setenv("KANBAN_CARD_WORK_EXECUTE", "1")
    shared = _FakeAgent("worked it on the opt-in path")
    monkeypatch.setattr(agent_module, "_shared_agent", shared, raising=False)

    agent_module._start_kanban_inbound()  # the production boot path

    issue_id = _linked_issue("card-x8", "Work button")
    assert _drain(data, _work_msg("card-x8")) == 1

    assert shared.prompts, "the opt-in boot never ran the card's turn"
    assert "worked it on the opt-in path" in _issue(issue_id)["evidence"]


# ── the default executor: one real agent turn ───────────────────────────────


class _FakeAgent:
    """Minimal stand-in for the parts of ``Agent`` the worker touches."""

    def __init__(self, answer: str = "done") -> None:
        self.answer = answer
        self.prompts: list[str] = []
        self._last_turn_answer = ""
        self._last_turn_error = None
        self._lock = asyncio.Lock()

    async def chat_nlp(self, prompt: str) -> None:
        self.prompts.append(prompt)
        self._last_turn_answer = self.answer


def test_agent_turn_worker_runs_one_turn_with_the_card_context():
    agent = _FakeAgent("closed the gap")
    issue = {
        "id": "iss-x",
        "title": "Work button",
        "evidence": "the bridge stops at the claim",
        "suggested_approach": "call the turn loop",
    }

    result = exec_mod.agent_turn_worker(issue, agent=agent)

    assert result["ok"] is True
    assert result["reply"] == "closed the gap"
    assert len(agent.prompts) == 1
    prompt = agent.prompts[0]
    assert "Work button" in prompt
    assert "the bridge stops at the claim" in prompt
    assert "call the turn loop" in prompt


def test_agent_turn_worker_reports_a_turn_error():
    class _Failing(_FakeAgent):
        async def chat_nlp(self, prompt: str) -> None:
            self.prompts.append(prompt)
            self._last_turn_error = "LLM timeout"

    result = exec_mod.agent_turn_worker({"id": "iss-x", "title": "t"}, agent=_Failing())

    assert result["ok"] is False
    assert "LLM timeout" in result["error"]


def test_agent_turn_worker_without_an_agent_fails_closed(monkeypatch):
    """No live session to run on: say so instead of silently doing nothing.

    Regression (full-suite order pollution): an earlier test published a stub
    on ``agent._shared_agent`` and the attribute leaked, so this fail-closed
    check saw a stub with no ``chat_nlp`` and asserted against the wrong
    error.  Deliberately remove the shared agent first: "no live session" is
    the state under test, not an accident of test order.
    """
    import agent as agent_module

    monkeypatch.delattr(agent_module, "_shared_agent", raising=False)

    result = exec_mod.agent_turn_worker({"id": "iss-x", "title": "t"}, agent=None)

    assert result["ok"] is False
    assert "agent" in result["error"].lower()


def test_agent_turn_worker_finds_the_shared_agent(monkeypatch):
    """The REPL publishes its agent on the ``agent`` module; use it."""
    import agent as agent_module

    shared = _FakeAgent("from the repl")
    monkeypatch.setattr(agent_module, "_shared_agent", shared, raising=False)

    result = exec_mod.agent_turn_worker({"id": "iss-x", "title": "t"})

    assert result["ok"] is True
    assert shared.prompts, "the published REPL agent was not used"


def test_card_work_through_the_default_worker_end_to_end(data, monkeypatch):
    """Full path: queue -> process_inbound -> claim -> real turn -> evidence."""
    import agent as agent_module

    shared = _FakeAgent("verified the Work path")
    monkeypatch.setattr(agent_module, "_shared_agent", shared, raising=False)
    exec_mod.register_card_work_executor(exec_mod.agent_turn_worker)
    issue_id = _linked_issue("card-x7", "Work button")

    assert _drain(data, _work_msg("card-x7")) == 1

    assert shared.prompts, "no Agent1 turn ran for the Work request"
    assert "verified the Work path" in _issue(issue_id)["evidence"]
