"""``repair_links``: prune what can never resolve, and never orphan live work.

``junk_audit`` only *reports* the two broken piles.  This is the repair that
follows it, so the tests pin the rules that make it safe to run against real
data:

* a **dead** pair (both ends gone) is dropped from the map;
* a **broken** pair keeps the end that still exists — the map entry is a cache,
  the ledger location is the durable link, so deleting the issue instead would
  destroy real work (the exact mistake the old single "dead link" label
  invited);
* BOTH directions of a pair go together, because a half-dropped pair is the
  asymmetry that recreates the bug one pass later;
* a dry run writes nothing, and a reading that sees no live cards or no live
  issues at all refuses even with ``--apply`` — on that reading every link
  looks dead, and a repair would wipe the whole map.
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
from harnessfix import kanban_inspect as ki  # noqa: E402


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    """One board and a ledger holding the three link shapes that matter.

    * ``c-live`` ↔ ``iss-live`` — healthy, must never be touched;
    * ``c-gone`` ↔ ``iss-orphan`` — card on no board, issue still open → broken;
    * ``c-dead`` ↔ ``iss-dead`` — neither end in the ledger or on the board,
      so it is genuinely dead.
    """
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(kb, "DATA_DIR", data)
    monkeypatch.setattr(kb, "CARD_ID_MAP_PATH", data / ".card_id_map.json")
    monkeypatch.setattr(
        kb, "QUEUE_AGENT1_TO_KANBAN", data / "queue-agent1-to-kanban"
    )
    monkeypatch.setattr(
        kb, "QUEUE_KANBAN_TO_AGENT1", data / "queue-kanban-to-agent1"
    )
    monkeypatch.setattr(issue_store, "ISSUES_PATH", tmp_path / "issues.json")

    (data / "active.json").write_text(json.dumps({"active": "b1"}), encoding="utf-8")
    (data / "board-b1.json").write_text(
        json.dumps(
            {
                "frames": [{"id": "f1", "title": "Issues", "card_ids": ["c-live"]}],
                "cards": {
                    "c-live": {
                        "id": "c-live",
                        "title": "healthy card",
                        "frame_id": "f1",
                        "tags": [],
                        "status": "open",
                    }
                },
                "sync": {"agent1": True},
            }
        ),
        encoding="utf-8",
    )

    issue_store.save_issues(
        [
            {
                "id": "iss-live",
                "title": "still open work",
                "status": "open",
                "locations": ["kanban:c-live"],
            },
            {
                "id": "iss-orphan",
                "title": "open work whose card vanished",
                "status": "open",
                "locations": ["kanban:c-gone"],
            },
        ]
    )

    (data / ".card_id_map.json").write_text(
        json.dumps(
            {
                "c-live": "iss-live",
                "iss-live": "c-live",
                "c-gone": "iss-orphan",
                "iss-orphan": "c-gone",
                "c-dead": "iss-dead",
                "iss-dead": "c-dead",
            }
        ),
        encoding="utf-8",
    )
    return data


def _issues() -> dict[str, dict]:
    return {i["id"]: i for i in issue_store.load_issues()}


def test_dry_run_is_the_default_and_writes_nothing(sandbox):
    """The default must be a preview; the caller opts in to writing."""
    before_map = kb._load_id_map()
    before_issues = issue_store.load_issues()

    summary = ki.repair_links()

    assert summary["dry_run"] is True
    assert summary["applied"] is False
    assert summary["dropped_map_keys"] == []
    assert kb._load_id_map() == before_map, "the preview wrote to the id map"
    assert issue_store.load_issues() == before_issues, "the preview wrote the ledger"


def test_dead_pair_is_dropped_in_both_directions(sandbox):
    """Both ends gone is junk, and a one-sided drop is the bug we are fixing."""
    ki.repair_links(dry_run=False)

    mapping = kb._load_id_map()
    assert "c-dead" not in mapping
    assert "iss-dead" not in mapping


def test_broken_pair_keeps_the_live_issue(sandbox):
    """A live issue must survive: deleting it would destroy real work."""
    ki.repair_links(dry_run=False)

    mapping = kb._load_id_map()
    assert "c-gone" not in mapping, "the stale card key should be gone"
    assert "iss-orphan" not in mapping, "the pair goes together"

    issues = _issues()
    assert "iss-orphan" in issues, "the live issue was deleted"
    assert issues["iss-orphan"]["status"] == "open"
    # The durable ledger location is NOT touched by default: it is what
    # re-links the card if it ever comes back (purge undo, restored backup).
    assert issues["iss-orphan"]["locations"] == ["kanban:c-gone"]


def test_prune_locations_is_opt_in_and_only_then_prunes(sandbox):
    """Pruning the durable link is a deliberate choice, not a side effect."""
    ki.repair_links(dry_run=False, prune_locations=True)

    issues = _issues()
    assert issues["iss-orphan"]["locations"] == []
    assert issues["iss-live"]["locations"] == ["kanban:c-live"]


def test_healthy_pair_is_untouched(sandbox):
    """Both ends alive is a working link — never a repair target."""
    ki.repair_links(dry_run=False)

    mapping = kb._load_id_map()
    assert mapping["c-live"] == "iss-live"
    assert mapping["iss-live"] == "c-live"
    assert _issues()["iss-live"]["locations"] == ["kanban:c-live"]


def test_repair_is_idempotent(sandbox):
    """A second run has nothing left to do — the map does not keep shrinking."""
    ki.repair_links(dry_run=False)
    once = kb._load_id_map()

    summary = ki.repair_links(dry_run=False)

    assert kb._load_id_map() == once
    assert summary["dropped_map_keys"] == []


def test_only_dead_leaves_the_broken_pile_alone(sandbox):
    """``--only`` must narrow the write, not the report."""
    ki.repair_links(dry_run=False, only="dead")

    mapping = kb._load_id_map()
    assert "c-dead" not in mapping
    assert mapping.get("c-gone") == "iss-orphan", "broken must survive"


def test_refuses_when_no_live_card_is_visible(sandbox):
    """An unreadable board makes every link look dead; refuse instead of wipe."""
    (sandbox / "board-b1.json").write_text(
        json.dumps({"frames": [], "cards": {}, "sync": {}}), encoding="utf-8"
    )
    before_map = kb._load_id_map()

    summary = ki.repair_links(dry_run=False)

    assert summary["applied"] is False
    assert summary["refused"]
    assert "no live card" in summary["refused"]
    assert kb._load_id_map() == before_map, "the refusal still wrote the map"


def test_refuses_when_the_ledger_is_empty(sandbox):
    """Same guard from the other side: no issues means nothing may be pruned."""
    issue_store.save_issues([])
    before_map = kb._load_id_map()

    summary = ki.repair_links(dry_run=False)

    assert summary["applied"] is False
    assert "no live issue" in (summary["refused"] or "")
    assert kb._load_id_map() == before_map


def test_rejects_an_unknown_only_value(sandbox):
    """A typo must not silently mean 'all'."""
    with pytest.raises(ValueError):
        ki.repair_links(only="junk")


# ── CLI wiring ───────────────────────────────────────────────────────────────


def test_cli_is_a_preview_without_apply(sandbox, capsys) -> None:
    assert ki.main(["repair-links"]) == 0
    out = json.loads(capsys.readouterr().out)

    assert out["applied"] is False
    assert "c-dead" in out["would_drop_map_keys"]
    assert "c-dead" in kb._load_id_map()


def test_cli_apply_writes(sandbox, capsys) -> None:
    assert ki.main(["repair-links", "--apply", "--only", "dead"]) == 0
    out = json.loads(capsys.readouterr().out)

    assert out["applied"] is True
    assert out["only"] == "dead"
    assert "c-dead" not in kb._load_id_map()


# ── REPL surface ─────────────────────────────────────────────────────────────


class _Agent:
    """Only what the ``kanban`` command reads off the agent."""

    def __init__(self, mode: str = "build") -> None:
        self.mode = mode


def _repl(args: list[str], mode: str = "build") -> None:
    import asyncio

    from agent_core.commands.kanban_cmd import KanbanCommand

    asyncio.run(KanbanCommand().execute(args, _Agent(mode)))


def test_repl_repair_links_writes_when_applied(sandbox, capsys) -> None:
    """The REPL is how an agent actually runs this, so it must be wired."""
    capsys.readouterr()

    _repl(["repair-links", "--apply"])

    out = capsys.readouterr().out
    assert '"applied": true' in out
    assert "c-dead" not in kb._load_id_map()


def test_repl_preview_is_allowed_in_plan_mode(sandbox, capsys) -> None:
    """A preview writes nothing, so a read-only session may still look."""
    capsys.readouterr()

    _repl(["repair-links"], mode="plan")

    out = capsys.readouterr().out
    assert "c-dead" in out
    assert "c-dead" in kb._load_id_map()


def test_repl_apply_is_blocked_in_plan_mode(sandbox, capsys) -> None:
    """Writing still needs build mode, matching ``backfill-links``."""
    capsys.readouterr()

    _repl(["repair-links", "--apply"], mode="plan")

    out = capsys.readouterr().out
    assert "plan mode" in out
    assert "c-dead" in kb._load_id_map()
