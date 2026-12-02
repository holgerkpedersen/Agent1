"""``junk_audit`` must judge link liveness against the whole board catalog.

``.card_id_map.json`` is a single map shared by every board, but the audit used
to build its set of live cards from the **active** board only.  The effect on
real data was not academic: 41 links were reported as dead, of which 29 pointed
at issues that were still open in the ledger — deleting that "junk" would have
orphaned real work, and a card living on a side board was reported as junk
purely because the active board had never heard of it.

These tests pin the two rules that came out of that:

* a card on **any** board is live, not just one on the active board;
* one live end means the link is *broken* (repair it), not *dead* (safe to
  delete) — only a link with both ends gone is junk.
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
    """Two boards, one ledger and one id map, all in a temp dir.

    Board ``b1`` is active and holds ``c-live``; board ``b2`` is a side board
    holding ``c-side``.  Neither is reachable from the other.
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
                        "title": "a card on the active board",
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
    (data / "board-b2.json").write_text(
        json.dumps(
            {
                "frames": [{"id": "g1", "title": "Issues", "card_ids": ["c-side"]}],
                "cards": {
                    "c-side": {
                        "id": "c-side",
                        "title": "a card on a side board nobody opened",
                        "frame_id": "g1",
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
            {"id": "iss-live", "title": "still open work", "status": "open"},
            {"id": "iss-side", "title": "work behind the side board", "status": "open"},
        ]
    )

    (data / ".card_id_map.json").write_text(
        json.dumps(
            {
                # alive on the side board — must not be reported at all
                "c-side": "iss-side",
                "iss-side": "c-side",
                # card gone from every board, issue still open -> broken
                "c-gone": "iss-live",
                "iss-live": "c-gone",
                # both ends gone -> genuinely dead junk
                "c-dead": "iss-dead",
                "iss-dead": "c-dead",
            }
        ),
        encoding="utf-8",
    )
    return data


def test_side_board_card_is_not_reported_as_dead_link(sandbox):
    """A card that lives on any board is live — the map spans the catalog."""
    audit = ki.junk_audit()

    reported = {
        entry["key"] for entry in audit["dead_links"] + audit["broken_links"]
    }
    assert "c-side" not in reported
    assert "iss-side" not in reported


def test_link_with_live_issue_is_broken_not_dead(sandbox):
    """Deleting a link whose issue is still open would orphan real work."""
    audit = ki.junk_audit()

    broken = {(e["kind"], e["key"]) for e in audit["broken_links"]}
    dead = {(e["kind"], e["key"]) for e in audit["dead_links"]}

    assert ("card→issue", "c-gone") in broken
    assert ("issue→card", "iss-live") in broken
    assert ("card→issue", "c-gone") not in dead
    assert ("issue→card", "iss-live") not in dead


def test_link_with_both_ends_gone_is_dead(sandbox):
    """Both ends absent is the only case that is safe to purge."""
    audit = ki.junk_audit()

    dead = {(e["kind"], e["key"]) for e in audit["dead_links"]}
    broken = {(e["kind"], e["key"]) for e in audit["broken_links"]}

    assert ("card→issue", "c-dead") in dead
    assert ("issue→card", "iss-dead") in dead
    assert ("card→issue", "c-dead") not in broken


def test_totals_match_the_reported_lists(sandbox):
    """The counters a caller reads must not lie about the lists beside them."""
    audit = ki.junk_audit()
    totals = audit["totals"]

    assert totals["dead_links"] == len(audit["dead_links"]) == 2
    assert totals["broken_links"] == len(audit["broken_links"]) == 2


def test_map_status_uses_the_same_all_boards_liveness(sandbox):
    """``status`` and ``junk`` must not disagree about which cards are stale."""
    status = ki.map_status()

    # c-side is on b2, so it is not stale; only c-gone and c-dead are.
    assert status["stale_card_keys"] == 2
    assert status["issue_keys_missing_from_ledger"] == 1
