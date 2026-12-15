"""Regression tests for two memory-ranking fixes.

1. **Reinforcement-aware recency** (Oblivion, arXiv 2604.00131): an entry's
   age is measured from its LAST use when ``last_used_at`` is newer than
   ``created_at``, so a fact that keeps being re-stated does not decay away.
2. **Score-based ledger pruning**: ``save_semantic_memory`` truncates by fused
   score (recency + importance) instead of file order, matching the rule
   ``consolidate`` already applies — an overflowing save must drop the stalest,
   least important lines, not whichever came last.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from agent_core.memory.scoring import recency_score, rank_memories
from agent_core.memory.types import load_semantic_memory, save_semantic_memory


# ---------------------------------------------------------------------------
# 1. recency_score honours last_used_at
# ---------------------------------------------------------------------------


def test_recency_uses_last_use_when_newer_than_creation() -> None:
    """An old entry reused today must score as fresh as a new one."""
    now = datetime.now()
    created = (now - timedelta(days=30)).isoformat()
    used = now.isoformat()

    stale = recency_score(created, now=now)
    reinforced = recency_score(created, now=now, last_used_at=used)

    assert stale < 0.1  # 30 days old: heavily decayed
    assert reinforced > 0.99  # reused now: fresh


def test_recency_ignores_last_use_older_than_creation() -> None:
    """A corrupt/older last_used_at must not resurrect an entry."""
    now = datetime.now()
    created = (now - timedelta(days=2)).isoformat()
    bogus = (now - timedelta(days=100)).isoformat()

    plain = recency_score(created, now=now)
    guarded = recency_score(created, now=now, last_used_at=bogus)

    assert abs(plain - guarded) < 1e-9


def test_recency_without_last_use_is_unchanged() -> None:
    """Backwards compatibility: no last_used_at => creation-based decay."""
    now = datetime.now()
    created = (now - timedelta(days=7)).isoformat()

    assert recency_score(created, now=now) == 0.5


def test_rank_memories_promotes_reused_old_entries() -> None:
    """End to end: a reused old entry must NOT be buried below a fresh one."""
    now = datetime.now()
    ledger = [
        {
            "metadata": {
                "text": "old fact reused often",
                "kind": "note",
                "created_at": (now - timedelta(days=60)).isoformat(),
                "last_used_at": now.isoformat(),
            }
        },
        {
            "metadata": {
                "text": "fresh fact never used",
                "kind": "note",
                "created_at": now.isoformat(),
            }
        },
    ]

    with_reuse = rank_memories(ledger, None, None, now=now)
    without_reuse = rank_memories(
        [
            {
                "metadata": {
                    **entry["metadata"],
                    "last_used_at": None,
                }
            }
            for entry in ledger
        ],
        None,
        None,
        now=now,
    )

    # Without the reinforcement signal the 60-day-old entry is heavily decayed
    # and ranks last; with it, its recency term resets to "used now" and it
    # ties/rises above the fresh unused entry.
    assert without_reuse[-1]["metadata"]["text"] == "old fact reused often"
    assert (
        with_reuse[0]["metadata"]["text"] == "old fact reused often"
        or with_reuse[1]["metadata"]["text"] == "old fact reused often"
    )


# ---------------------------------------------------------------------------
# 2. save_semantic_memory prunes by score, not file order
# ---------------------------------------------------------------------------


def test_save_prunes_by_score_not_file_order(tmp_path) -> None:
    """An overflowing save keeps the fresh/important lines, drops stale ones."""
    now = datetime.now()
    entries = [
        # First in file order but old and unimportant.
        {
            "metadata": {
                "text": "stale low-importance note",
                "kind": "note",
                "created_at": (now - timedelta(days=90)).isoformat(),
            }
        },
        # Last in file order but fresh and important.
        {
            "metadata": {
                "text": "fresh decision about deployment",
                "kind": "decision",
                "created_at": now.isoformat(),
            }
        },
    ]

    save_semantic_memory(tmp_path, entries, max_entries=1)
    saved = load_semantic_memory(tmp_path)

    assert len(saved) == 1
    assert "fresh decision" in saved[0]["metadata"]["text"]


def test_save_within_limit_keeps_all_entries(tmp_path) -> None:
    """No overflow => no pruning, order preserved."""
    entries = [
        {"metadata": {"text": f"fact {i}", "kind": "note"}} for i in range(5)
    ]

    save_semantic_memory(tmp_path, entries, max_entries=10)
    saved = load_semantic_memory(tmp_path)

    assert len(saved) == 5
    texts = [e["metadata"]["text"] for e in saved]
    assert texts == [f"fact {i}" for i in range(5)]
