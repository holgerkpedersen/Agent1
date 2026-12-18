"""Characterization tests for agent_core.scoring.

Covers ScoredCandidate dataclass and CandidateSelector.select_best logic.
"""

from __future__ import annotations

import pytest

from agent_core.scoring import CandidateSelector, ScoredCandidate


@pytest.fixture
def selector():
    return CandidateSelector()


# ---------------------------------------------------------------------------
# ScoredCandidate
# ---------------------------------------------------------------------------
class TestScoredCandidate:
    def test_stores_fields(self):
        sc = ScoredCandidate(result="answer", score=0.95)
        assert sc.result == "answer"
        assert sc.score == 0.95


# ---------------------------------------------------------------------------
# CandidateSelector.select_best
# ---------------------------------------------------------------------------
class TestSelectBest:
    def test_empty_raises_value_error(self, selector):
        with pytest.raises(ValueError, match="No candidates provided"):
            selector.select_best([])

    def test_single_candidate_returned(self, selector):
        sc = ScoredCandidate(result="only", score=0.5)
        assert selector.select_best([sc]) is sc

    def test_picks_highest_score(self, selector):
        low = ScoredCandidate(result="low", score=0.3)
        high = ScoredCandidate(result="high", score=0.9)
        mid = ScoredCandidate(result="mid", score=0.6)
        assert selector.select_best([low, high, mid]) is high

    def test_tie_returns_first_occurrence(self, selector):
        first = ScoredCandidate(result="first", score=0.7)
        second = ScoredCandidate(result="second", score=0.7)
        # max() returns the first occurrence on ties
        assert selector.select_best([first, second]) is first

    def test_negative_scores(self, selector):
        neg = ScoredCandidate(result="neg", score=-1.0)
        pos = ScoredCandidate(result="pos", score=0.1)
        assert selector.select_best([neg, pos]) is pos
