"""Tests for agent_core.scoring — ScoredCandidate and CandidateSelector."""

from __future__ import annotations

import pytest

from agent_core.scoring import CandidateSelector, ScoredCandidate


# ---------------------------------------------------------------------------
# ScoredCandidate
# ---------------------------------------------------------------------------


class TestScoredCandidate:
    def test_stores_result_and_score(self) -> None:
        sc = ScoredCandidate(result="answer", score=0.95)
        assert sc.result == "answer"
        assert sc.score == pytest.approx(0.95)

    def test_result_can_be_any_type(self) -> None:
        """ScoredCandidate.result is Any — dicts, lists, None all work."""
        sc1 = ScoredCandidate(result={"key": "value"}, score=0.5)
        assert sc1.result == {"key": "value"}

        sc2 = ScoredCandidate(result=[1, 2, 3], score=0.8)
        assert sc2.result == [1, 2, 3]

        sc3 = ScoredCandidate(result=None, score=0.0)
        assert sc3.result is None

    def test_score_can_be_negative(self) -> None:
        """No validation on score — negative values are allowed."""
        sc = ScoredCandidate(result="x", score=-1.5)
        assert sc.score == pytest.approx(-1.5)

    def test_score_can_be_zero(self) -> None:
        sc = ScoredCandidate(result="x", score=0.0)
        assert sc.score == 0.0


# ---------------------------------------------------------------------------
# CandidateSelector
# ---------------------------------------------------------------------------


class TestCandidateSelector:
    def test_selects_highest_score(self) -> None:
        selector = CandidateSelector()
        candidates = [
            ScoredCandidate(result="low", score=0.3),
            ScoredCandidate(result="high", score=0.9),
            ScoredCandidate(result="mid", score=0.6),
        ]
        best = selector.select_best(candidates)
        assert best.result == "high"
        assert best.score == pytest.approx(0.9)

    def test_single_candidate(self) -> None:
        selector = CandidateSelector()
        candidates = [ScoredCandidate(result="only", score=0.5)]
        best = selector.select_best(candidates)
        assert best.result == "only"

    def test_empty_list_raises_value_error(self) -> None:
        """select_best raises ValueError on empty input."""
        selector = CandidateSelector()
        with pytest.raises(ValueError, match="No candidates provided"):
            selector.select_best([])

    def test_tie_returns_first_occurrence(self) -> None:
        """When scores are equal, max() returns the first one."""
        selector = CandidateSelector()
        a = ScoredCandidate(result="first", score=0.7)
        b = ScoredCandidate(result="second", score=0.7)
        best = selector.select_best([a, b])
        assert best.result == "first"

    def test_all_negative_scores(self) -> None:
        """Selector works correctly with all-negative scores."""
        selector = CandidateSelector()
        candidates = [
            ScoredCandidate(result="worst", score=-2.0),
            ScoredCandidate(result="best", score=-0.1),
            ScoredCandidate(result="mid", score=-1.0),
        ]
        best = selector.select_best(candidates)
        assert best.result == "best"

    def test_preserves_original_list(self) -> None:
        """select_best does not mutate the input list."""
        selector = CandidateSelector()
        candidates = [
            ScoredCandidate(result="a", score=0.3),
            ScoredCandidate(result="b", score=0.8),
        ]
        original_len = len(candidates)
        selector.select_best(candidates)
        assert len(candidates) == original_len
