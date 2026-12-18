"""Characterization tests for agent_core.scoring.

Covers ScoredCandidate and CandidateSelector.
"""

from __future__ import annotations

import pytest

from agent_core.scoring import CandidateSelector, ScoredCandidate


class TestScoredCandidate:
    def test_dataclass_creation(self):
        candidate = ScoredCandidate(result="test", score=0.95)
        assert candidate.result == "test"
        assert candidate.score == 0.95

    def test_scored_candidate_with_any_result(self):
        # result can be any type
        candidate1 = ScoredCandidate(result={"key": "value"}, score=1.0)
        assert candidate1.result == {"key": "value"}

        candidate2 = ScoredCandidate(result=[1, 2, 3], score=0.5)
        assert candidate2.result == [1, 2, 3]


class TestCandidateSelector:
    def test_select_best_with_single_candidate(self):
        selector = CandidateSelector()
        candidates = [ScoredCandidate(result="only", score=0.5)]
        best = selector.select_best(candidates)
        assert best.result == "only"
        assert best.score == 0.5

    def test_select_best_with_multiple_candidates(self):
        selector = CandidateSelector()
        candidates = [
            ScoredCandidate(result="low", score=0.1),
            ScoredCandidate(result="high", score=0.9),
            ScoredCandidate(result="medium", score=0.5),
        ]
        best = selector.select_best(candidates)
        assert best.result == "high"
        assert best.score == 0.9

    def test_select_best_with_ties_returns_first(self):
        selector = CandidateSelector()
        candidates = [
            ScoredCandidate(result="first", score=0.8),
            ScoredCandidate(result="second", score=0.8),
        ]
        best = selector.select_best(candidates)
        # max() returns the first occurrence in case of ties
        assert best.result == "first"

    def test_select_best_raises_on_empty_list(self):
        selector = CandidateSelector()
        with pytest.raises(ValueError, match="No candidates provided"):
            selector.select_best([])

    def test_select_best_with_negative_scores(self):
        selector = CandidateSelector()
        candidates = [
            ScoredCandidate(result="negative", score=-0.5),
            ScoredCandidate(result="positive", score=0.1),
        ]
        best = selector.select_best(candidates)
        assert best.result == "positive"

    def test_select_best_with_zero_scores(self):
        selector = CandidateSelector()
        candidates = [
            ScoredCandidate(result="zero1", score=0.0),
            ScoredCandidate(result="zero2", score=0.0),
        ]
        best = selector.select_best(candidates)
        assert best.result == "zero1"  # First one wins
