"""Characterization tests for agent_core.scoring.

Covers ScoredCandidate and CandidateSelector.
"""

from __future__ import annotations

import pytest

from agent_core.scoring import CandidateSelector, ScoredCandidate


class TestScoredCandidate:
    def test_creation_with_result_and_score(self):
        candidate = ScoredCandidate(result="test_result", score=0.85)
        assert candidate.result == "test_result"
        assert candidate.score == 0.85

    def test_score_can_be_zero(self):
        candidate = ScoredCandidate(result=None, score=0.0)
        assert candidate.score == 0.0

    def test_score_can_be_negative(self):
        candidate = ScoredCandidate(result="test", score=-0.5)
        assert candidate.score == -0.5

    def test_score_can_be_greater_than_one(self):
        candidate = ScoredCandidate(result="test", score=1.5)
        assert candidate.score == 1.5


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
            ScoredCandidate(result="low", score=0.3),
            ScoredCandidate(result="high", score=0.9),
            ScoredCandidate(result="medium", score=0.6),
        ]
        best = selector.select_best(candidates)
        assert best.result == "high"
        assert best.score == 0.9

    def test_select_best_with_ties_returns_first(self):
        selector = CandidateSelector()
        candidates = [
            ScoredCandidate(result="first", score=0.7),
            ScoredCandidate(result="second", score=0.7),
            ScoredCandidate(result="third", score=0.7),
        ]
        best = selector.select_best(candidates)
        # max() returns the first occurrence in case of ties
        assert best.result == "first"

    def test_select_best_with_negative_scores(self):
        selector = CandidateSelector()
        candidates = [
            ScoredCandidate(result="worst", score=-1.0),
            ScoredCandidate(result="best", score=-0.1),
            ScoredCandidate(result="middle", score=-0.5),
        ]
        best = selector.select_best(candidates)
        assert best.result == "best"
        assert best.score == -0.1

    def test_select_best_raises_on_empty_list(self):
        selector = CandidateSelector()
        with pytest.raises(ValueError, match="No candidates provided"):
            selector.select_best([])

    def test_select_best_preserves_original_list(self):
        selector = CandidateSelector()
        candidates = [
            ScoredCandidate(result="a", score=0.3),
            ScoredCandidate(result="b", score=0.8),
        ]
        original_len = len(candidates)
        selector.select_best(candidates)
        # List should not be modified
        assert len(candidates) == original_len

    def test_select_best_with_none_result(self):
        selector = CandidateSelector()
        candidates = [
            ScoredCandidate(result=None, score=0.5),
            ScoredCandidate(result="value", score=0.7),
        ]
        best = selector.select_best(candidates)
        assert best.result == "value"
