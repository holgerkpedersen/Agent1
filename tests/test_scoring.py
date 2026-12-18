"""Characterization tests for agent_core.scoring.

Covers ScoredCandidate and CandidateSelector.
"""

from __future__ import annotations

import pytest

from agent_core.scoring import CandidateSelector, ScoredCandidate


class TestScoredCandidate:
    def test_stores_attributes(self):
        sc = ScoredCandidate(result="answer", score=0.9)
        assert sc.result == "answer"
        assert sc.score == 0.9


class TestCandidateSelector:
    def test_selects_highest_score(self):
        selector = CandidateSelector()
        candidates = [
            ScoredCandidate(result="a", score=0.3),
            ScoredCandidate(result="b", score=0.8),
            ScoredCandidate(result="c", score=0.5),
        ]
        best = selector.select_best(candidates)
        assert best.result == "b"
        assert best.score == 0.8

    def test_raises_on_empty_list(self):
        selector = CandidateSelector()
        with pytest.raises(ValueError, match="No candidates provided"):
            selector.select_best([])

    def test_single_candidate(self):
        selector = CandidateSelector()
        candidates = [ScoredCandidate(result="only", score=1.0)]
        best = selector.select_best(candidates)
        assert best.result == "only"

    def test_tie_returns_first_occurrence(self):
        selector = CandidateSelector()
        candidates = [
            ScoredCandidate(result="first", score=0.5),
            ScoredCandidate(result="second", score=0.5),
        ]
        best = selector.select_best(candidates)
        assert best.result == "first"
