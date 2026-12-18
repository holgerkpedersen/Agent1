"""Characterization tests for agent_core.scoring."""

from __future__ import annotations

import pytest

from agent_core.scoring import CandidateSelector, ScoredCandidate


class TestScoredCandidate:
    def test_dataclass_holds_result_and_score(self):
        c = ScoredCandidate(result="hello", score=0.9)
        assert c.result == "hello"
        assert c.score == 0.9

    def test_equality(self):
        a = ScoredCandidate(result=1, score=0.5)
        b = ScoredCandidate(result=1, score=0.5)
        assert a == b


class TestCandidateSelector:
    @pytest.fixture
    def selector(self):
        return CandidateSelector()

    def test_selects_highest_score(self, selector):
        candidates = [
            ScoredCandidate(result="a", score=0.3),
            ScoredCandidate(result="b", score=0.8),
            ScoredCandidate(result="c", score=0.5),
        ]
        best = selector.select_best(candidates)
        assert best.result == "b"
        assert best.score == 0.8

    def test_raises_on_empty_list(self, selector):
        with pytest.raises(ValueError, match="No candidates"):
            selector.select_best([])

    def test_single_candidate_returned(self, selector):
        c = ScoredCandidate(result="only", score=1.0)
        assert selector.select_best([c]) is c

    def test_tie_returns_first_occurrence(self, selector):
        a = ScoredCandidate(result="first", score=0.5)
        b = ScoredCandidate(result="second", score=0.5)
        best = selector.select_best([a, b])
        assert best.result == "first"

    def test_negative_scores(self, selector):
        candidates = [
            ScoredCandidate(result="neg", score=-1.0),
            ScoredCandidate(result="pos", score=0.1),
        ]
        best = selector.select_best(candidates)
        assert best.result == "pos"
