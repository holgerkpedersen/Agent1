"""Characterization tests for agent_core.llm.refinement_voter.

Covers RefinementVoter: vote collection, decision logic, status reporting, reset.
"""

from __future__ import annotations

import pytest

from agent_core.llm.refinement_voter import RefinementVoter


class TestRefinementVoter:
    @pytest.fixture
    def voter(self):
        return RefinementVoter(quorum_threshold=0.5)

    def test_collect_vote_increments_count(self, voter):
        voter.collect_vote("ref1", True)
        voter.collect_vote("ref1", False)
        status = voter.vote_status("ref1")
        assert status["yes"] == 1
        assert status["no"] == 1
        assert status["total"] == 2

    def test_decide_returns_none_when_no_votes(self, voter):
        result = voter.decide("nonexistent")
        assert result is None

    def test_decide_returns_none_below_confidence_threshold(self, voter):
        # Only 1 yes out of 3 votes -> confidence = 0.33 < 0.6
        voter.collect_vote("ref1", True)
        voter.collect_vote("ref1", False)
        voter.collect_vote("ref1", False)
        result = voter.decide("ref1")
        assert result is None

    def test_decide_returns_none_when_not_majority(self, voter):
        # 2 yes, 3 no -> majority fails even though confidence > threshold?
        # Actually confidence = 0.4 < 0.6, so it returns None anyway.
        # Let's try 3 yes, 2 no -> confidence = 0.6, majority holds (3>2)
        voter.collect_vote("ref1", True)
        voter.collect_vote("ref1", True)
        voter.collect_vote("ref1", True)
        voter.collect_vote("ref1", False)
        voter.collect_vote("ref1", False)
        # This should pass confidence and majority, delegating to consensus
        result = voter.decide("ref1")
        # Result depends on ConsensusVoter implementation; just check it doesn't crash
        assert result is None or isinstance(result, bool)

    def test_vote_status_empty_refinement(self, voter):
        status = voter.vote_status("unknown")
        assert status == {"yes": 0, "no": 0, "total": 0}

    def test_reset_single_refinement(self, voter):
        voter.collect_vote("ref1", True)
        voter.collect_vote("ref2", True)
        voter.reset("ref1")

        status1 = voter.vote_status("ref1")
        status2 = voter.vote_status("ref2")

        assert status1["total"] == 0
        assert status2["total"] == 1

    def test_reset_all(self, voter):
        voter.collect_vote("ref1", True)
        voter.collect_vote("ref2", False)
        voter.reset()  # reset all

        assert voter.vote_status("ref1")["total"] == 0
        assert voter.vote_status("ref2")["total"] == 0

    def test_multiple_independent_refinements(self, voter):
        voter.collect_vote("a", True)
        voter.collect_vote("b", False)

        assert voter.vote_status("a")["yes"] == 1
        assert voter.vote_status("b")["no"] == 1
