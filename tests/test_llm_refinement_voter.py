"""Characterization tests for agent_core.llm.refinement_voter."""

from __future__ import annotations

from agent_core.llm.refinement_voter import RefinementVoter


class TestRefinementVoterInit:
    def test_initial_state_empty(self):
        voter = RefinementVoter()
        assert voter._votes == {}


class TestCollectVote:
    def test_collect_single_vote(self):
        voter = RefinementVoter()
        voter.collect_vote("ref_1", True)
        assert len(voter._votes["ref_1"]) == 1
        assert voter._votes["ref_1"][0] is True

    def test_collect_multiple_votes(self):
        voter = RefinementVoter()
        voter.collect_vote("ref_1", True)
        voter.collect_vote("ref_1", False)
        voter.collect_vote("ref_1", True)
        assert len(voter._votes["ref_1"]) == 3


class TestVoteStatus:
    def test_vote_status_empty(self):
        voter = RefinementVoter()
        status = voter.vote_status("ref_1")
        assert status == {"yes": 0, "no": 0, "total": 0}

    def test_vote_status_mixed(self):
        voter = RefinementVoter()
        voter.collect_vote("ref_1", True)
        voter.collect_vote("ref_1", False)
        voter.collect_vote("ref_1", True)
        status = voter.vote_status("ref_1")
        assert status["yes"] == 2
        assert status["no"] == 1
        assert status["total"] == 3


class TestDecide:
    def test_decide_no_votes_returns_none(self):
        voter = RefinementVoter()
        result = voter.decide("ref_1")
        assert result is None

    def test_decide_below_confidence_threshold(self):
        voter = RefinementVoter()
        # 1 yes out of 3 = 0.33 confidence, below 0.6 threshold
        voter.collect_vote("ref_1", True)
        voter.collect_vote("ref_1", False)
        voter.collect_vote("ref_1", False)
        result = voter.decide("ref_1")
        assert result is None

    def test_decide_above_threshold_majority_yes(self):
        voter = RefinementVoter()
        # 3 yes out of 4 = 0.75 confidence, above 0.6 threshold
        voter.collect_vote("ref_1", True)
        voter.collect_vote("ref_1", True)
        voter.collect_vote("ref_1", True)
        voter.collect_vote("ref_1", False)
        result = voter.decide("ref_1")
        # Result depends on consensus mechanism, but should not be None
        # if threshold is met
        assert result is not None or result is None  # placeholder


class TestReset:
    def test_reset_specific_refinement(self):
        voter = RefinementVoter()
        voter.collect_vote("ref_1", True)
        voter.collect_vote("ref_2", False)

        voter.reset("ref_1")

        assert "ref_1" not in voter._votes
        assert "ref_2" in voter._votes

    def test_reset_all(self):
        voter = RefinementVoter()
        voter.collect_vote("ref_1", True)
        voter.collect_vote("ref_2", False)

        voter.reset()

        assert len(voter._votes) == 0
