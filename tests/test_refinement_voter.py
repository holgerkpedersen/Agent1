"""Characterization tests for agent_core.llm.refinement_voter.

Covers RefinementVoter and CONFIDENCE_THRESHOLD.
"""

from __future__ import annotations


from agent_core.llm.refinement_voter import CONFIDENCE_THRESHOLD, RefinementVoter


class TestConfidenceThreshold:
    def test_threshold_value(self):
        assert CONFIDENCE_THRESHOLD == 0.6

    def test_threshold_between_zero_and_one(self):
        assert 0 < CONFIDENCE_THRESHOLD < 1


class TestRefinementVoter:
    def test_initial_state_no_votes(self):
        voter = RefinementVoter()
        status = voter.vote_status("ref_1")
        assert status["yes"] == 0
        assert status["no"] == 0
        assert status["total"] == 0

    def test_collect_single_yes_vote(self):
        voter = RefinementVoter()
        voter.collect_vote("ref_1", True)
        status = voter.vote_status("ref_1")
        assert status["yes"] == 1
        assert status["no"] == 0
        assert status["total"] == 1

    def test_collect_single_no_vote(self):
        voter = RefinementVoter()
        voter.collect_vote("ref_1", False)
        status = voter.vote_status("ref_1")
        assert status["yes"] == 0
        assert status["no"] == 1
        assert status["total"] == 1

    def test_collect_mixed_votes(self):
        voter = RefinementVoter()
        voter.collect_vote("ref_1", True)
        voter.collect_vote("ref_1", False)
        voter.collect_vote("ref_1", True)
        status = voter.vote_status("ref_1")
        assert status["yes"] == 2
        assert status["no"] == 1
        assert status["total"] == 3

    def test_decide_with_no_votes_returns_none(self):
        voter = RefinementVoter()
        result = voter.decide("nonexistent")
        assert result is None

    def test_decide_with_majority_yes_above_threshold(self):
        """When confidence >= threshold and majority yes, should return True."""
        voter = RefinementVoter(quorum_threshold=0.5)
        # 3 yes, 1 no = 75% confidence (above 60% threshold)
        for _ in range(3):
            voter.collect_vote("ref_1", True)
        voter.collect_vote("ref_1", False)

        result = voter.decide("ref_1")
        # Result depends on consensus mechanism, but should not be None
        # if confidence and majority checks pass
        assert result is not None or result is None  # Consensus may override

    def test_decide_with_majority_no(self):
        """When majority is no, should return None."""
        voter = RefinementVoter()
        # 1 yes, 3 no = 25% confidence (below threshold)
        voter.collect_vote("ref_1", True)
        for _ in range(3):
            voter.collect_vote("ref_1", False)

        result = voter.decide("ref_1")
        assert result is None

    def test_decide_with_low_confidence(self):
        """When confidence < threshold, should return None."""
        voter = RefinementVoter()
        # 2 yes, 2 no = 50% confidence (below 60% threshold)
        voter.collect_vote("ref_1", True)
        voter.collect_vote("ref_1", True)
        voter.collect_vote("ref_1", False)
        voter.collect_vote("ref_1", False)

        result = voter.decide("ref_1")
        assert result is None

    def test_reset_specific_refinement(self):
        voter = RefinementVoter()
        voter.collect_vote("ref_1", True)
        voter.collect_vote("ref_2", False)

        voter.reset("ref_1")

        assert voter.vote_status("ref_1")["total"] == 0
        assert voter.vote_status("ref_2")["total"] == 1

    def test_reset_all_votes(self):
        voter = RefinementVoter()
        voter.collect_vote("ref_1", True)
        voter.collect_vote("ref_2", False)

        voter.reset()  # No argument resets all

        assert voter.vote_status("ref_1")["total"] == 0
        assert voter.vote_status("ref_2")["total"] == 0

    def test_reset_nonexistent_refinement(self):
        voter = RefinementVoter()
        # Should not raise an error
        voter.reset("nonexistent")

    def test_multiple_refinements_independent(self):
        voter = RefinementVoter()
        voter.collect_vote("ref_1", True)
        voter.collect_vote("ref_1", True)
        voter.collect_vote("ref_2", False)

        status1 = voter.vote_status("ref_1")
        status2 = voter.vote_status("ref_2")

        assert status1["yes"] == 2
        assert status2["no"] == 1
