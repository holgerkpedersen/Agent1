"""Characterization tests for agent_core.llm.orchestrator (ConsensusVoter)."""
from __future__ import annotations

import pytest

from agent_core.llm.orchestrator import ConsensusVoter, _vote_result_to_str
from agent_core.llm.llm_types import VoteResult


class TestVoteResultToStr:
    """Characterization tests for _vote_result_to_str."""

    def test_approve(self):
        assert _vote_result_to_str(VoteResult.APPROVE) == "approve"

    def test_reject(self):
        assert _vote_result_to_str(VoteResult.REJECT) == "reject"

    def test_abstain(self):
        assert _vote_result_to_str(VoteResult.ABSTAIN) == "abstain"


class TestConsensusVoterInit:
    """Characterization tests for ConsensusVoter initialization."""

    def test_default_threshold(self):
        voter = ConsensusVoter()
        assert voter.quorum_threshold == 0.5

    def test_custom_threshold(self):
        voter = ConsensusVoter(quorum_threshold=0.7)
        assert voter.quorum_threshold == 0.7

    def test_invalid_threshold_too_low(self):
        with pytest.raises(ValueError, match="between 0.0 and 1.0"):
            ConsensusVoter(quorum_threshold=-0.1)

    def test_invalid_threshold_too_high(self):
        with pytest.raises(ValueError, match="between 0.0 and 1.0"):
            ConsensusVoter(quorum_threshold=1.5)


class TestConsensusVoterVote:
    """Characterization tests for ConsensusVoter.vote."""

    def test_single_approve_vote(self):
        voter = ConsensusVoter()
        voter.vote("tpl1", "agent1", VoteResult.APPROVE)
        status = voter.get_vote_status("tpl1")
        assert status["approve"] == 1
        assert status["reject"] == 0
        assert status["abstain"] == 0

    def test_multiple_votes_same_agent_overwrites(self):
        voter = ConsensusVoter()
        voter.vote("tpl1", "agent1", VoteResult.APPROVE)
        voter.vote("tpl1", "agent1", VoteResult.REJECT)
        status = voter.get_vote_status("tpl1")
        assert status["approve"] == 0
        assert status["reject"] == 1

    def test_multiple_agents(self):
        voter = ConsensusVoter()
        voter.vote("tpl1", "agent1", VoteResult.APPROVE)
        voter.vote("tpl1", "agent2", VoteResult.REJECT)
        voter.vote("tpl1", "agent3", VoteResult.ABSTAIN)
        status = voter.get_vote_status("tpl1")
        assert status["approve"] == 1
        assert status["reject"] == 1
        assert status["abstain"] == 1

    def test_different_templates_isolated(self):
        voter = ConsensusVoter()
        voter.vote("tpl1", "agent1", VoteResult.APPROVE)
        voter.vote("tpl2", "agent1", VoteResult.REJECT)
        assert voter.get_vote_status("tpl1")["approve"] == 1
        assert voter.get_vote_status("tpl2")["reject"] == 1


class TestConsensusVoterTallyVotes:
    """Characterization tests for ConsensusVoter.tally_votes."""

    def test_no_votes_returns_false(self):
        voter = ConsensusVoter()
        assert voter.tally_votes("nonexistent") is False

    def test_all_approve_meets_threshold(self):
        voter = ConsensusVoter(quorum_threshold=0.5)
        voter.vote("tpl1", "a1", VoteResult.APPROVE)
        voter.vote("tpl1", "a2", VoteResult.APPROVE)
        assert voter.tally_votes("tpl1") is True

    def test_majority_approve_meets_threshold(self):
        voter = ConsensusVoter(quorum_threshold=0.5)
        voter.vote("tpl1", "a1", VoteResult.APPROVE)
        voter.vote("tpl1", "a2", VoteResult.APPROVE)
        voter.vote("tpl1", "a3", VoteResult.REJECT)
        assert voter.tally_votes("tpl1") is True

    def test_majority_reject_fails_threshold(self):
        voter = ConsensusVoter(quorum_threshold=0.5)
        voter.vote("tpl1", "a1", VoteResult.REJECT)
        voter.vote("tpl1", "a2", VoteResult.REJECT)
        voter.vote("tpl1", "a3", VoteResult.APPROVE)
        assert voter.tally_votes("tpl1") is False

    def test_high_threshold_not_met(self):
        voter = ConsensusVoter(quorum_threshold=0.8)
        voter.vote("tpl1", "a1", VoteResult.APPROVE)
        voter.vote("tpl1", "a2", VoteResult.REJECT)
        # 1/2 = 0.5 < 0.8
        assert voter.tally_votes("tpl1") is False

    def test_abstain_counts_in_total(self):
        voter = ConsensusVoter(quorum_threshold=0.5)
        voter.vote("tpl1", "a1", VoteResult.APPROVE)
        voter.vote("tpl1", "a2", VoteResult.ABSTAIN)
        # 1/2 = 0.5 >= 0.5
        assert voter.tally_votes("tpl1") is True


class TestConsensusVoterGetVoteStatus:
    """Characterization tests for ConsensusVoter.get_vote_status."""

    def test_nonexistent_template_returns_zeros(self):
        voter = ConsensusVoter()
        status = voter.get_vote_status("nonexistent")
        assert status == {"approve": 0, "reject": 0, "abstain": 0}

    def test_mixed_votes_counted_correctly(self):
        voter = ConsensusVoter()
        voter.vote("tpl1", "a1", VoteResult.APPROVE)
        voter.vote("tpl1", "a2", VoteResult.APPROVE)
        voter.vote("tpl1", "a3", VoteResult.REJECT)
        voter.vote("tpl1", "a4", VoteResult.ABSTAIN)
        status = voter.get_vote_status("tpl1")
        assert status["approve"] == 2
        assert status["reject"] == 1
        assert status["abstain"] == 1
