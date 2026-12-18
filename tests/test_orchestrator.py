"""Characterization tests for agent_core.llm.orchestrator.

Covers ConsensusVoter and _vote_result_to_str.
"""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

import pytest

from agent_core.llm.llm_types import VoteResult
from agent_core.llm.orchestrator import ConsensusVoter, _vote_result_to_str


class TestVoteResultToStr:
    def test_approve_converts_to_lowercase(self):
        assert _vote_result_to_str(VoteResult.APPROVE) == "approve"

    def test_reject_converts_to_lowercase(self):
        assert _vote_result_to_str(VoteResult.REJECT) == "reject"

    def test_abstain_converts_to_lowercase(self):
        assert _vote_result_to_str(VoteResult.ABSTAIN) == "abstain"


class TestConsensusVoter:
    def test_init_with_default_threshold(self):
        voter = ConsensusVoter()
        assert voter.quorum_threshold == 0.5

    def test_init_with_custom_threshold(self):
        voter = ConsensusVoter(quorum_threshold=0.7)
        assert voter.quorum_threshold == 0.7

    def test_init_rejects_invalid_threshold_too_low(self):
        with pytest.raises(ValueError, match="quorum_threshold must be between"):
            ConsensusVoter(quorum_threshold=-0.1)

    def test_init_rejects_invalid_threshold_too_high(self):
        with pytest.raises(ValueError, match="quorum_threshold must be between"):
            ConsensusVoter(quorum_threshold=1.5)

    def test_vote_records_single_vote(self):
        voter = ConsensusVoter()
        voter.vote("template_1", "agent_1", VoteResult.APPROVE)
        status = voter.get_vote_status("template_1")
        assert status["approve"] == 1
        assert status["reject"] == 0
        assert status["abstain"] == 0

    def test_vote_overwrites_previous_from_same_agent(self):
        voter = ConsensusVoter()
        voter.vote("template_1", "agent_1", VoteResult.APPROVE)
        voter.vote("template_1", "agent_1", VoteResult.REJECT)
        status = voter.get_vote_status("template_1")
        assert status["approve"] == 0
        assert status["reject"] == 1

    def test_get_vote_status_with_no_votes(self):
        voter = ConsensusVoter()
        status = voter.get_vote_status("nonexistent")
        assert status == {"approve": 0, "reject": 0, "abstain": 0}

    def test_tally_votes_with_no_votes_returns_false(self):
        voter = ConsensusVoter()
        result = voter.tally_votes("nonexistent")
        assert result is False

    def test_tally_votes_meets_threshold(self):
        voter = ConsensusVoter(quorum_threshold=0.5)
        voter.vote("template_1", "agent_1", VoteResult.APPROVE)
        voter.vote("template_1", "agent_2", VoteResult.APPROVE)
        voter.vote("template_1", "agent_3", VoteResult.REJECT)
        # 2/3 = 66.7% >= 50% threshold
        result = voter.tally_votes("template_1")
        assert result is True

    def test_tally_votes_below_threshold(self):
        voter = ConsensusVoter(quorum_threshold=0.7)
        voter.vote("template_1", "agent_1", VoteResult.APPROVE)
        voter.vote("template_1", "agent_2", VoteResult.REJECT)
        voter.vote("template_1", "agent_3", VoteResult.REJECT)
        # 1/3 = 33.3% < 70% threshold
        result = voter.tally_votes("template_1")
        assert result is False

    def test_tally_votes_with_abstain(self):
        voter = ConsensusVoter(quorum_threshold=0.5)
        voter.vote("template_1", "agent_1", VoteResult.APPROVE)
        voter.vote("template_1", "agent_2", VoteResult.ABSTAIN)
        # 1/2 = 50% >= 50% threshold
        result = voter.tally_votes("template_1")
        assert result is True

    def test_multiple_templates_independent(self):
        voter = ConsensusVoter()
        voter.vote("template_1", "agent_1", VoteResult.APPROVE)
        voter.vote("template_2", "agent_1", VoteResult.REJECT)

        status1 = voter.get_vote_status("template_1")
        status2 = voter.get_vote_status("template_2")

        assert status1["approve"] == 1
        assert status2["reject"] == 1

    def test_vote_with_db_path_persists(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "votes.db"
            voter = ConsensusVoter()
            voter.vote("template_1", "agent_1", VoteResult.APPROVE, db_path=db_path)

            # Verify data was persisted
            conn = sqlite3.connect(str(db_path))
            cursor = conn.execute(
                "SELECT template_id, agent_id, result FROM prompt_votes"
            )
            rows = cursor.fetchall()
            conn.close()

            assert len(rows) == 1
            assert rows[0] == ("template_1", "agent_1", "approve")

    def test_vote_with_db_path_overwrites(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "votes.db"
            voter = ConsensusVoter()
            voter.vote("template_1", "agent_1", VoteResult.APPROVE, db_path=db_path)
            voter.vote("template_1", "agent_1", VoteResult.REJECT, db_path=db_path)

            # Verify only one row (latest vote)
            conn = sqlite3.connect(str(db_path))
            cursor = conn.execute(
                "SELECT template_id, agent_id, result FROM prompt_votes"
            )
            rows = cursor.fetchall()
            conn.close()

            assert len(rows) == 1
            assert rows[0][2] == "reject"
