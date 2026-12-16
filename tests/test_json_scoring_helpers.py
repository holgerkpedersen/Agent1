"""Characterization tests for json_utils.py and scoring.py helpers.

These tests document current behavior without asserting it is correct —
they are regression guards for future refactors.
"""

from __future__ import annotations

import json
import os
import tempfile

import pytest

from agent_core.json_utils import _quarantine, _read_json_quarantining
from agent_core.scoring import CandidateSelector, ScoredCandidate


# ---------------------------------------------------------------------------
# _read_json_quarantining
# ---------------------------------------------------------------------------
class TestReadJsonQuarantining:
    def test_reads_valid_json(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"key": "value"}, f)
            path = f.name

        try:
            result = _read_json_quarantining(path, label="test")
            assert result == {"key": "value"}
        finally:
            os.unlink(path)

    def test_returns_default_for_missing_file(self):
        result = _read_json_quarantining("/nonexistent/file.json", default={})
        assert result == {}

    def test_returns_empty_dict_when_no_default(self):
        result = _read_json_quarantining("/nonexistent/file.json")
        assert result == {}

    def test_quarantines_corrupted_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("{invalid json")
            path = f.name

        try:
            result = _read_json_quarantining(
                path, label="test", default={"fallback": True}
            )
            assert result == {"fallback": True}
            # Original file should be quarantined (moved aside)
            assert not os.path.exists(path)
            # Quarantine file should exist with .bad- suffix
            import glob

            quarantined = glob.glob(f"{path}.bad-*")
            assert len(quarantined) == 1
        finally:
            if os.path.exists(path):
                os.unlink(path)
            for qf in glob.glob(f"{path}.bad-*"):
                os.unlink(qf)

    def test_handles_list_json(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump([1, 2, 3], f)
            path = f.name

        try:
            result = _read_json_quarantining(path)
            assert result == [1, 2, 3]
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# _quarantine
# ---------------------------------------------------------------------------
class TestQuarantine:
    def test_moves_file_with_timestamp_suffix(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("test content")
            path = f.name

        try:
            _quarantine(path)
            assert not os.path.exists(path)
            import glob

            quarantined = glob.glob(f"{path}.bad-*")
            assert len(quarantined) == 1
        finally:
            if os.path.exists(path):
                os.unlink(path)
            for qf in glob.glob(f"{path}.bad-*"):
                os.unlink(qf)

    def test_no_op_for_missing_file(self):
        # Should not raise
        _quarantine("/nonexistent/file.json")


# ---------------------------------------------------------------------------
# ScoredCandidate
# ---------------------------------------------------------------------------
class TestScoredCandidate:
    def test_dataclass_creation(self):
        candidate = ScoredCandidate(result="test", score=0.95)
        assert candidate.result == "test"
        assert candidate.score == 0.95

    def test_supports_comparison_by_score(self):
        c1 = ScoredCandidate(result="a", score=0.5)
        c2 = ScoredCandidate(result="b", score=0.8)
        assert max(c1, c2, key=lambda c: c.score) == c2


# ---------------------------------------------------------------------------
# CandidateSelector
# ---------------------------------------------------------------------------
class TestCandidateSelector:
    def test_selects_highest_score(self):
        selector = CandidateSelector()
        candidates = [
            ScoredCandidate(result="low", score=0.3),
            ScoredCandidate(result="high", score=0.9),
            ScoredCandidate(result="medium", score=0.6),
        ]
        best = selector.select_best(candidates)
        assert best.result == "high"
        assert best.score == 0.9

    def test_raises_on_empty_list(self):
        selector = CandidateSelector()
        with pytest.raises(ValueError, match="No candidates provided"):
            selector.select_best([])

    def test_handles_single_candidate(self):
        selector = CandidateSelector()
        candidate = ScoredCandidate(result="only", score=0.5)
        best = selector.select_best([candidate])
        assert best == candidate

    def test_tie_returns_first_occurrence(self):
        selector = CandidateSelector()
        c1 = ScoredCandidate(result="first", score=0.7)
        c2 = ScoredCandidate(result="second", score=0.7)
        best = selector.select_best([c1, c2])
        assert best.result == "first"

    def test_handles_negative_scores(self):
        selector = CandidateSelector()
        candidates = [
            ScoredCandidate(result="neg", score=-0.5),
            ScoredCandidate(result="pos", score=0.1),
        ]
        best = selector.select_best(candidates)
        assert best.result == "pos"
