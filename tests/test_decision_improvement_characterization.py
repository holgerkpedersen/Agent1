"""Characterization tests for decision_improvement module."""

import pytest
from agent_core.decision_improvement import (
    DriftAnalysis,
    DecisionUpdateProposal,
    _decision_index,
    _own_violations,
    _surface_size,
    _patterns,
    detect_drift,
    _update_proposal,
    _investigate_proposal,
    review_proposals,
    _suggestion_of,
    RECOMMEND_NONE,
    RECOMMEND_UPDATE,
    RECOMMEND_RESOLVE,
    RECOMMEND_INVESTIGATE,
    LABEL_APPLIED,
    LABEL_REJECTED,
    SOURCE_IMPROVEMENT,
)


@pytest.fixture
def workspace(tmp_path):
    """Create a temporary workspace with decisions and discrepancies files."""
    (tmp_path / ".decisions.json").write_text("[]")
    (tmp_path / ".discrepancies.jsonl").write_text("")
    return tmp_path


class TestDriftAnalysisDataclass:
    """Document DriftAnalysis dataclass behavior."""

    def test_defaults(self):
        """DriftAnalysis has sensible defaults."""
        d = DriftAnalysis(
            decision_id="001",
            violation_count=5,
            total_actions=10,
            violation_rate=0.5,
        )
        assert d.common_patterns == []
        assert d.recommendation == RECOMMEND_NONE

    def test_with_values(self):
        """DriftAnalysis can hold all fields."""
        d = DriftAnalysis(
            decision_id="001",
            violation_count=5,
            total_actions=10,
            violation_rate=0.5,
            common_patterns=["contradiction", "blocked_action"],
            recommendation=RECOMMEND_UPDATE,
        )
        assert len(d.common_patterns) == 2
        assert d.recommendation == RECOMMEND_UPDATE


class TestDecisionUpdateProposalDataclass:
    """Document DecisionUpdateProposal dataclass behavior."""

    def test_defaults(self):
        """DecisionUpdateProposal has sensible defaults."""
        p = DecisionUpdateProposal(decision_id="001")
        assert p.suggested_title is None
        assert p.suggested_decision is None
        assert p.suggested_rationale is None
        assert p.evidence == []
        assert p.confidence == 0.0
        assert p.review_label is None

    def test_with_values(self):
        """DecisionUpdateProposal can hold all fields."""
        p = DecisionUpdateProposal(
            decision_id="001",
            suggested_title="New title",
            suggested_decision="New decision text",
            suggested_rationale="New rationale",
            evidence=[{"type": "contradiction"}],
            confidence=0.75,
            review_label=LABEL_APPLIED,
        )
        assert p.suggested_title == "New title"
        assert p.confidence == 0.75


class TestDecisionIndex:
    """Document _decision_index behavior."""

    def test_returns_empty_on_no_decisions(self, workspace):
        """Empty decisions file returns empty index."""
        result = _decision_index(workspace)
        assert result == {}

    def test_indexes_by_id(self, workspace):
        """Decisions are indexed by their id field."""
        import json
        decisions = [
            {"id": "001", "title": "First"},
            {"id": "002", "title": "Second"},
        ]
        (workspace / ".decisions.json").write_text(json.dumps(decisions))

        result = _decision_index(workspace)
        assert len(result) == 2
        assert "001" in result
        assert "002" in result

    def test_skips_decisions_without_id(self, workspace):
        """Decisions without id are skipped."""
        import json
        decisions = [
            {"id": "001", "title": "First"},
            {"title": "No id"},
        ]
        (workspace / ".decisions.json").write_text(json.dumps(decisions))

        result = _decision_index(workspace)
        assert len(result) == 1


class TestOwnViolations:
    """Document _own_violations behavior."""

    def test_filters_by_decision_id(self):
        """Only violations for the specified decision are returned."""
        discrepancies = [
            {"decision_id": "001", "type": "contradiction"},
            {"decision_id": "002", "type": "blocked_action"},
            {"decision_id": "001", "type": "unresolved_context"},
        ]

        result = _own_violations("001", discrepancies)
        assert len(result) == 2

    def test_handles_none_discrepancies(self):
        """None discrepancies returns empty list."""
        result = _own_violations("001", None)
        assert result == []

    def test_handles_empty_list(self):
        """Empty list returns empty list."""
        result = _own_violations("001", [])
        assert result == []

    def test_skips_non_dict_entries(self):
        """Non-dict entries are skipped."""
        discrepancies = [
            {"decision_id": "001"},
            "not a dict",
            123,
        ]

        result = _own_violations("001", discrepancies)
        assert len(result) == 1

    def test_handles_missing_decision_id(self):
        """Entries without decision_id are skipped."""
        discrepancies = [
            {"decision_id": "001"},
            {"type": "no id"},
        ]

        result = _own_violations("001", discrepancies)
        assert len(result) == 1


class TestSurfaceSize:
    """Document _surface_size behavior."""

    def test_counts_existing_files(self, workspace):
        """Counts only files that exist on disk."""
        (workspace / "file1.py").write_text("content")
        (workspace / "file2.py").write_text("content")

        decision = {"affected_files": ["file1.py", "file2.py", "missing.py"]}
        result = _surface_size(workspace, decision)
        assert result == 2

    def test_returns_zero_for_no_files(self, workspace):
        """Decision with no affected_files returns 0."""
        decision = {"affected_files": []}
        result = _surface_size(workspace, decision)
        assert result == 0

    def test_handles_missing_affected_files_key(self, workspace):
        """Missing affected_files key returns 0."""
        decision = {}
        result = _surface_size(workspace, decision)
        assert result == 0


class TestPatterns:
    """Document _patterns behavior."""

    def test_counts_by_type(self):
        """Counts distinct discrepancy types."""
        violations = [
            {"discrepancy_type": "contradiction"},
            {"discrepancy_type": "contradiction"},
            {"discrepancy_type": "blocked_action"},
        ]

        result = _patterns(violations)
        assert len(result) == 2
        # Most frequent first
        assert result[0] == "contradiction"

    def test_handles_missing_type(self):
        """Missing discrepancy_type defaults to 'unknown'."""
        violations = [
            {"discrepancy_type": "contradiction"},
            {},
        ]

        result = _patterns(violations)
        assert "unknown" in result

    def test_empty_list(self):
        """Empty list returns empty list."""
        result = _patterns([])
        assert result == []


class TestDetectDrift:
    """Document detect_drift behavior and known bugs."""

    def test_no_violations_recommends_none(self, workspace):
        """No violations means RECOMMEND_NONE."""
        import json
        decisions = [{"id": "001", "status": "active", "affected_files": []}]
        (workspace / ".decisions.json").write_text(json.dumps(decisions))

        result = detect_drift(workspace, "001", [])
        assert result.recommendation == RECOMMEND_NONE
        assert result.violation_count == 0

    def test_single_pattern_recommends_update(self, workspace):
        """Single violation pattern recommends UPDATE."""
        import json
        decisions = [{"id": "001", "status": "active", "affected_files": []}]
        (workspace / ".decisions.json").write_text(json.dumps(decisions))

        discrepancies = [
            {"decision_id": "001", "discrepancy_type": "contradiction"},
        ]

        result = detect_drift(workspace, "001", discrepancies)
        assert result.recommendation == RECOMMEND_UPDATE

    def test_multiple_patterns_recommends_investigate(self, workspace):
        """Multiple violation patterns recommend INVESTIGATE."""
        import json
        decisions = [{"id": "001", "status": "active", "affected_files": []}]
        (workspace / ".decisions.json").write_text(json.dumps(decisions))

        discrepancies = [
            {"decision_id": "001", "discrepancy_type": "contradiction"},
            {"decision_id": "001", "discrepancy_type": "blocked_action"},
        ]

        result = detect_drift(workspace, "001", discrepancies)
        assert result.recommendation == RECOMMEND_INVESTIGATE

    def test_closed_decision_recommends_resolve(self, workspace):
        """Closed decision with violations recommends RESOLVE."""
        import json
        decisions = [{"id": "001", "status": "superseded", "affected_files": []}]
        (workspace / ".decisions.json").write_text(json.dumps(decisions))

        discrepancies = [
            {"decision_id": "001", "discrepancy_type": "contradiction"},
        ]

        result = detect_drift(workspace, "001", discrepancies)
        assert result.recommendation == RECOMMEND_RESOLVE

    def test_violation_rate_calculation(self, workspace):
        """Violation rate is violations / max(surface, violations)."""
        import json
        (workspace / "file1.py").write_text("content")
        (workspace / "file2.py").write_text("content")

        decisions = [
            {
                "id": "001",
                "status": "active",
                "affected_files": ["file1.py", "file2.py"],
            }
        ]
        (workspace / ".decisions.json").write_text(json.dumps(decisions))

        discrepancies = [
            {"decision_id": "001", "discrepancy_type": "contradiction"},
        ]

        result = detect_drift(workspace, "001", discrepancies)
        # surface=2, violations=1, total=max(2,1)=2, rate=1/2=0.5
        assert result.total_actions == 2
        assert result.violation_rate == 0.5

    def test_violations_exceed_surface(self, workspace):
        """When violations > surface, total_actions = violations."""
        import json
        decisions = [{"id": "001", "status": "active", "affected_files": []}]
        (workspace / ".decisions.json").write_text(json.dumps(decisions))

        discrepancies = [
            {"decision_id": "001", "discrepancy_type": "contradiction"},
            {"decision_id": "001", "discrepancy_type": "contradiction"},
            {"decision_id": "001", "discrepancy_type": "contradiction"},
        ]

        result = detect_drift(workspace, "001", discrepancies)
        # surface=0, violations=3, total=max(0,3)=3
        assert result.total_actions == 3


class TestUpdateProposal:
    """Document _update_proposal behavior."""

    def test_generates_suggested_text(self):
        """_update_proposal generates suggested decision and rationale."""
        decision = {"affected_files": ["file1.py", "file2.py"]}
        analysis = DriftAnalysis(
            decision_id="001",
            violation_count=5,
            total_actions=10,
            violation_rate=0.5,
            common_patterns=["contradiction"],
        )

        result = _update_proposal(decision, analysis)
        assert result.suggested_decision is not None
        assert result.suggested_rationale is not None
        assert "5" in result.suggested_decision or "5" in result.suggested_rationale

    def test_handles_no_files(self):
        """_update_proposal handles decisions with no files."""
        decision = {"affected_files": []}
        analysis = DriftAnalysis(
            decision_id="001",
            violation_count=3,
            total_actions=3,
            violation_rate=1.0,
            common_patterns=["contradiction"],
        )

        result = _update_proposal(decision, analysis)
        assert (
            "ambiguous" in result.suggested_decision.lower()
            or len(result.suggested_decision) > 0
        )


class TestInvestigateProposal:
    """Document _investigate_proposal behavior."""

    def test_generates_investigation_text(self):
        """_investigate_proposal generates investigation rationale."""
        decision = {"affected_files": ["file1.py"]}
        analysis = DriftAnalysis(
            decision_id="001",
            violation_count=5,
            total_actions=10,
            violation_rate=0.5,
            common_patterns=["contradiction", "blocked_action"],
        )

        result = _investigate_proposal(decision, analysis)
        assert result.suggested_decision is None  # No new wording
        assert result.suggested_rationale is not None
        assert "investigate" in result.suggested_rationale.lower()


class TestReviewProposals:
    """Document review_proposals behavior."""

    def test_splits_by_threshold(self):
        """Proposals are split by confidence threshold."""
        proposals = [
            DecisionUpdateProposal(decision_id="001", confidence=0.7),
            DecisionUpdateProposal(decision_id="002", confidence=0.3),
        ]

        accepted, rejected = review_proposals(proposals, threshold=0.5)
        assert len(accepted) == 1
        assert len(rejected) == 1
        assert accepted[0].decision_id == "001"

    def test_labels_accepted_as_applied(self):
        """Accepted proposals are labeled as applied."""
        proposals = [DecisionUpdateProposal(decision_id="001", confidence=0.7)]

        accepted, _ = review_proposals(proposals, threshold=0.5)
        assert accepted[0].review_label == LABEL_APPLIED

    def test_labels_rejected_as_rejected(self):
        """Rejected proposals are labeled as rejected."""
        proposals = [DecisionUpdateProposal(decision_id="001", confidence=0.3)]

        _, rejected = review_proposals(proposals, threshold=0.5)
        assert rejected[0].review_label == LABEL_REJECTED


class TestSuggestionOf:
    """Document _suggestion_of behavior."""

    def test_returns_decision_and_rationale(self):
        """Returns tuple of (decision, rationale)."""
        proposal = DecisionUpdateProposal(
            decision_id="001",
            suggested_decision="New decision",
            suggested_rationale="New rationale",
        )

        result = _suggestion_of(proposal)
        assert result == ("New decision", "New rationale")

    def test_handles_none_values(self):
        """None values become empty strings."""
        proposal = DecisionUpdateProposal(decision_id="001")

        result = _suggestion_of(proposal)
        assert result == ("", "")


class TestConstants:
    """Document module constants."""

    def test_recommendation_constants(self):
        """Recommendation constants have expected values."""
        assert RECOMMEND_NONE == "none"
        assert RECOMMEND_UPDATE == "update"
        assert RECOMMEND_RESOLVE == "resolve"
        assert RECOMMEND_INVESTIGATE == "investigate"

    def test_label_constants(self):
        """Label constants have expected values."""
        assert LABEL_APPLIED == "applied"
        assert LABEL_REJECTED == "rejected"

    def test_source_constant(self):
        """SOURCE_IMPROVEMENT has expected value."""
        assert SOURCE_IMPROVEMENT == "improvement"
