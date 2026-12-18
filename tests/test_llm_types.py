"""Characterization tests for agent_core.llm.llm_types."""
from __future__ import annotations

from agent_core.llm.llm_types import (
    FailureCategory,
    ProfileType,
    RetryParams,
    TaskType,
    VoteResult,
)


class TestTaskType:
    """Characterization tests for TaskType enum."""

    def test_all_members_exist(self):
        assert TaskType.IMPLEMENT.value == "implement"
        assert TaskType.FIX.value == "fix"
        assert TaskType.ANALYZE.value == "analyze"
        assert TaskType.WORKFLOW.value == "workflow"
        assert TaskType.OPTIMIZE.value == "optimize"
        assert TaskType.PERF_TUNING.value == "perf_tuning"

    def test_enum_has_six_members(self):
        assert len(TaskType) == 6


class TestFailureCategory:
    """Characterization tests for FailureCategory enum."""

    def test_all_members_exist(self):
        assert FailureCategory.TIMEOUT.value == "timeout"
        assert FailureCategory.TOKEN_LIMIT.value == "token_limit"
        assert FailureCategory.API_ERROR.value == "api_error"

    def test_enum_has_three_members(self):
        assert len(FailureCategory) == 3


class TestRetryParams:
    """Characterization tests for RetryParams TypedDict."""

    def test_create_valid_dict(self):
        params: RetryParams = {
            "base_delay": 1.0,
            "max_retries": 3,
            "timeout_multiplier": 2.0,
            "token_limit_multiplier": 1.5,
        }
        assert params["base_delay"] == 1.0
        assert params["max_retries"] == 3

    def test_all_required_fields(self):
        # TypedDict is not enforced at runtime, but we verify the keys exist
        params = RetryParams(
            base_delay=0.5,
            max_retries=5,
            timeout_multiplier=1.0,
            token_limit_multiplier=2.0,
        )
        assert "base_delay" in params
        assert "max_retries" in params
        assert "timeout_multiplier" in params
        assert "token_limit_multiplier" in params


class TestProfileType:
    """Characterization tests for ProfileType enum."""

    def test_all_members_exist(self):
        assert ProfileType.FAST_CODEGEN.value == "fast_codegen"
        assert ProfileType.DEEP_ANALYSIS.value == "deep_analysis"
        assert ProfileType.PRECISE.value == "precise"

    def test_enum_has_three_members(self):
        assert len(ProfileType) == 3


class TestVoteResult:
    """Characterization tests for VoteResult enum."""

    def test_all_members_exist(self):
        assert VoteResult.APPROVE.value == "approve"
        assert VoteResult.REJECT.value == "reject"
        assert VoteResult.ABSTAIN.value == "abstain"

    def test_enum_has_three_members(self):
        assert len(VoteResult) == 3


class TestPromptMetrics:
    """Characterization tests for PromptMetrics TypedDict."""

    def test_create_valid_dict(self):
        from agent_core.llm.llm_types import PromptMetrics

        metrics: PromptMetrics = {
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
            "latency_seconds": 2.5,
        }
        assert metrics["input_tokens"] == 100
        assert metrics["output_tokens"] == 50
        assert metrics["total_tokens"] == 150
        assert metrics["latency_seconds"] == 2.5

    def test_all_required_fields(self):
        from agent_core.llm.llm_types import PromptMetrics

        metrics = PromptMetrics(
            input_tokens=200,
            output_tokens=100,
            total_tokens=300,
            latency_seconds=1.0,
        )
        assert "input_tokens" in metrics
        assert "output_tokens" in metrics
        assert "total_tokens" in metrics
        assert "latency_seconds" in metrics
