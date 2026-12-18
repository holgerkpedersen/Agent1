"""Characterization tests for agent_core.plan_execution.chunking.

Covers env-knob helpers, summarize_result truncation, chunk_boundaries and
plan_chunks wave splitting.
"""

from __future__ import annotations


from agent_core.plan_execution.chunking import (
    DEFAULT_MAX_CONCURRENT,
    DEFAULT_MAX_SUMMARY_CHARS,
    _TRUNCATION_SUFFIX,
    _env_int,
    chunk_boundaries,
    max_concurrent,
    max_summary_chars,
    plan_chunks,
    summarize_result,
)


class TestEnvInt:
    def test_missing_returns_default(self, monkeypatch):
        monkeypatch.delenv("AGENT_PLAN_TEST_KNOB", raising=False)
        assert _env_int("AGENT_PLAN_TEST_KNOB", 7) == 7

    def test_valid_value(self, monkeypatch):
        monkeypatch.setenv("AGENT_PLAN_TEST_KNOB", "42")
        assert _env_int("AGENT_PLAN_TEST_KNOB", 7) == 42

    def test_invalid_value_returns_default(self, monkeypatch):
        monkeypatch.setenv("AGENT_PLAN_TEST_KNOB", "not-a-number")
        assert _env_int("AGENT_PLAN_TEST_KNOB", 7) == 7

    def test_zero_or_negative_returns_default(self, monkeypatch):
        monkeypatch.setenv("AGENT_PLAN_TEST_KNOB", "0")
        assert _env_int("AGENT_PLAN_TEST_KNOB", 7) == 7


class TestKnobHelpers:
    def test_max_summary_chars_default(self, monkeypatch):
        monkeypatch.delenv("AGENT_PLAN_MAX_SUMMARY_CHARS", raising=False)
        assert max_summary_chars() == DEFAULT_MAX_SUMMARY_CHARS

    def test_max_concurrent_default(self, monkeypatch):
        monkeypatch.delenv("AGENT_PLAN_MAX_CONCURRENT", raising=False)
        assert max_concurrent() == DEFAULT_MAX_CONCURRENT


class TestSummarizeResult:
    def test_short_summary_unchanged(self):
        result = summarize_result({"summary": "short"}, max_chars=100)
        assert result["summary"] == "short"
        assert "summary_truncated" not in result

    def test_long_summary_truncated_and_flagged(self):
        long_text = "x" * 200
        result = summarize_result({"summary": long_text}, max_chars=50)
        assert len(result["summary"]) == 50 + len(_TRUNCATION_SUFFIX)
        assert result["summary"].endswith(_TRUNCATION_SUFFIX)
        assert result["summary_truncated"] is True

    def test_result_field_truncated_no_flag(self):
        long_text = "y" * 200
        result = summarize_result({"result": long_text}, max_chars=50)
        assert result["result"].endswith(_TRUNCATION_SUFFIX)
        # summary_truncated flag is only set for the 'summary' key
        assert "summary_truncated" not in result

    def test_non_string_fields_preserved(self):
        result = summarize_result(
            {"status": "ok", "count": 5, "files": ["a.py"]}, max_chars=10
        )
        assert result["status"] == "ok"
        assert result["count"] == 5
        assert result["files"] == ["a.py"]

    def test_max_chars_clamped_to_at_least_one(self):
        result = summarize_result({"summary": "abc"}, max_chars=0)
        # max(1, 0) -> 1, so only first char kept
        assert result["summary"].startswith("a")


class TestChunkBoundaries:
    def test_empty_plan_no_waves(self):
        assert chunk_boundaries(0, max_concurrent_tasks=3) == []

    def test_exact_fit(self):
        waves = chunk_boundaries(6, max_concurrent_tasks=3)
        assert waves == [(0, 3), (3, 6)]

    def test_remainder_wave(self):
        waves = chunk_boundaries(7, max_concurrent_tasks=3)
        assert waves == [(0, 3), (3, 6), (6, 7)]

    def test_size_one(self):
        waves = chunk_boundaries(3, max_concurrent_tasks=1)
        assert waves == [(0, 1), (1, 2), (2, 3)]


class TestPlanChunks:
    def test_empty_order(self):
        assert plan_chunks([], max_concurrent_tasks=3) == []

    def test_groups_into_waves(self):
        order = ["a", "b", "c", "d", "e"]
        waves = plan_chunks(order, max_concurrent_tasks=2)
        assert waves == [["a", "b"], ["c", "d"], ["e"]]

    def test_single_wave_when_within_limit(self):
        order = ["x", "y"]
        waves = plan_chunks(order, max_concurrent_tasks=5)
        assert waves == [["x", "y"]]

    def test_preserves_order(self):
        order = list("abcdef")
        waves = plan_chunks(order, max_concurrent_tasks=2)
        flat = [t for wave in waves for t in wave]
        assert flat == order
