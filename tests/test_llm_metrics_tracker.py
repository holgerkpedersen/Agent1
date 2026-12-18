"""Characterization tests for agent_core.llm.metrics_tracker."""

from __future__ import annotations

import pytest
from agent_core.llm.metrics_tracker import MetricsTracker
from agent_core.llm.llm_types import TaskType, ProfileType


class TestMetricsTrackerInit:
    def test_initial_state_empty(self):
        tracker = MetricsTracker()
        assert tracker._success_counts == {}
        assert tracker._failure_counts == {}
        assert tracker._latencies == {}
        assert tracker._cache_stats == {}


class TestRecordSuccessAndFailure:
    def test_record_success_increments_count(self):
        tracker = MetricsTracker()
        tt, pt = TaskType.IMPLEMENT, ProfileType.FAST_CODEGEN
        tracker.record_success(tt, pt, 1.5)
        metrics = tracker.get_metrics(tt, pt)
        assert metrics["success_count"] == 1

    def test_record_failure_increments_count(self):
        tracker = MetricsTracker()
        tt, pt = TaskType.IMPLEMENT, ProfileType.FAST_CODEGEN
        tracker.record_failure(tt, pt)
        metrics = tracker.get_metrics(tt, pt)
        assert metrics["failure_count"] == 1

    def test_multiple_records_accumulate(self):
        tracker = MetricsTracker()
        tt, pt = TaskType.IMPLEMENT, ProfileType.FAST_CODEGEN
        for _ in range(3):
            tracker.record_success(tt, pt, 1.0)
        for _ in range(2):
            tracker.record_failure(tt, pt)
        metrics = tracker.get_metrics(tt, pt)
        assert metrics["success_count"] == 3
        assert metrics["failure_count"] == 2


class TestSuccessRate:
    def test_success_rate_all_success(self):
        tracker = MetricsTracker()
        tt, pt = TaskType.IMPLEMENT, ProfileType.FAST_CODEGEN
        for _ in range(5):
            tracker.record_success(tt, pt, 1.0)
        rate = tracker.get_success_rate(pt)
        assert rate == 1.0

    def test_success_rate_no_data_returns_default(self):
        tracker = MetricsTracker()
        rate = tracker.get_success_rate(ProfileType.DEEP_ANALYSIS)
        assert rate == 0.5  # default when no data

    def test_success_rate_mixed(self):
        tracker = MetricsTracker()
        tt, pt = TaskType.IMPLEMENT, ProfileType.FAST_CODEGEN
        for _ in range(3):
            tracker.record_success(tt, pt, 1.0)
        for _ in range(1):
            tracker.record_failure(tt, pt)
        rate = tracker.get_success_rate(pt)
        assert rate == pytest.approx(0.75)


class TestFailureCount:
    def test_failure_count(self):
        tracker = MetricsTracker()
        tt, pt = TaskType.ANALYZE, ProfileType.DEEP_ANALYSIS
        for _ in range(4):
            tracker.record_failure(tt, pt)
        count = tracker.get_failure_count(pt)
        assert count == 4


class TestPerformanceScore:
    def test_performance_score_no_data(self):
        tracker = MetricsTracker()
        tt, pt = TaskType.IMPLEMENT, ProfileType.FAST_CODEGEN
        score = tracker.get_performance_score(tt, pt)
        assert score == 0.5  # default

    def test_performance_score_all_success_fast(self):
        tracker = MetricsTracker()
        tt, pt = TaskType.IMPLEMENT, ProfileType.FAST_CODEGEN
        for _ in range(10):
            tracker.record_success(tt, pt, 0.1)
        score = tracker.get_performance_score(tt, pt)
        assert score > 0.8  # high success rate + low latency


class TestCacheMetrics:
    def test_cache_hit_and_miss(self):
        tracker = MetricsTracker()
        tt, pt = TaskType.IMPLEMENT, ProfileType.FAST_CODEGEN
        tracker.record_cache_hit("implement", "fast_codegen")
        tracker.record_cache_hit("implement", "fast_codegen")
        tracker.record_cache_miss("implement", "fast_codegen")

        metrics = tracker.get_cache_metrics(tt, pt)
        assert metrics["hits"] == 2
        assert metrics["misses"] == 1
        assert metrics["total_lookups"] == 3
        assert metrics["hit_rate_pct"] == pytest.approx(66.67, abs=0.1)

    def test_cache_metrics_empty(self):
        tracker = MetricsTracker()
        tt, pt = TaskType.IMPLEMENT, ProfileType.FAST_CODEGEN
        metrics = tracker.get_cache_metrics(tt, pt)
        assert metrics == {}


class TestRecordTurn:
    def test_record_turn_with_explicit_values(self):
        tracker = MetricsTracker()
        tt, pt = TaskType.IMPLEMENT, ProfileType.FAST_CODEGEN
        tracker.record_turn(
            tt,
            pt,
            latency_seconds=2.0,
            tokens=1500,
            cost=0.003,
        )
        metrics = tracker.get_metrics(tt, pt)
        assert metrics["total_tokens"] == 1500
        assert metrics["total_cost"] == pytest.approx(0.003)


class TestReset:
    def test_reset_clears_all(self):
        tracker = MetricsTracker()
        tt, pt = TaskType.IMPLEMENT, ProfileType.FAST_CODEGEN
        tracker.record_success(tt, pt, 1.0)
        tracker.record_cache_hit("implement", "fast_codegen")

        tracker.reset()

        metrics = tracker.get_metrics(tt, pt)
        assert metrics["success_count"] == 0
        cache = tracker.get_cache_metrics(tt, pt)
        assert cache == {}


class TestGetAllScores:
    def test_get_all_scores_empty(self):
        tracker = MetricsTracker()
        scores = tracker.get_all_scores()
        assert scores == {}

    def test_get_all_scores_with_data(self):
        tracker = MetricsTracker()
        tt, pt = TaskType.IMPLEMENT, ProfileType.FAST_CODEGEN
        tracker.record_success(tt, pt, 0.5)
        scores = tracker.get_all_scores()
        assert len(scores) > 0


class TestRecordTurnWithMetricsObject:
    """Cover lines 114-119: record_turn with a ResponseMetrics-like object."""

    def test_extracts_tokens_and_cost_from_metrics(self):
        tracker = MetricsTracker()
        tt, pt = TaskType.IMPLEMENT, ProfileType.FAST_CODEGEN

        class FakeMetrics:
            total_tokens = 2000
            cost = 0.005
            latency_ms = 1500.0

        tracker.record_turn(tt, pt, metrics=FakeMetrics())
        m = tracker.get_metrics(tt, pt)
        assert m["total_tokens"] == 2000
        assert m["total_cost"] == pytest.approx(0.005)
        # latency should be 1500ms / 1000 = 1.5s
        assert m["avg_latency"] == pytest.approx(1.5)

    def test_explicit_tokens_override_metrics(self):
        tracker = MetricsTracker()
        tt, pt = TaskType.FIX, ProfileType.DEEP_ANALYSIS

        class FakeMetrics:
            total_tokens = 2000
            cost = 0.005
            latency_ms = 1000.0

        tracker.record_turn(
            tt, pt, tokens=999, metrics=FakeMetrics()
        )
        m = tracker.get_metrics(tt, pt)
        assert m["total_tokens"] == 999

    def test_explicit_cost_override_metrics(self):
        tracker = MetricsTracker()
        tt, pt = TaskType.ANALYZE, ProfileType.PRECISE

        class FakeMetrics:
            total_tokens = 1000
            cost = 0.005
            latency_ms = 800.0

        tracker.record_turn(tt, pt, cost=0.042, metrics=FakeMetrics())
        m = tracker.get_metrics(tt, pt)
        assert m["total_cost"] == pytest.approx(0.042)


class TestGetAllCacheMetrics:
    """Cover lines 72-84: get_all_cache_metrics aggregation."""

    def test_empty_returns_empty_dict(self):
        tracker = MetricsTracker()
        assert tracker.get_all_cache_metrics() == {}

    def test_multiple_keys_aggregated(self):
        tracker = MetricsTracker()
        tracker.record_cache_hit("implement", "fast_codegen")
        tracker.record_cache_hit("implement", "fast_codegen")
        tracker.record_cache_miss("implement", "fast_codegen")
        tracker.record_cache_miss("fix", "deep_analysis")

        all_m = tracker.get_all_cache_metrics()
        assert len(all_m) == 2
        assert ("implement", "fast_codegen") in all_m
        assert ("fix", "deep_analysis") in all_m

        impl = all_m[("implement", "fast_codegen")]
        assert impl["hits"] == 2
        assert impl["misses"] == 1
        assert impl["total_lookups"] == 3

        fix = all_m[("fix", "deep_analysis")]
        assert fix["hits"] == 0
        assert fix["misses"] == 1
        assert fix["hit_rate_pct"] == pytest.approx(0.0)


class TestGetMetricsAvgTokensAndCost:
    """Cover avg_tokens and avg_cost fields in get_metrics."""

    def test_avg_tokens_computed(self):
        tracker = MetricsTracker()
        tt, pt = TaskType.IMPLEMENT, ProfileType.FAST_CODEGEN
        tracker.record_turn(tt, pt, tokens=1000)
        tracker.record_turn(tt, pt, tokens=2000)
        m = tracker.get_metrics(tt, pt)
        assert m["avg_tokens"] == pytest.approx(1500.0)

    def test_avg_cost_computed(self):
        tracker = MetricsTracker()
        tt, pt = TaskType.IMPLEMENT, ProfileType.FAST_CODEGEN
        tracker.record_turn(tt, pt, cost=0.001)
        tracker.record_turn(tt, pt, cost=0.003)
        m = tracker.get_metrics(tt, pt)
        assert m["avg_cost"] == pytest.approx(0.002)

    def test_no_tokens_returns_zero_avg(self):
        tracker = MetricsTracker()
        tt, pt = TaskType.IMPLEMENT, ProfileType.FAST_CODEGEN
        tracker.record_success(tt, pt, 1.0)
        m = tracker.get_metrics(tt, pt)
        assert m["avg_tokens"] == 0
        assert m["avg_cost"] == 0.0
