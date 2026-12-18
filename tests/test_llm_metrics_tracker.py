"""Characterization tests for agent_core.llm.metrics_tracker.

Pins the observable contract of:
- MetricsTracker class (success/failure/latency/token/cost/cache tracking)
- record_success, record_failure, record_turn
- get_success_rate, get_failure_count, get_performance_score
- get_metrics, reset, cache metrics
"""

from unittest.mock import Mock
from agent_core.llm.metrics_tracker import MetricsTracker
from agent_core.llm.llm_types import TaskType, ProfileType


class TestMetricsTrackerInit:
    """Characterization tests for MetricsTracker initialization."""

    def test_init_creates_empty_dicts(self):
        tracker = MetricsTracker()
        assert len(tracker._success_counts) == 0
        assert len(tracker._failure_counts) == 0
        assert len(tracker._latencies) == 0
        assert len(tracker._token_counts) == 0
        assert len(tracker._costs) == 0
        assert len(tracker._cache_stats) == 0


class TestRecordSuccessFailure:
    """Characterization tests for record_success and record_failure."""

    def test_record_success_increments_count(self):
        tracker = MetricsTracker()
        tracker.record_success(TaskType.ANALYZE, ProfileType.FAST_CODEGEN, 1.5)

        key = (TaskType.ANALYZE.value, ProfileType.FAST_CODEGEN.value)
        assert tracker._success_counts[key] == 1
        assert len(tracker._latencies[key]) == 1

    def test_record_failure_increments_count(self):
        tracker = MetricsTracker()
        tracker.record_failure(TaskType.FIX, ProfileType.DEEP_ANALYSIS)

        key = (TaskType.FIX.value, ProfileType.DEEP_ANALYSIS.value)
        assert tracker._failure_counts[key] == 1

    def test_multiple_successes_accumulate(self):
        tracker = MetricsTracker()
        tracker.record_success(TaskType.ANALYZE, ProfileType.FAST_CODEGEN, 1.0)
        tracker.record_success(TaskType.ANALYZE, ProfileType.FAST_CODEGEN, 2.0)

        key = (TaskType.ANALYZE.value, ProfileType.FAST_CODEGEN.value)
        assert tracker._success_counts[key] == 2
        assert len(tracker._latencies[key]) == 2


class TestRecordTurn:
    """Characterization tests for record_turn method."""

    def test_record_turn_with_explicit_values(self):
        tracker = MetricsTracker()
        tracker.record_turn(
            TaskType.IMPLEMENT,
            ProfileType.PRECISE,
            latency_seconds=2.5,
            tokens=100,
            cost=0.01,
        )

        key = (TaskType.IMPLEMENT.value, ProfileType.PRECISE.value)
        assert tracker._success_counts[key] == 1
        assert len(tracker._latencies[key]) == 1
        assert tracker._token_counts[key] == 100
        assert tracker._costs[key] == 0.01

    def test_record_turn_with_metrics_object(self):
        tracker = MetricsTracker()
        metrics = Mock()
        metrics.total_tokens = 200
        metrics.cost = 0.02
        metrics.latency_ms = 3000.0

        tracker.record_turn(
            TaskType.ANALYZE,
            ProfileType.DEEP_ANALYSIS,
            metrics=metrics,
        )

        key = (TaskType.ANALYZE.value, ProfileType.DEEP_ANALYSIS.value)
        assert tracker._token_counts[key] == 200
        assert tracker._costs[key] == 0.02
        assert len(tracker._latencies[key]) == 1
        # latency_ms / 1000 = 3.0
        assert tracker._latencies[key][0] == 3.0

    def test_record_turn_explicit_overrides_metrics(self):
        tracker = MetricsTracker()
        metrics = Mock()
        metrics.total_tokens = 200
        metrics.cost = 0.02
        metrics.latency_ms = 3000.0

        tracker.record_turn(
            TaskType.ANALYZE,
            ProfileType.DEEP_ANALYSIS,
            tokens=500,
            cost=0.05,
            latency_seconds=1.0,
            metrics=metrics,
        )

        key = (TaskType.ANALYZE.value, ProfileType.DEEP_ANALYSIS.value)
        # Explicit values should override metrics object
        assert tracker._token_counts[key] == 500
        assert tracker._costs[key] == 0.05
        assert tracker._latencies[key][0] == 1.0


class TestGetSuccessRate:
    """Characterization tests for get_success_rate method."""

    def test_get_success_rate_no_data(self):
        tracker = MetricsTracker()
        # No data -> returns 0.5 (neutral)
        assert tracker.get_success_rate(ProfileType.FAST_CODEGEN) == 0.5

    def test_get_success_rate_all_successes(self):
        tracker = MetricsTracker()
        tracker.record_success(TaskType.ANALYZE, ProfileType.FAST_CODEGEN, 1.0)
        tracker.record_success(TaskType.IMPLEMENT, ProfileType.FAST_CODEGEN, 2.0)

        # 2 successes, 0 failures -> 1.0
        assert tracker.get_success_rate(ProfileType.FAST_CODEGEN) == 1.0

    def test_get_success_rate_mixed(self):
        tracker = MetricsTracker()
        tracker.record_success(TaskType.ANALYZE, ProfileType.FAST_CODEGEN, 1.0)
        tracker.record_failure(TaskType.IMPLEMENT, ProfileType.FAST_CODEGEN)

        # 1 success, 1 failure -> 0.5
        assert tracker.get_success_rate(ProfileType.FAST_CODEGEN) == 0.5

    def test_get_success_rate_across_task_types(self):
        tracker = MetricsTracker()
        tracker.record_success(TaskType.ANALYZE, ProfileType.PRECISE, 1.0)
        tracker.record_success(TaskType.IMPLEMENT, ProfileType.PRECISE, 2.0)
        tracker.record_failure(TaskType.FIX, ProfileType.PRECISE)

        # 2 successes, 1 failure -> 2/3 ≈ 0.666...
        rate = tracker.get_success_rate(ProfileType.PRECISE)
        assert abs(rate - 2.0 / 3.0) < 0.001


class TestGetFailureCount:
    """Characterization tests for get_failure_count method."""

    def test_get_failure_count_no_data(self):
        tracker = MetricsTracker()
        assert tracker.get_failure_count(ProfileType.FAST_CODEGEN) == 0

    def test_get_failure_count_across_task_types(self):
        tracker = MetricsTracker()
        tracker.record_failure(TaskType.ANALYZE, ProfileType.DEEP_ANALYSIS)
        tracker.record_failure(TaskType.IMPLEMENT, ProfileType.DEEP_ANALYSIS)
        tracker.record_failure(TaskType.FIX, ProfileType.DEEP_ANALYSIS)

        # 3 failures across different task types
        assert tracker.get_failure_count(ProfileType.DEEP_ANALYSIS) == 3


class TestGetPerformanceScore:
    """Characterization tests for get_performance_score method."""

    def test_get_performance_score_no_data(self):
        tracker = MetricsTracker()
        # No data -> returns 0.5 (neutral)
        score = tracker.get_performance_score(
            TaskType.ANALYZE, ProfileType.FAST_CODEGEN
        )
        assert score == 0.5

    def test_get_performance_score_all_successes_fast(self):
        tracker = MetricsTracker()
        # Fast latency (0.5s) -> high latency_factor
        tracker.record_success(TaskType.ANALYZE, ProfileType.FAST_CODEGEN, 0.5)

        score = tracker.get_performance_score(
            TaskType.ANALYZE, ProfileType.FAST_CODEGEN
        )
        # success_rate=1.0, avg_latency=0.5, latency_factor=min(1.0, 1/0.5)=1.0
        # score = 1.0 * 0.7 + 1.0 * 0.3 = 1.0
        assert score == 1.0

    def test_get_performance_score_all_successes_slow(self):
        tracker = MetricsTracker()
        # Slow latency (5s) -> low latency_factor
        tracker.record_success(TaskType.ANALYZE, ProfileType.DEEP_ANALYSIS, 5.0)

        score = tracker.get_performance_score(
            TaskType.ANALYZE, ProfileType.DEEP_ANALYSIS
        )
        # success_rate=1.0, avg_latency=5.0, latency_factor=min(1.0, 1/5)=0.2
        # score = 1.0 * 0.7 + 0.2 * 0.3 = 0.76
        assert abs(score - 0.76) < 0.001

    def test_get_performance_score_mixed(self):
        tracker = MetricsTracker()
        tracker.record_success(TaskType.IMPLEMENT, ProfileType.PRECISE, 1.0)
        tracker.record_failure(TaskType.IMPLEMENT, ProfileType.PRECISE)

        score = tracker.get_performance_score(TaskType.IMPLEMENT, ProfileType.PRECISE)
        # success_rate=0.5, avg_latency=1.0, latency_factor=min(1.0, 1/1)=1.0
        # score = 0.5 * 0.7 + 1.0 * 0.3 = 0.65
        assert abs(score - 0.65) < 0.001


class TestGetMetrics:
    """Characterization tests for get_metrics method."""

    def test_get_metrics_no_data(self):
        tracker = MetricsTracker()
        metrics = tracker.get_metrics(TaskType.ANALYZE, ProfileType.FAST_CODEGEN)

        assert metrics["success_count"] == 0
        assert metrics["failure_count"] == 0
        assert metrics["avg_latency"] == 0.0
        assert metrics["total_tokens"] == 0
        assert metrics["avg_tokens"] == 0
        assert metrics["total_cost"] == 0.0
        assert metrics["avg_cost"] == 0.0

    def test_get_metrics_with_data(self):
        tracker = MetricsTracker()
        tracker.record_turn(
            TaskType.IMPLEMENT,
            ProfileType.PRECISE,
            latency_seconds=2.0,
            tokens=100,
            cost=0.01,
        )
        tracker.record_turn(
            TaskType.IMPLEMENT,
            ProfileType.PRECISE,
            latency_seconds=4.0,
            tokens=200,
            cost=0.03,
        )

        metrics = tracker.get_metrics(TaskType.IMPLEMENT, ProfileType.PRECISE)

        assert metrics["success_count"] == 2
        assert metrics["failure_count"] == 0
        assert metrics["avg_latency"] == 3.0  # (2+4)/2
        assert metrics["total_tokens"] == 300
        assert metrics["avg_tokens"] == 150.0  # 300/2
        assert metrics["total_cost"] == 0.04
        assert metrics["avg_cost"] == 0.02  # 0.04/2


class TestCacheMetrics:
    """Characterization tests for cache hit/miss tracking."""

    def test_record_cache_hit(self):
        tracker = MetricsTracker()
        tracker.record_cache_hit("analyze", "fast_codegen")

        metrics = tracker.get_cache_metrics(TaskType.ANALYZE, ProfileType.FAST_CODEGEN)
        assert metrics["hits"] == 1
        assert metrics["misses"] == 0
        assert metrics["total_lookups"] == 1
        assert metrics["hit_rate_pct"] == 100.0

    def test_record_cache_miss(self):
        tracker = MetricsTracker()
        tracker.record_cache_miss("analyze", "fast_codegen")

        metrics = tracker.get_cache_metrics(TaskType.ANALYZE, ProfileType.FAST_CODEGEN)
        assert metrics["hits"] == 0
        assert metrics["misses"] == 1
        assert metrics["total_lookups"] == 1
        assert metrics["hit_rate_pct"] == 0.0

    def test_mixed_cache_metrics(self):
        tracker = MetricsTracker()
        tracker.record_cache_hit("implement", "precise")
        tracker.record_cache_hit("implement", "precise")
        tracker.record_cache_miss("implement", "precise")

        metrics = tracker.get_cache_metrics(TaskType.IMPLEMENT, ProfileType.PRECISE)
        assert metrics["hits"] == 2
        assert metrics["misses"] == 1
        assert metrics["total_lookups"] == 3
        # hit_rate = 2/3 * 100 ≈ 66.67
        assert abs(metrics["hit_rate_pct"] - 66.67) < 0.01

    def test_get_cache_metrics_no_data(self):
        tracker = MetricsTracker()
        metrics = tracker.get_cache_metrics(TaskType.FIX, ProfileType.DEEP_ANALYSIS)
        assert metrics == {}

    def test_get_all_cache_metrics(self):
        tracker = MetricsTracker()
        tracker.record_cache_hit("analyze", "fast_codegen")
        tracker.record_cache_miss("implement", "precise")

        all_metrics = tracker.get_all_cache_metrics()
        assert len(all_metrics) == 2
        assert ("analyze", "fast_codegen") in all_metrics
        assert ("implement", "precise") in all_metrics


class TestReset:
    """Characterization tests for reset method."""

    def test_reset_clears_all_data(self):
        tracker = MetricsTracker()
        tracker.record_success(TaskType.ANALYZE, ProfileType.FAST_CODEGEN, 1.0)
        tracker.record_failure(TaskType.IMPLEMENT, ProfileType.PRECISE)
        tracker.record_cache_hit("analyze", "fast_codegen")

        tracker.reset()

        # All data should be cleared
        assert len(tracker._success_counts) == 0
        assert len(tracker._failure_counts) == 0
        assert len(tracker._latencies) == 0
        assert len(tracker._token_counts) == 0
        assert len(tracker._costs) == 0
        assert len(tracker._cache_stats) == 0

        # Methods should return neutral values
        assert tracker.get_success_rate(ProfileType.FAST_CODEGEN) == 0.5
        assert tracker.get_failure_count(ProfileType.PRECISE) == 0
