"""Characterization tests for agent_core.evolution_metrics.

These tests document the CURRENT behavior of EvolutionMetrics, including
the known issues identified in the analysis:
- should_evolve() returns True on empty window (0.0 < 0.75)
- recent_metrics() returns internal list (mutable by callers)
- _history.pop(0) is O(n) instead of using deque

These tests will need to be updated when the bugs are fixed.
"""

import pytest
from agent_core.evolution_metrics import ExecutionMetric, EvolutionMetrics


class TestExecutionMetric:
    """Characterization tests for ExecutionMetric dataclass."""

    def test_execution_metric_stores_all_fields(self):
        metric = ExecutionMetric(score=0.85, success=True, latency=1.2)
        assert metric.score == 0.85
        assert metric.success is True
        assert metric.latency == 1.2

    def test_execution_metric_with_zero_score(self):
        metric = ExecutionMetric(score=0.0, success=False, latency=0.0)
        assert metric.score == 0.0
        assert metric.success is False
        assert metric.latency == 0.0

    def test_execution_metric_with_negative_score(self):
        """Negative scores are allowed (no validation)."""
        metric = ExecutionMetric(score=-0.5, success=False, latency=2.0)
        assert metric.score == -0.5


class TestEvolutionMetrics:
    """Characterization tests for EvolutionMetrics class."""

    def test_init_with_defaults(self):
        metrics = EvolutionMetrics()
        assert metrics.window_size == 10
        assert metrics.threshold == 0.75
        assert len(metrics.recent_metrics()) == 0

    def test_init_with_custom_params(self):
        metrics = EvolutionMetrics(window_size=5, threshold=0.8)
        assert metrics.window_size == 5
        assert metrics.threshold == 0.8

    def test_record_adds_to_history(self):
        metrics = EvolutionMetrics()
        metric = ExecutionMetric(score=0.9, success=True, latency=1.0)
        metrics.record(metric)

        recent = metrics.recent_metrics()
        assert len(recent) == 1
        assert recent[0] is metric

    def test_record_respects_window_size(self):
        """Window size caps the history length."""
        metrics = EvolutionMetrics(window_size=3)

        for i in range(5):
            metrics.record(ExecutionMetric(score=float(i), success=True, latency=1.0))

        recent = metrics.recent_metrics()
        assert len(recent) == 3
        # Should keep the most recent (last 3)
        assert [m.score for m in recent] == [2.0, 3.0, 4.0]

    def test_average_score_empty_window(self):
        """BUG: Returns 0.0 on empty window."""
        metrics = EvolutionMetrics()
        assert metrics.average_score() == 0.0

    def test_average_score_with_metrics(self):
        metrics = EvolutionMetrics()
        metrics.record(ExecutionMetric(score=0.8, success=True, latency=1.0))
        metrics.record(ExecutionMetric(score=0.9, success=True, latency=1.0))

        assert metrics.average_score() == pytest.approx(0.85)

    def test_recent_metrics_returns_internal_list(self):
        """BUG: Returns the internal list, not a copy."""
        metrics = EvolutionMetrics()
        metric = ExecutionMetric(score=0.9, success=True, latency=1.0)
        metrics.record(metric)

        recent = metrics.recent_metrics()
        # Caller can mutate the internal state
        recent.clear()

        # Internal state is now corrupted
        assert len(metrics.recent_metrics()) == 0

    def test_score_returns_most_recent(self):
        """score() returns the most recent metric's score, not the average."""
        metrics = EvolutionMetrics()
        metrics.record(ExecutionMetric(score=0.7, success=True, latency=1.0))
        metrics.record(ExecutionMetric(score=0.9, success=True, latency=1.0))

        # score() returns the LAST metric's score, not average
        assert metrics.score() == pytest.approx(0.9)

    def test_score_empty_window(self):
        """BUG: Returns 0.0 on empty window."""
        metrics = EvolutionMetrics()
        assert metrics.score() == 0.0

    def test_should_evolve_empty_window(self):
        """BUG: Returns True on empty window (0.0 < 0.75)."""
        metrics = EvolutionMetrics(threshold=0.75)
        # Empty window has score 0.0, which is less than threshold
        assert metrics.should_evolve() is True

    def test_should_evolve_below_threshold(self):
        metrics = EvolutionMetrics(threshold=0.8)
        metrics.record(ExecutionMetric(score=0.6, success=True, latency=1.0))

        assert metrics.should_evolve() is True

    def test_should_evolve_above_threshold(self):
        metrics = EvolutionMetrics(threshold=0.7)
        metrics.record(ExecutionMetric(score=0.9, success=True, latency=1.0))

        assert metrics.should_evolve() is False

    def test_should_evolve_at_threshold(self):
        """At threshold, should NOT evolve (strict less-than)."""
        metrics = EvolutionMetrics(threshold=0.8)
        metrics.record(ExecutionMetric(score=0.8, success=True, latency=1.0))

        assert metrics.should_evolve() is False

    def test_summary_structure(self):
        metrics = EvolutionMetrics(window_size=5, threshold=0.75)
        metrics.record(ExecutionMetric(score=0.8, success=True, latency=1.0))
        metrics.record(ExecutionMetric(score=0.9, success=False, latency=2.0))

        summary = metrics.summary()

        assert "window_size" in summary
        assert "threshold" in summary
        assert "average_score" in summary
        assert "should_evolve" in summary
        assert "history_count" in summary

        assert summary["window_size"] == 5
        assert summary["threshold"] == 0.75
        assert summary["average_score"] == pytest.approx(0.85)
        assert summary["should_evolve"] is False
        assert summary["history_count"] == 2

    def test_summary_empty_window(self):
        """Summary on empty window shows zeros and should_evolve=True."""
        metrics = EvolutionMetrics()
        summary = metrics.summary()

        assert summary["average_score"] == 0.0
        assert summary["should_evolve"] is True
        assert summary["history_count"] == 0

    def test_window_size_one(self):
        """Edge case: window size of 1."""
        metrics = EvolutionMetrics(window_size=1)

        metrics.record(ExecutionMetric(score=0.5, success=True, latency=1.0))
        assert metrics.average_score() == 0.5

        metrics.record(ExecutionMetric(score=0.9, success=True, latency=1.0))
        # Should only keep the most recent
        assert metrics.average_score() == 0.9

    def test_large_window_size(self):
        """Window size larger than number of records."""
        metrics = EvolutionMetrics(window_size=100)

        for i in range(5):
            metrics.record(ExecutionMetric(score=float(i), success=True, latency=1.0))

        assert len(metrics.recent_metrics()) == 5
        assert metrics.average_score() == pytest.approx(2.0)

    def test_mixed_success_failure(self):
        """Success/failure doesn't affect score calculation."""
        metrics = EvolutionMetrics()
        metrics.record(ExecutionMetric(score=0.8, success=True, latency=1.0))
        metrics.record(ExecutionMetric(score=0.6, success=False, latency=2.0))

        # Score is just average, doesn't consider success/failure
        assert metrics.average_score() == pytest.approx(0.7)

    def test_latency_not_used_in_score(self):
        """Latency is stored but not used in score calculation."""
        metrics = EvolutionMetrics()
        metrics.record(ExecutionMetric(score=0.8, success=True, latency=10.0))
        metrics.record(ExecutionMetric(score=0.9, success=True, latency=0.1))

        # Score is just average of scores, not weighted by latency
        assert metrics.average_score() == pytest.approx(0.85)
