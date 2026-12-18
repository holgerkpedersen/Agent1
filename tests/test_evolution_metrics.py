"""Characterization tests for agent_core.evolution_metrics.

Covers ExecutionMetric and EvolutionMetrics.
"""

from __future__ import annotations


from agent_core.evolution_metrics import EvolutionMetrics, ExecutionMetric


class TestExecutionMetric:
    def test_creation_with_all_fields(self):
        metric = ExecutionMetric(score=0.85, success=True, latency=120.5)
        assert metric.score == 0.85
        assert metric.success is True
        assert metric.latency == 120.5

    def test_creation_with_zero_score(self):
        metric = ExecutionMetric(score=0.0, success=False, latency=0.0)
        assert metric.score == 0.0
        assert metric.success is False


class TestEvolutionMetrics:
    def test_initial_state(self):
        metrics = EvolutionMetrics()
        assert metrics.window_size == 10
        assert metrics.threshold == 0.75
        assert metrics.recent_metrics() == []

    def test_custom_window_size_and_threshold(self):
        metrics = EvolutionMetrics(window_size=5, threshold=0.8)
        assert metrics.window_size == 5
        assert metrics.threshold == 0.8

    def test_record_single_metric(self):
        metrics = EvolutionMetrics()
        metric = ExecutionMetric(score=0.9, success=True, latency=100.0)
        metrics.record(metric)
        assert len(metrics.recent_metrics()) == 1
        assert metrics.recent_metrics()[0] is metric

    def test_record_multiple_metrics(self):
        metrics = EvolutionMetrics()
        for i in range(5):
            score = 0.5 + i * 0.1
            metrics.record(ExecutionMetric(score=score, success=True, latency=100.0))
        assert len(metrics.recent_metrics()) == 5

    def test_sliding_window_maintains_size(self):
        metrics = EvolutionMetrics(window_size=3)
        for i in range(5):
            metrics.record(ExecutionMetric(score=float(i), success=True, latency=100.0))
        # Should only keep the last 3
        assert len(metrics.recent_metrics()) == 3
        assert metrics.recent_metrics()[0].score == 2.0
        assert metrics.recent_metrics()[-1].score == 4.0

    def test_average_score_with_empty_history(self):
        metrics = EvolutionMetrics()
        assert metrics.average_score() == 0.0

    def test_average_score_calculation(self):
        metrics = EvolutionMetrics()
        metrics.record(ExecutionMetric(score=0.6, success=True, latency=100.0))
        metrics.record(ExecutionMetric(score=0.8, success=True, latency=100.0))
        metrics.record(ExecutionMetric(score=0.7, success=True, latency=100.0))
        assert abs(metrics.average_score() - 0.7) < 0.001

    def test_score_returns_most_recent(self):
        metrics = EvolutionMetrics()
        metrics.record(ExecutionMetric(score=0.5, success=True, latency=100.0))
        metrics.record(ExecutionMetric(score=0.9, success=True, latency=100.0))
        assert metrics.score() == 0.9

    def test_score_with_empty_history(self):
        metrics = EvolutionMetrics()
        assert metrics.score() == 0.0

    def test_should_evolve_below_threshold(self):
        metrics = EvolutionMetrics(threshold=0.8)
        metrics.record(ExecutionMetric(score=0.5, success=True, latency=100.0))
        metrics.record(ExecutionMetric(score=0.6, success=True, latency=100.0))
        assert metrics.should_evolve() is True

    def test_should_evolve_above_threshold(self):
        metrics = EvolutionMetrics(threshold=0.5)
        metrics.record(ExecutionMetric(score=0.8, success=True, latency=100.0))
        metrics.record(ExecutionMetric(score=0.9, success=True, latency=100.0))
        assert metrics.should_evolve() is False

    def test_should_evolve_empty_history(self):
        metrics = EvolutionMetrics(threshold=0.75)
        # Empty history has average 0.0, which is below threshold
        assert metrics.should_evolve() is True

    def test_summary_structure(self):
        metrics = EvolutionMetrics(window_size=5, threshold=0.8)
        metrics.record(ExecutionMetric(score=0.7, success=True, latency=100.0))
        summary = metrics.summary()

        assert "window_size" in summary
        assert "threshold" in summary
        assert "average_score" in summary
        assert "history_count" in summary
        assert "should_evolve" in summary

        assert summary["window_size"] == 5
        assert summary["threshold"] == 0.8
        assert summary["history_count"] == 1
        assert abs(summary["average_score"] - 0.7) < 0.001

    def test_recent_metrics_returns_internal_list(self):
        metrics = EvolutionMetrics()
        metric = ExecutionMetric(score=0.5, success=True, latency=100.0)
        metrics.record(metric)
        # Returns the internal list (not a copy)
        assert metrics.recent_metrics() is metrics._history
