"""Characterization tests for agent_core.evolution_metrics.

Covers ExecutionMetric and EvolutionMetrics: recording, sliding window,
averaging, threshold checks, and summary.
"""

from __future__ import annotations


from agent_core.evolution_metrics import EvolutionMetrics, ExecutionMetric


class TestExecutionMetric:
    def test_stores_attributes(self):
        m = ExecutionMetric(score=0.8, success=True, latency=1.5)
        assert m.score == 0.8
        assert m.success is True
        assert m.latency == 1.5


class TestEvolutionMetrics:
    def test_initial_state_empty(self):
        em = EvolutionMetrics()
        assert em.recent_metrics() == []
        assert em.average_score() == 0.0
        assert em.score() == 0.0

    def test_record_single_metric(self):
        em = EvolutionMetrics()
        m = ExecutionMetric(score=0.9, success=True, latency=1.0)
        em.record(m)
        assert len(em.recent_metrics()) == 1
        assert em.score() == 0.9

    def test_sliding_window_respects_size(self):
        em = EvolutionMetrics(window_size=3)
        for i in range(5):
            em.record(ExecutionMetric(score=float(i), success=True, latency=1.0))
        # Only last 3 should remain: scores 2.0, 3.0, 4.0
        assert len(em.recent_metrics()) == 3
        assert em.score() == 4.0

    def test_average_score_calculation(self):
        em = EvolutionMetrics(window_size=5)
        em.record(ExecutionMetric(score=0.6, success=True, latency=1.0))
        em.record(ExecutionMetric(score=0.8, success=True, latency=1.0))
        # Average: (0.6 + 0.8) / 2 = 0.7
        assert abs(em.average_score() - 0.7) < 1e-9

    def test_should_evolve_below_threshold(self):
        em = EvolutionMetrics(threshold=0.75)
        em.record(ExecutionMetric(score=0.5, success=False, latency=2.0))
        assert em.should_evolve() is True

    def test_should_not_evolve_above_threshold(self):
        em = EvolutionMetrics(threshold=0.75)
        em.record(ExecutionMetric(score=0.9, success=True, latency=1.0))
        assert em.should_evolve() is False

    def test_summary_contains_expected_keys(self):
        em = EvolutionMetrics(window_size=10, threshold=0.8)
        em.record(ExecutionMetric(score=0.7, success=True, latency=1.0))
        summary = em.summary()
        assert "window_size" in summary
        assert "threshold" in summary
        assert "average_score" in summary
        assert "history_count" in summary
        assert "should_evolve" in summary
        assert summary["window_size"] == 10
        assert summary["threshold"] == 0.8
