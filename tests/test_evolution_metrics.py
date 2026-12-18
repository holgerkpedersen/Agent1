"""Characterization tests for agent_core.evolution_metrics."""

from __future__ import annotations

import pytest
from agent_core.evolution_metrics import ExecutionMetric, EvolutionMetrics


class TestExecutionMetric:
    def test_construction(self):
        m = ExecutionMetric(score=0.85, success=True, latency=120.5)
        assert m.score == 0.85
        assert m.success is True
        assert m.latency == 120.5


class TestEvolutionMetrics:
    def test_defaults(self):
        em = EvolutionMetrics()
        assert em.window_size == 10
        assert em.threshold == 0.75
        assert em._history == []

    def test_custom_params(self):
        em = EvolutionMetrics(window_size=5, threshold=0.9)
        assert em.window_size == 5
        assert em.threshold == 0.9

    def test_record_and_average_score(self):
        em = EvolutionMetrics(window_size=3)
        em.record(ExecutionMetric(score=0.8, success=True, latency=100))
        em.record(ExecutionMetric(score=0.6, success=False, latency=200))
        assert em.average_score() == pytest.approx(0.7)

    def test_sliding_window(self):
        em = EvolutionMetrics(window_size=3)
        for i in range(5):
            em.record(ExecutionMetric(score=float(i), success=True, latency=10))
        # Window should only keep last 3: scores 2, 3, 4
        assert len(em.recent_metrics()) == 3
        assert em.average_score() == pytest.approx(3.0)

    def test_empty_average_score(self):
        em = EvolutionMetrics()
        assert em.average_score() == 0.0

    def test_score_returns_most_recent(self):
        em = EvolutionMetrics()
        em.record(ExecutionMetric(score=0.5, success=True, latency=10))
        em.record(ExecutionMetric(score=0.9, success=True, latency=20))
        assert em.score() == 0.9

    def test_score_empty(self):
        em = EvolutionMetrics()
        assert em.score() == 0.0

    def test_should_evolve_below_threshold(self):
        em = EvolutionMetrics(threshold=0.8)
        em.record(ExecutionMetric(score=0.5, success=False, latency=100))
        assert em.should_evolve() is True

    def test_should_not_evolve_above_threshold(self):
        em = EvolutionMetrics(threshold=0.5)
        em.record(ExecutionMetric(score=0.9, success=True, latency=100))
        assert em.should_evolve() is False

    def test_summary_structure(self):
        em = EvolutionMetrics(window_size=5, threshold=0.7)
        em.record(ExecutionMetric(score=0.8, success=True, latency=50))
        s = em.summary()
        assert "window_size" in s
        assert "threshold" in s
        assert "average_score" in s
        assert "history_count" in s
        assert "should_evolve" in s
        assert s["window_size"] == 5
        assert s["threshold"] == 0.7
        assert s["history_count"] == 1
