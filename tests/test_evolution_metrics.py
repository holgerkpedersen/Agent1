"""Characterization tests for agent_core.evolution_metrics.

Covers ExecutionMetric dataclass and EvolutionMetrics sliding-window logic:
record, average_score, recent_metrics, score, should_evolve, summary.
"""

from __future__ import annotations

import pytest

from agent_core.evolution_metrics import EvolutionMetrics, ExecutionMetric


@pytest.fixture
def metrics():
    return EvolutionMetrics(window_size=3, threshold=0.75)


# ---------------------------------------------------------------------------
# ExecutionMetric
# ---------------------------------------------------------------------------
class TestExecutionMetric:
    def test_stores_fields(self):
        m = ExecutionMetric(score=0.9, success=True, latency=1.2)
        assert m.score == 0.9
        assert m.success is True
        assert m.latency == 1.2


# ---------------------------------------------------------------------------
# EvolutionMetrics.record + sliding window
# ---------------------------------------------------------------------------
class TestRecord:
    def test_empty_history(self, metrics):
        assert metrics.recent_metrics() == []

    def test_records_metric(self, metrics):
        m = ExecutionMetric(0.8, True, 1.0)
        metrics.record(m)
        assert len(metrics.recent_metrics()) == 1

    def test_window_size_enforced(self, metrics):
        for i in range(5):
            metrics.record(ExecutionMetric(float(i), True, 1.0))
        # window_size=3, so only last 3 should remain
        assert len(metrics.recent_metrics()) == 3
        # oldest entries (0, 1) should be gone
        scores = [m.score for m in metrics.recent_metrics()]
        assert 2.0 in scores
        assert 0.0 not in scores


# ---------------------------------------------------------------------------
# average_score
# ---------------------------------------------------------------------------
class TestAverageScore:
    def test_empty_returns_zero(self, metrics):
        assert metrics.average_score() == 0.0

    def test_single_metric(self, metrics):
        metrics.record(ExecutionMetric(0.6, True, 1.0))
        assert metrics.average_score() == pytest.approx(0.6)

    def test_multiple_metrics_averaged(self, metrics):
        metrics.record(ExecutionMetric(0.8, True, 1.0))
        metrics.record(ExecutionMetric(0.4, False, 2.0))
        assert metrics.average_score() == pytest.approx(0.6)


# ---------------------------------------------------------------------------
# score (most recent)
# ---------------------------------------------------------------------------
class TestScore:
    def test_empty_returns_zero(self, metrics):
        assert metrics.score() == 0.0

    def test_returns_last_recorded(self, metrics):
        metrics.record(ExecutionMetric(0.5, True, 1.0))
        metrics.record(ExecutionMetric(0.9, True, 1.0))
        assert metrics.score() == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# should_evolve
# ---------------------------------------------------------------------------
class TestShouldEvolve:
    def test_empty_history_triggers_evolution(self, metrics):
        # average_score() == 0.0 < threshold 0.75 -> True
        assert metrics.should_evolve() is True

    def test_high_scores_no_evolution(self, metrics):
        metrics.record(ExecutionMetric(0.9, True, 1.0))
        metrics.record(ExecutionMetric(0.8, True, 1.0))
        assert metrics.should_evolve() is False

    def test_low_scores_trigger_evolution(self, metrics):
        metrics.record(ExecutionMetric(0.3, False, 5.0))
        metrics.record(ExecutionMetric(0.4, False, 4.0))
        assert metrics.should_evolve() is True


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------
class TestSummary:
    def test_summary_keys(self, metrics):
        s = metrics.summary()
        assert "window_size" in s
        assert "threshold" in s
        assert "average_score" in s
        assert "history_count" in s
        assert "should_evolve" in s

    def test_summary_values(self, metrics):
        metrics.record(ExecutionMetric(0.8, True, 1.0))
        s = metrics.summary()
        assert s["window_size"] == 3
        assert s["threshold"] == 0.75
        assert s["average_score"] == pytest.approx(0.8)
        assert s["history_count"] == 1
        assert s["should_evolve"] is False
