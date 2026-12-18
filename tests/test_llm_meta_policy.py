"""Characterization tests for agent_core.llm.meta_policy."""

from __future__ import annotations

from agent_core.llm.meta_policy import MetaPolicyEvolver, DECAY_FACTOR
from agent_core.llm.metrics_tracker import MetricsTracker
from agent_core.llm.llm_types import TaskType, ProfileType


class TestMetaPolicyEvolverInit:
    def test_initial_weights_all_one(self):
        evolver = MetaPolicyEvolver()
        weights = evolver.get_preference_scores()

        assert weights[ProfileType.FAST_CODEGEN] == 1.0
        assert weights[ProfileType.DEEP_ANALYSIS] == 1.0
        assert weights[ProfileType.PRECISE] == 1.0


class TestUpdateWeights:
    def test_update_weights_no_data(self):
        evolver = MetaPolicyEvolver()
        tracker = MetricsTracker()

        result = evolver.update_weights(tracker)

        # With no data, success_rate defaults to 0.5, so adjustment is 0
        # When adjustment is 0, the weight is not updated (stays at initial value)
        assert result[ProfileType.FAST_CODEGEN] == 1.0

    def test_update_weights_high_success_rate(self):
        evolver = MetaPolicyEvolver()
        tracker = MetricsTracker()

        # Record many successes for FAST_CODEGEN
        for _ in range(10):
            tracker.record_success(
                TaskType.IMPLEMENT, ProfileType.FAST_CODEGEN, 1.0
            )

        result = evolver.update_weights(tracker)

        # High success rate should increase weight (before decay)
        assert result[ProfileType.FAST_CODEGEN] > result[ProfileType.DEEP_ANALYSIS]

    def test_update_weights_with_failures(self):
        evolver = MetaPolicyEvolver()
        tracker = MetricsTracker()

        # Record failures for DEEP_ANALYSIS
        for _ in range(5):
            tracker.record_failure(
                TaskType.ANALYZE, ProfileType.DEEP_ANALYSIS
            )

        result = evolver.update_weights(tracker)

        # Failures should dampen the weight adjustment
        deep_weight = result[ProfileType.DEEP_ANALYSIS]
        assert deep_weight < 1.0  # Should be less than initial due to decay


class TestGetPreferenceScores:
    def test_get_preference_scores_returns_copy(self):
        evolver = MetaPolicyEvolver()
        scores = evolver.get_preference_scores()

        # Modify the returned dict
        scores[ProfileType.FAST_CODEGEN] = 999.0

        # Original should be unchanged
        original = evolver.get_preference_scores()
        assert original[ProfileType.FAST_CODEGEN] == 1.0

    def test_get_preference_scores_all_profiles(self):
        evolver = MetaPolicyEvolver()
        scores = evolver.get_preference_scores()

        assert len(scores) == 3
        assert ProfileType.FAST_CODEGEN in scores
        assert ProfileType.DEEP_ANALYSIS in scores
        assert ProfileType.PRECISE in scores


class TestDecayFactor:
    def test_decay_factor_value(self):
        assert DECAY_FACTOR == 0.95

    def test_weights_bounded_by_decay(self):
        evolver = MetaPolicyEvolver()
        tracker = MetricsTracker()

        # Record extreme success
        for _ in range(100):
            tracker.record_success(
                TaskType.IMPLEMENT, ProfileType.FAST_CODEGEN, 0.1
            )

        result = evolver.update_weights(tracker)

        # Weight should be bounded (max 2.0 before decay, then * DECAY_FACTOR)
        assert result[ProfileType.FAST_CODEGEN] <= 2.0 * DECAY_FACTOR
