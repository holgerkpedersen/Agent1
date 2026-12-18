"""Characterization tests for agent_core.llm.meta_policy."""
from __future__ import annotations

import pytest

from agent_core.llm.meta_policy import MetaPolicyEvolver, DECAY_FACTOR
from agent_core.llm.metrics_tracker import MetricsTracker
from agent_core.llm.llm_types import ProfileType


class TestInit:
    """Characterization tests for MetaPolicyEvolver.__init__."""

    def test_initial_weights_all_one(self):
        evolver = MetaPolicyEvolver()
        scores = evolver.get_preference_scores()

        assert len(scores) == 3
        profiles = [
            ProfileType.FAST_CODEGEN,
            ProfileType.DEEP_ANALYSIS,
            ProfileType.PRECISE,
        ]
        for profile in profiles:
            assert scores[profile] == 1.0

    def test_weights_are_copies(self):
        evolver = MetaPolicyEvolver()
        scores = evolver.get_preference_scores()
        scores[ProfileType.FAST_CODEGEN] = 99.0

        # Original should be unchanged
        assert evolver.get_preference_scores()[ProfileType.FAST_CODEGEN] == 1.0


class TestUpdateWeights:
    """Characterization tests for update_weights method."""

    def test_no_data_applies_decay_only(self):
        """With no metrics data, success_rate=0.5 -> adjustment=0."""
        evolver = MetaPolicyEvolver()
        tracker = MetricsTracker()

        result = evolver.update_weights(tracker)

        # No successes or failures recorded, so get_success_rate returns 0.5
        # adjustment = (0.5 - 0.5) * 0.2 = 0
        # Since adjustment == 0, the if block doesn't execute
        # Weights should remain unchanged at 1.0
        for profile in result:
            assert result[profile] == 1.0

    def test_all_successes_increases_weight(self):
        """High success rate (1.0) -> positive adjustment -> weight increases."""
        evolver = MetaPolicyEvolver()
        tracker = MetricsTracker()

        # Record 3 successes for FAST_CODEGEN with fast latency
        tracker.record_success(
            ProfileType.FAST_CODEGEN, ProfileType.FAST_CODEGEN, 0.5
        )
        tracker.record_success(
            ProfileType.FAST_CODEGEN, ProfileType.FAST_CODEGEN, 0.5
        )
        tracker.record_success(
            ProfileType.FAST_CODEGEN, ProfileType.FAST_CODEGEN, 0.5
        )

        result = evolver.update_weights(tracker)

        # success_rate = 1.0, adjustment = (1.0 - 0.5) * 0.2 = 0.1
        # new_weight = max(0.1, min(1.0 + 0.1, 2.0)) = 1.1
        # final = 1.1 * 0.95 = 1.045
        assert result[ProfileType.FAST_CODEGEN] == pytest.approx(1.045, abs=0.001)

    def test_all_failures_decreases_weight(self):
        """Low success rate (0.0) -> negative adjustment -> weight decreases."""
        evolver = MetaPolicyEvolver()
        tracker = MetricsTracker()

        # Record 3 failures for DEEP_ANALYSIS
        tracker.record_failure(
            ProfileType.DEEP_ANALYSIS, ProfileType.DEEP_ANALYSIS
        )
        tracker.record_failure(
            ProfileType.DEEP_ANALYSIS, ProfileType.DEEP_ANALYSIS
        )
        tracker.record_failure(
            ProfileType.DEEP_ANALYSIS, ProfileType.DEEP_ANALYSIS
        )

        result = evolver.update_weights(tracker)

        # success_rate = 0.0, adjustment = (0.0 - 0.5) * 0.2 = -0.1
        # failure_count = 3, so decay applies: adjustment *= 0.95^3 ≈ 0.857
        # adjusted = -0.1 * 0.857 ≈ -0.0857
        # new_weight = max(0.1, min(1.0 - 0.0857, 2.0)) ≈ 0.9143
        # final = 0.9143 * 0.95 ≈ 0.8686
        base_adj = (0.0 - 0.5) * 0.2 * DECAY_FACTOR**3
        expected = max(0.1, min(1.0 + base_adj, 2.0)) * DECAY_FACTOR
        assert result[ProfileType.DEEP_ANALYSIS] == pytest.approx(expected, abs=0.001)

    def test_mixed_success_failure(self):
        """Mixed results -> moderate adjustment."""
        evolver = MetaPolicyEvolver()
        tracker = MetricsTracker()

        # 2 successes, 1 failure for PRECISE
        tracker.record_success(ProfileType.PRECISE, ProfileType.PRECISE, 1.0)
        tracker.record_success(ProfileType.PRECISE, ProfileType.PRECISE, 1.0)
        tracker.record_failure(ProfileType.PRECISE, ProfileType.PRECISE)

        result = evolver.update_weights(tracker)

        # success_rate = 2/3 ≈ 0.667, adjustment = (0.667 - 0.5) * 0.2 ≈ 0.0333
        # failure_count = 1, decay: adjustment *= 0.95^1 = 0.0317
        # new_weight = max(0.1, min(1.0 + 0.0317, 2.0)) ≈ 1.0317
        # final = 1.0317 * 0.95 ≈ 0.980
        success_rate = 2 / 3
        adjustment = (success_rate - 0.5) * 0.2 * DECAY_FACTOR**1
        expected = max(0.1, min(1.0 + adjustment, 2.0)) * DECAY_FACTOR
        assert result[ProfileType.PRECISE] == pytest.approx(expected, abs=0.001)

    def test_weight_capped_at_two(self):
        """Weight should not exceed 2.0 even with many successes."""
        evolver = MetaPolicyEvolver()
        tracker = MetricsTracker()

        # Record many successes to push weight high
        for _ in range(20):
            tracker.record_success(
                ProfileType.FAST_CODEGEN, ProfileType.FAST_CODEGEN, 0.1
            )

        result = evolver.update_weights(tracker)

        # Should be capped at 2.0 before decay
        assert result[ProfileType.FAST_CODEGEN] <= 2.0

    def test_weight_floored_at_one_tenth(self):
        """Weight should not go below 0.1 even with many failures."""
        evolver = MetaPolicyEvolver()
        tracker = MetricsTracker()

        # Record many failures to push weight low
        for _ in range(20):
            tracker.record_failure(
                ProfileType.DEEP_ANALYSIS, ProfileType.DEEP_ANALYSIS
            )

        result = evolver.update_weights(tracker)

        # Should be floored at 0.1 before decay
        assert result[ProfileType.DEEP_ANALYSIS] >= 0.1 * DECAY_FACTOR

    def test_returns_copy_of_weights(self):
        """Returned dict should be a copy, not the internal state."""
        evolver = MetaPolicyEvolver()
        tracker = MetricsTracker()

        result = evolver.update_weights(tracker)
        result[ProfileType.FAST_CODEGEN] = 99.0

        # Internal state should be unchanged
        assert evolver.get_preference_scores()[ProfileType.FAST_CODEGEN] != 99.0


class TestGetPreferenceScores:
    """Characterization tests for get_preference_scores method."""

    def test_returns_all_profiles(self):
        evolver = MetaPolicyEvolver()
        scores = evolver.get_preference_scores()

        assert ProfileType.FAST_CODEGEN in scores
        assert ProfileType.DEEP_ANALYSIS in scores
        assert ProfileType.PRECISE in scores

    def test_reflects_updates(self):
        evolver = MetaPolicyEvolver()
        tracker = MetricsTracker()

        # Record some successes
        tracker.record_success(
            ProfileType.FAST_CODEGEN, ProfileType.FAST_CODEGEN, 0.5
        )
        evolver.update_weights(tracker)

        scores = evolver.get_preference_scores()

        # FAST_CODEGEN should have changed from initial 1.0
        assert scores[ProfileType.FAST_CODEGEN] != 1.0
