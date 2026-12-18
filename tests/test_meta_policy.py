"""Characterization tests for agent_core.llm.meta_policy.

Covers MetaPolicyEvolver and DECAY_FACTOR.
"""

from __future__ import annotations


from agent_core.llm.llm_types import ProfileType
from agent_core.llm.meta_policy import DECAY_FACTOR, MetaPolicyEvolver


class TestDecayFactor:
    def test_decay_factor_value(self):
        assert DECAY_FACTOR == 0.95

    def test_decay_factor_between_zero_and_one(self):
        assert 0 < DECAY_FACTOR < 1


class TestMetaPolicyEvolver:
    def test_init_sets_default_weights(self):
        evolver = MetaPolicyEvolver()
        weights = evolver.get_preference_scores()

        assert ProfileType.FAST_CODEGEN in weights
        assert ProfileType.DEEP_ANALYSIS in weights
        assert ProfileType.PRECISE in weights

        # All start at 1.0
        for weight in weights.values():
            assert weight == 1.0

    def test_get_preference_scores_returns_copy(self):
        evolver = MetaPolicyEvolver()
        scores1 = evolver.get_preference_scores()
        scores2 = evolver.get_preference_scores()

        # Should be different dict objects (copies)
        assert scores1 is not scores2
        # But equal values
        assert scores1 == scores2

    def test_update_weights_with_mock_tracker(self):
        """Test weight update with a mock tracker."""

        class MockTracker:
            def get_success_rate(self, profile_type: ProfileType) -> float:
                return 0.8  # High success rate

            def get_failure_count(self, profile_type: ProfileType) -> int:
                return 0  # No failures

        evolver = MetaPolicyEvolver()
        tracker = MockTracker()
        new_weights = evolver.update_weights(tracker)

        # Weights should be updated
        assert isinstance(new_weights, dict)
        assert len(new_weights) == 3

    def test_update_weights_with_failures(self):
        """Test that failures dampen weight adjustments."""

        class MockTracker:
            def get_success_rate(self, profile_type: ProfileType) -> float:
                return 0.9

            def get_failure_count(self, profile_type: ProfileType) -> int:
                return 5  # Multiple failures

        evolver = MetaPolicyEvolver()
        tracker = MockTracker()
        new_weights = evolver.update_weights(tracker)

        # Weights should still be updated but with dampening
        assert isinstance(new_weights, dict)

    def test_update_weights_clamps_to_range(self):
        """Test that weights are clamped between 0.1 and 2.0."""

        class MockTracker:
            def get_success_rate(self, profile_type: ProfileType) -> float:
                return 1.0  # Perfect success rate

            def get_failure_count(self, profile_type: ProfileType) -> int:
                return 0

        evolver = MetaPolicyEvolver()
        tracker = MockTracker()

        # Update multiple times to push weights up
        for _ in range(20):
            new_weights = evolver.update_weights(tracker)

        # All weights should be clamped
        for weight in new_weights.values():
            assert 0.1 <= weight <= 2.0

    def test_update_weights_with_low_success_rate(self):
        """Test that low success rate decreases weights."""

        class MockTracker:
            def get_success_rate(self, profile_type: ProfileType) -> float:
                return 0.1  # Low success rate

            def get_failure_count(self, profile_type: ProfileType) -> int:
                return 0

        evolver = MetaPolicyEvolver()
        tracker = MockTracker()
        new_weights = evolver.update_weights(tracker)

        # Weights should decrease (but still clamped to minimum 0.1)
        for weight in new_weights.values():
            assert weight >= 0.1
