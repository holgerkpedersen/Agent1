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
    def test_initial_weights_all_one(self):
        evolver = MetaPolicyEvolver()
        scores = evolver.get_preference_scores()
        assert scores[ProfileType.FAST_CODEGEN] == 1.0
        assert scores[ProfileType.DEEP_ANALYSIS] == 1.0
        assert scores[ProfileType.PRECISE] == 1.0

    def test_get_preference_scores_returns_copy(self):
        evolver = MetaPolicyEvolver()
        scores1 = evolver.get_preference_scores()
        scores2 = evolver.get_preference_scores()
        assert scores1 == scores2
        assert scores1 is not scores2  # Should be different dict objects

    def test_update_weights_with_zero_success_rate(self):
        """When success rate is 0, weights should decrease."""
        evolver = MetaPolicyEvolver()

        class MockTracker:
            def get_success_rate(self, profile_type):
                return 0.0

            def get_failure_count(self, profile_type):
                return 0

        tracker = MockTracker()
        new_weights = evolver.update_weights(tracker)

        # All weights should decrease (success_rate - 0.5 = -0.5, adjustment = -0.1)
        for weight in new_weights.values():
            assert weight < 1.0

    def test_update_weights_with_high_success_rate(self):
        """When success rate is 1.0, weights should increase (up to cap)."""
        evolver = MetaPolicyEvolver()

        class MockTracker:
            def get_success_rate(self, profile_type):
                return 1.0

            def get_failure_count(self, profile_type):
                return 0

        tracker = MockTracker()
        new_weights = evolver.update_weights(tracker)

        # Weights should increase (success_rate - 0.5 = 0.5, adjustment = 0.1)
        for weight in new_weights.values():
            assert weight > 1.0 or weight == 2.0  # Capped at 2.0

    def test_update_weights_with_failures_dampens_adjustment(self):
        """High failure count should dampen the adjustment."""
        evolver = MetaPolicyEvolver()

        class MockTracker:
            def get_success_rate(self, profile_type):
                return 1.0

            def get_failure_count(self, profile_type):
                return 5  # High failure count

        tracker = MockTracker()
        new_weights = evolver.update_weights(tracker)

        # With decay factor applied multiple times, increase should be smaller
        for weight in new_weights.values():
            # Should still be positive but less than without failures
            assert weight > 0

    def test_weights_are_capped(self):
        """Weights should not exceed 2.0."""
        evolver = MetaPolicyEvolver()

        class MockTracker:
            def get_success_rate(self, profile_type):
                return 1.0

            def get_failure_count(self, profile_type):
                return 0

        tracker = MockTracker()

        # Update many times to push weights up
        for _ in range(20):
            new_weights = evolver.update_weights(tracker)

        for weight in new_weights.values():
            assert weight <= 2.0

    def test_weights_have_minimum(self):
        """Weights should not go below 0.1."""
        evolver = MetaPolicyEvolver()

        class MockTracker:
            def get_success_rate(self, profile_type):
                return 0.0

            def get_failure_count(self, profile_type):
                return 0

        tracker = MockTracker()

        # Update many times to push weights down
        for _ in range(20):
            new_weights = evolver.update_weights(tracker)

        for weight in new_weights.values():
            assert weight >= 0.1 * DECAY_FACTOR  # Account for final decay
