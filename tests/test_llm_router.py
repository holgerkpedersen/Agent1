"""Characterization tests for agent_core.llm.router.

Covers SessionBudget, compute_cost_per_turn, and _session_budget singleton.
"""

from __future__ import annotations

import pytest

from agent_core.llm.router import (
    SessionBudget,
    _session_budget,
    compute_cost_per_turn,
)


class TestSessionBudget:
    def test_init_with_default_cap(self):
        budget = SessionBudget()
        assert budget.cap is None
        assert budget.total_cost == 0.0
        assert budget.total_tokens == 0

    def test_init_with_cap(self):
        budget = SessionBudget(cap=10.0)
        assert budget.cap == 10.0
        assert budget.total_cost == 0.0
        assert budget.total_tokens == 0

    def test_add_usage_increments_totals(self):
        budget = SessionBudget()
        budget.add_usage(cost=0.5, tokens=100)
        assert budget.total_cost == 0.5
        assert budget.total_tokens == 100

    def test_add_usage_multiple_times(self):
        budget = SessionBudget()
        budget.add_usage(cost=0.3, tokens=50)
        budget.add_usage(cost=0.7, tokens=150)
        assert budget.total_cost == pytest.approx(1.0)
        assert budget.total_tokens == 200

    def test_add_usage_ignores_negative_cost(self):
        budget = SessionBudget()
        budget.add_usage(cost=-1.0, tokens=100)
        # Negative cost should be clamped to 0
        assert budget.total_cost == 0.0
        assert budget.total_tokens == 100

    def test_add_usage_ignores_negative_tokens(self):
        budget = SessionBudget()
        budget.add_usage(cost=0.5, tokens=-50)
        # Negative tokens should be clamped to 0
        assert budget.total_cost == 0.5
        assert budget.total_tokens == 0

    def test_exceeded_returns_false_when_cap_is_none(self):
        budget = SessionBudget(cap=None)
        budget.add_usage(cost=1000.0, tokens=10000)
        # No cap means never exceeded
        assert budget.exceeded() is False

    def test_exceeded_returns_false_below_cap(self):
        budget = SessionBudget(cap=10.0)
        budget.add_usage(cost=5.0, tokens=100)
        assert budget.exceeded() is False

    def test_exceeded_returns_true_at_cap(self):
        budget = SessionBudget(cap=10.0)
        budget.add_usage(cost=10.0, tokens=100)
        assert budget.exceeded() is True

    def test_exceeded_returns_true_above_cap(self):
        budget = SessionBudget(cap=10.0)
        budget.add_usage(cost=15.0, tokens=100)
        assert budget.exceeded() is True


class TestSessionBudgetSingleton:
    def test_session_budget_exists(self):
        # The singleton should exist and be a SessionBudget instance
        assert isinstance(_session_budget, SessionBudget)

    def test_session_budget_has_default_cap_none(self):
        # Default singleton should have no cap (unlimited)
        assert _session_budget.cap is None


class TestComputeCostPerTurn:
    def test_compute_cost_with_valid_profile(self):
        class MockProfile:
            prompt_cost_per_1m = 2.0  # $2 per 1M prompt tokens
            completion_cost_per_1m = 3.0  # $3 per 1M completion tokens

        profile = MockProfile()
        cost = compute_cost_per_turn(
            prompt_tokens=500_000,
            completion_tokens=500_000,
            profile_metadata=profile,
        )
        # (500000 * 2.0 + 500000 * 3.0) / 1_000_000 = 2.5
        assert cost == pytest.approx(2.5)

    def test_compute_cost_with_zero_tokens(self):
        class MockProfile:
            prompt_cost_per_1m = 2.0
            completion_cost_per_1m = 3.0

        profile = MockProfile()
        cost = compute_cost_per_turn(
            prompt_tokens=0,
            completion_tokens=0,
            profile_metadata=profile,
        )
        assert cost == 0.0

    def test_compute_cost_with_missing_attributes(self):
        # Profile without cost attributes should return 0.0
        class MockProfile:
            pass

        profile = MockProfile()
        cost = compute_cost_per_turn(
            prompt_tokens=1000,
            completion_tokens=500,
            profile_metadata=profile,
        )
        assert cost == 0.0

    def test_compute_cost_with_none_values(self):
        class MockProfile:
            prompt_cost_per_1m = None
            completion_cost_per_1m = None

        profile = MockProfile()
        cost = compute_cost_per_turn(
            prompt_tokens=1000,
            completion_tokens=500,
            profile_metadata=profile,
        )
        # None should be treated as 0.0
        assert cost == 0.0

    def test_compute_cost_with_exception_returns_zero(self):
        # Profile that raises an exception when accessing attributes
        class BadProfile:
            @property
            def prompt_cost_per_1m(self):
                raise ValueError("Bad profile")

        profile = BadProfile()
        cost = compute_cost_per_turn(
            prompt_tokens=1000,
            completion_tokens=500,
            profile_metadata=profile,
        )
        # Should return 0.0 on exception (never raises)
        assert cost == 0.0

    def test_compute_cost_with_small_token_counts(self):
        class MockProfile:
            prompt_cost_per_1m = 10.0
            completion_cost_per_1m = 20.0

        profile = MockProfile()
        cost = compute_cost_per_turn(
            prompt_tokens=100,
            completion_tokens=50,
            profile_metadata=profile,
        )
        # (100 * 10.0 + 50 * 20.0) / 1_000_000 = 0.002
        assert cost == pytest.approx(0.002)
