"""Characterization tests for agent_core.llm.router."""

from __future__ import annotations

import pytest
from agent_core.llm.router import SessionBudget, compute_cost_per_turn


class TestSessionBudgetInit:
    def test_initial_state_unlimited(self):
        budget = SessionBudget()
        assert budget.cap is None
        assert budget.total_cost == 0.0
        assert budget.total_tokens == 0

    def test_initial_state_with_cap(self):
        budget = SessionBudget(cap=10.0)
        assert budget.cap == 10.0
        assert budget.total_cost == 0.0


class TestAddUsage:
    def test_add_usage_accumulates(self):
        budget = SessionBudget()
        budget.add_usage(cost=0.5, tokens=100)
        budget.add_usage(cost=0.3, tokens=50)

        assert budget.total_cost == pytest.approx(0.8)
        assert budget.total_tokens == 150

    def test_add_usage_ignores_negative_values(self):
        budget = SessionBudget()
        budget.add_usage(cost=-1.0, tokens=-50)

        # Negative values should be clamped to 0
        assert budget.total_cost == 0.0
        assert budget.total_tokens == 0


class TestExceeded:
    def test_exceeded_no_cap(self):
        budget = SessionBudget()
        budget.add_usage(cost=1000.0, tokens=999999)

        # No cap means never exceeded
        assert not budget.exceeded()

    def test_exceeded_below_cap(self):
        budget = SessionBudget(cap=10.0)
        budget.add_usage(cost=5.0, tokens=100)

        assert not budget.exceeded()

    def test_exceeded_at_cap(self):
        budget = SessionBudget(cap=10.0)
        budget.add_usage(cost=10.0, tokens=100)

        # At cap should be exceeded (>= comparison)
        assert budget.exceeded()

    def test_exceeded_above_cap(self):
        budget = SessionBudget(cap=10.0)
        budget.add_usage(cost=15.0, tokens=100)

        assert budget.exceeded()


class TestComputeCostPerTurn:
    def test_compute_cost_normal_case(self):
        class MockProfile:
            prompt_cost_per_1m = 2.0
            completion_cost_per_1m = 3.0

        profile = MockProfile()
        cost = compute_cost_per_turn(500, 300, profile)

        # (500 * 2.0 + 300 * 3.0) / 1_000_000 = 1900 / 1_000_000 = 0.0019
        assert cost == pytest.approx(0.0019)

    def test_compute_cost_zero_tokens(self):
        class MockProfile:
            prompt_cost_per_1m = 2.0
            completion_cost_per_1m = 3.0

        profile = MockProfile()
        cost = compute_cost_per_turn(0, 0, profile)

        assert cost == 0.0

    def test_compute_cost_missing_attributes(self):
        class MockProfile:
            pass  # No cost attributes

        profile = MockProfile()
        cost = compute_cost_per_turn(500, 300, profile)

        # Missing attributes default to 0.0
        assert cost == 0.0

    def test_compute_cost_none_values(self):
        class MockProfile:
            prompt_cost_per_1m = None
            completion_cost_per_1m = None

        profile = MockProfile()
        cost = compute_cost_per_turn(500, 300, profile)

        # None values are converted to 0.0
        assert cost == 0.0

    def test_compute_cost_exception_handling(self):
        class BadProfile:
            @property
            def prompt_cost_per_1m(self):
                raise ValueError("Bad data")

        profile = BadProfile()
        cost = compute_cost_per_turn(500, 300, profile)

        # Should return 0.0 on exception (never raises)
        assert cost == 0.0
