"""Characterization tests for agent_core.llm.router."""

from __future__ import annotations

import pytest
from agent_core.llm.router import (
    SessionBudget,
    compute_cost_per_turn,
    _session_budget,
)


class TestSessionBudget:
    def test_initial_state(self):
        budget = SessionBudget()

        assert budget.total_cost == 0.0
        assert budget.total_tokens == 0
        assert budget.cap is None

    def test_initial_state_with_cap(self):
        budget = SessionBudget(cap=1.50)

        assert budget.cap == 1.50
        assert budget.total_cost == 0.0

    def test_add_usage_accumulates(self):
        budget = SessionBudget()

        budget.add_usage(cost=0.01, tokens=100)
        budget.add_usage(cost=0.02, tokens=200)

        assert budget.total_cost == pytest.approx(0.03)
        assert budget.total_tokens == 300

    def test_add_usage_ignores_negative_cost(self):
        budget = SessionBudget()

        budget.add_usage(cost=-0.5, tokens=100)

        assert budget.total_cost == 0.0
        assert budget.total_tokens == 100

    def test_add_usage_ignores_negative_tokens(self):
        budget = SessionBudget()

        budget.add_usage(cost=0.01, tokens=-50)

        assert budget.total_cost == pytest.approx(0.01)
        assert budget.total_tokens == 0

    def test_exceeded_no_cap(self):
        budget = SessionBudget(cap=None)

        budget.add_usage(cost=999.0, tokens=999999)

        assert budget.exceeded() is False

    def test_exceeded_under_cap(self):
        budget = SessionBudget(cap=1.0)

        budget.add_usage(cost=0.5, tokens=100)

        assert budget.exceeded() is False

    def test_exceeded_at_cap(self):
        budget = SessionBudget(cap=1.0)

        budget.add_usage(cost=1.0, tokens=100)

        assert budget.exceeded() is True

    def test_exceeded_over_cap(self):
        budget = SessionBudget(cap=1.0)

        budget.add_usage(cost=2.0, tokens=100)

        assert budget.exceeded() is True


class TestComputeCostPerTurn:
    def test_zero_tokens(self):
        class MockProfile:
            prompt_cost_per_1m = 1.0
            completion_cost_per_1m = 2.0

        result = compute_cost_per_turn(0, 0, MockProfile())

        assert result == 0.0

    def test_prompt_only(self):
        class MockProfile:
            prompt_cost_per_1m = 1.0
            completion_cost_per_1m = 2.0

        # 1000 tokens * $1.0/1M = $0.001
        result = compute_cost_per_turn(1000, 0, MockProfile())

        assert result == pytest.approx(0.001)

    def test_completion_only(self):
        class MockProfile:
            prompt_cost_per_1m = 1.0
            completion_cost_per_1m = 2.0

        # 500 tokens * $2.0/1M = $0.001
        result = compute_cost_per_turn(0, 500, MockProfile())

        assert result == pytest.approx(0.001)

    def test_both_tokens(self):
        class MockProfile:
            prompt_cost_per_1m = 3.0
            completion_cost_per_1m = 15.0

        # (1000*3 + 2000*15) / 1M = (3000 + 30000) / 1M = 0.033
        result = compute_cost_per_turn(1000, 2000, MockProfile())

        assert result == pytest.approx(0.033)

    def test_missing_cost_attributes(self):
        class MockProfile:
            pass

        result = compute_cost_per_turn(1000, 500, MockProfile())

        assert result == 0.0

    def test_none_cost_attributes(self):
        class MockProfile:
            prompt_cost_per_1m = None
            completion_cost_per_1m = None

        result = compute_cost_per_turn(1000, 500, MockProfile())

        assert result == 0.0


class TestSessionBudgetSingleton:
    def test_singleton_exists(self):
        assert _session_budget is not None
        assert isinstance(_session_budget, SessionBudget)

    def test_singleton_starts_unlimited(self):
        # The module-level singleton should start with cap=None
        assert _session_budget.cap is None


class TestComputeCostPerTurnExceptionPath:
    """Cover the except branch (lines 77-79) of compute_cost_per_turn."""

    def test_exception_during_computation_returns_zero(self):
        class ExplodingProfile:
            @property
            def prompt_cost_per_1m(self):
                raise RuntimeError("boom")

        result = compute_cost_per_turn(1000, 500, ExplodingProfile())
        assert result == 0.0
