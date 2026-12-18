"""Characterization tests for agent_core.llm.router.

Pins the observable contract of:
- SessionBudget class (cost/token tracking with optional cap)
- compute_cost_per_turn function (USD cost estimation from tokens and profile)
- Module-level singleton _session_budget
"""

from unittest.mock import Mock
from agent_core.llm.router import (
    SessionBudget,
    compute_cost_per_turn,
    _session_budget,
)


class TestSessionBudget:
    """Characterization tests for SessionBudget class."""

    def test_init_defaults(self):
        budget = SessionBudget()
        assert budget.cap is None
        assert budget.total_cost == 0.0
        assert budget.total_tokens == 0

    def test_init_with_cap(self):
        budget = SessionBudget(cap=10.0)
        assert budget.cap == 10.0

    def test_add_usage_accumulates(self):
        budget = SessionBudget()
        budget.add_usage(cost=0.5, tokens=100)
        budget.add_usage(cost=0.3, tokens=50)

        assert budget.total_cost == 0.8
        assert budget.total_tokens == 150

    def test_add_usage_negative_cost_clamped_to_zero(self):
        budget = SessionBudget()
        budget.add_usage(cost=-1.0, tokens=100)

        # Negative cost should be clamped to 0
        assert budget.total_cost == 0.0
        assert budget.total_tokens == 100

    def test_add_usage_negative_tokens_clamped_to_zero(self):
        budget = SessionBudget()
        budget.add_usage(cost=0.5, tokens=-50)

        # Negative tokens should be clamped to 0
        assert budget.total_cost == 0.5
        assert budget.total_tokens == 0

    def test_exceeded_no_cap(self):
        budget = SessionBudget()  # cap=None means unlimited
        budget.add_usage(cost=1000.0, tokens=1000)

        # With no cap, never exceeded
        assert budget.exceeded() is False

    def test_exceeded_with_cap_not_reached(self):
        budget = SessionBudget(cap=10.0)
        budget.add_usage(cost=5.0, tokens=100)

        assert budget.exceeded() is False

    def test_exceeded_with_cap_reached(self):
        budget = SessionBudget(cap=10.0)
        budget.add_usage(cost=10.0, tokens=100)

        # Exactly at cap should be exceeded (>=)
        assert budget.exceeded() is True

    def test_exceeded_with_cap_exceeded(self):
        budget = SessionBudget(cap=10.0)
        budget.add_usage(cost=15.0, tokens=100)

        # Over cap should be exceeded
        assert budget.exceeded() is True


class TestComputeCostPerTurn:
    """Characterization tests for compute_cost_per_turn function."""

    def test_compute_cost_normal(self):
        profile = Mock()
        profile.prompt_cost_per_1m = 2.0  # $2 per 1M prompt tokens
        profile.completion_cost_per_1m = 3.0  # $3 per 1M completion tokens

        # 500 prompt tokens, 200 completion tokens
        cost = compute_cost_per_turn(500, 200, profile)

        # (500 * 2 + 200 * 3) / 1_000_000 = (1000 + 600) / 1_000_000 = 0.0016
        assert cost == 0.0016

    def test_compute_cost_zero_tokens(self):
        profile = Mock()
        profile.prompt_cost_per_1m = 2.0
        profile.completion_cost_per_1m = 3.0

        cost = compute_cost_per_turn(0, 0, profile)
        assert cost == 0.0

    def test_compute_cost_missing_attributes(self):
        # Profile without cost attributes should return 0
        profile = Mock(spec=[])  # No attributes

        cost = compute_cost_per_turn(500, 200, profile)
        assert cost == 0.0

    def test_compute_cost_none_values(self):
        profile = Mock()
        profile.prompt_cost_per_1m = None
        profile.completion_cost_per_1m = None

        # None values should be treated as 0
        cost = compute_cost_per_turn(500, 200, profile)
        assert cost == 0.0

    def test_compute_cost_exception_returns_zero(self):
        # Profile that raises an exception when accessing attributes
        class BadProfile:
            @property
            def prompt_cost_per_1m(self):
                raise ValueError("bad data")

        profile = BadProfile()

        # Should not crash, returns 0
        cost = compute_cost_per_turn(500, 200, profile)
        assert cost == 0.0


class TestModuleSingleton:
    """Characterization tests for module-level singleton."""

    def test_session_budget_is_instance(self):
        assert isinstance(_session_budget, SessionBudget)

    def test_session_budget_default_unlimited(self):
        # The module-level singleton should have no cap by default
        assert _session_budget.cap is None
