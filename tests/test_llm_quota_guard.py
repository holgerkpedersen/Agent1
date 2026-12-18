"""Characterization tests for agent_core.llm.quota_guard.

Pins the observable contract of:
- _env_cooldown (environment override for cooldown)
- QuotaGuard class (tier exhaustion tracking with expiry)
- Module-level singleton functions (quota_guard, reset_quota_guard)
"""

from unittest.mock import patch, Mock
import json
import tempfile
import os
from agent_core.llm.quota_guard import (
    _env_cooldown,
    QuotaGuard,
    quota_guard,
    reset_quota_guard,
    DEFAULT_COOLDOWN_SECONDS,
    COOLDOWN_ENV_VAR,
    STATE_VERSION,
)


class TestEnvCooldown:
    """Characterization tests for _env_cooldown helper."""

    def test_env_cooldown_default(self):
        with patch.dict(os.environ, {}, clear=True):
            result = _env_cooldown()
            assert result == DEFAULT_COOLDOWN_SECONDS

    def test_env_cooldown_from_env(self):
        with patch.dict(os.environ, {COOLDOWN_ENV_VAR: "120.5"}):
            result = _env_cooldown()
            assert result == 120.5

    def test_env_cooldown_zero(self):
        with patch.dict(os.environ, {COOLDOWN_ENV_VAR: "0"}):
            result = _env_cooldown()
            assert result == 0.0

    def test_env_cooldown_negative_clamped_to_zero(self):
        with patch.dict(os.environ, {COOLDOWN_ENV_VAR: "-10"}):
            result = _env_cooldown()
            assert result == 0.0

    def test_env_cooldown_invalid_falls_back_to_default(self):
        with patch.dict(os.environ, {COOLDOWN_ENV_VAR: "not_a_number"}):
            result = _env_cooldown()
            assert result == DEFAULT_COOLDOWN_SECONDS


class TestQuotaGuard:
    """Characterization tests for QuotaGuard class."""

    def test_init_defaults(self):
        guard = QuotaGuard()
        assert guard._until == {}
        assert guard._cooldown is None
        assert guard._state_path is None

    def test_init_with_injected_clock(self):
        clock = Mock(return_value=100.0)
        guard = QuotaGuard(clock=clock)
        assert guard._clock is clock

    def test_init_with_fixed_cooldown(self):
        guard = QuotaGuard(cooldown=60.0)
        assert guard._cooldown == 60.0

    def test_is_exhausted_unknown_tier(self):
        guard = QuotaGuard()
        assert guard.is_exhausted("unknown-tier") is False

    def test_mark_exhausted_and_check(self):
        # mark_exhausted: clock() for deadline (call 1)
        # is_exhausted: clock() to compare (call 2)
        clock_values = [100.0, 100.0]
        clock = Mock(side_effect=clock_values)
        guard = QuotaGuard(clock=clock, cooldown=60.0)

        guard.mark_exhausted("tier1")
        assert guard.is_exhausted("tier1") is True

    def test_is_exhausted_after_cooldown_elapsed(self):
        # Mark at t=100 with 60s cooldown -> expires at t=160
        # Check at t=200 -> should be expired
        # mark_exhausted: clock() for deadline (call 1)
        # is_exhausted: clock() to compare (call 2), then _persist: clock() (call 3)
        clock_values = [100.0, 200.0, 200.0]
        clock = Mock(side_effect=clock_values)
        guard = QuotaGuard(clock=clock, cooldown=60.0)

        guard.mark_exhausted("tier1")
        assert guard.is_exhausted("tier1") is False

    def test_remaining_with_time_left(self):
        # Mark at t=100 with 60s cooldown -> expires at t=160
        # Check remaining at t=130 -> 30s left
        # mark_exhausted: clock() for deadline (call 1)
        # remaining: clock() to calculate left (call 2)
        clock_values = [100.0, 130.0]
        clock = Mock(side_effect=clock_values)
        guard = QuotaGuard(clock=clock, cooldown=60.0)

        guard.mark_exhausted("tier1")
        # At t=130, 30s left (until t=160)
        assert guard.remaining("tier1") == 30.0

    def test_remaining_after_expiry(self):
        # Mark at t=100 with 60s cooldown -> expires at t=160
        # Check remaining at t=200 -> should be expired (0.0)
        # mark_exhausted: clock() for deadline (call 1)
        # remaining: clock() to calculate left (call 2), then _persist: clock() (call 3)
        clock_values = [100.0, 200.0, 200.0]
        clock = Mock(side_effect=clock_values)
        guard = QuotaGuard(clock=clock, cooldown=60.0)

        guard.mark_exhausted("tier1")
        # At t=200, should be expired
        assert guard.remaining("tier1") == 0.0

    def test_mark_exhausted_with_retry_after(self):
        # mark_exhausted: clock() for deadline (call 1)
        # is_exhausted: clock() to compare (call 2)
        clock_values = [100.0, 100.0]
        clock = Mock(side_effect=clock_values)
        guard = QuotaGuard(clock=clock, cooldown=60.0)

        # retry_after overrides default cooldown
        guard.mark_exhausted("tier1", retry_after=30.0)
        assert guard.is_exhausted("tier1") is True

    def test_mark_exhausted_retry_after_zero_uses_default(self):
        # mark_exhausted: clock() for deadline (call 1)
        # is_exhausted: clock() to compare (call 2)
        clock_values = [100.0, 100.0]
        clock = Mock(side_effect=clock_values)
        guard = QuotaGuard(clock=clock, cooldown=60.0)

        # retry_after=0 should not override (not positive)
        guard.mark_exhausted("tier1", retry_after=0.0)
        assert guard.is_exhausted("tier1") is True

    def test_mark_exhausted_retry_after_invalid_uses_default(self):
        # mark_exhausted: clock() for deadline (call 1)
        # is_exhausted: clock() to compare (call 2)
        clock_values = [100.0, 100.0]
        clock = Mock(side_effect=clock_values)
        guard = QuotaGuard(clock=clock, cooldown=60.0)

        # Invalid retry_after should fall back to default
        guard.mark_exhausted("tier1", retry_after="invalid")
        assert guard.is_exhausted("tier1") is True

    def test_remaining_unknown_tier(self):
        guard = QuotaGuard()
        assert guard.remaining("unknown-tier") == 0.0

    def test_reset_specific_tier(self):
        # mark_exhausted: clock() for deadline (call 1)
        # reset: no clock call (just clears dict)
        # is_exhausted: clock() to compare (call 2)
        clock_values = [100.0, 100.0]
        clock = Mock(side_effect=clock_values)
        guard = QuotaGuard(clock=clock, cooldown=60.0)

        guard.mark_exhausted("tier1")
        guard.reset("tier1")
        assert guard.is_exhausted("tier1") is False

    def test_reset_all_tiers(self):
        # mark_exhausted tier1: clock() (call 1)
        # mark_exhausted tier2: clock() (call 2)
        # reset(): no clock call
        # is_exhausted tier1: clock() (call 3)
        # is_exhausted tier2: clock() (call 4)
        clock_values = [100.0, 100.0, 100.0, 100.0]
        clock = Mock(side_effect=clock_values)
        guard = QuotaGuard(clock=clock, cooldown=60.0)

        guard.mark_exhausted("tier1")
        guard.mark_exhausted("tier2")
        guard.reset()  # Reset all
        assert guard.is_exhausted("tier1") is False
        assert guard.is_exhausted("tier2") is False

    def test_multiple_tiers_independent(self):
        # mark_exhausted tier1: clock() (call 1)
        # is_exhausted tier1: clock() (call 2)
        # is_exhausted tier2: no clock call (unknown tier, returns early)
        clock_values = [100.0, 100.0]
        clock = Mock(side_effect=clock_values)
        guard = QuotaGuard(clock=clock, cooldown=60.0)

        guard.mark_exhausted("tier1")
        assert guard.is_exhausted("tier1") is True
        assert guard.is_exhausted("tier2") is False

    def test_cooldown_from_env_when_not_fixed(self):
        # mark_exhausted: clock() for deadline (call 1)
        # is_exhausted: clock() to compare (call 2)
        clock_values = [100.0, 100.0]
        clock = Mock(side_effect=clock_values)
        with patch.dict(os.environ, {COOLDOWN_ENV_VAR: "45"}):
            guard = QuotaGuard(clock=clock)  # No fixed cooldown
            guard.mark_exhausted("tier1")
            assert guard.is_exhausted("tier1") is True

    def test_persistence_with_state_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = os.path.join(tmpdir, "quota_state.json")
            clock_values = [100.0] * 10
            wall_values = [1000.0] * 10

            guard = QuotaGuard(
                clock=Mock(side_effect=clock_values),
                cooldown=60.0,
                state_path=lambda: state_file,
                wall_clock=Mock(side_effect=wall_values),
            )

            guard.mark_exhausted("tier1")

            # State file should exist
            assert os.path.exists(state_file)

            with open(state_file, "r") as f:
                data = json.load(f)

            assert data["version"] == STATE_VERSION
            assert "tier1" in data["tiers"]

    def test_load_from_persisted_state(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = os.path.join(tmpdir, "quota_state.json")

            # Create a state file with an active tier
            # Wall clock 1000 + 30s remaining = expires at wall 1030
            state_data = {
                "version": STATE_VERSION,
                "tiers": {"tier1": 1030.0},
                "updated": "2026-01-01T00:00:00",
            }
            with open(state_file, "w") as f:
                json.dump(state_data, f)

            # Current wall time is 1000, so tier1 has 30s left
            guard = QuotaGuard(
                clock=Mock(return_value=100.0),
                state_path=lambda: state_file,
                wall_clock=Mock(return_value=1000.0),
            )

            assert guard.is_exhausted("tier1") is True
            assert guard.remaining("tier1") == 30.0

    def test_load_from_persisted_state_expired(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = os.path.join(tmpdir, "quota_state.json")

            # Create a state file with an expired tier
            # Wall clock 1000 + (-10) = already expired
            state_data = {
                "version": STATE_VERSION,
                "tiers": {"tier1": 990.0},
                "updated": "2026-01-01T00:00:00",
            }
            with open(state_file, "w") as f:
                json.dump(state_data, f)

            guard = QuotaGuard(
                clock=Mock(return_value=100.0),
                state_path=lambda: state_file,
                wall_clock=Mock(return_value=1000.0),
            )

            # Expired tier should not be loaded
            assert guard.is_exhausted("tier1") is False

    def test_corrupt_state_file_no_crash(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = os.path.join(tmpdir, "quota_state.json")

            # Write invalid JSON
            with open(state_file, "w") as f:
                f.write("not valid json {{{")

            guard = QuotaGuard(
                clock=Mock(return_value=100.0),
                state_path=lambda: state_file,
            )

            # Should not crash, just ignore corrupt state
            assert guard.is_exhausted("tier1") is False


class TestSingletonFunctions:
    """Characterization tests for module-level singleton functions."""

    def teardown_method(self):
        """Reset singleton after each test."""
        reset_quota_guard()

    def test_quota_guard_returns_singleton(self):
        guard1 = quota_guard()
        guard2 = quota_guard()
        assert guard1 is guard2

    def test_reset_quota_guard_clears_state(self):
        guard = quota_guard()
        guard.mark_exhausted("test-tier")
        assert guard.is_exhausted("test-tier") is True

        reset_quota_guard()
        # After reset, the tier should be cleared
        # (Note: we're checking the same singleton instance)
        assert guard.is_exhausted("test-tier") is False
