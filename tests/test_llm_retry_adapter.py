"""Characterization tests for agent_core.llm.retry_adapter.

Pins the observable contract of RetryConfig, RateLimiter, and RetryAdapter:
- RetryConfig defaults and frozen behavior
- RateLimiter interval calculation and validation
- RetryAdapter exponential backoff with/without jitter
- RetryAdapter rate limiter integration
- RetryAdapter exception handling and retry exhaustion
"""

import pytest
from unittest.mock import Mock, patch
from agent_core.llm.retry_adapter import RetryConfig, RateLimiter, RetryAdapter


class TestRetryConfig:
    """Characterization tests for RetryConfig dataclass."""

    def test_default_values(self):
        config = RetryConfig()
        assert config.max_retries == 3
        assert config.base_delay == 1.0
        assert config.max_delay == 60.0
        assert config.backoff_factor == 2.0
        assert config.jitter is True
        assert config.retryable_exceptions == (Exception,)

    def test_custom_values(self):
        config = RetryConfig(
            max_retries=5,
            base_delay=0.5,
            max_delay=30.0,
            backoff_factor=3.0,
            jitter=False,
            retryable_exceptions=(ValueError, KeyError),
        )
        assert config.max_retries == 5
        assert config.base_delay == 0.5
        assert config.max_delay == 30.0
        assert config.backoff_factor == 3.0
        assert config.jitter is False
        assert config.retryable_exceptions == (ValueError, KeyError)

    def test_frozen_immutable(self):
        config = RetryConfig()
        with pytest.raises(AttributeError):
            config.max_retries = 10


class TestRateLimiter:
    """Characterization tests for RateLimiter."""

    def test_init_calculates_min_interval(self):
        limiter = RateLimiter(requests_per_second=10.0)
        assert limiter.min_interval == 0.1
        assert limiter._last_call_time == 0.0

    def test_init_rejects_zero_rps(self):
        with pytest.raises(ValueError, match="requests_per_second must be positive"):
            RateLimiter(requests_per_second=0.0)

    def test_init_rejects_negative_rps(self):
        with pytest.raises(ValueError, match="requests_per_second must be positive"):
            RateLimiter(requests_per_second=-5.0)

    @patch("agent_core.llm.retry_adapter.time.sleep")
    @patch("agent_core.llm.retry_adapter.time.monotonic")
    def test_wait_sleeps_when_interval_not_elapsed(self, mock_monotonic, mock_sleep):
        # wait() calls monotonic twice: once at start, once after sleep
        # First call at t=0.05 (elapsed = 0.05 - 0.0 = 0.05 < 0.1)
        # Should sleep for 0.1 - 0.05 = 0.05 seconds
        # Second monotonic call returns 0.1 (after sleep)
        mock_monotonic.side_effect = [0.05, 0.1]
        limiter = RateLimiter(requests_per_second=10.0)
        limiter._last_call_time = 0.0

        limiter.wait()

        # Should sleep for 0.05 seconds
        mock_sleep.assert_called_once_with(0.05)
        assert limiter._last_call_time == 0.1

    @patch("agent_core.llm.retry_adapter.time.sleep")
    @patch("agent_core.llm.retry_adapter.time.monotonic")
    def test_wait_no_sleep_when_interval_elapsed(self, mock_monotonic, mock_sleep):
        # wait() calls monotonic twice: once at start, once after (no sleep)
        # First call at t=0.2 (elapsed = 0.2 - 0.0 = 0.2 > 0.1)
        # Should not sleep since elapsed > min_interval
        mock_monotonic.side_effect = [0.2, 0.2]
        limiter = RateLimiter(requests_per_second=10.0)
        limiter._last_call_time = 0.0

        limiter.wait()

        # Should not sleep since elapsed > min_interval
        mock_sleep.assert_not_called()
        assert limiter._last_call_time == 0.2


class TestRetryAdapter:
    """Characterization tests for RetryAdapter."""

    def test_init_with_defaults(self):
        adapter = RetryAdapter()
        assert isinstance(adapter.config, RetryConfig)
        assert adapter.rate_limiter is None

    def test_init_with_custom_config(self):
        config = RetryConfig(max_retries=5)
        adapter = RetryAdapter(config=config)
        assert adapter.config is config

    def test_init_with_rate_limiter(self):
        limiter = RateLimiter(requests_per_second=10.0)
        adapter = RetryAdapter(rate_limiter=limiter)
        assert adapter.rate_limiter is limiter

    @patch("agent_core.llm.retry_adapter.time.sleep")
    def test_call_success_no_retry(self, mock_sleep):
        func = Mock(return_value="success")
        adapter = RetryAdapter()

        result = adapter.call(func, "arg1", kwarg1="value1")

        assert result == "success"
        func.assert_called_once_with("arg1", kwarg1="value1")
        mock_sleep.assert_not_called()

    @patch("agent_core.llm.retry_adapter.time.sleep")
    def test_call_success_after_retries(self, mock_sleep):
        # Fail twice, then succeed
        func = Mock(side_effect=[ValueError("fail1"), ValueError("fail2"), "success"])
        config = RetryConfig(max_retries=3, base_delay=1.0, jitter=False)
        adapter = RetryAdapter(config=config)

        result = adapter.call(func)

        assert result == "success"
        assert func.call_count == 3
        # Should sleep twice: after first and second failure
        assert mock_sleep.call_count == 2
        mock_sleep.assert_any_call(1.0)  # base_delay * (2^0)
        mock_sleep.assert_any_call(2.0)  # base_delay * (2^1)

    @patch("agent_core.llm.retry_adapter.time.sleep")
    def test_call_exhausts_retries_raises_last_exception(self, mock_sleep):
        func = Mock(side_effect=ValueError("persistent failure"))
        config = RetryConfig(max_retries=2, base_delay=0.5, jitter=False)
        adapter = RetryAdapter(config=config)

        with pytest.raises(ValueError, match="persistent failure"):
            adapter.call(func)

        assert func.call_count == 3  # initial + 2 retries
        assert mock_sleep.call_count == 2

    @patch("agent_core.llm.retry_adapter.time.sleep")
    def test_call_respects_retryable_exceptions(self, mock_sleep):
        func = Mock(side_effect=KeyError("not retryable"))
        config = RetryConfig(
            max_retries=3, retryable_exceptions=(ValueError,)  # KeyError not in tuple
        )
        adapter = RetryAdapter(config=config)

        with pytest.raises(KeyError):
            adapter.call(func)

        # Should not retry on non-retryable exception
        func.assert_called_once()
        mock_sleep.assert_not_called()

    @patch("agent_core.llm.retry_adapter.random.uniform")
    @patch("agent_core.llm.retry_adapter.time.sleep")
    def test_call_with_jitter(self, mock_sleep, mock_uniform):
        mock_uniform.return_value = 1.2  # jitter multiplier
        func = Mock(side_effect=[ValueError("fail"), "success"])
        config = RetryConfig(
            max_retries=1, base_delay=1.0, backoff_factor=2.0, jitter=True
        )
        adapter = RetryAdapter(config=config)

        result = adapter.call(func)

        assert result == "success"
        # delay = 1.0 * (2^0) = 1.0, then jittered by 1.2 -> 1.2
        mock_uniform.assert_called_once_with(0.5, 1.5)
        mock_sleep.assert_called_once_with(1.2)

    @patch("agent_core.llm.retry_adapter.time.sleep")
    def test_call_caps_delay_at_max_delay(self, mock_sleep):
        func = Mock(side_effect=[ValueError("fail1"), ValueError("fail2"), "success"])
        config = RetryConfig(
            max_retries=3,
            base_delay=10.0,
            backoff_factor=2.0,
            max_delay=15.0,
            jitter=False,
        )
        adapter = RetryAdapter(config=config)

        result = adapter.call(func)

        assert result == "success"
        # First delay: 10.0 * (2^0) = 10.0 (under cap)
        # Second delay: 10.0 * (2^1) = 20.0, capped to 15.0
        mock_sleep.assert_any_call(10.0)
        mock_sleep.assert_any_call(15.0)

    @patch("agent_core.llm.retry_adapter.time.sleep")
    def test_call_with_rate_limiter(self, mock_sleep):
        limiter = Mock(spec=RateLimiter)
        func = Mock(return_value="success")
        adapter = RetryAdapter(rate_limiter=limiter)

        result = adapter.call(func)

        assert result == "success"
        limiter.wait.assert_called_once()
        mock_sleep.assert_not_called()

    @patch("agent_core.llm.retry_adapter.time.sleep")
    def test_call_with_rate_limiter_and_retries(self, mock_sleep):
        limiter = Mock(spec=RateLimiter)
        func = Mock(side_effect=[ValueError("fail"), "success"])
        config = RetryConfig(max_retries=1, base_delay=0.5, jitter=False)
        adapter = RetryAdapter(config=config, rate_limiter=limiter)

        result = adapter.call(func)

        assert result == "success"
        # Rate limiter called once per attempt (2 attempts total)
        assert limiter.wait.call_count == 2
        mock_sleep.assert_called_once_with(0.5)
