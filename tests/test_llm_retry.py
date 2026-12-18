"""Characterization tests for agent_core.llm.retry."""

from __future__ import annotations

import pytest
from agent_core.llm.retry import (
    RetryPolicy,
    TransientHTTPError,
    TRANSIENT_HTTP_STATUSES,
)


class TestTransientHTTPStatuses:
    def test_contains_rate_limit(self):
        assert 429 in TRANSIENT_HTTP_STATUSES

    def test_contains_server_errors(self):
        assert 500 in TRANSIENT_HTTP_STATUSES
        assert 502 in TRANSIENT_HTTP_STATUSES
        assert 503 in TRANSIENT_HTTP_STATUSES
        assert 504 in TRANSIENT_HTTP_STATUSES

    def test_does_not_contain_client_errors(self):
        assert 400 not in TRANSIENT_HTTP_STATUSES
        assert 401 not in TRANSIENT_HTTP_STATUSES
        assert 403 not in TRANSIENT_HTTP_STATUSES
        assert 404 not in TRANSIENT_HTTP_STATUSES


class TestTransientHTTPError:
    def test_stores_status_and_detail(self):
        err = TransientHTTPError(503, "Service Unavailable")

        assert err.status == 503
        assert err.detail == "Service Unavailable"

    def test_message_format(self):
        err = TransientHTTPError(429, "Rate limited")

        assert str(err) == "HTTP Error 429: Rate limited"

    def test_is_runtime_error_subclass(self):
        err = TransientHTTPError(500, "Internal Server Error")

        assert isinstance(err, RuntimeError)


class TestRetryPolicyInit:
    def test_defaults(self):
        policy = RetryPolicy()

        assert policy.max_retries == 3
        assert policy.base_delay == 1.0
        assert TimeoutError in policy.retryable_errors
        assert ConnectionResetError in policy.retryable_errors
        assert TransientHTTPError in policy.retryable_errors

    def test_custom_params(self):
        policy = RetryPolicy(max_retries=5, base_delay=0.5)

        assert policy.max_retries == 5
        assert policy.base_delay == 0.5


class TestRetryPolicyExecuteWithRetry:
    @pytest.mark.asyncio
    async def test_success_on_first_attempt(self):
        policy = RetryPolicy(max_retries=3, base_delay=0.01)

        async def succeed():
            return "ok"

        result = await policy.execute_with_retry(succeed)

        assert result == "ok"

    @pytest.mark.asyncio
    async def test_success_after_transient_failures(self):
        policy = RetryPolicy(max_retries=3, base_delay=0.01)
        call_count = 0

        async def fail_twice():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ConnectionResetError("reset")
            return "recovered"

        result = await policy.execute_with_retry(fail_twice)

        assert result == "recovered"
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_raises_after_max_retries_exhausted(self):
        policy = RetryPolicy(max_retries=2, base_delay=0.01)

        async def always_fail():
            raise TimeoutError("timed out")

        with pytest.raises(TimeoutError, match="timed out"):
            await policy.execute_with_retry(always_fail)

    @pytest.mark.asyncio
    async def test_non_retryable_error_raises_immediately(self):
        policy = RetryPolicy(max_retries=5, base_delay=0.01)
        call_count = 0

        async def raise_value_error():
            nonlocal call_count
            call_count += 1
            raise ValueError("not retryable")

        with pytest.raises(ValueError, match="not retryable"):
            await policy.execute_with_retry(raise_value_error)

        # Should only be called once (no retries for non-retryable)
        assert call_count == 1

    @pytest.mark.asyncio
    async def test_on_retry_callback_called(self):
        policy = RetryPolicy(max_retries=3, base_delay=0.01)
        retry_calls: list[tuple[int, str, float]] = []

        async def fail_once():
            if len(retry_calls) == 0:
                raise ConnectionResetError("reset")
            return "ok"

        def on_retry(attempt: int, error_msg: str, wait_time: float):
            retry_calls.append((attempt, error_msg, wait_time))

        result = await policy.execute_with_retry(
            fail_once, on_retry=on_retry
        )

        assert result == "ok"
        assert len(retry_calls) == 1
        assert retry_calls[0][0] == 1  # attempt number
        assert "reset" in retry_calls[0][1]
        assert retry_calls[0][2] > 0  # wait time

    @pytest.mark.asyncio
    async def test_exponential_backoff_delays(self):
        policy = RetryPolicy(max_retries=3, base_delay=0.01)
        wait_times: list[float] = []

        async def always_fail():
            raise TimeoutError("timeout")

        def on_retry(attempt: int, error_msg: str, wait_time: float):
            wait_times.append(wait_time)

        with pytest.raises(TimeoutError):
            await policy.execute_with_retry(
                always_fail, on_retry=on_retry
            )

        # Should have 2 retries (attempt 0 and 1), not the last attempt
        assert len(wait_times) == 2
        # Exponential: base_delay * 2^0 = 0.01, base_delay * 2^1 = 0.02
        assert wait_times[0] == pytest.approx(0.01)
        assert wait_times[1] == pytest.approx(0.02)

    @pytest.mark.asyncio
    async def test_transient_http_error_is_retryable(self):
        policy = RetryPolicy(max_retries=3, base_delay=0.01)
        call_count = 0

        async def fail_with_transient():
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise TransientHTTPError(503, "unavailable")
            return "recovered"

        result = await policy.execute_with_retry(fail_with_transient)

        assert result == "recovered"
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_passes_args_and_kwargs(self):
        policy = RetryPolicy(max_retries=1, base_delay=0.01)

        async def add(a, b, *, scale=1):
            return (a + b) * scale

        result = await policy.execute_with_retry(add, 2, 3, scale=10)

        assert result == 50


class TestRetryPolicyEdgeCases:
    """Cover the RuntimeError fallback on line 94."""

    @pytest.mark.asyncio
    async def test_max_retries_zero_raises_runtime_error(self):
        """When max_retries=0, the loop never executes and last_error is None."""
        policy = RetryPolicy(max_retries=0, base_delay=0.01)

        async def always_fail():
            raise TimeoutError("should not reach here")

        with pytest.raises(RuntimeError, match="all retries exhausted"):
            await policy.execute_with_retry(always_fail)
