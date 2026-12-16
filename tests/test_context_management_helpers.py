"""Characterization tests for context_management.py helpers.

These tests document current behavior without asserting it is correct —
they are regression guards for future refactors.
"""

from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent_core.context_management import (
    CORRELATION_ID_CTX,
    CorrelationIdContext,
    copy_correlation_context,
)


# ---------------------------------------------------------------------------
# CorrelationIdContext
# ---------------------------------------------------------------------------
class TestCorrelationIdContext:
    def test_sets_and_restores_correlation_id(self):
        original = CORRELATION_ID_CTX.get()
        with CorrelationIdContext("test-123") as cid:
            assert cid == "test-123"
            assert CORRELATION_ID_CTX.get() == "test-123"

        # After exit, should be restored to original
        assert CORRELATION_ID_CTX.get() == original

    def test_generates_uuid_when_none_provided(self):
        with CorrelationIdContext() as cid:
            # Should be a valid UUID
            uuid.UUID(cid)  # Raises if invalid
            assert CORRELATION_ID_CTX.get() == cid

    def test_nested_contexts_restore_correctly(self):
        original = CORRELATION_ID_CTX.get()
        with CorrelationIdContext("outer"):
            assert CORRELATION_ID_CTX.get() == "outer"
            with CorrelationIdContext("inner"):
                assert CORRELATION_ID_CTX.get() == "inner"
            # After inner exits, should be back to outer
            assert CORRELATION_ID_CTX.get() == "outer"

        # After all exit, should be restored to original
        assert CORRELATION_ID_CTX.get() == original

    def test_exception_does_not_suppress(self):
        class TestError(Exception):
            pass

        with pytest.raises(TestError):
            with CorrelationIdContext("error-test"):
                raise TestError("test exception")

    def test_empty_string_generates_uuid(self):
        with CorrelationIdContext("") as cid:
            # Empty string should trigger UUID generation
            uuid.UUID(cid)  # Raises if invalid


# ---------------------------------------------------------------------------
# copy_correlation_context
# ---------------------------------------------------------------------------
class TestCopyCorrelationContext:
    def test_returns_context_object(self):
        import contextvars

        ctx = copy_correlation_context()
        assert isinstance(ctx, contextvars.Context)

    def test_captured_context_preserves_correlation_id(self):
        with CorrelationIdContext("captured-123"):
            ctx = copy_correlation_context()

            # Run in a new thread using the captured context
            result = {}

            def worker():
                result["cid"] = CORRELATION_ID_CTX.get()

            ctx.run(worker)
            assert result["cid"] == "captured-123"

    def test_thread_pool_with_captured_context(self):
        with CorrelationIdContext("pool-test"):
            ctx = copy_correlation_context()

            def worker():
                return CORRELATION_ID_CTX.get()

            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [executor.submit(ctx.run, worker) for _ in range(3)]
                results = [f.result() for f in futures]

            # All should see the captured correlation ID
            assert all(r == "pool-test" for r in results)


# ---------------------------------------------------------------------------
# CORRELATION_ID_CTX
# ---------------------------------------------------------------------------
class TestCorrelationIdContextVar:
    def test_default_is_empty_string(self):
        # Outside any context, should be empty string
        assert CORRELATION_ID_CTX.get() == ""

    def test_set_and_get_directly(self):
        token = CORRELATION_ID_CTX.set("direct-test")
        try:
            assert CORRELATION_ID_CTX.get() == "direct-test"
        finally:
            CORRELATION_ID_CTX.reset(token)

        # After reset, should be back to default
        assert CORRELATION_ID_CTX.get() == ""



