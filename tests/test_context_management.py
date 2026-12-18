"""Characterization tests for agent_core.context_management.

Covers CorrelationIdContext and copy_correlation_context.
"""

from __future__ import annotations

import contextvars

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
    def test_sets_and_resets_correlation_id(self):
        assert CORRELATION_ID_CTX.get() == ""
        with CorrelationIdContext("req-123") as cid:
            assert cid == "req-123"
            assert CORRELATION_ID_CTX.get() == "req-123"
        # After exit, should be restored to default
        assert CORRELATION_ID_CTX.get() == ""

    def test_auto_generates_uuid_when_none(self):
        with CorrelationIdContext() as cid:
            # Should be a non-empty string (UUID format)
            assert len(cid) > 0
            assert CORRELATION_ID_CTX.get() == cid

    def test_nested_contexts(self):
        with CorrelationIdContext("outer"):
            assert CORRELATION_ID_CTX.get() == "outer"
            with CorrelationIdContext("inner"):
                assert CORRELATION_ID_CTX.get() == "inner"
            # After inner exit, should restore to outer
            assert CORRELATION_ID_CTX.get() == "outer"
        # After outer exit, should be default
        assert CORRELATION_ID_CTX.get() == ""

    def test_exception_does_not_suppress(self):
        with pytest.raises(ValueError, match="test error"):
            with CorrelationIdContext("err-context"):
                raise ValueError("test error")
        # Context should still be cleaned up
        assert CORRELATION_ID_CTX.get() == ""


# ---------------------------------------------------------------------------
# copy_correlation_context
# ---------------------------------------------------------------------------
class TestCopyCorrelationContext:
    def test_returns_context_object(self):
        ctx = copy_correlation_context()
        assert isinstance(ctx, contextvars.Context)

    def test_captured_context_has_current_value(self):
        with CorrelationIdContext("captured-id"):
            ctx = copy_correlation_context()
            # Run a function in the captured context
            result = ctx.run(CORRELATION_ID_CTX.get)
            assert result == "captured-id"

    def test_empty_context_returns_default(self):
        ctx = copy_correlation_context()
        result = ctx.run(CORRELATION_ID_CTX.get)
        assert result == ""
