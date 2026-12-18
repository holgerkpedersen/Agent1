"""Characterization tests for agent_core.context_management.

Covers CORRELATION_ID_CTX, CorrelationIdContext and copy_correlation_context.
"""

from __future__ import annotations

import contextvars

from agent_core.context_management import (
    CORRELATION_ID_CTX,
    CorrelationIdContext,
    copy_correlation_context,
)


class TestCorrelationIdCtx:
    def test_default_is_empty_string(self):
        assert CORRELATION_ID_CTX.get() == ""


class TestCorrelationIdContext:
    def test_sets_and_restores_id(self):
        with CorrelationIdContext("req-123") as cid:
            assert cid == "req-123"
            assert CORRELATION_ID_CTX.get() == "req-123"
        # Restored to default after exit
        assert CORRELATION_ID_CTX.get() == ""

    def test_generates_uuid_when_no_id_given(self):
        with CorrelationIdContext() as cid:
            # Should be a non-empty UUID string
            assert isinstance(cid, str)
            assert len(cid) > 0
            assert CORRELATION_ID_CTX.get() == cid

    def test_nested_contexts_restore_outer_value(self):
        with CorrelationIdContext("outer"):
            assert CORRELATION_ID_CTX.get() == "outer"
            with CorrelationIdContext("inner"):
                assert CORRELATION_ID_CTX.get() == "inner"
            assert CORRELATION_ID_CTX.get() == "outer"
        assert CORRELATION_ID_CTX.get() == ""

    def test_exception_does_not_suppress_and_restores(self):
        try:
            with CorrelationIdContext("boom"):
                raise ValueError("test error")
        except ValueError:
            pass
        else:
            raise AssertionError("exception should propagate")
        assert CORRELATION_ID_CTX.get() == ""

    def test_empty_string_id_generates_uuid(self):
        # Empty string is falsy -> should generate a UUID
        with CorrelationIdContext("") as cid:
            assert len(cid) > 0
            assert cid != ""


class TestCopyCorrelationContext:
    def test_returns_context_object(self):
        ctx = copy_correlation_context()
        assert isinstance(ctx, contextvars.Context)

    def test_run_propagates_correlation_id(self):
        results = []

        def worker():
            results.append(CORRELATION_ID_CTX.get())

        with CorrelationIdContext("propagated-id"):
            ctx = copy_correlation_context()
            ctx.run(worker)

        assert results == ["propagated-id"]
