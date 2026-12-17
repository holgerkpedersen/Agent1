"""Tests for agent_core.suppress_log — _suppress_and_log context manager."""

from __future__ import annotations

import logging

import pytest

from agent_core.suppress_log import _suppress_and_log


class TestSuppressAndLog:
    def test_no_exception_yields_normally(self) -> None:
        """When no exception occurs, the block runs and exits cleanly."""
        with _suppress_and_log("test label"):
            pass  # No exception — should not raise

    def test_exception_is_suppressed(self) -> None:
        """Exceptions inside the block are caught and do not propagate."""
        with _suppress_and_log("test label"):
            raise ValueError("should be suppressed")
        # If we reach here, the exception was suppressed

    def test_logs_warning_on_exception(self, caplog: pytest.LogCaptureFixture) -> None:
        """When an exception occurs, a warning is logged with the label."""
        with caplog.at_level(logging.WARNING):
            with _suppress_and_log("cleanup failed"):
                raise RuntimeError("disk error")

        # Check that the log contains the label and exception info
        assert len(caplog.records) == 1
        record = caplog.records[0]
        assert record.levelname == "WARNING"
        assert "cleanup failed" in record.message
        assert "RuntimeError" in record.message or "disk error" in record.message

    def test_block_return_value_not_accessible(self) -> None:
        """The context manager doesn't yield a value (Iterator[None])."""
        # This is more of a type-checking concern, but we verify it doesn't crash
        with _suppress_and_log("test"):
            x = 42  # Can do work inside the block
            assert x == 42

    def test_multiple_exceptions_all_suppressed(self) -> None:
        """Multiple sequential uses each suppress their own exceptions."""
        with _suppress_and_log("first"):
            raise ValueError("first error")

        with _suppress_and_log("second"):
            raise TypeError("second error")

        # Both should be suppressed without crashing
