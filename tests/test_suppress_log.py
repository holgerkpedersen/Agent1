"""Characterization tests for agent_core.suppress_log.

Covers the _suppress_and_log context manager: it must swallow exceptions,
log them with the given label, and not propagate.
"""

from __future__ import annotations

import logging


from agent_core.suppress_log import _suppress_and_log


class TestSuppressAndLog:
    def test_no_exception_yields_normally(self):
        """Block runs without error; context manager exits cleanly."""
        with _suppress_and_log("test_label"):
            pass  # no exception

    def test_exception_is_swallowed(self, caplog):
        """Exception inside the block is caught and logged, not raised."""
        with caplog.at_level(logging.WARNING):
            with _suppress_and_log("my_label"):
                raise ValueError("boom")
        # The exception should NOT propagate; we reach here only if swallowed.

    def test_exception_message_is_logged(self, caplog):
        """The label and traceback appear in the log output."""
        with caplog.at_level(logging.WARNING):
            with _suppress_and_log("operation_failed"):
                raise RuntimeError("disk full")
        # Check that the label appears in at least one log record
        assert any("operation_failed" in rec.message for rec in caplog.records)

    def test_multiple_sequential_uses(self, caplog):
        """Context manager can be reused; each invocation is independent."""
        with caplog.at_level(logging.WARNING):
            with _suppress_and_log("first"):
                raise ValueError("e1")
            with _suppress_and_log("second"):
                pass  # no error this time

        labels = [rec.message for rec in caplog.records]
        assert any("first" in msg for msg in labels)
        # 'second' should NOT appear because no exception was raised
        assert not any("second" in msg for msg in labels)
