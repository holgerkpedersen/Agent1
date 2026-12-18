"""Characterization tests for agent_core.suppress_log.

Covers the _suppress_and_log context manager: happy path, exception
swallowing, and logging behaviour.
"""

from __future__ import annotations

import logging

import pytest

from agent_core.suppress_log import _suppress_and_log


class TestSuppressAndLog:
    def test_happy_path_no_exception(self):
        # No exception -> block runs normally, nothing raised
        with _suppress_and_log("test-label"):
            x = 1 + 1
        assert x == 2

    def test_exception_is_swallowed(self):
        # Exception inside the block must NOT propagate
        with _suppress_and_log("swallow-test"):
            raise ValueError("should be swallowed")
        # If we get here, the exception was suppressed

    def test_exception_logs_warning(self, caplog):
        with caplog.at_level(logging.WARNING, logger="agent_core.suppress_log"):
            with _suppress_and_log("my-label"):
                raise RuntimeError("boom")

        # A warning record should have been emitted
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) >= 1
        # The label and the exception message should appear in the log
        combined = "\n".join(r.getMessage() for r in warnings)
        assert "my-label" in combined
        assert "boom" in combined

    def test_base_exception_not_swallowed(self):
        # BaseException (e.g. KeyboardInterrupt) is not Exception, so it
        # should propagate through the context manager
        with pytest.raises(KeyboardInterrupt):
            with _suppress_and_log("base-exc"):
                raise KeyboardInterrupt()

    def test_return_value_of_block_unaffected(self):
        # The context manager yields None; block code still executes
        executed = []
        with _suppress_and_log("track"):
            executed.append("ran")
        assert executed == ["ran"]
