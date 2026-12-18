"""Characterization tests for agent_core.security.shutdown.

Covers safe_signal_break_handler, register_signal_break_handler, and
shutdown_for_exit. Signal handlers are tested by mocking os._exit and
signal.signal to avoid actually killing the test process.
"""

from __future__ import annotations

import signal
from unittest.mock import MagicMock, patch


from agent_core.security import shutdown as mod


# ---------------------------------------------------------------------------
# safe_signal_break_handler
# ---------------------------------------------------------------------------
class TestSafeSignalBreakHandler:
    def test_calls_save_memory_and_trace_close(self):
        save_fn = MagicMock()
        close_fn = MagicMock()
        with patch.object(mod.os, "_exit") as mock_exit:
            mod.safe_signal_break_handler("/tmp/mem", close_fn, save_fn)
            save_fn.assert_called_once()
            close_fn.assert_called_once()
            mock_exit.assert_called_once_with(1)

    def test_handles_none_callbacks(self):
        with patch.object(mod.os, "_exit") as mock_exit:
            mod.safe_signal_break_handler("/tmp/mem", None, None)
            mock_exit.assert_called_once_with(1)

    def test_save_memory_exception_does_not_abort(self):
        save_fn = MagicMock(side_effect=RuntimeError("save failed"))
        close_fn = MagicMock()
        with patch.object(mod.os, "_exit") as mock_exit:
            mod.safe_signal_break_handler("/tmp/mem", close_fn, save_fn)
            # trace close should still be called even if save failed
            close_fn.assert_called_once()
            mock_exit.assert_called_once_with(1)

    def test_trace_close_exception_does_not_abort(self):
        save_fn = MagicMock()
        close_fn = MagicMock(side_effect=RuntimeError("close failed"))
        with patch.object(mod.os, "_exit") as mock_exit:
            mod.safe_signal_break_handler("/tmp/mem", close_fn, save_fn)
            save_fn.assert_called_once()
            mock_exit.assert_called_once_with(1)


# ---------------------------------------------------------------------------
# register_signal_break_handler
# ---------------------------------------------------------------------------
class TestRegisterSignalBreakHandler:
    def test_returns_true_on_success(self):
        with patch.object(signal, "signal") as mock_sig:
            result = mod.register_signal_break_handler("/tmp/mem")
            assert result is True
            mock_sig.assert_called_once()

    def test_returns_false_on_value_error(self):
        with patch.object(
            signal, "signal", side_effect=ValueError("not supported")
        ):
            result = mod.register_signal_break_handler("/tmp/mem")
            assert result is False

    def test_returns_false_on_os_error(self):
        with patch.object(
            signal, "signal", side_effect=OSError("platform issue")
        ):
            result = mod.register_signal_break_handler("/tmp/mem")
            assert result is False


# ---------------------------------------------------------------------------
# shutdown_for_exit
# ---------------------------------------------------------------------------
class TestShutdownForExit:
    def test_calls_save_memory_and_trace_close(self):
        save_fn = MagicMock()
        close_fn = MagicMock()
        mod.shutdown_for_exit("/tmp/mem", save_fn, close_fn)
        save_fn.assert_called_once()
        close_fn.assert_called_once()

    def test_handles_none_callbacks(self):
        # Should not raise
        mod.shutdown_for_exit("/tmp/mem", None, None)

    def test_save_memory_exception_does_not_abort(self):
        save_fn = MagicMock(side_effect=RuntimeError("save failed"))
        close_fn = MagicMock()
        mod.shutdown_for_exit("/tmp/mem", save_fn, close_fn)
        # trace close should still be called
        close_fn.assert_called_once()

    def test_trace_close_exception_does_not_abort(self):
        save_fn = MagicMock()
        close_fn = MagicMock(side_effect=RuntimeError("close failed"))
        mod.shutdown_for_exit("/tmp/mem", save_fn, close_fn)
        # Should not raise — exception is suppressed
