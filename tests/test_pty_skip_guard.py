"""Regression: the pty suite must SKIP (not fail) wherever pty is unavailable.

``tests/test_repl_line_editing.py`` imports ``pty`` behind a try/except and
then skips itself with a ``pytestmark``.  The original mark keyed the skip on
the platform string alone::

    skipif(sys.platform == "win32", reason="pty test needs a POSIX pseudo terminal")

That is not the condition the module actually depends on.  The dependency is
the ``pty`` IMPORT.  Any interpreter that is not literally ``"win32"`` yet
still lacks ``pty`` -- a Windows build reporting a different ``sys.platform``,
a stripped-down POSIX build, an embedded interpreter -- collected all six
tests and then failed every single one with
``AttributeError: 'NoneType' object has no attribute 'fork'``, because the
module-level ``pty`` had been rebound to ``None``.  A green-by-skipping suite
turned into a red one for a reason that has nothing to do with the REPL.

These tests drive the REAL guard by making ``import pty`` fail the same way it
fails on Windows (a ``None`` entry in ``sys.modules`` raises ``ImportError``
on import) and re-executing the actual test module, then inspecting the skip
mark pytest would honour.
"""

from __future__ import annotations

import importlib
import sys

import pytest

HYGIENE_MODULE = "tests.test_repl_line_editing"
MODULE_PATH = "tests/test_repl_line_editing.py"


def _load(monkeypatch: pytest.MonkeyPatch, *, pty_available: bool):
    """Re-import the pty suite with ``pty`` importable or not.

    ``sys.modules["pty"] = None`` is exactly what a ``pip``-less Windows CPython
    looks like: the entry exists but importing it raises ImportError.  The
    module's own ``except ImportError`` branch therefore runs for real -- this
    is not a mock of the guard, it is the guard.
    """
    monkeypatch.delitem(sys.modules, HYGIENE_MODULE, raising=False)
    if pty_available:
        monkeypatch.undo()  # restore the genuine pty module first
        return importlib.import_module(HYGIENE_MODULE)
    monkeypatch.setitem(sys.modules, "pty", None)
    return importlib.import_module(HYGIENE_MODULE)


def test_guard_reports_missing_pty_even_off_win32(monkeypatch):
    """The skip must follow the import, not the platform string.

    This is the discriminating assertion: on a POSIX host the old
    ``sys.platform == "win32"`` mark evaluated False, so the suite ran and
    errored.  The guard is asked directly here.
    """
    module = _load(monkeypatch, pty_available=False)
    assert module.pty is None, "the module did not take the ImportError branch"
    assert module._missing_posix_pty() is True


def test_skip_mark_is_active_when_pty_is_missing(monkeypatch):
    """pytest must SEE a skip: the collected mark's condition has to be True."""
    module = _load(monkeypatch, pty_available=False)
    mark = module.pytestmark
    # A single skipif is applied at module level; if that ever becomes a list,
    # find the skipif entry by name rather than assuming position.
    marks = mark if isinstance(mark, (list, tuple)) else [mark]
    skipifs = [m for m in marks if m.name == "skipif"]
    assert skipifs, f"no module-level skipif mark on the pty suite: {marks}"
    condition = skipifs[0].args[0]
    assert condition is True, (
        "with pty unimportable the module would still RUN its tests "
        f"(skipif condition was {condition!r}) -> all six fail with AttributeError"
    )


def test_guard_is_quiet_when_pty_is_present():
    """Sanity: on a host that HAS pty the guard must not over-skip."""
    module = importlib.import_module(HYGIENE_MODULE)
    if sys.platform == "win32":  # pragma: no cover - cannot happen with pty
        assert module._missing_posix_pty() is True
        return
    if module.pty is None:  # pragma: no cover - pty-less POSIX host
        assert module._missing_posix_pty() is True
        return
    assert module._missing_posix_pty() is False


def test_the_suite_module_still_has_all_six_tests():
    """Guards the guard: a skip that silently drops collection proves nothing."""
    source = (sys.modules[HYGIENE_MODULE].__file__ or "").replace("\\", "/")
    assert source.endswith(MODULE_PATH), source
    text = open(sys.modules[HYGIENE_MODULE].__file__, encoding="utf-8").read()
    assert text.count("\ndef test_") == 6, "the pty suite changed size; re-check"
