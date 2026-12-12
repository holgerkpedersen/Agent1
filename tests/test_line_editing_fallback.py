"""Cross-platform coverage for ``agent_core.line_editing``.

Why this file exists
--------------------
``tests/test_repl_line_editing.py`` drives the REAL terminal through a POSIX
pseudo terminal, so on Windows the whole module is skipped - and there
``readline`` is not even installed.  That leaves two things with no automated
coverage on this machine:

1. the graceful-degradation path (``readline`` missing) - on POSIX the module
   always imports, so those ``return False`` branches never execute there;
2. the history bookkeeping (load/dedupe/save/suspend), whose only test was the
   POSIX-only ``test_history_survives_a_restart``.

Neither needs a terminal: ``_readline()`` is the single seam every entry point
goes through, so an absent or stubbed ``readline`` exercises the real code
without faking the line-editing behaviour itself.  The pty test remains the
authority on "the up arrow actually recalls a line"; this file makes sure the
module is never silently broken where it cannot run.
"""

from __future__ import annotations

import sys

import pytest

from agent_core import line_editing


class _FakeReadline:
    """Minimal stand-in for the stdlib ``readline`` module.

    Only the surface ``line_editing`` actually touches, so the real
    ``enable`` / ``_load_history`` / ``save_history`` / ``suspend_history``
    code runs unchanged.
    """

    def __init__(self, entries: list[str] | None = None, *, auto_history: bool = True):
        self.entries: list[str] = list(entries or [])
        self.history_length: int | None = None
        self.auto_history = auto_history

    # -- readline API used by the module --------------------------------
    def get_current_history_length(self) -> int:
        return len(self.entries)

    def get_history_item(self, index: int) -> str | None:
        # readline is 1-based here, like the stdlib.
        if 1 <= index <= len(self.entries):
            return self.entries[index - 1]
        return None

    def add_history(self, item: str) -> None:
        self.entries.append(item)

    def set_history_length(self, length: int) -> None:
        self.history_length = length

    def set_auto_history(self, enabled: bool) -> None:
        self.auto_history = enabled


class _NoAutoHistoryReadline(_FakeReadline):
    """``readline`` build without ``set_auto_history`` (e.g. some pyreadline3)."""

    set_auto_history = None  # type: ignore[assignment]


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    """Start from a clean module state and restore it afterwards."""
    saved = dict(line_editing._state)
    line_editing._state.update({"enabled": False, "workspace": None, "path": None})
    yield
    line_editing._state.clear()
    line_editing._state.update(saved)


@pytest.fixture
def no_readline(monkeypatch) -> None:
    """Make ``import readline`` fail, as it does on Windows.

    ``sys.modules[name] = None`` makes the import machinery raise
    ``ImportError`` for that name - the exact condition ``_readline`` catches.
    """
    monkeypatch.setitem(sys.modules, "readline", None)


# ── 1. graceful degradation when readline is missing ───────────────────────


def test_the_seam_reports_readline_is_absent(no_readline):
    """``_readline`` must return None instead of raising ImportError."""
    assert line_editing._readline() is None


def test_enable_without_readline_reports_inactive(no_readline, tmp_path):
    """No readline -> enable() returns False and never claims to be on."""
    assert line_editing.enable(workspace=tmp_path) is False
    assert line_editing.is_enabled() is False


def test_enable_without_readline_creates_no_history_file(no_readline, tmp_path):
    """Degrading must not leave a history file that nothing would ever fill."""
    line_editing.enable(workspace=tmp_path)
    assert not (tmp_path / line_editing.HISTORY_FILENAME).exists()


def test_save_history_without_readline_reports_failure(no_readline, tmp_path):
    """save_history() must fail cleanly rather than crash the REPL shutdown."""
    line_editing.enable(workspace=tmp_path)
    assert line_editing.save_history(workspace=tmp_path) is False
    assert not (tmp_path / line_editing.HISTORY_FILENAME).exists()


def test_suspend_history_without_readline_yields_false(no_readline):
    """The paste reader must be told the suspension is NOT in effect."""
    with line_editing.suspend_history() as active:
        assert active is False


def test_the_repl_entry_point_survives_a_missing_readline(no_readline, tmp_path):
    """The real CLI entry point must degrade, not raise, without readline."""
    from agent_core.cli import interactive

    class _FakeAgent:
        workspace = str(tmp_path)

    assert interactive._start_line_editing(_FakeAgent()) is False


# ── 2. history bookkeeping (runs on every platform) ────────────────────────


def test_enable_creates_the_history_file_and_sets_the_cap(monkeypatch, tmp_path):
    """Enabling creates the history file and applies MAX_HISTORY_ENTRIES."""
    fake = _FakeReadline()
    monkeypatch.setattr(line_editing, "_readline", lambda: fake)

    assert line_editing.enable(workspace=tmp_path) is True
    assert line_editing.is_enabled() is True
    assert (tmp_path / line_editing.HISTORY_FILENAME).exists()
    assert fake.history_length == line_editing.MAX_HISTORY_ENTRIES


def test_loading_history_does_not_duplicate_entries(monkeypatch, tmp_path):
    """A line already in memory must not be added a second time."""
    (tmp_path / line_editing.HISTORY_FILENAME).write_text(
        "deploy the thing\nshow status\ndeploy the thing\n", encoding="utf-8"
    )
    fake = _FakeReadline(entries=["deploy the thing"])
    monkeypatch.setattr(line_editing, "_readline", lambda: fake)

    line_editing.enable(workspace=tmp_path)

    assert fake.entries == ["deploy the thing", "show status"]


def test_loading_history_skips_blank_lines(monkeypatch, tmp_path):
    """Blank lines in the file must never become recallable "commands"."""
    (tmp_path / line_editing.HISTORY_FILENAME).write_text(
        "\n   \nreal command\n\n", encoding="utf-8"
    )
    fake = _FakeReadline()
    monkeypatch.setattr(line_editing, "_readline", lambda: fake)

    line_editing.enable(workspace=tmp_path)

    assert fake.entries == ["real command"]


def test_a_missing_history_file_is_not_an_error(monkeypatch, tmp_path):
    """A workspace with no history file must still enable cleanly."""
    fake = _FakeReadline()
    monkeypatch.setattr(line_editing, "_readline", lambda: fake)

    assert line_editing.enable(workspace=tmp_path) is True
    assert fake.entries == []


def test_save_history_persists_only_single_line_entries(monkeypatch, tmp_path):
    """A pasted multi-line block must not be stored as several commands."""
    fake = _FakeReadline(entries=["first", "pasted\nblock", "  ", "second"])
    monkeypatch.setattr(line_editing, "_readline", lambda: fake)

    assert line_editing.save_history(workspace=tmp_path) is True

    written = (tmp_path / line_editing.HISTORY_FILENAME).read_text(encoding="utf-8")
    assert written == "first\nsecond\n"


def test_saving_then_loading_round_trips(monkeypatch, tmp_path):
    """A saved history must come back in the next session, in order."""
    monkeypatch.setattr(line_editing, "_readline", lambda: _FakeReadline(
        entries=["alpha", "beta"]
    ))
    assert line_editing.save_history(workspace=tmp_path) is True

    fresh = _FakeReadline()
    monkeypatch.setattr(line_editing, "_readline", lambda: fresh)
    line_editing.enable(workspace=tmp_path)

    assert fresh.entries == ["alpha", "beta"]


# ── 3. defensive behaviour of the suspend hook ─────────────────────────────


def test_suspend_history_toggles_auto_history_off_and_back(monkeypatch):
    """Pasting must stop input() recording lines, then restore recording."""
    fake = _FakeReadline()
    monkeypatch.setattr(line_editing, "_readline", lambda: fake)

    with line_editing.suspend_history() as active:
        assert active is True
        assert fake.auto_history is False

    assert fake.auto_history is True


def test_suspend_history_degrades_without_set_auto_history(monkeypatch):
    """An older readline build must not break the paste reader."""
    fake = _NoAutoHistoryReadline()
    monkeypatch.setattr(line_editing, "_readline", lambda: fake)

    with line_editing.suspend_history() as active:
        assert active is False


def test_the_history_file_is_git_ignored():
    """Remembered commands are user input - they must never be committed.

    The POSIX-only module asserts this too; checking it here keeps the
    guarantee under test on Windows, where that module is skipped.
    """
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent
    gitignore = (repo_root / ".gitignore").read_text(encoding="utf-8")
    assert line_editing.HISTORY_FILENAME in gitignore


def test_enable_survives_a_hostile_set_history_length(monkeypatch, tmp_path):
    """A readline that rejects set_history_length must not break the REPL."""

    class _Hostile(_FakeReadline):
        def set_history_length(self, length: int) -> None:
            raise RuntimeError("no history for you")

    fake = _Hostile()
    monkeypatch.setattr(line_editing, "_readline", lambda: fake)

    assert line_editing.enable(workspace=tmp_path) is True
    assert line_editing.is_enabled() is True
