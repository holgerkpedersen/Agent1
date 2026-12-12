"""Regression tests for REPL TAB completion.

Before this, the REPL had line editing and history recall but no completion:
``readline`` was imported, yet neither ``set_completer`` nor a TAB binding was
ever installed, so the user had to type all 43 command names from memory and
every file argument in full.

Two contracts are pinned here:

1. ``completion_matches`` is the pure decision rule - command names in the
   first position, workspace paths afterwards - so it is testable without a
   terminal (and therefore on Windows, where ``readline`` is absent);
2. ``enable`` installs that rule AND binds TAB.  A completer that is set but
   unreachable is the trap this guards against: on a terminal TAB inserts a
   literal tab instead of asking for completions.

The CLI wiring is pinned too: the completer must know the real registry
names, because an empty command list would silently complete nothing.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agent_core import line_editing
from agent_core.cli import interactive


class _CompleterReadline:
    """Stand-in for ``readline`` that records the completion wiring."""

    def __init__(self) -> None:
        self.entries: list[str] = []
        self.completer = None
        self.delims: str | None = None
        self.bindings: list[str] = []
        self.history_length: int | None = None

    # -- history surface (used by enable/_load_history) ------------------
    def get_current_history_length(self) -> int:
        return len(self.entries)

    def get_history_item(self, index: int) -> str | None:
        if 1 <= index <= len(self.entries):
            return self.entries[index - 1]
        return None

    def add_history(self, item: str) -> None:
        self.entries.append(item)

    def set_history_length(self, length: int) -> None:
        self.history_length = length

    # -- completion surface ---------------------------------------------
    def set_completer(self, fn) -> None:
        self.completer = fn

    def set_completer_delims(self, delims: str) -> None:
        self.delims = delims

    def parse_and_bind(self, binding: str) -> None:
        self.bindings.append(binding)


class _NoBindReadline(_CompleterReadline):
    """A libedit build: ``parse_and_bind`` exists but rejects readline syntax."""

    def parse_and_bind(self, binding: str) -> None:
        raise RuntimeError("libedit: unknown binding")


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    """Start from a clean module state and restore it afterwards."""
    saved = dict(line_editing._state)
    line_editing._state.update(
        {"enabled": False, "workspace": None, "path": None, "commands": ()}
    )
    line_editing._state.pop("matches", None)
    yield
    line_editing._state.clear()
    line_editing._state.update(saved)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    (tmp_path / "agent_core").mkdir()
    (tmp_path / "agent_core" / "line_editing.py").write_text("x", encoding="utf-8")
    (tmp_path / "agent_core" / "interactive.py").write_text("x", encoding="utf-8")
    (tmp_path / "agent_core" / "cli").mkdir()
    (tmp_path / "README.md").write_text("x", encoding="utf-8")
    (tmp_path / ".hidden").write_text("x", encoding="utf-8")
    return tmp_path


# ── 1. the pure decision rule ──────────────────────────────────────────────


def test_first_token_completes_command_names(workspace):
    """A shared prefix narrows the command names without ending the word."""
    names = ["read", "reconstruct", "run", "write"]
    assert line_editing.completion_matches("re", names, workspace) == [
        "read",
        "reconstruct",
    ]


def test_a_unique_command_is_completed_with_a_trailing_space(workspace):
    """One match means the user wants to type the argument next."""
    assert line_editing.completion_matches("wr", ["write"], workspace) == ["write "]


def test_an_exact_command_still_offers_itself(workspace):
    """Tab after a complete word must not blank the line."""
    assert line_editing.completion_matches("read", ["read"], workspace) == ["read "]


def test_an_unmatched_command_completes_to_nothing(workspace):
    """No match must return an empty list, never a bogus candidate."""
    assert line_editing.completion_matches("zzz", ["read"], workspace) == []


def test_empty_input_offers_nothing(workspace):
    """TAB on a blank prompt must not dump all 43 commands."""
    assert line_editing.completion_matches("", ["read"], workspace) == []


def test_argument_position_completes_paths(workspace):
    """The second word completes a workspace path, not a command name."""
    matches = line_editing.completion_matches(
        "read agent_core/line", ["read"], workspace
    )
    assert matches == ["read agent_core/line_editing.py "]


def test_a_directory_argument_gets_a_separator_not_a_space(workspace):
    """Completion must descend into a directory instead of ending the word."""
    matches = line_editing.completion_matches("read agent_core/cl", ["read"], workspace)
    assert matches == ["read agent_core/cli/"]


def test_dotfiles_are_hidden_unless_asked_for(workspace):
    """A dotfile must not be offered to a prefix that does not start with a dot.

    ``tmp_path`` also holds pytest's own fixtures, so this asserts the two
    properties that matter rather than an exact list: directories stay open
    with the platform separator, files end with a space, and ``.hidden`` stays
    out of the offer.
    """
    offered = line_editing.completion_matches("read ", ["read"], workspace)
    assert f"read agent_core{os.sep}" in offered
    assert "read README.md " in offered
    assert not any(" ." in candidate for candidate in offered)
    assert line_editing.completion_matches("read .h", ["read"], workspace) == [
        "read .hidden "
    ]


def test_completion_is_relative_to_the_workspace_not_the_process(
    workspace, monkeypatch
):
    """Candidates must come from the agent workspace, whatever the cwd is."""
    monkeypatch.chdir(Path(workspace) / "agent_core")
    matches = line_editing.completion_matches(
        "read agent_core/line", ["read"], workspace
    )
    assert matches == ["read agent_core/line_editing.py "]


def test_a_missing_directory_completes_to_nothing(workspace):
    """A nonexistent path must fail closed, not raise."""
    assert line_editing.completion_matches("read nope/x", ["read"], workspace) == []


def test_the_prefix_before_the_token_is_preserved(workspace):
    """Completing the third word must keep the first two intact."""
    matches = line_editing.completion_matches(
        "write foo READM", ["write"], workspace
    )
    assert matches == ["write foo README.md "]


# ── 2. the readline hook ───────────────────────────────────────────────────


def test_the_completer_serves_matches_by_state(workspace, monkeypatch):
    """readline polls state 0, 1, 2 ... until None - that contract must hold."""
    line_editing.set_command_names(["read", "reconstruct"])
    line_editing._state["workspace"] = str(workspace)

    assert line_editing._completer("re", 0) == "read"
    assert line_editing._completer("re", 1) == "reconstruct"
    assert line_editing._completer("re", 2) is None


def test_the_completer_restarts_on_a_new_prefix(workspace):
    """State 0 must recompute, or a second TAB would repeat the old answer."""
    line_editing.set_command_names(["read", "reconstruct", "write"])
    line_editing._state["workspace"] = str(workspace)

    assert line_editing._completer("re", 0) == "read"
    assert line_editing._completer("wr", 0) == "write "


def test_enable_installs_the_completer_and_binds_tab(monkeypatch, tmp_path):
    """Setting a completer is useless unless TAB actually calls it."""
    fake = _CompleterReadline()
    monkeypatch.setattr(line_editing, "_readline", lambda: fake)

    assert line_editing.enable(workspace=tmp_path) is True

    assert fake.completer is line_editing._completer
    assert any("complete" in binding for binding in fake.bindings)
    assert fake.delims is not None and " " in fake.delims


def test_a_libedit_binding_does_not_break_enabling(monkeypatch, tmp_path):
    """A build that rejects the TAB binding must still keep the completer."""
    fake = _NoBindReadline()
    monkeypatch.setattr(line_editing, "_readline", lambda: fake)

    assert line_editing.enable(workspace=tmp_path) is True
    assert fake.completer is line_editing._completer


def test_a_readline_without_completion_still_enables_history(monkeypatch, tmp_path):
    """An old/pyreadline build must degrade, not crash the REPL startup."""

    class _NoCompleter:
        history_length = None

        def get_current_history_length(self) -> int:
            return 0

        def set_history_length(self, length: int) -> None:
            self.history_length = length

    monkeypatch.setattr(line_editing, "_readline", lambda: _NoCompleter())

    assert line_editing.enable(workspace=tmp_path) is True
    assert line_editing.is_enabled() is True


# ── 3. the CLI must hand the real command names to the completer ───────────


def test_start_line_editing_passes_the_registry_names(monkeypatch, tmp_path):
    """An empty name list would make every command TAB complete to nothing.

    ``interactive`` binds ``enable`` at import time (``_enable_line_editing``),
    so the seam to patch is that alias, not ``line_editing.enable``.
    """
    monkeypatch.setattr(
        interactive, "_enable_line_editing", lambda workspace=None: True
    )

    class _FakeAgent:
        workspace = str(tmp_path)

    assert interactive._start_line_editing(_FakeAgent(), ["read", "write"]) is True
    assert line_editing._state["commands"] == ("read", "write")


def test_the_repl_hands_it_the_live_registry_names(monkeypatch):
    """``run_interactive`` must pass ``registry.names()``, not a hand-kept list."""
    import inspect

    source = inspect.getsource(interactive.run_interactive)
    assert "_start_line_editing(agent, registry.names())" in source


def test_completion_covers_every_registered_command(monkeypatch, tmp_path):
    """Every dispatcher command must be reachable by TAB, not just by typing."""
    registry = interactive._build_registry()
    monkeypatch.setattr(
        "agent_core.line_editing.enable", lambda workspace=None: True
    )

    class _FakeAgent:
        workspace = str(tmp_path)

    interactive._start_line_editing(_FakeAgent(), registry.names())
    for name in registry.names():
        matches = line_editing.completion_matches(name, registry.names(), tmp_path)
        assert name in "".join(m.strip() for m in matches), f"{name} not completable"
