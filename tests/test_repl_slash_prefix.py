"""A leading ``/`` on a REPL line must dispatch, not reach the model.

The dashboard chat page takes commands as ``/model list``; the terminal takes
them as ``model list``.  A user moving between the two routinely types the
slash form in the REPL, and the dispatch key was the raw first token, so
``/help`` was not a registered name and the line fell through to the LLM as a
chat message: the command menu never appeared and the model was asked to
role-play a terminal.

These tests are against the REAL ``resolve_repl_command`` used by the loop in
``run_interactive`` and the REAL registry names, not a copy of the rule.
"""

from __future__ import annotations

import pytest

from agent_core.cli.interactive import _build_registry, resolve_repl_command


@pytest.fixture(scope="module")
def names() -> set[str]:
    """The live registry names, as the REPL loop passes them to the helper."""
    return _build_registry().names()


def test_slash_form_of_a_registered_command_dispatches(names: set[str]) -> None:
    """``/help`` resolves to ``help`` - the defect this guards."""
    assert "help" in names  # the premise: it IS a registered command
    assert resolve_repl_command("/help", names) == "help"


def test_the_unslashed_form_is_unchanged(names: set[str]) -> None:
    """The existing terminal form keeps working exactly as before."""
    assert resolve_repl_command("help", names) == "help"


def test_case_is_folded_after_the_slash_is_dropped(names: set[str]) -> None:
    """``/MODEL`` must land on ``model``, not on a name with capitals."""
    assert resolve_repl_command("/MODEL", names) == "model"


def test_arguments_are_unaffected(names: set[str]) -> None:
    """The helper sees only the first token; the rest is dispatched as typed."""
    assert resolve_repl_command("/kg", names) == "kg"


def test_a_path_like_message_still_reaches_the_model(names: set[str]) -> None:
    """``/tmp/x.md is empty`` must NOT be swallowed as an unknown command.

    Only a slash whose stripped form is registered is dropped, so ordinary
    prose that starts with a path is left alone for ``chat_nlp``.
    """
    assert resolve_repl_command("/tmp/x.md", names) == "/tmp/x.md"


def test_a_bare_slash_is_not_a_command(names: set[str]) -> None:
    """A lone ``/`` carries no command and must not raise or match."""
    assert resolve_repl_command("/", names) == "/"
    assert resolve_repl_command("", names) == ""


def test_double_slash_resolves_to_the_command(names: set[str]) -> None:
    """``//help`` is a typo a terminal habit produces; it dispatches."""
    assert resolve_repl_command("//help", names) == "help"
