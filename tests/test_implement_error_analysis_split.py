"""Regression tests for the implement_cmd error-analysis extraction.

``agent_core/commands/implement_cmd.py`` was the largest module in the project
(210 KB, research Finding 5).  Its error-analysis layer — line-number parsing,
error classification, root-cause grouping and fix-prompt building — now lives
in ``agent_core/commands/implement_error_analysis.py``.

The extraction is only safe if the historical import surface keeps working:
``fix_cmd`` and several tests import ``implement_cmd._classify_error``,
``implement_cmd._parse_line_number`` and so on.  These tests pin that contract
and the acyclicity it depends on.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

import agent_core.commands.implement_cmd as implement_cmd
import agent_core.commands.implement_error_analysis as err_analysis

#: Every name the extraction moved out of ``implement_cmd`` and re-exported.
#: A new error-analysis helper must be added here too, so the re-export
#: contract cannot silently drift.
REEXPORTED = (
    "_PATH_LINE_RE",
    "_FILE_LINE_RE",
    "_WORD_LINE_RE",
    "_DEF_PARAMS_RE",
    "_build_fix_prompt",
    "_build_root_cause_prompt",
    "_classify_error",
    "_extract_window",
    "_find_class_definition_file",
    "_find_variable_definition",
    "_group_related_errors",
    "_parse_line_number",
    "_topological_sort_groups",
    "_trace_variable_source",
)


@pytest.mark.parametrize("name", REEXPORTED)
def test_implement_cmd_re_exports_the_moved_name(name):
    """``implement_cmd.<name>`` must be the very object the new module defines."""
    assert hasattr(err_analysis, name), f"{name} is not defined in the new module"
    assert getattr(implement_cmd, name) is getattr(err_analysis, name)


def test_line_number_parsing_still_works_through_the_command_module():
    """Behaviour, not just identity: the moved helpers keep their semantics."""
    assert implement_cmd._parse_line_number("agent_core/llm/v2/client.py:88:") == 88
    before, after, instruction = implement_cmd._classify_error("COMPILE: bad syntax")
    assert (before, after) == (10, 10)
    assert "syntax error" in instruction
    window = implement_cmd._extract_window(["a", "b", "c"], 2, 1, 1)
    assert ">> b" in window


def _imported_modules(path: pathlib.Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
        elif isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
    return found


def test_error_analysis_module_does_not_import_the_command():
    """The split is only acyclic while the analysis layer never imports the command.

    ``implement_cmd`` imports ``implement_error_analysis``; a reverse import
    would be a circular import that blows up at load time.
    """
    imports = _imported_modules(pathlib.Path(err_analysis.__file__))
    assert not any(m.endswith("implement_cmd") for m in imports), imports


def test_command_module_no_longer_defines_the_analysis_helpers_inline():
    """They must be imported, not redeclared — otherwise the extraction regresses."""
    tree = ast.parse(
        pathlib.Path(implement_cmd.__file__).read_text(encoding="utf-8")
    )
    defined = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    leaked = sorted(defined & set(REEXPORTED))
    assert leaked == [], f"analysis helpers re-declared in implement_cmd.py: {leaked}"
