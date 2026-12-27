"""Regression tests for the tool_loop display extraction.

``agent_core/llm/tool_loop.py`` was the largest module in the project
(research Finding 5).  The NORMAL/INTENT display helpers and the
consecutive-failure error classifier were moved to their own modules:

* ``agent_core.llm.tool_loop_display`` — the pure display helpers + printers;
* ``agent_core.llm.tool_result_kind`` — ``is_tool_error_result``.

The extraction is only safe if the historical import surface keeps working:
callers and tests import ``tool_loop._print_intent``, ``tool_loop._why_base``,
``tool_loop._is_tool_error_result`` and so on.  These tests pin that contract
and the acyclicity it depends on.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

import agent_core.llm.tool_loop as tool_loop
import agent_core.llm.tool_loop_display as disp
from agent_core.llm.tool_result_kind import is_tool_error_result

#: Every name the display extraction moved out of ``tool_loop`` and
#: re-exported.  A new display helper must be added here too, so the
#: re-export contract cannot silently drift.
REEXPORTED = (
    "_COMMAND_KEYS",
    "_NORMAL_FAILURE_PREFIXES",
    "_NORMAL_MAX_ACTIONS",
    "_NORMAL_MAX_EVIDENCE",
    "_NORMAL_TEXT_WIDTH",
    "_NORMAL_THOUGHT_CHARS",
    "_NORMAL_THOUGHT_LINES",
    "_THINK_BLOCK_RE",
    "_THINK_CLOSE_RE",
    "_THINK_OPEN_RE",
    "_TOOL_ARTIFACT_RE",
    "_clean_summary",
    "_condense_thought",
    "_derive_reason",
    "_evidence_from_proof",
    "_fmt_args",
    "_fmt_args_full",
    "_narration_text",
    "_normal_action_phrase",
    "_normal_evidence",
    "_normal_first_line",
    "_normal_subject",
    "_normal_width",
    "_planned_command",
    "_print_intent",
    "_print_intent_quiet",
    "_print_normal_evidence",
    "_print_normal_round",
    "_quoted_arg",
    "_quiet_safe_args",
    "_result_reports_failure",
    "_run_purpose",
    "_short_arg",
    "_short_intent_why",
    "_split_reasoning",
    "_summarize_proof",
    "_summarize_result",
    "_why_base",
)


@pytest.mark.parametrize("name", REEXPORTED)
def test_tool_loop_re_exports_the_moved_name(name):
    """``tool_loop.<name>`` must be the very object the display module defines."""
    assert hasattr(disp, name), f"{name} is no longer defined in tool_loop_display"
    assert getattr(tool_loop, name) is getattr(disp, name)


def test_error_classifier_is_shared_not_duplicated():
    """The loop and the display layer must agree on what an error result is."""
    assert tool_loop._is_tool_error_result is is_tool_error_result
    assert tool_loop._is_tool_error_result("Tool error (ValueError): boom") is True
    assert tool_loop._is_tool_error_result("Tool error: boom") is True
    assert tool_loop._is_tool_error_result("done\n[EXIT CODE: 0]") is False


def test_failure_detection_still_works_through_the_loop_module():
    """Behaviour, not just identity: the moved guard keeps its old semantics."""
    assert tool_loop._result_reports_failure("Read error: nope") is True
    assert tool_loop._result_reports_failure("boom\n[EXIT CODE: 2]") is True
    code_line = 'raise RuntimeError("Error: text")'
    assert tool_loop._result_reports_failure(code_line) is False


def _imported_modules(path: pathlib.Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
        elif isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
    return found


def test_display_module_does_not_import_the_loop():
    """The split is only acyclic while the display layer never imports the loop.

    ``tool_loop`` imports ``tool_loop_display``; a reverse import would be a
    circular import that blows up at load time.
    """
    imports = _imported_modules(pathlib.Path(disp.__file__))
    assert not any(m.endswith("tool_loop") for m in imports), imports


def test_loop_module_no_longer_defines_the_display_helpers_inline():
    """They must be imported, not redeclared — otherwise the extraction regresses."""
    tree = ast.parse(pathlib.Path(tool_loop.__file__).read_text(encoding="utf-8"))
    defined = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    leaked = sorted(defined & set(REEXPORTED))
    assert leaked == [], f"display helpers re-declared in tool_loop.py: {leaked}"
