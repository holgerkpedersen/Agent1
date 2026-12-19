"""Regression tests: deterministic regression-gate for generated plan docs.

The ``analyze`` stage already verified its claims claim-by-claim
(analysis_verifier); ``plan`` / ``entities`` / ``taskplan`` output used to be
written straight from LLM text. These tests pin the new gate:

* :mod:`agent_core.commands.plan_verifier` — deterministic checks
  (path existence vs [NEW]/create-intent, python-fence parsability,
  duplicate definitions across taskplan-referenced files / entity blocks),
* the standalone commands (``plan`` / ``entities`` / ``taskplan``) halt on
  flagged output in autonomous mode (safe default) and append a Verification
  Report when ``--force`` writes anyway,
* ``workflow_cmd._plan_doc_gate`` — the shared gate used by all nine inline
  workflow write sites.
"""

from __future__ import annotations

import asyncio
import os
import shlex
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from agent_core.commands.doc_paths import output_conflict, same_file
from agent_core.commands.entities_cmd import EntitiesCommand
from agent_core.commands.plan_cmd import PlanCommand
from agent_core.commands.plan_verifier import (
    apply_report,
    check_doc,
    report_section,
    summarize,
    verify_entities_doc,
    verify_plan_doc,
    verify_taskplan_doc,
)
from agent_core.commands.plan_verifier import (
    _duplicate_definitions,
    _foreign_abs_paths,
    _json_tool_envelope,
    _looks_like_path,
    _norm,
    _top_level_names,
    PlanVerifier,
)
from agent_core.commands.taskplan_cmd import TaskplanCommand
from agent_core.commands.workflow_cmd import _plan_doc_gate
from agent_core.commands.base import set_autonomous


@pytest.fixture(autouse=True)
def _autonomous_decline():
    """Gates must auto-DECLINE without stdin (safe default)."""
    set_autonomous(True)
    yield
    set_autonomous(None)


@pytest.fixture()
def ws(tmp_path: Path) -> Path:
    """Workspace with one real module the generated docs can reference."""
    (tmp_path / "existing.py").write_text("def parse(): ...\n", encoding="utf-8")
    return tmp_path


# ---------------------------------------------------------------------------
# plan_verifier: path existence vs creation intent
# ---------------------------------------------------------------------------


class TestPlanPathChecks:
    def test_existing_path_is_clean(self, ws: Path) -> None:
        result = verify_plan_doc("Update `existing.py` for speed.\n", str(ws))
        assert result.clean
        assert result.checked == 1

    def test_missing_path_without_intent_is_flagged(self, ws: Path) -> None:
        result = verify_plan_doc("Touch `missing_thing.py`.\n", str(ws))
        assert not result.clean
        assert "not found" in result.findings[0]

    def test_create_wording_marks_new_file_ok(self, ws: Path) -> None:
        result = verify_plan_doc(
            "1. Create `utils/forgotten_helper.py` for caching.\n", str(ws)
        )
        assert result.clean

    def test_new_tag_marks_new_file_ok(self, ws: Path) -> None:
        result = verify_taskplan_doc(
            "1. [NEW] `agent_core/newmod.py` — add module\n", str(ws)
        )
        assert result.clean

    def test_modify_tag_on_missing_file_is_flagged(self, ws: Path) -> None:
        result = verify_taskplan_doc(
            "1. [MODIFY] `ghost.py` — extend handler\n", str(ws)
        )
        assert not result.clean
        assert "modify target" in result.findings[0]

    def test_stale_report_is_not_rechecked(self, ws: Path) -> None:
        doc = (
            "Touch `missing_thing.py`.\n\n---\n\n## Verification Report\n\n"
            "- plan claims checked: 1 — 0 verified, 1 flagged.\n"
            "- [UNVERIFIED] `missing_thing.py` — not found\n"
        )
        result = verify_plan_doc(doc, str(ws))
        # Only the real claim is counted — the report's own copy is ignored.
        assert result.checked == 1


# ---------------------------------------------------------------------------
# plan_verifier: duplicate definitions
# ---------------------------------------------------------------------------


class TestDuplicateDefinitions:
    def test_taskplan_flags_dup_defs_in_same_dir(self, ws: Path) -> None:
        (ws / "a_mod.py").write_text("def handle(): ...\n", encoding="utf-8")
        (ws / "b_mod.py").write_text("def handle(): ...\n", encoding="utf-8")
        doc = "1. `a_mod.py` — update\n2. `b_mod.py` — update\n"
        result = verify_taskplan_doc(doc, str(ws))
        assert any("`handle` defined" in f for f in result.findings)

    def test_same_name_in_different_dirs_is_ok(self, ws: Path) -> None:
        (ws / "a_mod.py").write_text("def handle(): ...\n", encoding="utf-8")
        sub = ws / "sub"
        sub.mkdir()
        (sub / "b_mod.py").write_text("def handle(): ...\n", encoding="utf-8")
        doc = "1. `a_mod.py` — update\n2. `sub/b_mod.py` — update\n"
        result = verify_taskplan_doc(doc, str(ws))
        assert result.clean


# ---------------------------------------------------------------------------
# plan_verifier: entity blocks must parse and define unique names
# ---------------------------------------------------------------------------


class TestEntitiesChecks:
    CLEAN = "```python\n@dataclass\nclass Config:\n    name: str\n```\n"
    BROKEN = "```python\ndef broken(:\n```\n"

    def test_clean_block_passes(self, tmp_path: Path) -> None:
        result = verify_entities_doc(self.CLEAN, str(tmp_path))
        assert result.clean and result.checked == 1

    def test_syntax_error_flagged_with_block_number(self, tmp_path: Path) -> None:
        result = verify_entities_doc(self.CLEAN + self.BROKEN, str(tmp_path))
        assert not result.clean
        assert "block #2" in result.findings[0]

    def test_duplicate_name_across_blocks_flagged(self, tmp_path: Path) -> None:
        dup = self.CLEAN + "```python\nclass Config:\n    other: int\n```\n"
        result = verify_entities_doc(dup, str(tmp_path))
        assert any("`Config` defined 2" in f for f in result.findings)


# ---------------------------------------------------------------------------
# dispatch + report rendering
# ---------------------------------------------------------------------------


def test_check_doc_unknown_kind_raises() -> None:
    with pytest.raises(ValueError):
        check_doc("spec", "text", ".")


def test_apply_report_is_idempotent_under_recheck(ws: Path) -> None:
    doc = "# Plan\n\nTouch `missing_thing.py`.\n"
    first = check_doc("plan", doc, str(ws))
    written = apply_report(doc, first)
    second = check_doc("plan", written, str(ws))
    assert second.flagged == first.flagged == 1
    assert written.count("## Verification Report") == 1


def test_report_section_caps_findings(ws: Path) -> None:
    from agent_core.commands.plan_verifier import PlanCheckResult

    result = PlanCheckResult(
        "plan", checked=30, flagged=25, findings=[f"f{i}" for i in range(25)]
    )
    section = report_section(result)
    assert section.count("[UNVERIFIED]") == 20
    assert "5 more finding(s)" in section


def test_summarize_prints_findings(capsys) -> None:
    from agent_core.commands.plan_verifier import PlanCheckResult

    summarize(PlanCheckResult("plan", checked=2, flagged=1, findings=["boom"]), "plan")
    out = capsys.readouterr().out
    assert "Regression-checked 2 claims (1 flagged)" in out
    assert "[UNVERIFIED] boom" in out


# ---------------------------------------------------------------------------
# standalone commands halt / force-write through the gate
# ---------------------------------------------------------------------------


def _make_agent(ws: Path, reply: str) -> AsyncMock:
    agent = AsyncMock()
    agent.workspace = str(ws)
    agent.llm.chat = AsyncMock(return_value=reply)
    return agent


class TestOutputConflict:
    """Regression: fixing the quoted-path ``OSError`` removed the only thing
    that stopped ``plan "C:\\dir\\analysis.md" "C:\\dir\\plan.txt"`` from
    OVERWRITING the human-written spec — ``plan`` writes with
    ``open(plan_file, "w")`` and had no existence check."""

    def test_output_equal_to_input_is_refused(self, tmp_path):
        spec = tmp_path / "plan.txt"
        spec.write_text("my spec", encoding="utf-8")
        assert output_conflict(spec, [spec]) is not None

    def test_input_clobber_survives_force(self, tmp_path):
        # Losing the source document is always a bug, so --force cannot allow it.
        spec = tmp_path / "plan.txt"
        spec.write_text("my spec", encoding="utf-8")
        assert output_conflict(spec, [spec], force=True) is not None

    def test_existing_output_refused_without_force(self, tmp_path):
        out = tmp_path / "entities.md"
        out.write_text("old", encoding="utf-8")
        assert output_conflict(out, [], force=False) is not None

    def test_existing_output_allowed_with_force(self, tmp_path):
        out = tmp_path / "entities.md"
        out.write_text("old", encoding="utf-8")
        assert output_conflict(out, [], force=True) is None

    def test_fresh_output_is_clean(self, tmp_path):
        assert output_conflict(tmp_path / "new.md", [tmp_path / "a.md"]) is None

    def test_same_file_is_separator_insensitive(self, tmp_path):
        target = tmp_path / "plan.txt"
        target.write_text("x", encoding="utf-8")
        variant = str(tmp_path) + os.sep + "." + os.sep + "plan.txt"
        assert same_file(target, variant)

    @pytest.mark.skipif(
        os.path.normcase("A") == "A",
        reason="case-sensitive filesystem (POSIX): /TMP is a different path",
    )
    def test_same_file_is_case_insensitive_on_case_insensitive_os(self, tmp_path):
        target = tmp_path / "plan.txt"
        target.write_text("x", encoding="utf-8")
        variant = str(tmp_path).upper() + os.sep + "plan.txt"
        assert same_file(target, variant)

    def test_distinct_files_are_not_equal(self, tmp_path):
        a = tmp_path / "analysis.md"
        b = tmp_path / "plan.md"
        a.write_text("x", encoding="utf-8")
        b.write_text("y", encoding="utf-8")
        assert not same_file(a, b)

    def test_case_fold_follows_the_filesystem_not_os_normcase(self, tmp_path):
        """Nothing may assume ``os.path.normcase`` mirrors the FILESYSTEM.

        macOS HFS+/APFS fold case while ``normcase`` is a POSIX no-op, so a
        string comparison called ``/Users/me/plan.txt`` and ``/USERS/ME/...``
        different files - and ``output_conflict`` would have let the pipeline
        overwrite its own input. Identity is decided by probing the filesystem
        here, so this assertion holds on case-sensitive Linux/Windows-as-is
        and on case-folding runners alike; the old skipif test hid macOS.
        """
        target = tmp_path / "plan.txt"
        target.write_text("x", encoding="utf-8")
        upper = Path(str(tmp_path).upper()) / "PLAN.TXT"
        fs_folds_case = upper.exists()
        assert same_file(target, upper) == fs_folds_case

    def test_same_file_sees_through_a_hardlink(self, tmp_path):
        """One file reached by two paths: an inode is stronger than text."""
        target = tmp_path / "plan.txt"
        target.write_text("x", encoding="utf-8")
        link = tmp_path / "plan-link.txt"
        try:
            os.link(target, link)
        except (OSError, AttributeError, NotImplementedError):
            pytest.skip("filesystem does not support hardlinks")
        assert same_file(target, link)
        assert same_file(link, target)

    def test_missing_paths_still_compare_by_normalised_form(self, tmp_path):
        """A not-yet-written output has no inode; the text rule must remain."""
        ghost = tmp_path / "ghost.md"
        assert not ghost.exists()
        assert same_file(ghost, str(tmp_path) + os.sep + "." + os.sep + "ghost.md")
        assert not same_file(ghost, tmp_path / "other.md")


class TestPlanDoesNotOverwriteItsSource:
    """End-to-end guard on the REAL command path, mirroring the user's session:
    ``plan "<analysis.md>" "<plan.txt>"`` (quoted Windows paths)."""

    def test_plan_refuses_to_overwrite_spec(self, ws: Path) -> None:
        analysis = ws / "analysis.md"
        analysis.write_text("The module `existing.py` parses.\n", encoding="utf-8")
        spec = ws / "plan.txt"
        spec.write_text("MY PRECIOUS SPEC", encoding="utf-8")
        agent = _make_agent(ws, "Update `existing.py` for speed.\n")

        tokens = [str(analysis), str(spec)]  # output == an existing file
        rc = asyncio.run(PlanCommand().execute(tokens, agent))

        assert rc is True
        assert spec.read_text(encoding="utf-8") == "MY PRECIOUS SPEC"
        # The LLM must not even have been asked to generate.
        agent.llm.chat.assert_not_awaited()

    def test_plan_force_still_refuses_input_clobber(self, ws: Path) -> None:
        # --force may replace an existing OUTPUT, but never the source document
        # being consumed: here the analysis is named as both input and output.
        analysis = ws / "analysis.md"
        analysis.write_text("The module `existing.py` parses.\n", encoding="utf-8")
        agent = _make_agent(ws, "Update `existing.py`.\n")

        rc = asyncio.run(
            PlanCommand().execute([str(analysis), str(analysis), "--force"], agent)
        )
        assert rc is True
        assert analysis.read_text(encoding="utf-8") == (
            "The module `existing.py` parses.\n"
        )
        agent.llm.chat.assert_not_awaited()


class TestStandaloneCommands:
    def test_plan_halts_on_hallucinated_modify_target(self, ws: Path) -> None:
        analysis = ws / "analysis.md"
        analysis.write_text("The module `existing.py` parses.\n", encoding="utf-8")
        plan_md = ws / "plan.md"
        agent = _make_agent(ws, "1. Update `ghost.py` — refactor internals\n")
        rc = asyncio.run(PlanCommand().execute([str(analysis), str(plan_md)], agent))
        assert rc is True
        assert not plan_md.exists()  # autonomous default DECLINED

    def test_plan_force_writes_with_report(self, ws: Path) -> None:
        analysis = ws / "analysis.md"
        analysis.write_text("The module `existing.py` parses.\n", encoding="utf-8")
        plan_md = ws / "plan.md"
        agent = _make_agent(ws, "Touch `missing_thing.py`.\n")
        rc = asyncio.run(
            PlanCommand().execute([str(analysis), str(plan_md), "--force"], agent)
        )
        assert rc is True
        content = plan_md.read_text(encoding="utf-8")
        assert "Verification Report" in content

    def test_plan_accepts_repl_quoted_paths(self, ws: Path) -> None:
        """Quoted positional paths must work (REPL keeps the quotes).

        Regression: ``plan "C:\\dir\\a.md" "C:\\dir\\b.md"`` reached
        ``open()`` as the literal string ``'"C:\\dir\\a.md"'`` because the REPL
        tokenizes with ``shlex.split(..., posix=False)``, which keeps quotes —
        raising ``OSError: [Errno 22] Invalid argument`` on Windows.
        """
        analysis = ws / "analysis space.md"  # space forces real quoting
        analysis.write_text("The module `existing.py` parses.\n", encoding="utf-8")
        plan_md = ws / "plan out.md"
        agent = _make_agent(ws, "Update `existing.py` for speed.\n")
        # Tokenize exactly like the REPL (posix=False keeps the quotes).
        tokens = shlex.split(f'"{analysis}" "{plan_md}" --force', posix=False)
        assert tokens[0].startswith('"'), "REPL must hand over quoted tokens"
        rc = asyncio.run(PlanCommand().execute(tokens, agent))
        assert rc is True
        assert plan_md.is_file()
        # No file may be created next to the workspace under a quoted name.
        assert not list(ws.glob('"*'))

    def test_entities_halt_on_broken_blocks(self, ws: Path) -> None:
        analysis = ws / "analysis.md"
        analysis.write_text("x\n", encoding="utf-8")
        ent_md = ws / "entities.md"
        agent = _make_agent(ws, "```python\ndef broken(:\n```\n")
        rc = asyncio.run(EntitiesCommand().execute([str(analysis), str(ent_md)], agent))
        assert rc is True
        assert not ent_md.exists()

    def test_taskplan_halt_on_duplicate_defs(self, ws: Path) -> None:
        (ws / "a_mod.py").write_text("def handle(): ...\n", encoding="utf-8")
        (ws / "b_mod.py").write_text("def handle(): ...\n", encoding="utf-8")
        analysis = ws / "analysis.md"
        analysis.write_text("x\n", encoding="utf-8")
        plan_md = ws / "plan.md"
        plan_md.write_text("# Plan\n", encoding="utf-8")
        tasks_md = ws / "tasks.md"
        agent = _make_agent(ws, "1. `a_mod.py` — update\n2. `b_mod.py` — update\n")
        rc = asyncio.run(
            TaskplanCommand().execute(
                [str(analysis), str(plan_md), str(tasks_md)], agent
            )
        )
        assert rc is True
        assert not tasks_md.exists()

    def test_taskplan_clean_writes_without_report(self, ws: Path) -> None:
        analysis = ws / "analysis.md"
        analysis.write_text("x\n", encoding="utf-8")
        plan_md = ws / "plan.md"
        plan_md.write_text("# Plan\n", encoding="utf-8")
        tasks_md = ws / "tasks.md"
        agent = _make_agent(ws, "1. `existing.py` — extend parser\n")
        rc = asyncio.run(
            TaskplanCommand().execute(
                [str(analysis), str(plan_md), str(tasks_md)], agent
            )
        )
        assert rc is True
        content = tasks_md.read_text(encoding="utf-8")
        assert "Verification Report" not in content


# ---------------------------------------------------------------------------
# workflow shared gate
# ---------------------------------------------------------------------------


class TestWorkflowPlanDocGate:
    def test_clean_content_returned_unchanged(self, ws: Path) -> None:
        content = "1. `existing.py` — extend parser\n"
        out = _plan_doc_gate("taskplan", content, str(ws), force=False)
        assert out == content

    def test_flagged_force_returns_content_with_report(self, ws: Path) -> None:
        content = "Touch `missing_thing.py`.\n"
        out = _plan_doc_gate("plan", content, str(ws), force=True)
        assert out is not None
        assert "Verification Report" in out

    def test_flagged_autonomous_halts(self, ws: Path) -> None:
        assert (
            _plan_doc_gate(
                "taskplan",
                "1. [MODIFY] `ghost.py` — x\n",
                str(ws),
                force=False,
            )
            is None
        )

    def test_all_workflow_write_sites_use_the_gate(self) -> None:
        import inspect

        src = inspect.getsource(
            __import__("agent_core.commands.workflow_cmd", fromlist=["_plan_doc_gate"])
        )
        # 9 inline write sites (3 branches × plan/entities/taskplan) + 1 def.
        assert src.count("_plan_doc_gate(") >= 10
        assert 'f.write(strip_reasoning(r, mode="light"))' not in src


# ---------------------------------------------------------------------------
# structural validity: fabricated / malformed documents never score clean
# ---------------------------------------------------------------------------

#: The exact envelope shape a 1.5B branch model produced for the plan prompt
#: on 2026-10-15 (workflow run 2026-10-15_14-03-37) — a hallucinated tool
#: result for a foreign training-data path, written verbatim as
#: ``project_plan.md`` because it contained no backticked paths to check.
_HALLUCINATED_PLAN_ENVELOPE = """{
  "status": "success",
  "type": "text",
  "filename": "/home/josh56/repos/agent-harness/agent-harness/agent.py",
  "content": "import os\\nimport sys\\n",
  "start_line": 1,
  "total_lines": 115,
  "truncated": false
}"""


class TestStructuralValidity:
    def test_tool_result_envelope_flagged_for_every_doc_kind(self, ws: Path) -> None:
        for kind in ("plan", "taskplan", "entities"):
            result = check_doc(kind, _HALLUCINATED_PLAN_ENVELOPE, str(ws))
            assert not result.clean, kind
            assert any("JSON envelope" in f for f in result.findings), kind

    def test_envelope_gate_halts_in_autonomous_mode(self, ws: Path) -> None:
        assert (
            _plan_doc_gate(
                "plan",
                _HALLUCINATED_PLAN_ENVELOPE,
                str(ws),
                force=False,
            )
            is None
        )

    def test_foreign_absolute_path_flagged(self, ws: Path) -> None:
        result = check_doc(
            "plan",
            "# Plan\n\nUpdate `/home/somebody/other_repo/agent.py`.\n",
            str(ws),
        )
        assert not result.clean
        assert any("outside the workspace" in f for f in result.findings)

    def test_workspace_internal_absolute_path_clean(self, ws: Path) -> None:
        inside = ws / "existing.py"
        result = check_doc("plan", f"# Plan\n\nTouch `{inside}`.\n", str(ws))
        assert result.clean

    def test_fabricated_tool_xml_flagged(self, ws: Path) -> None:
        result = check_doc(
            "plan",
            '# Plan\n\n<definitions path="path/to/thing.py" />\n',
            str(ws),
        )
        assert not result.clean
        assert any("fabricated tool-call XML" in f for f in result.findings)

    def test_entities_without_fences_flagged(self, ws: Path) -> None:
        result = check_doc("entities", "no code here at all\n", str(ws))
        assert not result.clean
        assert any("no ```python" in f for f in result.findings)

    def test_plan_without_markdown_structure_flagged(self, ws: Path) -> None:
        result = check_doc("plan", "just a flat paragraph of prose.\n", str(ws))
        assert not result.clean
        assert any("no markdown headings" in f for f in result.findings)

    def test_valid_plan_with_headings_stays_clean(self, ws: Path) -> None:
        content = "# Plan\n\n- Update `existing.py` for speed.\n"
        assert check_doc("plan", content, str(ws)).clean


class TestLooksLikePath:
    """Only real file-path claims are checked; globs, URLs and anchors are not."""

    @pytest.mark.parametrize("token", ["*.py", "agent_*.py", "agent?.py"])
    def test_glob_tokens_are_not_claims(self, token: str) -> None:
        assert _looks_like_path(token) is False

    @pytest.mark.parametrize(
        "token",
        ["#section.py", "http://example.com/a.py", "https://example.com/a.py"],
    )
    def test_anchor_and_url_tokens_are_not_claims(self, token: str) -> None:
        assert _looks_like_path(token) is False

    def test_dot_slash_dot_prefix_is_not_a_claim(self) -> None:
        """``./.something.py`` names a hidden dir relative to cwd, not a plan target."""
        assert _looks_like_path("./.cache/x.py") is False

    @pytest.mark.parametrize("token", ["agent.py", "./agent.py", "docs/plan.md"])
    def test_plain_paths_are_claims(self, token: str) -> None:
        assert _looks_like_path(token) is True


class TestNormalization:
    """`_norm` strips repeated leading `./` but never eats an absolute root."""

    def test_repeated_dot_slash_is_stripped(self) -> None:
        assert _norm("././agent.py") == "agent.py"

    def test_windows_separator_becomes_forward_slash(self) -> None:
        assert _norm(r"agent_core\file.py") == "agent_core/file.py"

    def test_absolute_posix_root_is_preserved(self) -> None:
        assert _norm("/home/somebody/agent.py") == "/home/somebody/agent.py"


class TestTopLevelNames:
    """Top-level symbol extraction, and the unreadable-file signal."""

    def test_collects_classes_and_functions(self, tmp_path: Path) -> None:
        mod = tmp_path / "m.py"
        mod.write_text(
            "class A: ...\ndef f(): ...\nasync def g(): ...\nX = 1\n",
            encoding="utf-8",
        )
        names, err = _top_level_names(mod)
        assert err is None
        assert names == ["A", "f", "g"]

    def test_syntax_error_is_reported_not_raised(self, tmp_path: Path) -> None:
        mod = tmp_path / "broken.py"
        mod.write_text("def f(:\n", encoding="utf-8")
        names, err = _top_level_names(mod)
        assert names == []
        assert err == "unreadable (SyntaxError)"

    def test_missing_file_is_reported_not_raised(self, tmp_path: Path) -> None:
        names, err = _top_level_names(tmp_path / "nope.py")
        assert names == []
        assert err == "unreadable (FileNotFoundError)"


class TestDuplicateDefinitionsEdgeCases:
    """Non-.py paths are ignored; an unparsable module is a finding, not a crash."""

    def test_non_python_paths_are_skipped(self, tmp_path: Path) -> None:
        (tmp_path / "notes.md").write_text("def f(): ...\n", encoding="utf-8")
        assert _duplicate_definitions(["notes.md"], tmp_path) == []

    def test_missing_python_file_is_skipped(self, tmp_path: Path) -> None:
        assert _duplicate_definitions(["ghost.py"], tmp_path) == []

    def test_unparsable_module_is_flagged(self, tmp_path: Path) -> None:
        (tmp_path / "broken.py").write_text("def f(:\n", encoding="utf-8")
        problems = _duplicate_definitions(["broken.py"], tmp_path)
        assert problems == ["`broken.py` — unreadable (SyntaxError)"]

    def test_duplicate_only_within_same_directory(self, tmp_path: Path) -> None:
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        (tmp_path / "a" / "one.py").write_text("def f(): ...\n", encoding="utf-8")
        (tmp_path / "b" / "two.py").write_text("def f(): ...\n", encoding="utf-8")
        assert _duplicate_definitions(["a/one.py", "b/two.py"], tmp_path) == []


class TestEntitiesAssignmentNames:
    """Top-level assignments count as entity names; imports and expressions do not."""

    def test_duplicate_assignment_across_blocks_is_flagged(
        self, tmp_path: Path
    ) -> None:
        text = (
            "```python\nPARAMS = 3\n```\n"
            "```python\nPARAMS = 4\n```\n"
        )
        result = verify_entities_doc(text, tmp_path)
        assert not result.clean
        assert any("`PARAMS` defined 2" in f for f in result.findings)

    def test_imports_and_expressions_are_not_entities(self, tmp_path: Path) -> None:
        """`import` nodes and bare calls carry no top-level name to collide on."""
        text = (
            "```python\nimport os\nprint('hi')\n```\n"
            "```python\nimport os\nprint('bye')\n```\n"
        )
        assert verify_entities_doc(text, tmp_path).clean


class TestJsonEnvelopeDetection:
    """A promise of JSON that does not parse still counts if it is envelope-shaped."""

    def test_malformed_envelope_with_keys_is_detected(self) -> None:
        text = '{"content": "broken", "filename": "project_plan.md",,}'
        assert _json_tool_envelope(text) is True

    def test_malformed_json_without_envelope_keys_is_not(self) -> None:
        assert _json_tool_envelope('{"content": "x",,}') is False

    def test_plain_prose_is_not_an_envelope(self) -> None:
        assert _json_tool_envelope("# Plan\n\ncontent is prose\n") is False

    def test_valid_envelope_is_detected(self) -> None:
        assert _json_tool_envelope('{"content": "x", "filename": "f.md"}') is True


class TestForeignAbsPaths:
    """An absolute path that resolves inside the workspace is never 'foreign'."""

    def test_new_file_inside_workspace_is_not_foreign(self, tmp_path: Path) -> None:
        candidate = tmp_path / "not_created_yet.py"
        assert _foreign_abs_paths(f"see {candidate}", tmp_path) == []

    def test_path_outside_workspace_is_foreign(self, tmp_path: Path) -> None:
        assert _foreign_abs_paths("see /home/somebody/other/agent.py", tmp_path) == [
            "/home/somebody/other/agent.py"
        ]


class TestPlanVerifierClass:
    """The `PlanVerifier` facade delegates to the module-level checks."""

    def test_verify_affected_files_exist_delegates(self, ws: Path) -> None:
        verifier = PlanVerifier(ws)
        assert verifier.workspace == ws
        clean = verifier.verify_affected_files_exist("Update `existing.py`.\n")
        assert clean.clean is True
        flagged = verifier.verify_affected_files_exist("Update `ghost.py`.\n")
        assert flagged.clean is False

    def test_verify_schema_compliance_accepts_a_valid_plan(
        self, tmp_path: Path
    ) -> None:
        ok, errors = PlanVerifier(tmp_path).verify_schema_compliance(
            "# Proposed Plan\n\n## Tasks\n\n- do the thing\n"
        )
        assert ok is True
        assert errors == []

    def test_verify_schema_compliance_reports_missing_parts(
        self, tmp_path: Path
    ) -> None:
        ok, errors = PlanVerifier(tmp_path).verify_schema_compliance("no structure\n")
        assert ok is False
        assert any("Missing required heading" in e for e in errors)

    @pytest.mark.parametrize(
        "line",
        [
            "run rm -rf / to clean up",
            "then git reset --hard HEAD~1",
            "and git clean -f -d",
            "del /s /q everything",
            "format C: at the end",
        ],
    )
    def test_verify_no_unsupported_operations_blocks_dangerous_lines(
        self, tmp_path: Path, line: str
    ) -> None:
        ok, violations = PlanVerifier(tmp_path).verify_no_unsupported_operations(
            f"# Proposed Plan\n\n- {line}\n"
        )
        assert ok is False
        assert len(violations) == 1
        assert "Unsupported operation found" in violations[0]

    def test_verify_no_unsupported_operations_passes_a_safe_plan(
        self, tmp_path: Path
    ) -> None:
        ok, violations = PlanVerifier(tmp_path).verify_no_unsupported_operations(
            "# Proposed Plan\n\n- run python -m pytest\n"
        )
        assert ok is True
        assert violations == []
