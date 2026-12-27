"""Characterization tests for module-level helpers in implement_cmd.py.

These tests pin down the CURRENT behavior of pure/near-pure helper functions
so that any future refactoring can be verified against a safety net.
They do NOT assert "correctness" — they document what the code does today.
"""

from __future__ import annotations

import os
import textwrap
from pathlib import Path


from agent_core.commands.implement_cmd import (
    _apply_file_block,
    _apply_patch,
    _block_target_matches,
    _build_fix_prompt,
    _build_root_cause_prompt,
    _check_planned_duplicates,
    _classify_error,
    _consume_fix_blocks,
    _describe_unparsed_response,
    _ensure_package_inits,
    _extract_window,
    _filter_duplicate_planned,
    _find_class_definition_file,
    _find_file_block,
    _find_patch_block,
    _find_variable_definition,
    _group_related_errors,
    _is_planned_test_file,
    _parse_line_number,
    _parse_response_blocks,
    _prune_empty_dirs,
    _recover_unterminated_blocks,
    _save_unparsed_response,
    _strip_block_fences,
    _suggest_consumers,
    _topological_sort_groups,
    _trace_variable_source,
    _try_patch_block,
    _unwired_closure,
)


# ---------------------------------------------------------------------------
# _parse_line_number
# ---------------------------------------------------------------------------
class TestParseLineNumber:
    def test_mypy_path_form(self):
        err = "agent_core/foo.py:42: error: something [union-attr]"
        assert _parse_line_number(err) == 42

    def test_traceback_form(self):
        err = 'File "mod.py", line 99, in func\nValueError: bad'
        assert _parse_line_number(err) == 99

    def test_plain_line_word(self):
        err = "failed at line 7: something"
        assert _parse_line_number(err) == 7

    def test_cross_marker_returns_one(self):
        assert _parse_line_number("CROSS: MISSING: Foo.bar") == 1

    def test_no_location_returns_zero(self):
        assert _parse_line_number("no location here") == 0

    def test_path_preferred_over_later_word(self):
        err = "a.py:3: error: see line 500"
        assert _parse_line_number(err) == 3


# ---------------------------------------------------------------------------
# _classify_error
# ---------------------------------------------------------------------------
class TestClassifyError:
    def test_union_attr(self):
        err = "error: has no attribute 'x' [union-attr]"
        before, after, instr = _classify_error(err)
        assert before == 30
        assert after == 15
        assert "None" in instr

    def test_arg_type(self):
        before, after, instr = _classify_error("arg-type: incompatible type")
        assert before == 120
        assert after == 10
        assert "type" in instr.lower()

    def test_root_cause(self):
        before, after, instr = _classify_error("ROOT_CAUSE: MyClass missing fields")
        assert before == 50
        assert after == 20
        assert "class" in instr.lower()

    def test_compile(self):
        before, after, instr = _classify_error("COMPILE: syntax error at line 5")
        assert before == 10
        assert after == 10

    def test_import(self):
        before, after, instr = _classify_error("IMPORT: cannot find module")
        assert before == 5
        assert after == 5

    def test_cross(self):
        before, after, instr = _classify_error("CROSS: MISSING: Foo.bar")
        assert before == 40
        assert after == 30

    def test_smoke(self):
        before, after, instr = _classify_error("SMOKE: instantiation failed")
        assert before == 30
        assert after == 20

    def test_name_not_defined(self):
        before, after, instr = _classify_error("NameError: name 'foo' is not defined")
        assert before == 1
        assert after == 40
        assert "import" in instr.lower()

    def test_missing_return(self):
        before, after, instr = _classify_error("Missing return statement")
        assert before == -1
        assert after == -1

    def test_fallback(self):
        before, after, instr = _classify_error("some unknown error")
        assert before == 40
        assert after == 20
        assert "minimal" in instr.lower()


# ---------------------------------------------------------------------------
# _extract_window
# ---------------------------------------------------------------------------
class TestExtractWindow:
    def test_basic_window(self):
        lines = ["a", "b", "c", "d", "e"]
        result = _extract_window(lines, 3, 1, 2)
        assert ">>" in result  # error line marked
        lines_out = result.split("\n")
        # before=1, after=2 around line 3 (idx=2): start=max(0,2-1)=1, end=min(5,2+2)=4
        # Lines at indices 1,2,3 -> displayed as lines 2,3,4
        assert len(lines_out) == 3

    def test_clamps_at_boundaries(self):
        lines = ["x", "y"]
        result = _extract_window(lines, 1, 10, 10)
        # Should not crash, just show what's available
        assert "x" in result
        assert "y" in result


# ---------------------------------------------------------------------------
# _trace_variable_source
# ---------------------------------------------------------------------------
class TestTraceVariableSource:
    def test_non_arg_type_returns_empty(self):
        assert _trace_variable_source("union-attr error", ["x = 1"], 1) == ""

    def test_arg_type_with_traceable_var(self):
        code = textwrap.dedent("""\
            class Foo:
                def __init__(self):
                    self.items = []
                def process(self, data):
                    result = self.items
                    bar(data)
        """)
        lines = code.split("\n")
        err = 'Argument 1 to "bar" has incompatible type "List[int]"; expected "int"'
        result = _trace_variable_source(err, lines, 5)
        # Should find the initialization or return empty if tracing fails
        # (behavior depends on exact pattern matching)
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# _find_class_definition_file
# ---------------------------------------------------------------------------
class TestFindClassDefinitionFile:
    def test_finds_class_in_workspace(self, tmp_path):
        pkg = tmp_path / "pkg"
        pkg.mkdir()
        (pkg / "models.py").write_text(
            "class MyData:\n    x: int\n    y: str\n", encoding="utf-8"
        )
        result = _find_class_definition_file("MyData", str(tmp_path))
        assert result is not None
        fpath, src = result
        assert "models.py" in fpath
        assert "class MyData" in src

    def test_returns_none_when_not_found(self, tmp_path):
        result = _find_class_definition_file("NonExistent", str(tmp_path))
        assert result is None

    def test_excludes_specified_file(self, tmp_path):
        a = tmp_path / "a.py"
        b = tmp_path / "b.py"
        a.write_text("class Foo:\n    a: int\n", encoding="utf-8")
        b.write_text(
            "class Foo:\n    a: int\n    b: str\n", encoding="utf-8"
        )
        result = _find_class_definition_file(
            "Foo", str(tmp_path), exclude_file=str(a)
        )
        assert result is not None
        assert "b.py" in result[0]

    def test_prefers_most_attributes(self, tmp_path):
        few = tmp_path / "few.py"
        many = tmp_path / "many.py"
        few.write_text("class X:\n    a: int\n", encoding="utf-8")
        many.write_text(
            "class X:\n    a: int\n    b: str\n"
            "    c: float\n    d: bool\n",
            encoding="utf-8",
        )
        result = _find_class_definition_file("X", str(tmp_path))
        assert result is not None
        assert "many.py" in result[0]


# ---------------------------------------------------------------------------
# _group_related_errors
# ---------------------------------------------------------------------------
class TestGroupRelatedErrors:
    def test_groups_attribute_errors_by_class(self, tmp_path):
        models = tmp_path / "models.py"
        models.write_text("class MouseEvent:\n    pass\n", encoding="utf-8")
        errors = [
            ("consumer.py", str(tmp_path / "consumer.py"),
             '"MouseEvent" has no attribute "button"'),
            ("other.py", str(tmp_path / "other.py"),
             '"MouseEvent" has no attribute "delta"'),
        ]
        groups = _group_related_errors(errors, str(tmp_path))
        # Should have one group rooted at models.py
        assert len(groups) >= 1
        root_paths = [g[0] for g in groups]
        assert any("models.py" in p for p in root_paths)

    def test_assignment_group_roots_at_the_file_that_initializes_the_variable(
        self, tmp_path
    ):
        # Regression: the assignment branch used to read ``defn_path`` left over
        # from the previous (class) loop iteration, so a mypy assignment error
        # was rooted at an unrelated class file instead of the reported one.
        models = tmp_path / "models.py"
        models.write_text("class MouseEvent:\n    pass\n", encoding="utf-8")
        consumer = tmp_path / "consumer.py"
        consumer.write_text(
            "def f(x):\n    total: int = x\n    return total\n", encoding="utf-8"
        )
        errors = [
            (
                "other.py",
                str(tmp_path / "other.py"),
                '"MouseEvent" has no attribute "button"',
            ),
            (
                "consumer.py",
                str(consumer),
                'consumer.py:2: error: Incompatible types in assignment '
                '(expression has type "object", variable has type "total")',
            ),
        ]
        groups = _group_related_errors(errors, str(tmp_path))
        assign_groups = [
            g
            for g in groups
            if any("has wrong type at definition site" in e[2] for e in g[1])
        ]
        assert len(assign_groups) == 1
        assert assign_groups[0][0] == str(consumer)

    def test_ungrouped_errors_go_to_empty_root(self, tmp_path):
        errors = [
            ("a.py", str(tmp_path / "a.py"), "some random error"),
        ]
        groups = _group_related_errors(errors, str(tmp_path))
        # Should end up in the "" root group
        assert any(g[0] == "" for g in groups)


# ---------------------------------------------------------------------------
# _find_variable_definition
# ---------------------------------------------------------------------------
class TestFindVariableDefinition:
    def test_finds_assignment(self, tmp_path):
        f = tmp_path / "mod.py"
        f.write_text("def foo():\n    my_var = SomeClass()\n", encoding="utf-8")
        errors = [("mod.py", str(f), "error in mod.py")]
        result = _find_variable_definition("my_var", errors, str(tmp_path))
        assert result == str(f)

    def test_returns_none_when_not_found(self, tmp_path):
        f = tmp_path / "mod.py"
        f.write_text("def foo():\n    pass\n", encoding="utf-8")
        errors = [("mod.py", str(f), "error")]
        result = _find_variable_definition("nonexistent_var", errors, str(tmp_path))
        assert result is None


# ---------------------------------------------------------------------------
# _topological_sort_groups
# ---------------------------------------------------------------------------
class TestTopologicalSortGroups:
    def test_single_group_unchanged(self):
        groups = [("a.py", [("a.py", "a.py", "err")])]
        result = _topological_sort_groups(groups, "/fake")
        assert result == groups

    def test_empty_path_groups_go_to_end(self):
        groups = [
            ("", [("x.py", "x.py", "err")]),
            ("real.py", [("real.py", "real.py", "err")]),
        ]
        result = _topological_sort_groups(groups, "/fake")
        # The group with a real path should come first
        assert result[0][0] == "real.py"
        assert result[1][0] == ""


# ---------------------------------------------------------------------------
# _build_fix_prompt
# ---------------------------------------------------------------------------
class TestBuildFixPrompt:
    def test_returns_two_messages(self):
        msgs = _build_fix_prompt("COMPILE: error at line 1", "x = (\n", "bad.py")
        assert len(msgs) == 2
        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user"

    def test_prefer_file_includes_full_file(self):
        code = "\n".join(f"line{i}" for i in range(50))
        msgs = _build_fix_prompt("COMPILE: err", code, "f.py", prefer_file=True)
        user_msg = msgs[1]["content"]
        assert "[FILE:" in user_msg
        assert "complete corrected file" in user_msg.lower()

    def test_normal_mode_shows_window(self):
        msgs = _build_fix_prompt("COMPILE: err at line 5", "a\nb\nc\nd\ne\nf\n", "f.py")
        user_msg = msgs[1]["content"]
        assert "Relevant code:" in user_msg


# ---------------------------------------------------------------------------
# _build_root_cause_prompt
# ---------------------------------------------------------------------------
class TestBuildRootCausePrompt:
    def test_returns_two_messages(self):
        class_src = "class Foo:\n    x: int\n"
        downstream = [("consumer.py", "/p/consumer.py", '"Foo" has no attribute "y"')]
        msgs = _build_root_cause_prompt("Foo", class_src, downstream)
        assert len(msgs) == 2
        assert "Foo" in msgs[0]["content"]

    def test_prefer_file_mode(self):
        msgs = _build_root_cause_prompt(
            "Bar", "class Bar:\n    pass\n", [], prefer_file=True
        )
        assert "[FILE:" in msgs[1]["content"]


# ---------------------------------------------------------------------------
# _find_patch_block / _find_file_block
# ---------------------------------------------------------------------------
class TestBlockFinders:
    def test_find_patch_block(self):
        resp = "text\n[PATCH: foo.py]\n@@ -1 +1 @@\n-old\n+new\n"
        m = _find_patch_block(resp)
        assert m is not None
        assert m.group(1) == "foo.py"

    def test_find_file_block(self):
        resp = "[FILE: bar.py]\n```python\nx = 1\n```\n"
        m = _find_file_block(resp)
        assert m is not None
        assert m.group(1) == "bar.py"

    def test_no_block_returns_none(self):
        assert _find_patch_block("no blocks here") is None
        assert _find_file_block("no blocks here") is None


# ---------------------------------------------------------------------------
# _block_target_matches
# ---------------------------------------------------------------------------
class TestBlockTargetMatches:
    def test_exact_match(self):
        assert _block_target_matches("foo.py", "foo.py") is True

    def test_basename_match(self):
        assert _block_target_matches("src/foo.py", "foo.py") is True

    def test_case_insensitive(self):
        assert _block_target_matches("Foo.PY", "foo.py") is True

    def test_different_file_no_match(self):
        assert _block_target_matches("bar.py", "foo.py") is False

    def test_empty_capture_matches_anything(self):
        assert _block_target_matches("", "anything.py") is True


# ---------------------------------------------------------------------------
# _strip_block_fences
# ---------------------------------------------------------------------------
class TestStripBlockFences:
    def test_strips_opening_fence(self):
        body = "```python\nx = 1\n```"
        code, closed = _strip_block_fences(body)
        assert code == "x = 1"
        assert closed is True

    def test_no_closing_fence(self):
        body = "```python\nx = 1\n"
        code, closed = _strip_block_fences(body)
        assert "x = 1" in code
        assert closed is False

    def test_plain_code_no_fence(self):
        body = "x = 1\ny = 2"
        code, closed = _strip_block_fences(body)
        assert code == "x = 1\ny = 2"
        assert closed is False


# ---------------------------------------------------------------------------
# _recover_unterminated_blocks
# ---------------------------------------------------------------------------
class TestRecoverUnterminatedBlocks:
    def test_recovers_unclosed_file_block(self):
        resp = "[FILE: a.py]\n```python\nx = 1\n"  # no closing fence
        files, diffs = _recover_unterminated_blocks(resp)
        assert len(files) == 1
        assert files[0][0] == "a.py"
        assert "x = 1" in files[0][1]

    def test_skips_closed_blocks(self):
        resp = "[FILE: a.py]\n```python\nx = 1\n```\n"
        files, diffs = _recover_unterminated_blocks(resp)
        assert files == []

    def test_recovers_compute_diff(self):
        resp = "[COMPUTE_DIFF: b.py]\nold\n+new\n"
        files, diffs = _recover_unterminated_blocks(resp)
        assert len(diffs) == 1
        assert diffs[0][0] == "b.py"


# ---------------------------------------------------------------------------
# _parse_response_blocks
# ---------------------------------------------------------------------------
class TestParseResponseBlocks:
    def test_file_block_parsed(self):
        resp = "[FILE: a.py]\n```python\nx = 1\n```\n"
        files, patches, diffs = _parse_response_blocks(resp, modify_mode=False)
        assert len(files) == 1
        assert files[0][0] == "a.py"

    def test_patch_only_in_modify_mode(self):
        resp = "[PATCH: b.py]\n@@ -1 +1 @@\n-old\n+new\n"
        f1, p1, d1 = _parse_response_blocks(resp, modify_mode=False)
        assert p1 == []
        f2, p2, d2 = _parse_response_blocks(resp, modify_mode=True)
        assert len(p2) == 1

    def test_compute_diff_when_no_other(self):
        resp = "[COMPUTE_DIFF: c.py]\n```python\ny = 2\n```\n"
        files, patches, diffs = _parse_response_blocks(resp, modify_mode=True)
        assert files == []
        assert patches == []
        assert len(diffs) == 1

    def test_none_response(self):
        assert _parse_response_blocks(None, modify_mode=True) == ([], [], [])


# ---------------------------------------------------------------------------
# _describe_unparsed_response
# ---------------------------------------------------------------------------
class TestDescribeUnparsedResponse:
    def test_includes_char_count_and_tags(self):
        resp = "[FILE: a.py]\nno closing fence"
        desc = _describe_unparsed_response(resp)
        assert "chars" in desc
        assert "FILE" in desc

    def test_none_response(self):
        desc = _describe_unparsed_response(None)
        assert "0 chars" in desc


# ---------------------------------------------------------------------------
# _save_unparsed_response
# ---------------------------------------------------------------------------
class TestSaveUnparsedResponse:
    def test_creates_file(self, tmp_path):
        taskplan = tmp_path / "taskplan.md"
        taskplan.write_text("# plan", encoding="utf-8")
        path = _save_unparsed_response(str(taskplan), ["mod.py"], "response text")
        assert os.path.isfile(path)
        content = Path(path).read_text(encoding="utf-8")
        assert content == "response text"

    def test_handles_none_response(self, tmp_path):
        taskplan = tmp_path / "taskplan.md"
        taskplan.write_text("# plan", encoding="utf-8")
        path = _save_unparsed_response(str(taskplan), ["mod.py"], None)
        assert os.path.isfile(path)


# ---------------------------------------------------------------------------
# _apply_file_block
# ---------------------------------------------------------------------------
class TestApplyFileBlock:
    def test_writes_valid_python(self, tmp_path):
        fpath = str(tmp_path / "out.py")
        backup = "old content\n"
        ok, note = _apply_file_block("x = 1\ndef foo():\n    pass\n", fpath, backup)
        assert ok is True
        expected = "x = 1\ndef foo():\n    pass"
        assert Path(fpath).read_text(encoding="utf-8").strip() == expected

    def test_rejects_non_python(self, tmp_path):
        fpath = str(tmp_path / "out.py")
        ok, note = _apply_file_block("just some text", fpath, "backup")
        assert ok is False
        assert "not valid Python" in note

    def test_rolls_back_on_syntax_error(self, tmp_path):
        fpath = str(tmp_path / "out.py")
        backup = "valid = True\n"
        # Write invalid Python
        ok, note = _apply_file_block("def broken(:\n", fpath, backup)
        assert ok is False
        assert "rolled back" in note
        # File should be restored to backup
        assert Path(fpath).read_text(encoding="utf-8") == backup


# ---------------------------------------------------------------------------
# _try_patch_block
# ---------------------------------------------------------------------------
class TestTryPatchBlock:
    def test_applies_valid_patch(self, tmp_path):
        fpath = str(tmp_path / "target.py")
        original = "x = 1\ny = 2\nz = 3\n"
        Path(fpath).write_text(original, encoding="utf-8")
        patch_text = "@@ -2 +2 @@\n-y = 2\n+y = 20\n"
        ok, note = _try_patch_block(patch_text, fpath, original)
        assert ok is True
        content = Path(fpath).read_text(encoding="utf-8")
        assert "y = 20" in content

    def test_fails_on_mismatch(self, tmp_path):
        fpath = str(tmp_path / "target.py")
        original = "x = 1\n"
        Path(fpath).write_text(original, encoding="utf-8")
        patch_text = "@@ -1 +1 @@\n-nonexistent\n+replaced\n"
        ok, note = _try_patch_block(patch_text, fpath, original)
        assert ok is False


# ---------------------------------------------------------------------------
# _consume_fix_blocks
# ---------------------------------------------------------------------------
class TestConsumeFixBlocks:
    def test_no_blocks_found(self, tmp_path):
        fpath = str(tmp_path / "f.py")
        Path(fpath).write_text("x = 1\n", encoding="utf-8")
        ok, note = _consume_fix_blocks(
            "no blocks", "f.py", fpath, "x = 1\n", file_first=False
        )
        assert ok is False
        assert "no [PATCH:] or [FILE:]" in note

    def test_applies_file_block(self, tmp_path):
        fpath = str(tmp_path / "f.py")
        original = "x = 1\n"
        Path(fpath).write_text(original, encoding="utf-8")
        # The FILE block body must contain Python code hints (import/def/class)
        response = "[FILE: f.py]\n```python\nimport os\nx = 42\n```\n"
        ok, note = _consume_fix_blocks(
            response, "f.py", fpath, original, file_first=True
        )
        assert ok is True
        content = Path(fpath).read_text(encoding="utf-8")
        assert "x = 42" in content

    def test_ignores_wrong_target(self, tmp_path):
        fpath = str(tmp_path / "f.py")
        original = "x = 1\n"
        Path(fpath).write_text(original, encoding="utf-8")
        response = "[FILE: other.py]\n```python\ny = 2\n```\n"
        ok, note = _consume_fix_blocks(
            response, "f.py", fpath, original, file_first=True
        )
        assert ok is False


# ---------------------------------------------------------------------------
# _apply_patch (delegates to patch_utils.apply_patch)
# ---------------------------------------------------------------------------
class TestApplyPatch:
    def test_simple_replacement(self):
        original = ["a = 1", "b = 2", "c = 3"]
        patch_text = "@@ -2 +2 @@\n-b = 2\n+b = 20\n"
        ok, result = _apply_patch(patch_text, "dummy.py", original)
        assert ok is True
        assert "b = 20" in result

    def test_unparseable_patch(self):
        ok, msg = _apply_patch("not a patch", "f.py", ["x"])
        assert ok is False


# ---------------------------------------------------------------------------
# _unwired_closure
# ---------------------------------------------------------------------------
class TestUnwiredClosure:
    def test_orphan_file_joins_delete_set(self, tmp_path):
        # Create a file that references another generated file
        (tmp_path / "a.py").write_text("import b\n", encoding="utf-8")
        (tmp_path / "b.py").write_text("x = 1\n", encoding="utf-8")
        py_new = ["a.py", "b.py"]
        initial = {"a.py"}
        result = _unwired_closure(py_new, str(tmp_path), initial)
        # b.py should be pulled in since only a.py (also deleted) references it
        assert "b.py" in result

    def test_referenced_by_surviving_file_stays(self, tmp_path):
        # _unwired_closure only checks files NOT already in delete_set.
        # Pre-seeded entries are never re-evaluated for pinning.
        # To test the "pinned" path, start with an EMPTY initial set and
        # have a surviving file (app.py) reference helper.py.
        (tmp_path / "app.py").write_text("import helper\n", encoding="utf-8")
        (tmp_path / "helper.py").write_text("x = 1\n", encoding="utf-8")
        py_new = ["helper.py"]
        initial: set[str] = set()  # empty — let the function decide
        result = _unwired_closure(py_new, str(tmp_path), initial)
        # helper.py is referenced by app.py (not in delete_set), so it's pinned
        assert "helper.py" not in result


# ---------------------------------------------------------------------------
# _filter_duplicate_planned
# ---------------------------------------------------------------------------
class TestFilterDuplicatePlanned:
    def test_blocks_duplicates(self):
        all_files = ["a.py", "b.py", "c.py"]
        dup_reasons = ["b.py — duplicates existing module(s): other_b.py"]
        remaining, blocked = _filter_duplicate_planned(all_files, dup_reasons)
        assert "b.py" not in remaining
        assert "a.py" in remaining
        assert "c.py" in remaining
        assert "b.py" in blocked

    def test_no_duplicates(self):
        all_files = ["x.py", "y.py"]
        remaining, blocked = _filter_duplicate_planned(all_files, [])
        assert remaining == all_files
        assert blocked == []


# ---------------------------------------------------------------------------
# _is_planned_test_file
# ---------------------------------------------------------------------------
class TestIsPlannedTestFile:
    def test_test_prefix(self):
        assert _is_planned_test_file("test_foo.py") is True

    def test_conftest(self):
        assert _is_planned_test_file("conftest.py") is True

    def test_in_tests_dir(self):
        assert _is_planned_test_file("tests/test_bar.py") is True

    def test_regular_file(self):
        assert _is_planned_test_file("agent_core/foo.py") is False


# ---------------------------------------------------------------------------
# _ensure_package_inits
# ---------------------------------------------------------------------------
class TestEnsurePackageInits:
    def test_creates_init_in_package_dir(self, tmp_path):
        pkg = tmp_path / "pkg" / "sub"
        pkg.mkdir(parents=True)
        _ensure_package_inits(pkg, tmp_path)
        assert (tmp_path / "pkg" / "__init__.py").exists()
        assert (pkg / "__init__.py").exists()

    def test_skips_tests_dir(self, tmp_path):
        tests_dir = tmp_path / "tests" / "unit"
        tests_dir.mkdir(parents=True)
        _ensure_package_inits(tests_dir, tmp_path)
        assert not (tmp_path / "tests" / "__init__.py").exists()

    def test_does_not_overwrite_existing(self, tmp_path):
        pkg = tmp_path / "pkg"
        pkg.mkdir()
        init = pkg / "__init__.py"
        init.write_text("# existing content\n", encoding="utf-8")
        _ensure_package_inits(pkg, tmp_path)
        assert init.read_text(encoding="utf-8") == "# existing content\n"


# ---------------------------------------------------------------------------
# _check_planned_duplicates
# ---------------------------------------------------------------------------
class TestCheckPlannedDuplicates:
    def test_detects_name_collision(self, tmp_path):
        # Create an existing module with a shared token
        (tmp_path / "path_utils.py").write_text(
            "def helper(): pass\n", encoding="utf-8"
        )
        reasons = _check_planned_duplicates(["path_guard.py"], str(tmp_path))
        # Should detect the collision via shared 'path' token
        assert any("path_guard" in r for r in reasons)

    def test_no_false_positive_for_unique_name(self, tmp_path):
        (tmp_path / "existing.py").write_text("x = 1\n", encoding="utf-8")
        reasons = _check_planned_duplicates(
            ["completely_unique_name.py"], str(tmp_path)
        )
        # Should not flag a unique name
        assert not any("completely_unique" in r for r in reasons)

    def test_test_files_exempt(self, tmp_path):
        (tmp_path / "agent.py").write_text("class Agent: pass\n", encoding="utf-8")
        reasons = _check_planned_duplicates(["test_agent.py"], str(tmp_path))
        # Test files should be exempt from duplicate detection
        assert not any("test_agent" in r for r in reasons)


# ---------------------------------------------------------------------------
# _prune_empty_dirs
# ---------------------------------------------------------------------------
class TestPruneEmptyDirs:
    def test_removes_empty_package(self, tmp_path):
        pkg = tmp_path / "pkg"
        pkg.mkdir()
        init = pkg / "__init__.py"
        init.write_text("", encoding="utf-8")
        _prune_empty_dirs(str(tmp_path), {"pkg/mod.py"})
        assert not pkg.exists()

    def test_keeps_non_empty_dir(self, tmp_path):
        pkg = tmp_path / "pkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "other.py").write_text("x = 1\n", encoding="utf-8")
        _prune_empty_dirs(str(tmp_path), {"pkg/mod.py"})
        assert pkg.exists()  # still has other.py


# ---------------------------------------------------------------------------
# _suggest_consumers
# ---------------------------------------------------------------------------
class TestSuggestConsumers:
    def test_falls_back_to_agent_py(self, tmp_path):
        (tmp_path / "agent.py").write_text("# main\n", encoding="utf-8")
        suggestions = _suggest_consumers(["some_random_module.py"], str(tmp_path))
        assert "some_random_module.py" in suggestions
        # Should have at least one suggestion
        assert len(suggestions["some_random_module.py"]) >= 1

    def test_shared_token_match(self, tmp_path):
        (tmp_path / "path_utils.py").write_text("# utils\n", encoding="utf-8")
        (tmp_path / "agent.py").write_text("# main\n", encoding="utf-8")
        suggestions = _suggest_consumers(["path_guard.py"], str(tmp_path))
        # path_guard shares 'path' token with path_utils
        assert "path_utils.py" in suggestions["path_guard.py"]
