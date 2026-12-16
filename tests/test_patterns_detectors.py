"""Characterization tests for agent_core.patterns — all 18+ detectors.

Each detector is a pure function: takes source code as a string, returns
a list of (line_number, pattern_name, suggestion) tuples.  These tests
lock down current behaviour so refactoring can proceed safely.
"""

from __future__ import annotations


from agent_core.patterns import (
    analyze,
    detect_bare_except,
    detect_class_conflicts,
    detect_dead_assignment,
    detect_duplicate_imports,
    detect_file_read_in_loop,
    detect_fstring_without_placeholder,
    detect_iter_dict_keys,
    detect_list_append_join,
    detect_missing_context_manager,
    detect_module_collisions,
    detect_mutable_default_arg,
    detect_none_eq,
    detect_redundant_bool_expr,
    detect_regex_in_loop,
    detect_silent_except,
    detect_string_concat_in_loop,
    detect_type_comparison,
    detect_unreachable_code,
    detect_unused_imports,
    detect_walrus_in_comprehension,
    _balance_delta,
    _shared_name_tokens,
    _strip_strings,
    string_literal_rows,
)


# ---------------------------------------------------------------------------
# string_literal_rows
# ---------------------------------------------------------------------------
class TestStringLiteralRows:
    def test_triple_quoted_marks_inner_lines(self):
        src = 'x = """\nline1\nline2\n"""\n'
        rows = string_literal_rows(src)
        # Lines 2,3 are inside the triple-quoted string
        assert 2 in rows
        assert 3 in rows

    def test_single_line_with_escaped_newline(self):
        src = 'code = "if x == None:\\n    return"\n'
        rows = string_literal_rows(src)
        assert 1 in rows  # the line with \\n inside a single-line string

    def test_no_strings_returns_empty(self):
        assert string_literal_rows("x = 1\ny = 2\n") == frozenset()

    def test_caching_returns_same_object(self):
        src = "a = 1\n"
        r1 = string_literal_rows(src)
        r2 = string_literal_rows(src)
        assert r1 is r2  # cached


# ---------------------------------------------------------------------------
# detect_regex_in_loop
# ---------------------------------------------------------------------------
class TestDetectRegexInLoop:
    def test_compile_inside_for_detected(self):
        src = (
            "for item in items:\n"
            "    m = re.compile(r'pattern')\n"
        )
        findings = detect_regex_in_loop(src)
        assert len(findings) == 1
        assert findings[0][1] == "regex_in_loop"

    def test_compile_outside_loop_not_flagged(self):
        src = "m = re.compile(r'pattern')\nfor item in items:\n    pass\n"
        assert detect_regex_in_loop(src) == []

    def test_fstring_pattern_not_hoistable(self):
        src = (
            "for item in items:\n"
            "    m = re.compile(f'{item}')\n"
        )
        # f-string with interpolation → not hoistable → no finding
        assert detect_regex_in_loop(src) == []

    def test_while_loop_detected(self):
        src = (
            "while True:\n"
            "    m = re.search(r'x', s)\n"
        )
        findings = detect_regex_in_loop(src)
        assert len(findings) == 1


# ---------------------------------------------------------------------------
# detect_string_concat_in_loop
# ---------------------------------------------------------------------------
class TestDetectStringConcatInLoop:
    def test_plus_eq_string_detected(self):
        src = (
            "for x in items:\n"
            '    result += "hello"\n'
        )
        findings = detect_string_concat_in_loop(src)
        assert len(findings) == 1
        assert findings[0][1] == "string_concat_in_loop"

    def test_plus_eq_outside_loop_not_flagged(self):
        src = 'result += "hello"\n'
        assert detect_string_concat_in_loop(src) == []

    def test_non_string_plus_eq_not_flagged(self):
        src = (
            "for x in items:\n"
            "    total += 1\n"
        )
        assert detect_string_concat_in_loop(src) == []


# ---------------------------------------------------------------------------
# detect_bare_except
# ---------------------------------------------------------------------------
class TestDetectBareExcept:
    def test_bare_except_detected(self):
        src = "try:\n    pass\nexcept:\n    pass\n"
        findings = detect_bare_except(src)
        assert len(findings) == 1
        assert findings[0][1] == "bare_except"

    def test_typed_except_not_flagged(self):
        src = "try:\n    pass\nexcept ValueError:\n    pass\n"
        assert detect_bare_except(src) == []


# ---------------------------------------------------------------------------
# detect_silent_except
# ---------------------------------------------------------------------------
class TestDetectSilentExcept:
    def test_except_pass_detected(self):
        src = "try:\n    pass\nexcept Exception:\n    pass\n"
        findings = detect_silent_except(src)
        assert len(findings) == 1
        assert findings[0][1] == "silent_except"

    def test_except_with_logging_not_flagged(self):
        src = (
            "try:\n    pass\n"
            "except Exception:\n"
            "    print('error')\n"
        )
        assert detect_silent_except(src) == []

    def test_comment_before_pass_still_detected(self):
        src = (
            "try:\n    pass\n"
            "except Exception:\n"
            "    # ignore\n"
            "    pass\n"
        )
        findings = detect_silent_except(src)
        assert len(findings) == 1


# ---------------------------------------------------------------------------
# detect_duplicate_imports
# ---------------------------------------------------------------------------
class TestDetectDuplicateImports:
    def test_duplicate_import_detected(self):
        src = "import os\nimport os\n"
        findings = detect_duplicate_imports(src)
        assert len(findings) == 1
        assert findings[0][1] == "duplicate_import"

    def test_different_imports_not_flagged(self):
        src = "import os\nimport sys\n"
        assert detect_duplicate_imports(src) == []

    def test_function_level_imports_not_flagged(self):
        src = (
            "def foo():\n"
            "    import os\n"
            "def bar():\n"
            "    import os\n"
        )
        # Indented imports are per-function, not duplicates
        assert detect_duplicate_imports(src) == []


# ---------------------------------------------------------------------------
# detect_missing_context_manager
# ---------------------------------------------------------------------------
class TestDetectMissingContextManager:
    def test_open_without_with_detected(self):
        src = "f = open('data.txt')\ncontent = f.read()\n"
        findings = detect_missing_context_manager(src)
        assert len(findings) == 1
        assert findings[0][1] == "missing_context_manager"

    def test_open_with_with_not_flagged(self):
        src = "with open('data.txt') as f:\n    content = f.read()\n"
        assert detect_missing_context_manager(src) == []

    def test_shadowed_open_not_flagged(self):
        src = (
            "def my_open():\n"
            "    pass\n"
            "f = my_open('x')\n"
        )
        # 'open' is not called here, so no finding regardless
        assert detect_missing_context_manager(src) == []


# ---------------------------------------------------------------------------
# detect_file_read_in_loop
# ---------------------------------------------------------------------------
class TestDetectFileReadInLoop:
    def test_same_file_read_in_loop_detected(self):
        src = (
            "for i in range(10):\n"
            "    with open('config.txt') as f:\n"
            "        data = f.read()\n"
        )
        findings = detect_file_read_in_loop(src)
        assert len(findings) >= 1
        assert any(f[1] == "file_read_in_loop" for f in findings)

    def test_distinct_files_per_iteration_not_flagged(self):
        src = (
            "for fp in files:\n"
            "    with open(fp) as f:\n"
            "        data = f.read()\n"
        )
        # Path changes per iteration → not hoistable → no finding
        findings = detect_file_read_in_loop(src)
        assert len(findings) == 0

    def test_write_mode_not_flagged(self):
        src = (
            "for i in range(10):\n"
            "    with open('out.txt', 'w') as f:\n"
            "        f.write('x')\n"
        )
        findings = detect_file_read_in_loop(src)
        assert len(findings) == 0


# ---------------------------------------------------------------------------
# detect_list_append_join
# ---------------------------------------------------------------------------
class TestDetectListAppendJoin:
    def test_append_then_join_detected(self):
        src = (
            "parts = []\n"
            "for x in items:\n"
            "    parts.append(x)\n"
            "result = ''.join(parts)\n"
        )
        findings = detect_list_append_join(src)
        assert len(findings) == 1
        assert findings[0][1] == "list_append_join"

    def test_append_without_join_not_flagged(self):
        src = (
            "parts = []\n"
            "for x in items:\n"
            "    parts.append(x)\n"
            "result = sorted(parts)\n"
        )
        assert detect_list_append_join(src) == []


# ---------------------------------------------------------------------------
# detect_dead_assignment
# ---------------------------------------------------------------------------
class TestDetectDeadAssignment:
    def test_immediate_overwrite_detected(self):
        src = (
            "def foo():\n"
            "    x = 1\n"
            "    x = 2\n"
            "    return x\n"
        )
        findings = detect_dead_assignment(src)
        assert len(findings) >= 1
        assert any(f[1] == "dead_assignment" for f in findings)

    def test_used_variable_not_flagged(self):
        src = (
            "def foo():\n"
            "    x = 1\n"
            "    return x\n"
        )
        # x is used after assignment → not dead
        findings = detect_dead_assignment(src)
        assert len(findings) == 0

    def test_module_level_not_flagged(self):
        src = "x = 1\ny = 2\nprint(y)\n"
        # Module-level assignments may be imported elsewhere
        findings = detect_dead_assignment(src)
        assert len(findings) == 0


# ---------------------------------------------------------------------------
# detect_unreachable_code
# ---------------------------------------------------------------------------
class TestDetectUnreachableCode:
    def test_code_after_return_detected(self):
        src = (
            "def foo():\n"
            "    return 1\n"
            "    print('unreachable')\n"
        )
        findings = detect_unreachable_code(src)
        assert len(findings) == 1
        assert findings[0][1] == "unreachable_code"

    def test_no_unreachable_when_return_is_last(self):
        src = (
            "def foo():\n"
            "    x = 1\n"
            "    return x\n"
        )
        assert detect_unreachable_code(src) == []

    def test_multiline_return_not_detected_known_limitation(self):
        # The detector tracks per-line balance but does NOT accumulate it
        # across continuation lines, so a multi-line return whose parens
        # close on a later line is not detected.  This documents current behaviour.
        src = (
            "def foo():\n"
            "    return sorted(\n"
            "        set([1, 2]),\n"
            "    )\n"
            "    print('dead')\n"
        )
        findings = detect_unreachable_code(src)
        assert len(findings) == 0  # known limitation: balance not accumulated


# ---------------------------------------------------------------------------
# detect_walrus_in_comprehension
# ---------------------------------------------------------------------------
class TestDetectWalrusInComprehension:
    def test_walrus_in_listcomp_detected(self):
        src = "result = [y := x*2 for x in range(10)]\n"
        findings = detect_walrus_in_comprehension(src)
        assert len(findings) == 1
        assert findings[0][1] == "walrus_in_comprehension"

    def test_walrus_outside_comprehension_not_flagged(self):
        src = (
            "if (m := re.match(r'x', s)):\n"
            "    print(m)\n"
        )
        assert detect_walrus_in_comprehension(src) == []


# ---------------------------------------------------------------------------
# detect_unused_imports
# ---------------------------------------------------------------------------
class TestDetectUnusedImports:
    def test_unused_import_detected(self):
        src = "import os\nx = 1\n"
        findings = detect_unused_imports(src)
        assert len(findings) == 1
        assert findings[0][1] == "unused_import"

    def test_used_import_not_flagged(self):
        src = "import os\nprint(os.getcwd())\n"
        assert detect_unused_imports(src) == []

    def test_future_import_ignored(self):
        src = "from __future__ import annotations\nx: int = 1\n"
        assert detect_unused_imports(src) == []


# ---------------------------------------------------------------------------
# detect_none_eq
# ---------------------------------------------------------------------------
class TestDetectNoneEq:
    def test_eq_none_detected(self):
        src = "if x == None:\n    pass\n"
        findings = detect_none_eq(src)
        assert len(findings) == 1
        assert findings[0][1] == "none_eq"

    def test_is_none_not_flagged(self):
        src = "if x is None:\n    pass\n"
        assert detect_none_eq(src) == []

    def test_comment_skipped(self):
        src = "# if x == None:\n"
        assert detect_none_eq(src) == []


# ---------------------------------------------------------------------------
# detect_fstring_without_placeholder
# ---------------------------------------------------------------------------
class TestDetectFstringWithoutPlaceholder:
    def test_fstring_no_interp_detected(self):
        src = 'x = f"hello world"\n'
        findings = detect_fstring_without_placeholder(src)
        assert len(findings) == 1
        assert findings[0][1] == "fstring_without_placeholder"

    def test_fstring_with_interp_not_flagged(self):
        src = 'x = f"hello {name}"\n'
        assert detect_fstring_without_placeholder(src) == []


# ---------------------------------------------------------------------------
# detect_iter_dict_keys
# ---------------------------------------------------------------------------
class TestDetectIterDictKeys:
    def test_for_in_keys_detected(self):
        src = "for k in d.keys():\n    print(k)\n"
        findings = detect_iter_dict_keys(src)
        assert len(findings) == 1
        assert findings[0][1] == "iter_dict_keys"

    def test_for_in_dict_not_flagged(self):
        src = "for k in d:\n    print(k)\n"
        assert detect_iter_dict_keys(src) == []


# ---------------------------------------------------------------------------
# detect_type_comparison
# ---------------------------------------------------------------------------
class TestDetectTypeComparison:
    def test_type_eq_detected(self):
        src = "if type(x) == int:\n    pass\n"
        findings = detect_type_comparison(src)
        assert len(findings) == 1
        assert findings[0][1] == "type_comparison"

    def test_isinstance_not_flagged(self):
        src = "if isinstance(x, int):\n    pass\n"
        assert detect_type_comparison(src) == []


# ---------------------------------------------------------------------------
# detect_mutable_default_arg
# ---------------------------------------------------------------------------
class TestDetectMutableDefaultArg:
    def test_empty_list_default_detected(self):
        src = "def foo(items=[]):\n    pass\n"
        findings = detect_mutable_default_arg(src)
        assert len(findings) == 1
        assert findings[0][1] == "mutable_default_arg"

    def test_none_default_not_flagged(self):
        src = "def foo(items=None):\n    pass\n"
        assert detect_mutable_default_arg(src) == []


# ---------------------------------------------------------------------------
# detect_redundant_bool_expr
# ---------------------------------------------------------------------------
class TestDetectRedundantBoolExpr:
    def test_true_if_else_false_detected(self):
        src = "def check(x):\n    return True if x > 0 else False\n"
        findings = detect_redundant_bool_expr(src)
        assert len(findings) == 1
        assert findings[0][1] == "redundant_bool_expr"

    def test_plain_return_not_flagged(self):
        src = "def check(x):\n    return x > 0\n"
        assert detect_redundant_bool_expr(src) == []


# ---------------------------------------------------------------------------
# analyze() — unified entry point
# ---------------------------------------------------------------------------
class TestAnalyze:
    def test_returns_findings_for_known_patterns(self):
        src = (
            "import os\n"
            "def foo():\n"
            "    try:\n"
            "        pass\n"
            "    except:\n"
            "        pass\n"
        )
        findings = analyze(src)
        patterns_found = {f["pattern"] for f in findings}
        assert "bare_except" in patterns_found or "silent_except" in patterns_found

    def test_clean_source_returns_empty(self):
        src = (
            "import os\n"
            "def foo():\n"
            "    return os.getcwd()\n"
        )
        findings = analyze(src)
        assert findings == []

    def test_caching_works(self):
        src = "x = 1\n"
        r1 = analyze(src)
        r2 = analyze(src)
        assert r1 == r2


# ---------------------------------------------------------------------------
# detect_module_collisions
# ---------------------------------------------------------------------------
class TestDetectModuleCollisions:
    def test_similar_name_detected(self):
        generated = ["path_guard.py"]
        existing = ["path_utils.py", "other.py"]
        findings = detect_module_collisions(generated, existing)
        assert len(findings) >= 1
        assert findings[0]["pattern"] == "module_collision"

    def test_distinct_name_not_flagged(self):
        generated = ["unique_xyz.py"]
        existing = ["alpha.py", "beta.py"]
        findings = detect_module_collisions(generated, existing)
        assert len(findings) == 0


# ---------------------------------------------------------------------------
# _shared_name_tokens (helper)
# ---------------------------------------------------------------------------
class TestSharedNameTokens:
    def test_shared_meaningful_token(self):
        assert _shared_name_tokens("path_guard", "path_utils") is True

    def test_no_shared_tokens(self):
        assert _shared_name_tokens("alpha_beta", "gamma_delta") is False

    def test_generic_tokens_ignored(self):
        # 'core' and 'util' are generic → should not match
        assert _shared_name_tokens("my_core_mod", "other_util_mod") is False


# ---------------------------------------------------------------------------
# _strip_strings / _balance_delta (helpers)
# ---------------------------------------------------------------------------
class TestStripStrings:
    def test_removes_double_quoted(self):
        result = _strip_strings('x = "hello" + y')
        assert "hello" not in result

    def test_preserves_code(self):
        result = _strip_strings("x = 1 + 2")
        assert "1" in result


class TestBalanceDelta:
    def test_balanced_line(self):
        assert _balance_delta("foo(a, b)") == 0

    def test_unbalanced_open(self):
        assert _balance_delta("foo(a, b") == 1

    def test_strings_ignored(self):
        # Parens inside strings should not count
        assert _balance_delta('x = ")"') == 0


# ---------------------------------------------------------------------------
# detect_class_conflicts (cross-file)
# ---------------------------------------------------------------------------
class TestDetectClassConflicts:
    def test_same_dir_conflict_detected(self, tmp_path):
        # Create existing module with a class
        existing = tmp_path / "models.py"
        existing.write_text("class Foo:\n    pass\n", encoding="utf-8")
        # Create generated module in same dir with conflicting name
        gen_dir = tmp_path
        gen_file = gen_dir / "new_module.py"
        gen_file.write_text(
            "class Foo:\n    pass\n", encoding="utf-8"
        )
        findings = detect_class_conflicts(
            ["new_module.py"], str(tmp_path)
        )
        assert len(findings) >= 1
        assert findings[0]["pattern"] == "class_conflict"

    def test_different_dir_no_conflict(self, tmp_path):
        pkg_a = tmp_path / "pkg_a"
        pkg_b = tmp_path / "pkg_b"
        pkg_a.mkdir()
        pkg_b.mkdir()
        (pkg_a / "models.py").write_text(
            "class Foo:\n    pass\n", encoding="utf-8"
        )
        (pkg_b / "new_mod.py").write_text(
            "class Foo:\n    pass\n", encoding="utf-8"
        )
        findings = detect_class_conflicts(
            ["pkg_b/new_mod.py"], str(tmp_path)
        )
        assert len(findings) == 0
