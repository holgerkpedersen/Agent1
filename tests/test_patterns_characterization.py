"""Characterization tests for agent_core.patterns — static detectors."""

from __future__ import annotations

from agent_core.patterns import (
    DETECTORS,
    _docstring_lines,
    _loop_body_lines,
    _loop_spans,
    analyze,
    detect_bare_except,
    detect_dead_assignment,
    detect_duplicate_imports,
    detect_fstring_without_placeholder,
    detect_iter_dict_keys,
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
    string_literal_rows,
)


class TestStringLiteralRows:
    def test_triple_quoted_marks_inner_rows(self):
        source = 'x = """\nline2\nline3\n"""\n'
        rows = string_literal_rows(source)
        assert 2 in rows
        assert 3 in rows

    def test_escaped_newline_single_line_marked(self):
        source = 'code = "if x == None:\\n    return"\n'
        rows = string_literal_rows(source)
        assert 1 in rows

    def test_plain_code_no_rows(self):
        source = "x = 1\ny = 2\n"
        assert string_literal_rows(source) == frozenset()


class TestDocstringLines:
    def test_module_docstring(self):
        source = '"""Module doc.\nMore text.\n"""\nx = 1\n'
        lines = _docstring_lines(source)
        assert 1 in lines
        assert 2 in lines

    def test_function_docstring(self):
        source = "def f():\n    '''Doc.'''\n    return 1\n"
        lines = _docstring_lines(source)
        assert 2 in lines

    def test_syntax_error_returns_empty(self):
        assert _docstring_lines("def (:") == set()


class TestLoopBodyLines:
    def test_simple_loop(self):
        source = "for x in y:\n    a = 1\nb = 2\n"
        flags = _loop_body_lines(source.split("\n"))
        assert flags[0] is False  # header line itself
        assert flags[1] is True  # body
        assert flags[2] is False  # after loop

    def test_nested_loop(self):
        source = "for x in y:\n    for z in w:\n        a = 1\n"
        flags = _loop_body_lines(source.split("\n"))
        # The inner header line itself is skipped (continue), but the inner
        # body stays inside the outer loop.
        assert flags[1] is False  # inner header: not flagged
        assert flags[2] is True  # inner body still in a loop


class TestLoopSpans:
    def test_single_loop(self):
        source = "for x in y:\n    a = 1\n"
        spans = _loop_spans(source.split("\n"))
        assert len(spans) == 1
        start, end, indent = spans[0]
        assert start == 0
        assert indent == 0

    def test_nested_loops(self):
        source = "for x in y:\n    for z in w:\n        a = 1\n"
        spans = _loop_spans(source.split("\n"))
        assert len(spans) == 2


class TestDetectRegexInLoop:
    def test_compile_in_loop_flagged(self):
        source = "for x in y:\n    m = re.compile(r'foo')\n"
        findings = detect_regex_in_loop(source)
        assert len(findings) >= 1
        assert findings[0][1] == "regex_in_loop"

    def test_compile_outside_loop_not_flagged(self):
        source = "m = re.compile(r'foo')\n"
        assert detect_regex_in_loop(source) == []

    def test_variable_arg_not_flagged(self):
        source = "for x in y:\n    m = re.compile(pattern)\n"
        assert detect_regex_in_loop(source) == []


class TestDetectStringConcatInLoop:
    def test_plus_eq_string_flagged(self):
        source = "for x in y:\n    s += 'text'\n"
        findings = detect_string_concat_in_loop(source)
        assert len(findings) >= 1
        assert findings[0][1] == "string_concat_in_loop"

    def test_plus_eq_number_not_flagged(self):
        source = "for x in y:\n    s += 1\n"
        assert detect_string_concat_in_loop(source) == []


class TestDetectBareExcept:
    def test_bare_except_flagged(self):
        source = "try:\n    pass\nexcept:\n    pass\n"
        findings = detect_bare_except(source)
        assert len(findings) >= 1
        assert findings[0][1] == "bare_except"

    def test_typed_except_not_flagged(self):
        source = "try:\n    pass\nexcept ValueError:\n    pass\n"
        assert detect_bare_except(source) == []


class TestDetectSilentExcept:
    def test_except_pass_flagged(self):
        source = "try:\n    pass\nexcept Exception:\n    pass\n"
        findings = detect_silent_except(source)
        assert len(findings) >= 1
        assert findings[0][1] == "silent_except"

    def test_except_with_log_not_flagged(self):
        source = "try:\n    pass\nexcept Exception:\n    print('err')\n"
        assert detect_silent_except(source) == []


class TestDetectDuplicateImports:
    def test_duplicate_import_flagged(self):
        source = "import os\nimport os\n"
        findings = detect_duplicate_imports(source)
        assert len(findings) >= 1
        assert findings[0][1] == "duplicate_import"

    def test_different_imports_not_flagged(self):
        source = "import os\nimport sys\n"
        assert detect_duplicate_imports(source) == []


class TestDetectUnusedImports:
    def test_unused_import_flagged(self):
        source = "import os\nx = 1\n"
        findings = detect_unused_imports(source)
        assert len(findings) >= 1
        assert findings[0][1] == "unused_import"

    def test_used_import_not_flagged(self):
        source = "import os\nprint(os.getcwd())\n"
        assert detect_unused_imports(source) == []

    def test_future_import_skipped(self):
        source = "from __future__ import annotations\nx = 1\n"
        assert detect_unused_imports(source) == []


class TestDetectNoneEq:
    def test_eq_none_flagged(self):
        source = "if x == None:\n    pass\n"
        findings = detect_none_eq(source)
        assert len(findings) >= 1
        assert findings[0][1] == "none_eq"

    def test_is_none_not_flagged(self):
        source = "if x is None:\n    pass\n"
        assert detect_none_eq(source) == []


class TestDetectFstringWithoutPlaceholder:
    def test_fstring_no_interp_flagged(self):
        source = 'x = f"hello"\n'
        findings = detect_fstring_without_placeholder(source)
        assert len(findings) >= 1
        assert findings[0][1] == "fstring_without_placeholder"

    def test_fstring_with_interp_not_flagged(self):
        source = 'name = "world"\nx = f"hello {name}"\n'
        assert detect_fstring_without_placeholder(source) == []


class TestDetectIterDictKeys:
    def test_for_in_keys_flagged(self):
        source = "for k in d.keys():\n    pass\n"
        findings = detect_iter_dict_keys(source)
        assert len(findings) >= 1
        assert findings[0][1] == "iter_dict_keys"

    def test_plain_iteration_not_flagged(self):
        source = "for k in d:\n    pass\n"
        assert detect_iter_dict_keys(source) == []


class TestDetectTypeComparison:
    def test_type_eq_flagged(self):
        source = "if type(x) == int:\n    pass\n"
        findings = detect_type_comparison(source)
        assert len(findings) >= 1
        assert findings[0][1] == "type_comparison"

    def test_isinstance_not_flagged(self):
        source = "if isinstance(x, int):\n    pass\n"
        assert detect_type_comparison(source) == []


class TestDetectMutableDefaultArg:
    def test_list_default_flagged(self):
        source = "def f(x=[]):\n    pass\n"
        findings = detect_mutable_default_arg(source)
        assert len(findings) >= 1
        assert findings[0][1] == "mutable_default_arg"

    def test_none_default_not_flagged(self):
        source = "def f(x=None):\n    pass\n"
        assert detect_mutable_default_arg(source) == []


class TestDetectRedundantBoolExpr:
    def test_true_if_else_false_flagged(self):
        source = "def f():\n    return True if x else False\n"
        findings = detect_redundant_bool_expr(source)
        assert len(findings) >= 1
        assert findings[0][1] == "redundant_bool_expr"

    def test_normal_return_not_flagged(self):
        source = "def f():\n    return x\n"
        assert detect_redundant_bool_expr(source) == []


class TestDetectDeadAssignment:
    def test_adjacent_overwrite_flagged(self):
        source = "def f():\n    x = 1\n    x = 2\n    return x\n"
        findings = detect_dead_assignment(source)
        assert len(findings) >= 1
        assert findings[0][1] == "dead_assignment"

    def test_overwrite_reading_rhs_not_flagged(self):
        source = "def f():\n    x = 1\n    x = x + 1\n    return x\n"
        assert detect_dead_assignment(source) == []

    def test_module_level_not_flagged(self):
        source = "x = 1\ny = 2\n"
        assert detect_dead_assignment(source) == []


class TestDetectUnreachableCode:
    def test_after_return_flagged(self):
        source = "def f():\n    return 1\n    x = 2\n"
        findings = detect_unreachable_code(source)
        assert len(findings) >= 1

    def test_clean_code_not_flagged(self):
        source = "def f():\n    x = 1\n    return x\n"
        assert detect_unreachable_code(source) == []


class TestDetectWalrusInComprehension:
    def test_walrus_in_listcomp_flagged(self):
        source = "result = [y := x for x in range(10)]\n"
        findings = detect_walrus_in_comprehension(source)
        assert len(findings) >= 1
        assert findings[0][1] == "walrus_in_comprehension"

    def test_walrus_outside_not_flagged(self):
        source = "if (y := f(x)):\n    pass\n"
        assert detect_walrus_in_comprehension(source) == []


class TestAnalyze:
    def test_analyze_returns_findings(self):
        source = "for x in y:\n    s += 'text'\n"
        findings = analyze(source)
        assert len(findings) >= 1
        assert isinstance(findings[0], dict)
        assert "line" in findings[0]
        assert "pattern" in findings[0]

    def test_analyze_sorted_by_line(self):
        source = "import os\nfor x in y:\n    s += 'text'\n"
        findings = analyze(source)
        lines = [f["line"] for f in findings]
        assert lines == sorted(lines)

    def test_analyze_cached(self):
        source = "x = 1\n"
        result1 = analyze(source)
        result2 = analyze(source)
        assert result1 == result2


class TestDetectorsList:
    def test_detectors_not_empty(self):
        assert len(DETECTORS) >= 10

    def test_all_detectors_callable(self):
        for detector in DETECTORS:
            assert callable(detector)
