"""Characterization tests for agent_core.patterns — static code pattern detectors."""

from __future__ import annotations


from agent_core.patterns import (
    DETECTORS,
    analyze,
    detect_bare_except,
    detect_duplicate_imports,
    detect_fstring_without_placeholder,
    detect_iter_dict_keys,
    detect_mutable_default_arg,
    detect_none_eq,
    detect_redundant_bool_expr,
    detect_regex_in_loop,
    detect_silent_except,
    detect_type_comparison,
    string_literal_rows,
)


class TestStringLiteralRows:
    """Tests for string_literal_rows() helper."""

    def test_empty_source(self) -> None:
        """Empty source returns empty set."""
        result = string_literal_rows("")
        assert result == frozenset()

    def test_single_line_string_not_marked(self) -> None:
        """Single-line strings without escaped newlines are not marked."""
        code = 'x = "hello"'
        result = string_literal_rows(code)
        # Single-line strings without \n are NOT marked (only multi-line or
        # escaped-newline strings).
        assert len(result) == 0

    def test_multiline_string(self) -> None:
        """Multi-line string marks lines after the start."""
        code = '''x = """
line2
line3
"""'''
        result = string_literal_rows(code)
        # Lines 2, 3 should be marked (inside the triple-quoted string)
        assert len(result) > 0

    def test_escaped_newline(self) -> None:
        """String with escaped newline marks the line."""
        code = 'code = "if x == None:\\n    return"'
        result = string_literal_rows(code)
        assert 1 in result


class TestDetectRegexInLoop:
    """Tests for detect_regex_in_loop()."""

    def test_regex_compile_in_loop(self) -> None:
        """Detects re.compile() inside a loop."""
        code = """
for x in range(10):
    pattern = re.compile(r"test")
"""
        findings = detect_regex_in_loop(code)
        assert len(findings) == 1
        assert findings[0][1] == "regex_in_loop"

    def test_no_regex_outside_loop(self) -> None:
        """Does not flag regex outside loops."""
        code = """
pattern = re.compile(r"test")
"""
        findings = detect_regex_in_loop(code)
        assert len(findings) == 0


class TestDetectBareExcept:
    """Tests for detect_bare_except()."""

    def test_bare_except_detected(self) -> None:
        """Detects bare except clause."""
        code = """
try:
    pass
except:
    pass
"""
        findings = detect_bare_except(code)
        assert len(findings) == 1
        assert findings[0][1] == "bare_except"

    def test_specific_except_not_flagged(self) -> None:
        """Does not flag specific exception types."""
        code = """
try:
    pass
except ValueError:
    pass
"""
        findings = detect_bare_except(code)
        assert len(findings) == 0


class TestDetectSilentExcept:
    """Tests for detect_silent_except()."""

    def test_silent_except_detected(self) -> None:
        """Detects except with pass."""
        code = """
try:
    pass
except Exception:
    pass
"""
        findings = detect_silent_except(code)
        assert len(findings) == 1
        assert findings[0][1] == "silent_except"

    def test_except_with_handling_not_flagged(self) -> None:
        """Does not flag except with actual handling."""
        code = """
try:
    pass
except Exception as e:
    print(e)
"""
        findings = detect_silent_except(code)
        assert len(findings) == 0


class TestDetectDuplicateImports:
    """Tests for detect_duplicate_imports()."""

    def test_duplicate_import_detected(self) -> None:
        """Detects duplicate import statements."""
        code = """
import os
import os
print(os)
"""
        findings = detect_duplicate_imports(code)
        assert len(findings) == 1
        assert findings[0][1] == "duplicate_import"

    def test_different_imports_not_flagged(self) -> None:
        """Does not flag different imports."""
        code = """
import os
import sys
"""
        findings = detect_duplicate_imports(code)
        assert len(findings) == 0


class TestDetectMutableDefaultArg:
    """Tests for detect_mutable_default_arg()."""

    def test_list_default_detected(self) -> None:
        """Detects mutable list default argument."""
        code = """
def f(x=[]):
    pass
"""
        findings = detect_mutable_default_arg(code)
        assert len(findings) == 1
        assert findings[0][1] == "mutable_default_arg"

    def test_dict_default_detected(self) -> None:
        """Detects mutable dict default argument."""
        code = """
def f(x={}):
    pass
"""
        findings = detect_mutable_default_arg(code)
        assert len(findings) == 1
        assert findings[0][1] == "mutable_default_arg"

    def test_immutable_default_not_flagged(self) -> None:
        """Does not flag immutable defaults."""
        code = """
def f(x=None):
    pass
"""
        findings = detect_mutable_default_arg(code)
        assert len(findings) == 0


class TestDetectIterDictKeys:
    """Tests for detect_iter_dict_keys()."""

    def test_for_in_keys_detected(self) -> None:
        """Detects 'for k in d.keys():'."""
        code = """
for k in d.keys():
    print(k)
"""
        findings = detect_iter_dict_keys(code)
        assert len(findings) == 1
        assert findings[0][1] == "iter_dict_keys"

    def test_direct_iteration_not_flagged(self) -> None:
        """Does not flag direct iteration."""
        code = """
for k in d:
    print(k)
"""
        findings = detect_iter_dict_keys(code)
        assert len(findings) == 0


class TestDetectTypeComparison:
    """Tests for detect_type_comparison()."""

    def test_type_eq_detected(self) -> None:
        """Detects type(x) == SomeType."""
        code = """
if type(x) == int:
    pass
"""
        findings = detect_type_comparison(code)
        assert len(findings) == 1
        assert findings[0][1] == "type_comparison"

    def test_isinstance_not_flagged(self) -> None:
        """Does not flag isinstance checks."""
        code = """
if isinstance(x, int):
    pass
"""
        findings = detect_type_comparison(code)
        assert len(findings) == 0


class TestDetectRedundantBoolExpr:
    """Tests for detect_redundant_bool_expr()."""

    def test_true_if_else_false_detected(self) -> None:
        """Detects 'return True if cond else False'."""
        code = """
def f():
    return True if x else False
"""
        findings = detect_redundant_bool_expr(code)
        assert len(findings) == 1
        assert findings[0][1] == "redundant_bool_expr"

    def test_false_if_else_true_detected(self) -> None:
        """Detects 'return False if cond else True'."""
        code = """
def f():
    return False if x else True
"""
        findings = detect_redundant_bool_expr(code)
        assert len(findings) == 1
        assert findings[0][1] == "redundant_bool_expr"

    def test_simple_return_not_flagged(self) -> None:
        """Does not flag simple returns."""
        code = """
def f():
    return x
"""
        findings = detect_redundant_bool_expr(code)
        assert len(findings) == 0


class TestDetectFstringWithoutPlaceholder:
    """Tests for detect_fstring_without_placeholder()."""

    def test_fstring_without_placeholder_detected(self) -> None:
        """Detects f-string without interpolation."""
        code = 'x = f"hello"'
        findings = detect_fstring_without_placeholder(code)
        assert len(findings) == 1
        assert findings[0][1] == "fstring_without_placeholder"

    def test_fstring_with_placeholder_not_flagged(self) -> None:
        """Does not flag f-strings with placeholders."""
        code = 'x = f"hello {name}"'
        findings = detect_fstring_without_placeholder(code)
        assert len(findings) == 0


class TestDetectNoneEq:
    """Tests for detect_none_eq()."""

    def test_none_eq_detected(self) -> None:
        """Detects 'x == None'."""
        code = """
if x == None:
    pass
"""
        findings = detect_none_eq(code)
        assert len(findings) == 1
        assert findings[0][1] == "none_eq"

    def test_is_none_not_flagged(self) -> None:
        """Does not flag 'is None' checks."""
        code = """
if x is None:
    pass
"""
        findings = detect_none_eq(code)
        assert len(findings) == 0


class TestAnalyzeFunction:
    """Tests for the main analyze() function."""

    def test_analyze_returns_findings(self) -> None:
        """analyze() returns findings from all detectors."""
        code = """
for x in range(10):
    import re
    re.compile("test")
"""
        findings = analyze(code)
        assert len(findings) > 0
        # Should have at least one finding
        assert any(f["pattern"] == "regex_in_loop" for f in findings)

    def test_analyze_sorts_by_line(self) -> None:
        """analyze() returns findings sorted by line number."""
        code = """
try:
    pass
except:
    pass
if x == None:
    pass
"""
        findings = analyze(code)
        lines = [f["line"] for f in findings]
        assert lines == sorted(lines)

    def test_analyze_empty_source(self) -> None:
        """analyze() handles empty source."""
        findings = analyze("")
        assert findings == []


class TestDetectorsList:
    """Tests for the DETECTORS list."""

    def test_detectors_list_complete(self) -> None:
        """DETECTORS contains all detector functions."""
        assert len(DETECTORS) == 18
        # Check that all are callable
        for detector in DETECTORS:
            assert callable(detector)

    def test_all_detectors_have_names(self) -> None:
        """All detectors have descriptive names."""
        for detector in DETECTORS:
            assert detector.__name__.startswith("detect_")
