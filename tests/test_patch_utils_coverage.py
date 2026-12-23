"""Tests for agent_core.patch_utils — pure functions for patch parsing/application.

Targets the lowest-coverage module with significant logic: 498 lines, ~4% hit.
Covers normalize_patch_block, split_patch_hunks, apply_patch, compute_diff,
apply_anchored_patch, and helper functions.
"""

from __future__ import annotations


from agent_core.patch_utils import (
    _match_score,
    _mode_delta,
    _reindent,
    _run_score,
    _strip_numbered_prefix,
    apply_anchored_patch,
    apply_patch,
    compute_diff,
    normalize_ctx,
    normalize_patch_block,
    split_patch_hunks,
    split_source_lines,
)


# ── normalize_patch_block ──────────────────────────────────────────────────────


class TestNormalizePatchBlock:
    def test_plain_hunk_passthrough(self):
        text = "@@ -1,3 +1,3 @@\n-a\n+b\n c"
        assert normalize_patch_block(text) == text

    def test_strips_markdown_fence(self):
        text = "```python\n@@ -1 +1 @@\n-old\n+new\n```"
        result = normalize_patch_block(text)
        assert result.startswith("@@")
        assert "```" not in result

    def test_strips_prose_before_hunk(self):
        text = "Here is the patch:\n@@ -1 +1 @@\n-a\n+b"
        result = normalize_patch_block(text)
        assert result.startswith("@@")

    def test_returns_empty_when_no_hunk_header(self):
        assert normalize_patch_block("no diff here") == ""
        assert normalize_patch_block("") == ""

    def test_strips_trailing_fence_only(self):
        text = "@@ -1 +1 @@\n-a\n+b\n```"
        result = normalize_patch_block(text)
        assert "```" not in result


# ── _strip_numbered_prefix ─────────────────────────────────────────────────────


class TestStripNumberedPrefix:
    def test_strips_line_numbers(self):
        # The function strips the "NN |" prefix and collapses whitespace after it
        result = _strip_numbered_prefix("46 |     foo()")
        assert result.strip() == "foo()"

    def test_preserves_minus_marker(self):
        # The function prepends the leading whitespace group + marker;
        # result has a space prefix
        result = _strip_numbered_prefix("10 |-old line")
        assert "-old line" in result

    def test_no_prefix_unchanged(self):
        assert _strip_numbered_prefix("  normal line") == "  normal line"


# ── _mode_delta ────────────────────────────────────────────────────────────────


class TestModeDelta:
    def test_empty_returns_zero(self):
        assert _mode_delta([]) == 0

    def test_single_nonzero(self):
        assert _mode_delta([2]) == 2

    def test_single_zero(self):
        assert _mode_delta([0]) == 0

    def test_majority_wins(self):
        # 3 of 4 are +1 → delta = 1
        assert _mode_delta([1, 1, 1, 0]) == 1

    def test_below_threshold_returns_zero(self):
        # Only 1 occurrence of nonzero in 5 items → below majority
        assert _mode_delta([1, 0, 0, 0, 0]) == 0

    def test_all_zero(self):
        assert _mode_delta([0, 0, 0]) == 0


# ── _reindent ──────────────────────────────────────────────────────────────────


class TestReindent:
    def test_adds_indentation(self):
        assert _reindent("foo()", 4) == "    foo()"

    def test_empty_text_unchanged(self):
        assert _reindent("", 4) == ""

    def test_zero_lead(self):
        assert _reindent("  foo()", 0) == "foo()"


# ── split_patch_hunks ──────────────────────────────────────────────────────────


class TestSplitPatchHunks:
    def test_single_hunk(self):
        text = "@@ -1,3 +1,3 @@\n context\n-old line\n+new line"
        hunks = split_patch_hunks(text)
        assert len(hunks) == 1
        start, chunks = hunks[0]
        assert start == 1
        ops = [op for op, _ in chunks]
        assert " " in ops
        assert "-" in ops
        assert "+" in ops

    def test_multiple_hunks(self):
        text = (
            "@@ -1,2 +1,2 @@\n-a\n+b\n"
            "@@ -10,2 +10,2 @@\n-c\n+d\n"
        )
        hunks = split_patch_hunks(text)
        assert len(hunks) == 2
        assert hunks[0][0] == 1
        assert hunks[1][0] == 10

    def test_empty_input(self):
        assert split_patch_hunks("") == []
        assert split_patch_hunks("no hunks") == []


# ── apply_patch ────────────────────────────────────────────────────────────────


class TestApplyPatch:
    def test_simple_replacement(self):
        original = ["line1", "line2", "line3"]
        patch = "@@ -2 +2 @@\n-line2\n+LINE2_REPLACED"
        ok, result = apply_patch(patch, original)
        assert ok
        lines = result.splitlines()
        assert lines[1] == "LINE2_REPLACED"

    def test_insertion(self):
        original = ["aaa", "bbb"]
        patch = "@@ -1,1 +1,2 @@\n aaa\n+inserted"
        ok, result = apply_patch(patch, original)
        assert ok
        lines = result.splitlines()
        assert "inserted" in lines

    def test_deletion(self):
        original = ["aaa", "bbb", "ccc"]
        patch = "@@ -1,3 +1,2 @@\n-aaa\n bbb\n ccc"
        ok, result = apply_patch(patch, original)
        assert ok
        lines = result.splitlines()
        assert "aaa" not in lines

    def test_mismatch_returns_error(self):
        original = ["aaa", "bbb"]
        patch = "@@ -1 +1 @@\n-WRONG\n+correct"
        ok, result = apply_patch(patch, original)
        assert not ok
        assert "mismatch" in result.lower()

    def test_no_hunks_returns_error(self):
        ok, result = apply_patch("no patch here", ["a"])
        assert not ok

    def test_syntax_break_rejected(self):
        original = ["def foo():", "    return 1"]
        # Use a patch that passes the incomplete-ops filter but breaks syntax
        patch = "@@ -1,2 +1,2 @@\n-def foo():\n-    return 1\n+broken syntax here"
        ok, result = apply_patch(patch, original)
        assert not ok
        # Could be rejected as invalid hunk or syntax error — both are valid rejections
        assert "syntax" in result.lower() or "no valid hunks" in result.lower()

    def test_whitespace_tolerant_match(self):
        original = ["    indented_line", "other"]
        patch = "@@ -1 +1 @@\n-indented_line\n+replaced"
        ok, result = apply_patch(patch, original)
        assert ok


# ── compute_diff ───────────────────────────────────────────────────────────────


class TestComputeDiff:
    def test_produces_unified_diff(self):
        old = "line1\nline2\nline3\n"
        new = "line1\nCHANGED\nline3\n"
        diff = compute_diff(old, new, filename="test.py")
        assert "---" in diff or "@@" in diff
        assert "-line2" in diff or "+CHANGED" in diff

    def test_identical_text_empty_diff(self):
        text = "same\ncontent\n"
        diff = compute_diff(text, text)
        # No actual changes → no hunk lines
        assert "@@" not in diff


# ── normalize_ctx / split_source_lines ─────────────────────────────────────────


class TestHelpers:
    def test_normalize_ctx_strips_trailing(self):
        assert normalize_ctx("  hello  \n") == "  hello"

    def test_split_source_lines_drops_trailing_empty(self):
        assert split_source_lines("a\nb\n") == ["a", "b"]

    def test_split_source_lines_no_trailing_newline(self):
        assert split_source_lines("a\nb") == ["a", "b"]


# ── _match_score / _run_score ──────────────────────────────────────────────────


class TestMatchScore:
    def test_identical(self):
        assert _match_score("hello", "hello") == 1.0

    def test_whitespace_normalized(self):
        assert _match_score("  hello  ", "hello") == 1.0

    def test_different(self):
        score = _match_score("abc", "xyz")
        assert score < 0.5


class TestRunScore:
    def test_exact_match(self):
        lines = ["aaa", "bbb", "ccc"]
        old = ["aaa", "bbb"]
        score = _run_score(lines, old, 0)
        assert score == 1.0

    def test_out_of_bounds_returns_none(self):
        lines = ["aaa"]
        old = ["aaa", "bbb"]
        score = _run_score(lines, old, 0)
        assert score is None


# ── apply_anchored_patch ───────────────────────────────────────────────────────


class TestApplyAnchoredPatch:
    def test_correct_line_number(self):
        original = ["def foo():", "    return 1", "", "def bar():", "    return 2"]
        patch = "@@ -5 +5 @@\n-    return 2\n+    return 42"
        ok, result = apply_anchored_patch(patch, original)
        assert ok
        assert "return 42" in result

    def test_wrong_line_number_still_anchors(self):
        """Anchored patch should find content even with wrong @@ line numbers."""
        original = ["alpha", "beta", "gamma", "delta"]
        # Claims line 1 but content is at line 3 — anchored patch finds it by content
        patch = "@@ -1 +1 @@\n-gamma\n+GAMMA_REPLACED"
        ok, result = apply_anchored_patch(patch, original)
        assert ok
        assert "GAMMA_REPLACED" in result

    def test_no_valid_hunks(self):
        ok, result = apply_anchored_patch("no patch", ["a"])
        assert not ok

    def test_unanchorable_content(self):
        original = ["aaa", "bbb"]
        patch = "@@ -1 +1 @@\n-completely_different_xyz\n+new"
        ok, result = apply_anchored_patch(patch, original)
        assert not ok
        assert "anchor" in result.lower() or "mismatch" in result.lower()

    def test_syntax_gate(self):
        original = ["x = 1", "y = 2"]
        patch = "@@ -1,2 +1,2 @@\n-x = 1\n-y = 2\n+broken === syntax"
        ok, result = apply_anchored_patch(patch, original)
        assert not ok
        assert "syntax" in result.lower()

    def test_context_lines_preserved(self):
        original = ["start", "middle", "end"]
        patch = "@@ -1,3 +1,3 @@\n start\n-middle\n+MIDDLE_NEW\n end"
        ok, result = apply_anchored_patch(patch, original)
        assert ok
        lines = result.splitlines()
        assert "start" in lines
        assert "end" in lines
        assert "MIDDLE_NEW" in lines
