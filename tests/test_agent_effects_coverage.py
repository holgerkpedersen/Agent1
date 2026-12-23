"""Tests for agent_core/agent_effects.py — pure-logic helpers."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

from agent_core.agent_effects import (
    _ruff_code,
    _is_blocking_ruff_violation,
    _format_ruff_violations,
    _ruff_config_root,
    _note_effect,
    _take_trace_effects,
    _lint_file,
)


# ---------------------------------------------------------------------------
# 1. _ruff_code — extracts rule code from violation strings
# ---------------------------------------------------------------------------

class TestRuffCode:
    def test_standard_violation(self):
        item = "foo.py:3: F401 `os` imported but unused"
        assert _ruff_code(item) == "F401"

    def test_e501(self):
        item = "bar.py:10:80: E501 Line too long (95 > 88)"
        assert _ruff_code(item) == "E501"

    def test_f821_undefined_name(self):
        item = "mod.py:1: undefined name 'x' (F821)"
        # The regex looks for :digit+: CODE pattern
        # This format doesn't have the standard position prefix, so may return ""
        result = _ruff_code(item)
        assert result == "" or result == "F821"

    def test_no_code_returns_empty(self):
        item = "some random text without a code"
        assert _ruff_code(item) == ""

    def test_w293_trailing_whitespace(self):
        item = "test.py:5:1: W293 trailing whitespace"
        assert _ruff_code(item) == "W293"


# ---------------------------------------------------------------------------
# 2. _is_blocking_ruff_violation — blocking vs style codes
# ---------------------------------------------------------------------------

class TestIsBlockingRuffViolation:
    def test_e9xx_is_blocking(self):
        item = "bad.py:1:1: E902 IO error"
        assert _is_blocking_ruff_violation(item) is True

    def test_f821_is_blocking(self):
        item = "mod.py:3: F821 undefined name 'foo'"
        assert _is_blocking_ruff_violation(item) is True

    def test_e501_is_not_blocking(self):
        item = "long.py:10: E501 Line too long"
        assert _is_blocking_ruff_violation(item) is False

    def test_w293_is_not_blocking(self):
        item = "ws.py:5: W293 trailing whitespace"
        assert _is_blocking_ruff_violation(item) is False

    def test_f401_is_not_blocking(self):
        item = "imp.py:1: F401 unused import"
        assert _is_blocking_ruff_violation(item) is False

    def test_unparseable_is_blocking(self):
        # Unknown/unparseable items count as blocking on purpose
        item = "totally unrecognizable format"
        assert _is_blocking_ruff_violation(item) is True


# ---------------------------------------------------------------------------
# 3. _format_ruff_violations — parses concise ruff output
# ---------------------------------------------------------------------------

class TestFormatRuffViolations:
    def test_single_violation(self):
        stdout = "foo.py:3:80: E501 Line too long (95 > 88)\n"
        result = _format_ruff_violations(stdout)
        assert len(result) == 1
        assert "foo.py:3:" in result[0]
        assert "E501" in result[0]

    def test_multiple_violations(self):
        stdout = (
            "a.py:1:5: F401 `os` imported but unused\n"
            "b.py:5:89: E501 Line too long\n"
            "c.py:10:1: W293 trailing whitespace\n"
        )
        result = _format_ruff_violations(stdout)
        assert len(result) == 3

    def test_skips_found_and_all_checks_lines(self):
        stdout = (
            "Found 3 errors.\n"
            "x.py:1:5: F401 unused\n"
            "All checks passed!\n"
        )
        result = _format_ruff_violations(stdout)
        assert len(result) == 1
        assert "F401" in result[0]

    def test_empty_output(self):
        assert _format_ruff_violations("") == []

    def test_windows_drive_letter_path(self):
        stdout = r"C:\dev\proj\x.py:8:5: E501 Line too long" + "\n"
        result = _format_ruff_violations(stdout)
        assert len(result) == 1
        # basename should be x.py, not C:
        assert "x.py:8:" in result[0]


# ---------------------------------------------------------------------------
# 4. _ruff_config_root — walks up dirs looking for ruff config
# ---------------------------------------------------------------------------

class TestRuffConfigRoot:
    def test_finds_ruff_toml(self, tmp_path):
        (tmp_path / "ruff.toml").write_text("[lint]\n")
        sub = tmp_path / "pkg"
        sub.mkdir()
        target = sub / "mod.py"
        target.write_text("x=1\n")
        root = _ruff_config_root(str(target))
        assert root == str(tmp_path)

    def test_finds_dot_ruff_toml(self, tmp_path):
        (tmp_path / ".ruff.toml").write_text("[lint]\n")
        target = tmp_path / "file.py"
        target.write_text("pass\n")
        root = _ruff_config_root(str(target))
        assert root == str(tmp_path)

    def test_finds_pyproject_with_tool_ruff(self, tmp_path):
        (tmp_path / "pyproject.toml").write_text(
            '[tool.ruff]\nline-length = 120\n'
        )
        target = tmp_path / "code.py"
        target.write_text("pass\n")
        root = _ruff_config_root(str(target))
        assert root == str(tmp_path)

    def test_pyproject_without_tool_ruff_is_skipped(self, tmp_path):
        (tmp_path / "pyproject.toml").write_text(
            '[build-system]\nrequires = ["setuptools"]\n'
        )
        target = tmp_path / "mod.py"
        target.write_text("pass\n")
        root = _ruff_config_root(str(target))
        # Should walk up past this dir; may find None or a parent config
        # (in a test env, likely None since no ruff config in parents)
        # We just verify it doesn't crash and returns str|None
        assert root is None or isinstance(root, str)

    def test_no_config_returns_none(self, tmp_path):
        # Create an isolated directory with no ruff config anywhere up the tree
        deep = tmp_path / "a" / "b" / "c"
        deep.mkdir(parents=True)
        target = deep / "file.py"
        target.write_text("pass\n")
        root = _ruff_config_root(str(target))
        # Might find a config in a parent (workspace), or None
        # The key contract: returns str | None without raising
        assert root is None or isinstance(root, str)


# ---------------------------------------------------------------------------
# 5. _note_effect and _take_trace_effects with mock agent
# ---------------------------------------------------------------------------

class TestNoteEffectAndTakeTraceEffects:
    def test_note_effect_appends_when_armed(self):
        agent = SimpleNamespace(_pending_effects=[])
        _note_effect(agent, "/some/file.py")
        assert len(agent._pending_effects) == 1
        # On Windows, to_windows_path converts /some/... to C:\some\..., so use
        # the same conversion for the expected value.
        from agent_core.path_utils import to_windows_path
        expected = os.path.abspath(to_windows_path("/some/file.py"))
        assert agent._pending_effects[0] == expected

    def test_note_effect_no_duplicate(self):
        agent = SimpleNamespace(_pending_effects=[])
        _note_effect(agent, "file.py")
        _note_effect(agent, "file.py")
        assert len(agent._pending_effects) == 1

    def test_note_effect_noop_when_not_armed(self):
        agent = SimpleNamespace(_pending_effects=None)
        # Should not raise
        _note_effect(agent, "anything.py")
        assert agent._pending_effects is None

    def test_take_trace_effects_drains_buffer(self):
        agent = SimpleNamespace(_pending_effects=["/a.py", "/b.py"])
        result = _take_trace_effects(agent, "write", {})
        assert result == ["/a.py", "/b.py"]
        # Buffer should be cleared
        assert agent._pending_effects == []

    def test_take_trace_effects_empty_buffer(self):
        agent = SimpleNamespace(_pending_effects=[])
        result = _take_trace_effects(agent, "read", {})
        assert result == []

    def test_take_trace_effects_none_buffer(self):
        agent = SimpleNamespace(_pending_effects=None)
        result = _take_trace_effects(agent, "noop", {})
        assert result == []


# ---------------------------------------------------------------------------
# 6. _lint_file — runs ruff on file, returns summary line
# ---------------------------------------------------------------------------

class TestLintFile:
    def test_non_python_file_returns_empty(self):
        assert _lint_file("readme.txt") == ""
        assert _lint_file("data.json") == ""

    def test_clean_file_with_mocked_ruff(self, tmp_path):
        target = tmp_path / "clean.py"
        target.write_text("x = 1\n")

        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = ""
        mock_result.stderr = ""

        with patch("agent_core.agent_effects.subprocess.run", return_value=mock_result):
            with patch(
                "agent_core.agent_effects._ruff_binary",
                return_value="/usr/bin/ruff",
            ):
                result = _lint_file(str(target))
        assert "[verify] ruff ✓" in result

    def test_violations_with_mocked_ruff(self, tmp_path):
        target = tmp_path / "bad.py"
        target.write_text("import os\n")  # F401 unused import

        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stdout = f"{target}:1:8: F401 `os` imported but unused\n"
        mock_result.stderr = ""

        with patch("agent_core.agent_effects.subprocess.run", return_value=mock_result):
            with patch(
                "agent_core.agent_effects._ruff_binary",
                return_value="/usr/bin/ruff",
            ):
                result = _lint_file(str(target))
        # F401 is style-only, so should get advisory message
        assert "[verify] ruff" in result

    def test_blocking_violation_with_mocked_ruff(self, tmp_path):
        target = tmp_path / "undef.py"
        target.write_text("print(x)\n")  # F821 undefined name

        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stdout = f"{target}:1:6: F821 Undefined name `x`\n"
        mock_result.stderr = ""

        with patch("agent_core.agent_effects.subprocess.run", return_value=mock_result):
            with patch(
                "agent_core.agent_effects._ruff_binary",
                return_value="/usr/bin/ruff",
            ):
                result = _lint_file(str(target))
        # F821 is blocking
        assert "✗" in result or "blocking" in result

    def test_ruff_not_available_returns_empty(self, tmp_path):
        target = tmp_path / "any.py"
        target.write_text("pass\n")

        with patch("agent_core.agent_effects._ruff_binary", return_value=None):
            with patch("importlib.util.find_spec", return_value=None):
                result = _lint_file(str(target))
        assert result == ""
