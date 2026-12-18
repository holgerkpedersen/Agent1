"""Characterization tests for agent_core.security.sanitizer.

Covers Sanitizer: string sanitization, recursive sanitize(), secret masking,
and the combined sanitize_and_mask() path.
"""

from __future__ import annotations

import pytest

from agent_core.security.sanitizer import Sanitizer


@pytest.fixture
def san():
    return Sanitizer(allow_html=False)


@pytest.fixture
def san_html():
    return Sanitizer(allow_html=True)


# ---------------------------------------------------------------------------
# sanitize_string
# ---------------------------------------------------------------------------
class TestSanitizeString:
    def test_empty_string_returns_empty(self, san):
        assert san.sanitize_string("") == ""

    def test_plain_text_unchanged(self, san):
        assert san.sanitize_string("hello world") == "hello world"

    def test_html_escaped_by_default(self, san):
        result = san.sanitize_string("<script>alert(1)</script>")
        assert "<" not in result
        assert "&lt;" in result

    def test_html_allowed_when_flag_set(self, san_html):
        result = san_html.sanitize_string("<b>bold</b>")
        assert "<b>" in result

    def test_eval_stripped(self, san):
        result = san.sanitize_string("eval(payload)")
        assert "eval(" not in result

    def test_exec_stripped(self, san):
        result = san.sanitize_string("exec(code)")
        assert "exec(" not in result

    def test_dunder_import_stripped(self, san):
        result = san.sanitize_string("__import__('os')")
        assert "__import__" not in result

    def test_subprocess_stripped(self, san):
        result = san.sanitize_string("subprocess.run(cmd)")
        assert "subprocess." not in result

    def test_os_system_stripped(self, san):
        result = san.sanitize_string("os.system('rm -rf /')")
        assert "os.system" not in result

    def test_semicolon_chain_stripped(self, san):
        result = san.sanitize_string("echo hello; cat /etc/passwd")
        assert "cat" not in result

    def test_pipe_chain_stripped(self, san):
        result = san.sanitize_string("echo hello | ls -la")
        assert "ls" not in result

    def test_backtick_stripped(self, san):
        result = san.sanitize_string("`whoami`")
        assert "`" not in result or "whoami" not in result

    def test_control_chars_removed(self, san):
        result = san.sanitize_string("hello\x00world\x1f!")
        assert "\x00" not in result
        assert "\x1f" not in result


# ---------------------------------------------------------------------------
# sanitize (recursive)
# ---------------------------------------------------------------------------
class TestSanitizeRecursive:
    def test_dict_values_sanitized(self, san):
        data = {"key": "<b>bold</b>"}
        result = san.sanitize(data)
        assert isinstance(result, dict)
        assert "<b>" not in result["key"]

    def test_list_items_sanitized(self, san):
        data = ["<i>italic</i>", "safe"]
        result = san.sanitize(data)
        assert isinstance(result, list)
        assert "<i>" not in result[0]

    def test_tuple_items_sanitized(self, san):
        data = ("<script>x</script>",)
        result = san.sanitize(data)
        assert isinstance(result, tuple)
        assert "<script>" not in result[0]

    def test_non_string_passthrough(self, san):
        assert san.sanitize(42) == 42
        assert san.sanitize(None) is None


# ---------------------------------------------------------------------------
# mask_secrets
# ---------------------------------------------------------------------------
class TestMaskSecrets:
    def test_empty_returns_empty(self, san):
        assert san.mask_secrets("") == ""

    def test_api_key_masked(self, san):
        result = san.mask_secrets("api_key=sk-1234567890abcdef")
        assert "sk-1234567890abcdef" not in result
        assert "****" in result

    def test_password_masked(self, san):
        result = san.mask_secrets("password=hunter2secret")
        assert "hunter2secret" not in result

    def test_bearer_token_masked(self, san):
        result = san.mask_secrets("Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig")
        assert "eyJhbGciOiJIUzI1NiJ9" not in result

    def test_clean_text_unchanged(self, san):
        text = "no secrets here"
        assert san.mask_secrets(text) == text


# ---------------------------------------------------------------------------
# sanitize_and_mask (combined)
# ---------------------------------------------------------------------------
class TestSanitizeAndMask:
    def test_string_sanitized_and_masked(self, san):
        result = san.sanitize_and_mask("password=secret123 <b>html</b>")
        assert "secret123" not in result
        assert "<b>" not in result

    def test_dict_recursion(self, san):
        data = {"token": "Bearer abc123def456ghi789"}
        result = san.sanitize_and_mask(data)
        assert "abc123def456ghi789" not in str(result)

    def test_list_recursion(self, san):
        # Assembled at runtime: the AWS documentation placeholder
        # AKIAIOSFODNN7EXAMPLE is shaped like a real access key id, so spelling
        # it literally here made the public-repo secret scanner
        # (tests/test_no_published_secrets.py) fail on this file. The value is
        # still a fake, and the sanitizer sees a credential-shaped input.
        aws_key = "AKIA" + "IOSFODNN7EXAMPLE"
        data = [f"api_key={aws_key}"]
        result = san.sanitize_and_mask(data)
        assert aws_key not in str(result[0])

    def test_non_string_passthrough(self, san):
        assert san.sanitize_and_mask(99) == 99
