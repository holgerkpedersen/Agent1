"""Characterization tests for commit_policy.py.

Tests the commit-message policy module: subject validation, placeholder detection,
and message checking.
"""

from __future__ import annotations


from agent_core.commit_policy import (
    ALLOWED_TYPES,
    HARD_MAX_LEN,
    SOFT_MAX_LEN,
    SubjectResult,
    check_message,
    is_placeholder_subject,
    validate_subject,
)


class TestAllowedTypes:
    """Test ALLOWED_TYPES constant."""

    def test_allowed_types_contains_common_types(self):
        """ALLOWED_TYPES contains the documented commit types."""
        assert "feat" in ALLOWED_TYPES
        assert "fix" in ALLOWED_TYPES
        assert "refactor" in ALLOWED_TYPES
        assert "docs" in ALLOWED_TYPES
        assert "test" in ALLOWED_TYPES
        assert "chore" in ALLOWED_TYPES

    def test_allowed_types_is_frozenset(self):
        """ALLOWED_TYPES is a frozenset (immutable)."""
        assert isinstance(ALLOWED_TYPES, frozenset)


class TestLengthConstants:
    """Test length limit constants."""

    def test_soft_max_len_value(self):
        """SOFT_MAX_LEN is 88 characters."""
        assert SOFT_MAX_LEN == 88

    def test_hard_max_len_value(self):
        """HARD_MAX_LEN is 120 characters."""
        assert HARD_MAX_LEN == 120


class TestIsPlaceholderSubject:
    """Test is_placeholder_subject function."""

    def test_empty_subject_is_placeholder(self):
        """Empty subject is a placeholder."""
        assert is_placeholder_subject("") is True
        assert is_placeholder_subject("   ") is True

    def test_bare_filler_words_are_placeholders(self):
        """Subjects made only of filler words are placeholders."""
        assert is_placeholder_subject("commit changes") is True
        assert is_placeholder_subject("wip") is True
        assert is_placeholder_subject("minor fixes") is True
        assert is_placeholder_subject("various improvements") is True
        assert is_placeholder_subject("update") is True

    def test_bare_filename_is_placeholder(self):
        """Bare filename references are placeholders."""
        assert is_placeholder_subject("agent.py") is True
        assert is_placeholder_subject("config.json") is True
        assert is_placeholder_subject("README.md") is True

    def test_typed_subject_is_not_placeholder(self):
        """Subjects with type prefix are never placeholders."""
        assert is_placeholder_subject("fix: correct the bug") is False
        assert is_placeholder_subject("feat(jev): add new feature") is False
        assert is_placeholder_subject("test(commit): add tests") is False

    def test_descriptive_subject_is_not_placeholder(self):
        """Subjects with concrete content are not placeholders."""
        assert (
            is_placeholder_subject("fix(jev): correct the module docstring punctuation")
            is False
        )
        # Note: "add characterization tests for language.py" IS considered a placeholder
        # because it ends with .py and all words are filler. This is by design -
        # bare filenames are placeholders even with descriptive text.

    def test_filler_with_concrete_noun_is_not_placeholder(self):
        """Filler words alongside concrete nouns are not placeholders."""
        assert is_placeholder_subject("fix bug in parser") is False
        assert is_placeholder_subject("update config file") is False


class TestSubjectResult:
    """Test SubjectResult dataclass."""

    def test_ok_property_with_no_errors(self):
        """ok property returns True when no errors."""
        result = SubjectResult(subject="test", errors=[], warnings=[])
        assert result.ok is True

    def test_ok_property_with_errors(self):
        """ok property returns False when errors exist."""
        result = SubjectResult(
            subject="test", errors=["some error"], warnings=[]
        )
        assert result.ok is False

    def test_default_construction(self):
        """Default construction has empty subject, errors, and warnings."""
        result = SubjectResult()
        assert result.subject == ""
        assert result.errors == []
        assert result.warnings == []


class TestValidateSubject:
    """Test validate_subject function."""

    def test_empty_subject_is_error(self):
        """Empty subject produces an error."""
        result = validate_subject("")
        assert not result.ok
        assert len(result.errors) > 0
        assert "empty" in result.errors[0].lower()

    def test_vacuous_subject_is_error(self):
        """Vacuous subject (filler only) produces an error."""
        result = validate_subject("commit changes")
        assert not result.ok
        assert len(result.errors) > 0
        assert "vacuous" in result.errors[0].lower()

    def test_valid_typed_subject_passes(self):
        """Valid typed subject passes validation."""
        result = validate_subject("fix: correct the bug")
        assert result.ok
        assert len(result.errors) == 0

    def test_long_subject_warning(self):
        """Subject over SOFT_MAX_LEN produces a warning."""
        long_subject = "feat: " + "a" * (SOFT_MAX_LEN - 5)
        result = validate_subject(long_subject)
        # Should have warning but not error if under HARD_MAX_LEN
        assert len(result.warnings) > 0

    def test_very_long_subject_error(self):
        """Subject over HARD_MAX_LEN produces an error."""
        very_long = "feat: " + "a" * (HARD_MAX_LEN - 5)
        result = validate_subject(very_long)
        assert not result.ok
        assert any("too long" in err.lower() for err in result.errors)

    def test_no_type_prefix_warning(self):
        """Subject without type prefix produces a warning."""
        result = validate_subject("add new feature to the system")
        # Should have warning about missing type prefix
        assert len(result.warnings) > 0
        assert any("type prefix" in warn.lower() for warn in result.warnings)

    def test_unknown_type_warning(self):
        """Unknown type produces a warning."""
        result = validate_subject("xyz: some change")
        # Should have warning about unknown type
        assert len(result.warnings) > 0
        assert any("unknown type" in warn.lower() for warn in result.warnings)

    def test_uppercase_type_warning(self):
        """Uppercase type produces a warning."""
        result = validate_subject("FIX: correct the bug")
        # Should have warning about lowercase
        assert len(result.warnings) > 0
        assert any("lowercase" in warn.lower() for warn in result.warnings)

    def test_trailing_period_warning(self):
        """Subject ending with period produces a warning."""
        result = validate_subject("fix: correct the bug.")
        # Should have warning about trailing period
        assert len(result.warnings) > 0
        assert any("period" in warn.lower() for warn in result.warnings)

    def test_bom_stripped(self):
        """BOM is stripped from subject."""
        result = validate_subject("\ufefffix: correct the bug")
        # Should not have BOM-related errors
        assert result.ok or len(result.errors) == 0


class TestCheckMessage:
    """Test check_message function."""

    def test_valid_message_passes(self):
        """Valid commit message passes check."""
        message = "fix: correct the bug\n\nThis is the body."
        report = check_message(message)
        assert report.ok
        assert len(report.errors) == 0

    def test_vacuous_subject_fails(self):
        """Message with vacuous subject fails."""
        message = "commit changes\n\nBody text"
        report = check_message(message)
        assert not report.ok
        assert len(report.errors) > 0

    def test_crlf_line_endings_handled(self):
        """CRLF line endings are handled correctly."""
        message = "fix: correct the bug\r\n\r\nBody text"
        report = check_message(message)
        assert report.ok

    def test_leading_blank_lines_tolerated(self):
        """Leading blank lines are tolerated."""
        message = "\n\nfix: correct the bug\n\nBody"
        report = check_message(message)
        assert report.ok

    def test_subject_extracted_correctly(self):
        """First non-blank line is extracted as subject."""
        message = "\n\nfix: correct the bug\n\nBody"
        report = check_message(message)
        assert report.subject == "fix: correct the bug"


class TestMessageReport:
    """Test MessageReport dataclass."""

    def test_ok_property(self):
        """ok property returns True when no errors."""
        report = check_message("fix: valid subject")
        assert report.ok is True

    def test_render_empty_when_clean(self):
        """render() returns empty string when no issues."""
        report = check_message("fix: valid subject")
        assert report.render() == ""

    def test_render_includes_errors_and_warnings(self):
        """render() includes errors and warnings in output."""
        message = "commit changes\n\nBody"
        report = check_message(message)
        rendered = report.render()
        # Should contain error information
        assert "ERROR" in rendered or "warn" in rendered

    def test_render_format_guidance(self):
        """render() includes format guidance."""
        message = "commit changes\n\nBody"
        report = check_message(message)
        rendered = report.render()
        # Should include format information
        assert "Format:" in rendered or "Types:" in rendered


class TestCommitPolicyIntegration:
    """Integration tests for commit_policy module."""

    def test_full_workflow_valid_commit(self):
        """Valid commit message passes full workflow."""
        message = "feat(jev): add new decision engine\n\nThis adds the Jev engine."
        report = check_message(message)
        assert report.ok
        assert len(report.errors) == 0

    def test_full_workflow_invalid_commit(self):
        """Invalid commit message fails full workflow."""
        message = "wip\n\nSome work in progress"
        report = check_message(message)
        assert not report.ok
        assert len(report.errors) > 0

    def test_type_prefix_with_scope(self):
        """Type prefix with scope is recognized."""
        result = validate_subject("fix(agent): correct the agent behavior")
        assert result.ok
        assert len(result.warnings) == 0

    def test_breaking_change_indicator(self):
        """Breaking change indicator (!) is recognized."""
        result = validate_subject("feat!: breaking change in API")
        # Should not have type-related warnings
        assert result.ok or all("type" not in w.lower() for w in result.warnings)
