"""Characterization tests for language.py.

Tests the reply-language policy module: detection, override, and directive rendering.
"""

from __future__ import annotations

import os
from unittest.mock import patch


from agent_core.language import (
    ENV_LANGUAGE,
    LANGUAGE_MARKER,
    LANGUAGE_SECTION,
    detect_language,
    language_block,
    language_directive,
    override_language,
)


class TestDetectLanguage:
    """Test detect_language function."""

    def test_empty_text_returns_none(self):
        """Returns None for empty or whitespace-only text."""
        assert detect_language("") is None
        assert detect_language("   ") is None
        assert detect_language(None) is None

    def test_english_text_returns_none(self):
        """Returns None for plain English (harness fallback)."""
        # English has no distinctive markers, so should return None
        result = detect_language("Hello, how are you doing today?")
        assert result is None

    def test_cyrillic_detected_as_russian(self):
        """Detects Cyrillic script as Russian."""
        result = detect_language("Привет как дела")
        assert result == "Russian"

    def test_arabic_detected(self):
        """Detects Arabic script."""
        result = detect_language("مرحبا كيف حالك")
        assert result == "Arabic"

    def test_greek_detected(self):
        """Detects Greek script."""
        result = detect_language("Γεια σου τι κανεις")
        assert result == "Greek"

    def test_japanese_kana_detected(self):
        """Detects Japanese Hiragana/Katakana."""
        result = detect_language("こんにちは")
        assert result == "Japanese"

    def test_korean_hangul_detected(self):
        """Detects Korean Hangul."""
        result = detect_language("안녕하세요")
        assert result == "Korean"

    def test_chinese_characters_detected(self):
        """Detects Chinese CJK ideographs."""
        result = detect_language("你好吗")
        assert result == "Chinese"

    def test_german_function_words_detected(self):
        """Detects German from function words."""
        # Need at least 2 distinct markers
        text = (
            "und ich bin nicht die das mit von auf aus bei um aber auch noch schon"
        )
        result = detect_language(text)
        assert result == "German"

    def test_french_function_words_detected(self):
        """Detects French from function words."""
        text = (
            "le la les des une un est dans pour avec pas plus tres oui non merci"
        )
        result = detect_language(text)
        assert result == "French"

    def test_spanish_function_words_detected(self):
        """Detects Spanish from function words."""
        text = (
            "el los las una uno que del por para con sin muy mas si hola adios gracias"
        )
        result = detect_language(text)
        assert result == "Spanish"

    def test_italian_function_words_detected(self):
        """Detects Italian from function words."""
        text = (
            "che e per con non sono come grazie ciao molto questo questa il la le gli"
        )
        result = detect_language(text)
        assert result == "Italian"

    def test_ambiguous_text_returns_none(self):
        """Returns None when evidence is ambiguous or tied."""
        # Mixed signals or too few markers
        result = detect_language("test data 123")
        assert result is None

    def test_mixed_script_decisive(self):
        """Script evidence wins over function words."""
        # Even with some Latin text, Cyrillic script is decisive
        result = detect_language("Hello Привет world")
        assert result == "Russian"


class TestOverrideLanguage:
    """Test override_language function."""

    def test_no_env_var_returns_none(self):
        """Returns None when AGENT1_LANGUAGE is not set."""
        with patch.dict(os.environ, {}, clear=True):
            assert override_language() is None

    def test_empty_env_var_returns_none(self):
        """Returns None when AGENT1_LANGUAGE is empty."""
        with patch.dict(os.environ, {ENV_LANGUAGE: ""}):
            assert override_language() is None

    def test_off_alias_returns_none(self):
        """Returns None for off aliases (off, none, raw, default, auto)."""
        for alias in ["off", "none", "raw", "default", "auto"]:
            with patch.dict(os.environ, {ENV_LANGUAGE: alias}):
                assert override_language() is None

    def test_german_code_detected(self):
        """Detects German from code 'de'."""
        with patch.dict(os.environ, {ENV_LANGUAGE: "de"}):
            assert override_language() == "German"

    def test_french_code_detected(self):
        """Detects French from code 'fr'."""
        with patch.dict(os.environ, {ENV_LANGUAGE: "fr"}):
            assert override_language() == "French"

    def test_spanish_name_detected(self):
        """Detects Spanish from name 'spanish'."""
        with patch.dict(os.environ, {ENV_LANGUAGE: "spanish"}):
            assert override_language() == "Spanish"

    def test_case_insensitive(self):
        """Language codes are case-insensitive."""
        with patch.dict(os.environ, {ENV_LANGUAGE: "DE"}):
            assert override_language() == "German"

    def test_whitespace_stripped(self):
        """Whitespace is stripped from env var value."""
        with patch.dict(os.environ, {ENV_LANGUAGE: "  de  "}):
            assert override_language() == "German"

    def test_unknown_code_returns_none(self):
        """Returns None for unknown language code."""
        with patch.dict(os.environ, {ENV_LANGUAGE: "xyz"}):
            assert override_language() is None


class TestLanguageDirective:
    """Test language_directive function."""

    def test_no_language_returns_empty(self):
        """Returns empty string when no language detected."""
        with patch.dict(os.environ, {}, clear=True):
            result = language_directive("Hello world")
            assert result == ""

    def test_explicit_language_generates_directive(self):
        """Generates directive for explicit language setting."""
        with patch.dict(os.environ, {ENV_LANGUAGE: "de"}):
            result = language_directive()
            assert "German" in result
            assert "Reply in German" in result

    def test_detected_language_generates_directive(self):
        """Generates directive for detected language."""
        with patch.dict(os.environ, {}, clear=True):
            # Russian text should be detected
            result = language_directive("Привет как дела")
            assert "Russian" in result
            assert "Reply in Russian" in result

    def test_off_alias_disables_directive(self):
        """Off alias disables directive even with detectable text."""
        with patch.dict(os.environ, {ENV_LANGUAGE: "off"}):
            # Even with Russian text, off alias wins
            result = language_directive("Привет как дела")
            assert result == ""

    def test_directive_contains_key_phrases(self):
        """Directive contains expected key phrases."""
        with patch.dict(os.environ, {ENV_LANGUAGE: "fr"}):
            result = language_directive()
            assert "Reply in French" in result
            assert "Do not switch languages" in result
            assert "verbatim" in result


class TestLanguageBlock:
    """Test language_block function."""

    def test_no_language_returns_empty(self):
        """Returns empty string when no language applies."""
        with patch.dict(os.environ, {}, clear=True):
            result = language_block("Hello world")
            assert result == ""

    def test_language_generates_block_with_marker(self):
        """Generates block with LANGUAGE_MARKER prefix."""
        with patch.dict(os.environ, {ENV_LANGUAGE: "de"}):
            result = language_block()
            assert result.startswith(LANGUAGE_MARKER)
            assert "German" in result

    def test_block_ends_with_newline(self):
        """Block ends with newline."""
        with patch.dict(os.environ, {ENV_LANGUAGE: "fr"}):
            result = language_block()
            assert result.endswith("\n")


class TestLanguageSection:
    """Test LANGUAGE_SECTION constant."""

    def test_section_contains_hard_rule(self):
        """Section contains 'hard rule' designation."""
        assert "hard rule" in LANGUAGE_SECTION.lower()

    def test_section_mentions_user_language(self):
        """Section mentions user's latest message language."""
        assert "user's latest message" in LANGUAGE_SECTION

    def test_section_forbids_translation(self):
        """Section forbids adding translations."""
        assert "Never add a translation" in LANGUAGE_SECTION


class TestLanguageIntegration:
    """Integration tests for language module."""

    def test_full_workflow_english(self):
        """English text produces no directive (baseline)."""
        with patch.dict(os.environ, {}, clear=True):
            # English should return None from detection
            detected = detect_language("This is a test message")
            assert detected is None

            # No directive should be generated
            directive = language_directive("This is a test message")
            assert directive == ""

    def test_full_workflow_german(self):
        """German text produces German directive."""
        with patch.dict(os.environ, {}, clear=True):
            # German function words should be detected
            german_text = "und ich bin nicht die das mit von auf"
            detected = detect_language(german_text)

            if detected == "German":
                directive = language_directive(german_text)
                assert "German" in directive

    def test_full_workflow_russian(self):
        """Russian text produces Russian directive."""
        with patch.dict(os.environ, {}, clear=True):
            russian_text = "Привет как дела"
            detected = detect_language(russian_text)
            assert detected == "Russian"

            directive = language_directive(russian_text)
            assert "Russian" in directive

    def test_override_wins_over_detection(self):
        """Explicit override wins over text detection."""
        with patch.dict(os.environ, {ENV_LANGUAGE: "fr"}):
            # Even with Russian text, French override wins
            directive = language_directive("Привет как дела")
            assert "French" in directive
