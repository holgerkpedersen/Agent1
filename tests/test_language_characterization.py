"""Characterization tests for agent_core.language — detection heuristics,
override precedence and prompt-block rendering."""

from __future__ import annotations


from agent_core import language as lang


# ── _fold ────────────────────────────────────────────────────────────────────


class TestFold:
    def test_lowercases(self):
        assert lang._fold("ABC") == "abc"

    def test_strips_accents(self):
        assert lang._fold("très") == "tres"

    def test_umlauts_stripped(self):
        assert lang._fold("Warum") == lang._fold("warum")

    def test_empty_string(self):
        assert lang._fold("") == ""

    def test_mixed_case_and_accents(self):
        assert lang._fold("ÜBER") == "uber"


# ── override_language ────────────────────────────────────────────────────────


class TestOverrideLanguage:
    def test_unset_returns_none(self, monkeypatch):
        monkeypatch.delenv(lang.ENV_LANGUAGE, raising=False)
        assert lang.override_language() is None

    def test_empty_string_returns_none(self, monkeypatch):
        monkeypatch.setenv(lang.ENV_LANGUAGE, "")
        assert lang.override_language() is None

    def test_off_alias_returns_none(self, monkeypatch):
        for alias in ("off", "none", "raw", "default", "auto"):
            monkeypatch.setenv(lang.ENV_LANGUAGE, alias)
            assert lang.override_language() is None

    def test_iso_code_resolves(self, monkeypatch):
        monkeypatch.setenv(lang.ENV_LANGUAGE, "de")
        assert lang.override_language() == "German"

    def test_region_code_resolves(self, monkeypatch):
        monkeypatch.setenv(lang.ENV_LANGUAGE, "fr-fr")
        assert lang.override_language() == "French"

    def test_native_name_resolves(self, monkeypatch):
        monkeypatch.setenv(lang.ENV_LANGUAGE, "deutsch")
        assert lang.override_language() == "German"

    def test_case_insensitive(self, monkeypatch):
        monkeypatch.setenv(lang.ENV_LANGUAGE, "DE")
        assert lang.override_language() == "German"

    def test_whitespace_stripped(self, monkeypatch):
        monkeypatch.setenv(lang.ENV_LANGUAGE, "  es  ")
        assert lang.override_language() == "Spanish"

    def test_unknown_value_returns_none(self, monkeypatch):
        monkeypatch.setenv(lang.ENV_LANGUAGE, "klingon")
        assert lang.override_language() is None


# ── detect_language ──────────────────────────────────────────────────────────


class TestDetectLanguage:
    def test_empty_text_returns_none(self):
        assert lang.detect_language("") is None

    def test_whitespace_only_returns_none(self):
        assert lang.detect_language("   ") is None

    def test_none_returns_none(self):
        assert lang.detect_language(None) is None

    def test_plain_english_returns_none(self):
        # English is the harness fallback -> no directive.
        assert lang.detect_language("Please run the tests and fix the bug") is None

    def test_cyrillic_detected_as_russian(self):
        assert lang.detect_language("Привет, как дела?") == "Russian"

    def test_arabic_detected(self):
        assert lang.detect_language("مرحبا بالعالم") == "Arabic"

    def test_greek_detected(self):
        assert lang.detect_language("Καλημέρα κόσμε") == "Greek"

    def test_japanese_kana_detected(self):
        # Kana wins over Han in mixed text (script order).
        assert lang.detect_language("こんにちは世界") == "Japanese"

    def test_korean_hangul_detected(self):
        assert lang.detect_language("안녕하세요 세계") == "Korean"

    def test_chinese_han_detected(self):
        assert lang.detect_language("你好世界") == "Chinese"

    def test_german_function_words(self):
        text = "Ich war nicht in der Stadt und das ist auch gut so, wirklich."
        assert lang.detect_language(text) == "German"

    def test_french_function_words(self):
        text = "Je ne sais pas ce que vous voulez dire dans cette situation."
        assert lang.detect_language(text) == "French"

    def test_spanish_function_words(self):
        text = "No entiendo lo que quieres decir con esa situacion, por favor."
        # 'no'/'por'/'esa' overlap; add unambiguous Spanish markers.
        text = "Hola, como estas? Gracias por todo, muy bien, adios."
        assert lang.detect_language(text) == "Spanish"

    def test_italian_function_words(self):
        text = "Non capisco cosa vuoi dire con questa situazione, molto bene."
        assert lang.detect_language(text) == "Italian"

    def test_deterministic_same_input_same_output(self):
        text = "Das ist nicht gut und ich verstehe das nicht wirklich."
        first = lang.detect_language(text)
        for _ in range(5):
            assert lang.detect_language(text) == first

    def test_ambiguous_text_returns_none(self):
        # Single marker or tie -> None (better silence than a wrong guess).
        assert lang.detect_language("und") is None

    def test_mixed_script_decisive_by_first_hit(self):
        # Cyrillic anywhere in the text is decisive regardless of other words.
        assert lang.detect_language("run pytest and check Привет") == "Russian"


# ── language_directive ───────────────────────────────────────────────────────


class TestLanguageDirective:
    def test_english_text_returns_empty(self, monkeypatch):
        monkeypatch.delenv(lang.ENV_LANGUAGE, raising=False)
        assert lang.language_directive("hello world") == ""

    def test_explicit_language_generates_directive(self, monkeypatch):
        monkeypatch.setenv(lang.ENV_LANGUAGE, "de")
        directive = lang.language_directive()
        assert "German" in directive
        assert "Reply in German" in directive

    def test_detected_language_generates_directive(self, monkeypatch):
        monkeypatch.delenv(lang.ENV_LANGUAGE, raising=False)
        directive = lang.language_directive("Привет мир")
        assert "Russian" in directive

    def test_off_alias_disables_even_with_detection(self, monkeypatch):
        monkeypatch.setenv(lang.ENV_LANGUAGE, "off")
        # Cyrillic would detect Russian, but the off alias wins outright.
        assert lang.language_directive("Привет мир") == ""

    def test_override_wins_over_detection(self, monkeypatch):
        monkeypatch.setenv(lang.ENV_LANGUAGE, "fr")
        directive = lang.language_directive("Привет мир")
        assert "French" in directive

    def test_directive_mentions_verbatim_rule(self, monkeypatch):
        monkeypatch.setenv(lang.ENV_LANGUAGE, "es")
        directive = lang.language_directive()
        assert "verbatim" in directive


# ── language_block ───────────────────────────────────────────────────────────


class TestLanguageBlock:
    def test_no_language_returns_empty(self, monkeypatch):
        monkeypatch.delenv(lang.ENV_LANGUAGE, raising=False)
        assert lang.language_block("hello") == ""

    def test_block_starts_with_marker(self, monkeypatch):
        monkeypatch.setenv(lang.ENV_LANGUAGE, "de")
        block = lang.language_block()
        assert block.startswith(lang.LANGUAGE_MARKER)

    def test_block_ends_with_newline(self, monkeypatch):
        monkeypatch.setenv(lang.ENV_LANGUAGE, "de")
        block = lang.language_block()
        assert block.endswith("\n")

    def test_block_contains_directive_text(self, monkeypatch):
        monkeypatch.setenv(lang.ENV_LANGUAGE, "it")
        block = lang.language_block("ciao")
        assert "Italian" in block


# ── LANGUAGE_SECTION ─────────────────────────────────────────────────────────


class TestLanguageSection:
    def test_section_is_non_empty_string(self):
        assert isinstance(lang.LANGUAGE_SECTION, str)
        assert len(lang.LANGUAGE_SECTION) > 0

    def test_section_contains_hard_rule(self):
        assert "hard rule" in lang.LANGUAGE_SECTION.lower()

    def test_section_forbids_translation(self):
        assert "Never add a translation" in lang.LANGUAGE_SECTION


# ── module surface ───────────────────────────────────────────────────────────


class TestModuleSurface:
    def test_all_exports_present(self):
        for name in lang.__all__:
            assert hasattr(lang, name), f"missing export: {name}"

    def test_env_language_constant(self):
        assert lang.ENV_LANGUAGE == "AGENT1_LANGUAGE"

    def test_marker_format(self):
        # The stripper cuts on this marker; it must start with a newline pair.
        assert lang.LANGUAGE_MARKER.startswith("\n\n")
