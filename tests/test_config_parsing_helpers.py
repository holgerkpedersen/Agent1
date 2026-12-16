"""Characterization tests for config.py pure parsing helpers.

These tests document current behavior of the type-safe parsers and provider
chain logic — regression guards for future refactors.
"""

from __future__ import annotations


import pytest

from agent_core.config import (
    AgentDisplayMode,
    _chain_entry_provider,
    _parse_bool,
    _parse_display_mode,
    _parse_float,
    _parse_int,
    _parse_provider_chain,
    _parse_zen_fallbacks,
)


# ---------------------------------------------------------------------------
# _parse_int
# ---------------------------------------------------------------------------
class TestParseInt:
    def test_valid_integer(self):
        assert _parse_int("42", 0) == 42

    def test_negative_integer(self):
        assert _parse_int("-10", 0) == -10

    def test_whitespace_stripped(self):
        assert _parse_int("  123  ", 0) == 123

    def test_none_returns_default(self):
        assert _parse_int(None, 99) == 99

    def test_invalid_returns_default(self):
        assert _parse_int("not_a_number", 7) == 7

    def test_empty_string_returns_default(self):
        assert _parse_int("", 5) == 5


# ---------------------------------------------------------------------------
# _parse_float
# ---------------------------------------------------------------------------
class TestParseFloat:
    def test_valid_float(self):
        assert _parse_float("3.14", 0.0) == pytest.approx(3.14)

    def test_integer_as_float(self):
        assert _parse_float("42", 0.0) == pytest.approx(42.0)

    def test_whitespace_stripped(self):
        assert _parse_float("  2.5  ", 0.0) == pytest.approx(2.5)

    def test_none_returns_default(self):
        assert _parse_float(None, 1.5) == pytest.approx(1.5)

    def test_invalid_returns_default(self):
        assert _parse_float("invalid", 9.9) == pytest.approx(9.9)


# ---------------------------------------------------------------------------
# _parse_bool
# ---------------------------------------------------------------------------
class TestParseBool:
    @pytest.mark.parametrize("value", ["1", "true", "True", "yes", "on"])
    def test_truthy_values(self, value):
        assert _parse_bool(value, False) is True

    @pytest.mark.parametrize("value", ["0", "false", "False", "no", "off"])
    def test_falsy_values(self, value):
        assert _parse_bool(value, True) is False

    def test_none_returns_default_false(self):
        assert _parse_bool(None, False) is False

    def test_none_returns_default_true(self):
        assert _parse_bool(None, True) is True

    def test_invalid_returns_default(self):
        assert _parse_bool("maybe", False) is False
        assert _parse_bool("maybe", True) is True

    def test_whitespace_stripped(self):
        assert _parse_bool("  yes  ", False) is True


# ---------------------------------------------------------------------------
# _parse_display_mode
# ---------------------------------------------------------------------------
class TestParseDisplayMode:
    @pytest.mark.parametrize(
        "value,expected",
        [
            ("verbose", AgentDisplayMode.VERBOSE),
            ("normal", AgentDisplayMode.NORMAL),
            ("clean", AgentDisplayMode.CLEAN),
            ("quiet", AgentDisplayMode.QUIET),
            ("intent", AgentDisplayMode.INTENT),
        ],
    )
    def test_valid_modes(self, value, expected):
        assert _parse_display_mode(value) == expected

    def test_case_insensitive(self):
        assert _parse_display_mode("VERBOSE") == AgentDisplayMode.VERBOSE
        assert _parse_display_mode("Normal") == AgentDisplayMode.NORMAL

    def test_whitespace_stripped(self):
        assert _parse_display_mode("  quiet  ") == AgentDisplayMode.QUIET

    def test_none_returns_default(self):
        assert _parse_display_mode(None) == AgentDisplayMode.VERBOSE
        assert (
            _parse_display_mode(None, AgentDisplayMode.QUIET) == AgentDisplayMode.QUIET
        )

    def test_invalid_returns_default(self):
        assert _parse_display_mode("invalid") == AgentDisplayMode.VERBOSE


# ---------------------------------------------------------------------------
# _chain_entry_provider
# ---------------------------------------------------------------------------
class TestChainEntryProvider:
    def test_simple_provider(self):
        assert _chain_entry_provider("lmstudio") == "lmstudio"

    def test_provider_with_model(self):
        assert _chain_entry_provider("opencode:go-model") == "opencode"

    def test_cheapest_cloud_keyword_maps_to_opencode(self):
        assert _chain_entry_provider("cheapest-cloud") == "opencode"

    def test_whitespace_stripped(self):
        assert _chain_entry_provider("  lmstudio  ") == "lmstudio"


# ---------------------------------------------------------------------------
# _parse_provider_chain
# ---------------------------------------------------------------------------
class TestParseProviderChain:
    def test_comma_separated_string(self):
        result = _parse_provider_chain("lmstudio,opencode")
        assert result == ("lmstudio", "opencode")

    def test_whitespace_stripped_and_lowercased(self):
        result = _parse_provider_chain("  LMStudio , OpenCode  ")
        assert result == ("lmstudio", "opencode")

    def test_empty_entries_dropped(self):
        result = _parse_provider_chain("lmstudio,,opencode,")
        assert result == ("lmstudio", "opencode")

    def test_tuple_input(self):
        result = _parse_provider_chain(("lmstudio", "opencode"))
        assert result == ("lmstudio", "opencode")

    def test_none_returns_default(self):
        assert _parse_provider_chain(None) == ("lmstudio",)

    def test_empty_string_returns_default(self):
        assert _parse_provider_chain("") == ("lmstudio",)


# ---------------------------------------------------------------------------
# _parse_zen_fallbacks
# ---------------------------------------------------------------------------
class TestParseZenFallbacks:
    def test_comma_separated_models(self):
        result = _parse_zen_fallbacks("model-a,model-b")
        assert result == ("model-a", "model-b")

    def test_whitespace_stripped(self):
        result = _parse_zen_fallbacks("  model-a , model-b  ")
        assert result == ("model-a", "model-b")

    def test_empty_entries_dropped(self):
        result = _parse_zen_fallbacks("model-a,,model-b,")
        assert result == ("model-a", "model-b")

    def test_none_returns_empty_tuple(self):
        assert _parse_zen_fallbacks(None) == ()

    def test_empty_string_returns_empty_tuple(self):
        assert _parse_zen_fallbacks("") == ()
