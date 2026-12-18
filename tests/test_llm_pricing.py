"""Characterization tests for agent_core.llm.pricing."""
from __future__ import annotations


from agent_core.llm.pricing import (
    BASELINE_PRICES,
    _AMOUNT_RE,
    _DOCS_NAME_TO_ID,
    _extract_prices_from_snippet,
    _is_free_tier,
    _is_local_provider,
    _money,
    _strip_html_to_rows,
    cost_per_token,
    estimate_cost,
    load_prices,
    parse_opencode_docs_prices,
)


class TestConstants:
    """Characterization tests for pricing constants."""

    def test_baseline_prices_not_empty(self):
        assert len(BASELINE_PRICES) > 0

    def test_amount_regex_matches_dollar_amounts(self):
        assert _AMOUNT_RE.search("$2.50") is not None
        assert _AMOUNT_RE.search("$100") is not None
        snippet = "Cost: $3.14 per 1M tokens, output $6.28"
        assert _AMOUNT_RE.findall(snippet) == ["3.14", "6.28"]

    def test_docs_name_to_id_mapping_exists(self):
        assert len(_DOCS_NAME_TO_ID) > 0
        # Spot check a few known mappings
        assert "Grok 4.6" in _DOCS_NAME_TO_ID
        assert "opencode-go/grok-4.6" in _DOCS_NAME_TO_ID.values()


class TestIsFreeTier:
    """Characterization tests for _is_free_tier function."""

    def test_free_suffix(self):
        assert _is_free_tier("some-model-free") is True

    def test_colon_free(self):
        assert _is_free_tier("provider:model:free") is True

    def test_zen_prefix(self):
        # Zen tier prefixes are defined in constants
        assert _is_free_tier("opencode-zen/hy3-free") is True

    def test_not_free(self):
        assert _is_free_tier("opencode-go/grok-4.6") is False

    def test_empty_string(self):
        assert _is_free_tier("") is False


class TestIsLocalProvider:
    """Characterization tests for _is_local_provider function."""

    def test_lmstudio(self):
        assert _is_local_provider("lmstudio") is True

    def test_llama(self):
        assert _is_local_provider("llama") is True

    def test_cloud_provider(self):
        assert _is_local_provider("opencode") is False


class TestExtractPricesFromSnippet:
    """Characterization tests for _extract_prices_from_snippet function."""

    def test_no_token_keyword_returns_none(self):
        result = _extract_prices_from_snippet("$2.00 per request")
        assert result is None

    def test_single_amount_used_for_both(self):
        result = _extract_prices_from_snippet("Price: $3.50 per 1M tokens")
        assert result == (3.5, 3.5)

    def test_two_amounts_input_output(self):
        result = _extract_prices_from_snippet("$2.00 input, $6.00 output per 1M tokens")
        assert result == (2.0, 6.0)

    def test_empty_snippet_returns_none(self):
        result = _extract_prices_from_snippet("")
        assert result is None

    def test_no_amounts_returns_none(self):
        result = _extract_prices_from_snippet("Pricing available on request for tokens")
        assert result is None


class TestMoney:
    """Characterization tests for _money function."""

    def test_dollar_amount(self):
        assert _money("$2.50") == 2.50

    def test_plain_number(self):
        assert _money("3.14") == 3.14

    def test_dash_returns_none(self):
        assert _money("-") is None

    def test_empty_returns_none(self):
        assert _money("") is None

    def test_em_dash_returns_none(self):
        assert _money("—") is None

    def test_en_dash_returns_none(self):
        assert _money("–") is None


class TestStripHtmlToRows:
    """Characterization tests for _strip_html_to_rows function."""

    def test_simple_table(self):
        html = (
            "<table><tr><td>A</td><td>B</td></tr>"
            "<tr><td>C</td><td>D</td></tr></table>"
        )
        rows = _strip_html_to_rows(html)
        assert len(rows) == 2
        assert rows[0] == ["A", "B"]
        assert rows[1] == ["C", "D"]

    def test_th_elements(self):
        html = "<tr><th>Header1</th><th>Header2</th></tr>"
        rows = _strip_html_to_rows(html)
        assert len(rows) == 1
        assert rows[0] == ["Header1", "Header2"]

    def test_nested_tags_stripped(self):
        html = "<tr><td><b>Bold</b> text</td></tr>"
        rows = _strip_html_to_rows(html)
        assert rows[0][0] == "Bold text"


class TestLoadPrices:
    """Characterization tests for load_prices function."""

    def test_returns_baseline_when_no_cache(self):
        # This test assumes no cache file exists or is empty
        prices = load_prices()
        assert isinstance(prices, dict)
        # Should have at least the baseline entries
        assert len(prices) >= len(BASELINE_PRICES)


class TestCostPerToken:
    """Characterization tests for cost_per_token function."""

    def test_free_tier_returns_zero(self):
        assert cost_per_token("opencode-zen/hy3-free") == 0.0

    def test_local_provider_returns_zero(self):
        assert cost_per_token("some-model", provider="lmstudio") == 0.0

    def test_unknown_model_returns_zero(self):
        assert cost_per_token("unknown/model") == 0.0

    def test_known_model_returns_positive(self):
        # Use a model from baseline prices
        cost = cost_per_token("opencode-go/grok-4.6", provider="opencode")
        assert cost > 0.0


class TestEstimateCost:
    """Characterization tests for estimate_cost function."""

    def test_free_tier_returns_zero(self):
        assert estimate_cost(1000, 500, "opencode-zen/hy3-free") == 0.0

    def test_local_provider_returns_zero(self):
        assert estimate_cost(1000, 500, "some-model", provider="llama") == 0.0

    def test_unknown_model_returns_zero(self):
        assert estimate_cost(1000, 500, "unknown/model") == 0.0

    def test_known_model_calculates_correctly(self):
        # grok-4.6: prompt=$2.00/1M, completion=$6.00/1M
        # 1000 prompt + 500 completion = (1000*2 + 500*6) / 1M = 5000/1M = 0.005
        cost = estimate_cost(1000, 500, "opencode-go/grok-4.6", provider="opencode")
        expected = (1000 * 2.0 + 500 * 6.0) / 1_000_000.0
        assert abs(cost - expected) < 0.0001


class TestParseOpencodeDocsPrices:
    """Characterization tests for parse_opencode_docs_prices function."""

    def test_empty_html_returns_empty(self):
        result = parse_opencode_docs_prices("")
        assert result == {}

    def test_simple_price_row(self):
        html = (
            "<table>"
            "<tr><td>Grok 4.6</td><td>$2.00</td><td>$6.00</td>"
            "<td>$0.50</td><td>-</td><td>Usage</td></tr>"
            "</table>"
        )
        result = parse_opencode_docs_prices(html)
        assert "opencode-go/grok-4.6" in result
        entry = result["opencode-go/grok-4.6"]
        assert entry["prompt_per_1m"] == 2.0
        assert entry["completion_per_1m"] == 6.0

    def test_unknown_model_skipped(self):
        html = (
            "<table>"
            "<tr><td>Unknown Model</td><td>$1.00</td><td>$2.00</td>"
            "<td>-</td><td>-</td><td>Usage</td></tr>"
            "</table>"
        )
        result = parse_opencode_docs_prices(html)
        assert len(result) == 0

    def test_row_with_fewer_than_6_cells_skipped(self):
        html = (
            "<table>"
            "<tr><td>Grok 4.6</td><td>$2.00</td></tr>"
            "</table>"
        )
        result = parse_opencode_docs_prices(html)
        assert len(result) == 0

    def test_tiered_models_keep_lower_tier(self):
        html = (
            "<table>"
            "<tr><td>Grok 4.6 (\u2264 200K tokens)</td>"
            "<td>$2.00</td><td>$6.00</td>"
            "<td>-</td><td>-</td><td>Usage</td></tr>"
            "<tr><td>Grok 4.6 (> 200K tokens)</td>"
            "<td>$4.00</td><td>$12.00</td>"
            "<td>-</td><td>-</td><td>Usage</td></tr>"
            "</table>"
        )
        result = parse_opencode_docs_prices(html)
        # Should keep the lower tier (\u2264 200K)
        assert result["opencode-go/grok-4.6"]["prompt_per_1m"] == 2.0


class TestBaseDocsName:
    """Characterization tests for _base_docs_name function."""

    def test_strips_parenthetical_suffix(self):
        from agent_core.llm.pricing import _base_docs_name

        assert _base_docs_name("Grok 4.6 (≤ 200K tokens)") == "Grok 4.6"
        assert _base_docs_name("DeepSeek V4 Pro (Off-Peak)") == "DeepSeek V4 Pro"

    def test_no_suffix_passes_through(self):
        from agent_core.llm.pricing import _base_docs_name

        assert _base_docs_name("Grok 4.6") == "Grok 4.6"
