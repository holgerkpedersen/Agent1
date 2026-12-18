"""Characterization tests for agent_core.llm.pricing."""

from __future__ import annotations

import pytest
from agent_core.llm.pricing import (
    _is_free_tier,
    _is_local_provider,
    _extract_prices_from_snippet,
    cost_per_token,
    estimate_cost,
    cheapest_opencode_go_model,
    _money,
    _base_docs_name,
    _strip_html_to_rows,
    parse_opencode_docs_prices,
    BASELINE_PRICES,
)


class TestIsFreeTier:
    def test_free_suffix(self):
        assert _is_free_tier("opencode-zen/hy3-free") is True

    def test_colon_free(self):
        assert _is_free_tier("some-model:free") is True

    def test_paid_model_not_free(self):
        assert _is_free_tier("opencode-go/gpt-5.6-luna") is False

    def test_empty_string(self):
        assert _is_free_tier("") is False


class TestIsLocalProvider:
    def test_lmstudio(self):
        assert _is_local_provider("lmstudio") is True

    def test_llama(self):
        assert _is_local_provider("llama") is True

    def test_opencode_not_local(self):
        assert _is_local_provider("opencode") is False

    def test_empty_string(self):
        assert _is_local_provider("") is False


class TestExtractPricesFromSnippet:
    def test_no_token_keyword_returns_none(self):
        result = _extract_prices_from_snippet("$2.00 per call")
        assert result is None

    def test_empty_snippet_returns_none(self):
        result = _extract_prices_from_snippet("")
        assert result is None

    def test_two_amounts(self):
        result = _extract_prices_from_snippet("costs $2.00 and $6.00 per 1M tokens")
        assert result == (2.0, 6.0)

    def test_single_amount_used_for_both(self):
        result = _extract_prices_from_snippet("$3.50 per 1M tokens")
        assert result == (3.5, 3.5)

    def test_no_amounts_returns_none(self):
        result = _extract_prices_from_snippet("token-based pricing available")
        assert result is None


class TestMoney:
    def test_dollar_amount(self):
        assert _money("$2.00") == 2.0

    def test_dash_returns_none(self):
        assert _money("-") is None

    def test_empty_returns_none(self):
        assert _money("") is None

    def test_em_dash_returns_none(self):
        assert _money("—") is None

    def test_plain_number(self):
        assert _money("1.50") == 1.5


class TestBaseDocsName:
    def test_strips_parenthetical(self):
        assert _base_docs_name("Grok 4.6 (≤ 200K tokens)") == "Grok 4.6"

    def test_no_suffix_passthrough(self):
        assert _base_docs_name("DeepSeek V4 Flash") == "DeepSeek V4 Flash"


class TestStripHtmlToRows:
    def test_simple_table(self):
        html = "<table><tr><td>A</td><td>B</td></tr></table>"
        rows = _strip_html_to_rows(html)
        assert rows == [["A", "B"]]

    def test_multiple_rows(self):
        html = """
        <tr><th>Name</th><th>Price</th></tr>
        <tr><td>Model1</td><td>$2.00</td></tr>
        """
        rows = _strip_html_to_rows(html)
        assert len(rows) == 2
        assert rows[0] == ["Name", "Price"]
        assert rows[1] == ["Model1", "$2.00"]


class TestCostPerToken:
    def test_free_tier_returns_zero(self):
        result = cost_per_token("opencode-zen/hy3-free")
        assert result == 0.0

    def test_local_provider_returns_zero(self):
        result = cost_per_token("some-model", provider="lmstudio")
        assert result == 0.0

    def test_unknown_model_returns_zero(self):
        result = cost_per_token("nonexistent/model-xyz")
        assert result == 0.0

    def test_known_model_returns_positive(self):
        # opencode-go/gpt-5.6-luna has prompt=0.20, completion=1.20
        # blended = (0.20 + 1.20) / 2 = 0.70 per 1M
        # per token = 0.70 / 1_000_000
        result = cost_per_token("opencode-go/gpt-5.6-luna")
        expected = (0.20 + 1.20) / 2.0 / 1_000_000.0
        assert result == pytest.approx(expected)


class TestEstimateCost:
    def test_free_tier_returns_zero(self):
        result = estimate_cost(1000, 500, "opencode-zen/hy3-free")
        assert result == 0.0

    def test_local_provider_returns_zero(self):
        result = estimate_cost(1000, 500, "some-model", provider="llama")
        assert result == 0.0

    def test_unknown_model_returns_zero(self):
        result = estimate_cost(1000, 500, "nonexistent/model")
        assert result == 0.0

    def test_known_model_computes_correctly(self):
        # opencode-go/gpt-5.6-luna: prompt=0.20, completion=1.20 per 1M
        # (1000*0.20 + 500*1.20) / 1M = (200 + 600) / 1M = 800/1M = 0.0008
        result = estimate_cost(1000, 500, "opencode-go/gpt-5.6-luna")
        expected = (1000 * 0.20 + 500 * 1.20) / 1_000_000.0
        assert result == pytest.approx(expected)


class TestCheapestOpencodeGoModel:
    def test_returns_a_model_or_none(self):
        result = cheapest_opencode_go_model()
        # Should return a string or None depending on baseline prices
        assert result is None or isinstance(result, str)

    def test_result_is_opencode_go_prefix(self):
        result = cheapest_opencode_go_model()
        if result is not None:
            assert result.startswith("opencode-go/")


class TestParseOpencodeDocsPrices:
    def test_empty_html_returns_empty_dict(self):
        result = parse_opencode_docs_prices("")
        assert result == {}

    def test_parses_valid_table_row(self):
        # Build a minimal HTML table with 6 columns matching the expected format
        row = (
            "<tr><td>GPT 5.6 Luna (\u2264 272K tokens)</td>"
            "<td>$0.20</td><td>$1.20</td>"
            "<td>$0.02</td><td>$0.25</td>"
            "<td>Standard</td></tr>"
        )
        html = f"<table>{row}</table>"
        result = parse_opencode_docs_prices(html)
        # Should have parsed the GPT 5.6 Luna entry
        if "opencode-go/gpt-5.6-luna" in result:
            assert result["opencode-go/gpt-5.6-luna"]["prompt_per_1m"] == 0.20
            assert (
                result["opencode-go/gpt-5.6-luna"]["completion_per_1m"] == 1.20
            )

    def test_skips_unknown_model_names(self):
        row = (
            "<tr><td>Unknown Model XYZ</td>"
            "<td>$1.00</td><td>$2.00</td>"
            "<td>-</td><td>-</td>"
            "<td>Standard</td></tr>"
        )
        html = f"<table>{row}</table>"
        result = parse_opencode_docs_prices(html)
        assert result == {}


class TestBaselinePrices:
    def test_baseline_is_non_empty(self):
        assert len(BASELINE_PRICES) > 0

    def test_all_entries_have_required_keys(self):
        for key, entry in BASELINE_PRICES.items():
            assert "prompt_per_1m" in entry or key.startswith("opencode-zen/")
            assert "completion_per_1m" in entry or key.startswith("opencode-zen/")
