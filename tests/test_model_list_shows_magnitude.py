"""Regression: Magnitude models must be VISIBLE in the ``model`` listing.

User report: "the magnitude models are not visible in the model command".

Root cause: ``ModelCommand._catalog_entries`` carried a magnitude section
(so magnitude rows received global numbers and ``model <number>`` could
select them), but ``_list_models`` printed no ``[magnitude]`` block at all and
the provider header did not name magnitude.  The models were therefore
numbered but invisible — the listing looked like magnitude had no models.

Contract pinned here:

* ``[magnitude] <N> model(s)`` is printed with a row per live magnitude id and
  the same global number ``model <number>`` resolves against.
* When the server is down the block still appears, with the hint naming
  ``magnitude start`` — a silent absence is what hid the provider.
* The provider header names magnitude and marks it active when it is.

Hermetic: every catalog/provider touchpoint is stubbed; no server is contacted.
"""

from __future__ import annotations

import types
from typing import Any

_MAGNITUDE_MODELS = [
    "magnitude/ggml-org/gemma-4-e4b-it",
    "magnitude/ggml-org/qwen3-4b",
]

_LMSTUDIO_MODELS = [
    {
        "key": "laguna-s-2.1",
        "display_name": "Laguna S 2.1",
        "params_string": "9B",
        "size_bytes": 1_000_000,
        "loaded": True,
        "instance_id": "inst-1",
    },
]


def _make_agent(current: str = "laguna-s-2.1", provider: str = "lmstudio") -> Any:
    """Agent stub whose session provider name is *provider*."""
    provider_obj = types.SimpleNamespace(model_name=current, _profile_name=None)
    llm = types.SimpleNamespace(model_name=current, _provider=provider_obj)
    return types.SimpleNamespace(
        llm=llm,
        model_name=current,
        _session_provider_name=lambda: provider,
    )


def _cmd(monkeypatch, magnitude_models: list[str]):
    """A ModelCommand whose every catalog is pinned to a fixture."""
    import agent_core.commands.model_cmd as mc

    cmd = mc.ModelCommand()
    monkeypatch.setattr(cmd, "_fetch_models", lambda: (list(_LMSTUDIO_MODELS), []))
    monkeypatch.setattr(cmd, "_get_vram_display", lambda models: "fake vram")
    monkeypatch.setattr(cmd, "_opencode_catalog", lambda agent: ([], [], False))
    monkeypatch.setattr(cmd, "_llama_catalog", lambda agent: [])
    monkeypatch.setattr(cmd, "_openrouter_catalog", lambda agent, free_only=True: [])
    monkeypatch.setattr(cmd, "_lemonade_catalog", lambda agent: [])
    monkeypatch.setattr(
        cmd, "_magnitude_catalog", lambda agent: list(magnitude_models)
    )
    # Never touch the real providers/LM Studio.
    monkeypatch.setattr(
        "agent_core.commands.model_cmd._lms.get_models_status",
        lambda: list(_LMSTUDIO_MODELS),
    )
    monkeypatch.setattr(
        "agent_core.commands.model_cmd.ModelCommand._sync_with_lmstudio",
        lambda self, agent: None,
    )
    return cmd, mc


class TestMagnitudeSectionIsPrinted:
    def test_magnitude_models_appear_in_the_listing(self, monkeypatch, capsys):
        cmd, _mc = _cmd(monkeypatch, _MAGNITUDE_MODELS)

        cmd._list_models(_make_agent())

        out = capsys.readouterr().out
        assert "[magnitude] 2 model(s)" in out
        for key in _MAGNITUDE_MODELS:
            assert key in out

    def test_magnitude_row_carries_the_number_the_picker_resolves(
        self, monkeypatch, capsys
    ):
        """The printed number must be the global one ``model <N>`` selects."""
        cmd, _mc = _cmd(monkeypatch, _MAGNITUDE_MODELS)
        agent = _make_agent()

        cmd._list_models(agent)
        out = capsys.readouterr().out

        entries = {e.value: e.number for e in cmd._catalog_entries(agent)}
        first = _MAGNITUDE_MODELS[0]
        row = next(line for line in out.splitlines() if first in line)
        assert f"{entries[first]:>3}." in row
        assert "(provider=magnitude)" in row

    def test_unreachable_magnitude_still_prints_its_block(
        self, monkeypatch, capsys
    ):
        """An empty catalog must be a hinted block, not silence."""
        cmd, _mc = _cmd(monkeypatch, [])

        cmd._list_models(_make_agent())

        out = capsys.readouterr().out
        assert "[magnitude]" in out
        assert "unreachable" in out
        assert "magnitude start" in out


class TestProviderHeaderNamesMagnitude:
    def test_header_lists_magnitude(self, monkeypatch, capsys):
        cmd, _mc = _cmd(monkeypatch, _MAGNITUDE_MODELS)

        cmd._list_models(_make_agent())

        header = next(
            line
            for line in capsys.readouterr().out.splitlines()
            if line.startswith("  Providers:")
        )
        assert "magnitude (active:" in header

    def test_header_marks_magnitude_active(self, monkeypatch, capsys):
        cmd, _mc = _cmd(monkeypatch, _MAGNITUDE_MODELS)
        agent = _make_agent(current=_MAGNITUDE_MODELS[0], provider="magnitude")

        cmd._list_models(agent)

        header = next(
            line
            for line in capsys.readouterr().out.splitlines()
            if line.startswith("  Providers:")
        )
        assert "magnitude (active: *)" in header
        assert "lemonade (active:  )" in header
