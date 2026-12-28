"""Shared model catalogue: collection, caching and switching.

Covers ``agent_core.commands.model_catalog`` — the single collector the REPL
``/models`` command and the dashboard chat endpoint both consume.
"""

from __future__ import annotations

import asyncio

import pytest

import agent_core.commands.model_catalog as mc
from agent_core.commands.model_catalog import (
    ModelsCommand,
    clear_cache,
    collect_catalog,
    model_catalog,
    select_model,
)


class _FakeLlm:
    """Minimal LLM client: only ``model_name`` is read/written."""

    def __init__(self, model_name: str = "") -> None:
        self.model_name = model_name


class FakeAgent:
    """Agent stub: pinned model plus the live provider name."""

    def __init__(self, model_name="qwen-7b", provider="lmstudio", llm=True) -> None:
        self.model_name = model_name
        self._provider = provider
        self.llm = _FakeLlm() if llm else None

    def _session_provider_name(self) -> str:
        return self._provider


class FakeModelCommand:
    """Stands in for ModelCommand's five provider fetchers."""

    def __init__(
        self,
        lmstudio=(),
        opencode_go=(),
        opencode_zen=(),
        llama=(),
        openrouter=(),
        lemonade=(),
        magnitude=(),
        fail=frozenset(),
    ) -> None:
        self.lmstudio = list(lmstudio)
        self.opencode_go = list(opencode_go)
        self.opencode_zen = list(opencode_zen)
        self.llama = list(llama)
        self.openrouter = list(openrouter)
        self.lemonade = list(lemonade)
        self.magnitude = list(magnitude)
        self.fail = set(fail)

    def _check(self, name: str) -> None:
        if name in self.fail:
            raise RuntimeError(f"{name} down")

    def _fetch_models(self):
        self._check("lmstudio")
        return self.lmstudio, []

    def _opencode_catalog(self, agent):
        self._check("opencode")
        return self.opencode_go, self.opencode_zen, "keyless"

    def _llama_catalog(self, agent):
        self._check("llama")
        return self.llama

    def _openrouter_catalog(self, agent):
        self._check("openrouter")
        return self.openrouter

    def _lemonade_catalog(self, agent):
        self._check("lemonade")
        return self.lemonade

    def _magnitude_catalog(self, agent):
        self._check("magnitude")
        return self.magnitude


LM_MODEL = {
    "key": "qwen-7b",
    "display_name": "Qwen 7B",
    "params_string": "7B",
    "size_bytes": 4 * 1024**3,
    "loaded": True,
}


@pytest.fixture(autouse=True)
def _clean_cache():
    clear_cache()
    yield
    clear_cache()


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def test_current_model_reads_agent_then_llm() -> None:
    class LlmOnly:
        class llm:
            model_name = "from-llm"

    assert mc._current_model(FakeAgent(model_name="pinned")) == "pinned"
    assert mc._current_model(LlmOnly()) == "from-llm"
    assert mc._current_model(object()) == ""


def test_active_provider_prefers_the_live_client() -> None:
    assert mc._active_provider(FakeAgent(provider="openrouter")) == "openrouter"


def test_active_provider_falls_back_to_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mc, "_live_provider_name", lambda agent: "")
    monkeypatch.setattr(
        "agent_core.llm.provider.provider_for", lambda *a, **k: "lemonade"
    )
    assert mc._active_provider(FakeAgent(provider="")) == "lemonade"


def test_active_provider_defaults_when_routing_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mc, "_live_provider_name", lambda agent: "")

    def boom(*a, **k):
        raise RuntimeError("no routing")

    monkeypatch.setattr("agent_core.llm.provider.provider_for", boom)
    assert mc._active_provider(FakeAgent(provider="")) == "lmstudio"


def test_entry_defaults_label_and_detail() -> None:
    entry = mc._entry("m", provider="llama", current="m")
    assert entry == {
        "value": "m",
        "label": "m",
        "provider": "llama",
        "current": True,
        "loaded": False,
        "detail": "",
    }


def test_group_drops_empty_inactive_providers() -> None:
    assert mc._group("llama", [], active="lmstudio") is None


def test_group_keeps_empty_active_provider_with_hint() -> None:
    group = mc._group("lmstudio", [], active="lmstudio")
    assert group is not None
    assert group["entries"] == []
    assert group["active"] is True
    assert "Start Server" in group["hint"]


def test_group_falls_back_to_generic_hint() -> None:
    group = mc._group("unknown-gw", [], active="unknown-gw")
    assert group is not None
    assert group["hint"] == "not reachable"


# --------------------------------------------------------------------------
# collect_catalog
# --------------------------------------------------------------------------


def test_collect_catalog_builds_lmstudio_entries() -> None:
    agent = FakeAgent()
    payload = collect_catalog(agent, FakeModelCommand(lmstudio=[LM_MODEL]))

    assert payload["current"] == "qwen-7b"
    assert payload["active_provider"] == "lmstudio"
    assert payload["count"] == 1
    group = payload["groups"][0]
    assert group["provider"] == "lmstudio"
    assert group["title"] == "LM Studio"
    assert group["active"] is True
    entry = group["entries"][0]
    assert entry["value"] == "qwen-7b"
    assert entry["label"] == "Qwen 7B"
    assert entry["current"] is True
    assert entry["loaded"] is True
    assert entry["detail"] == "7B · 4.0 GB"


def test_collect_catalog_skips_lmstudio_rows_without_key() -> None:
    payload = collect_catalog(
        FakeAgent(), FakeModelCommand(lmstudio=[{"display_name": "no key"}])
    )
    assert payload["count"] == 0


def test_collect_catalog_survives_a_dead_provider() -> None:
    payload = collect_catalog(
        FakeAgent(),
        FakeModelCommand(
            llama=["llama-3"],
            fail={"opencode", "openrouter", "lemonade"},
        ),
    )
    providers = [g["provider"] for g in payload["groups"]]
    assert providers == ["lmstudio", "llama"]
    assert payload["count"] == 1


def test_collect_catalog_splits_opencode_into_two_groups() -> None:
    payload = collect_catalog(
        FakeAgent(provider="opencode"),
        FakeModelCommand(opencode_go=["opencode/gpt"], opencode_zen=["zen/free"]),
    )
    providers = [g["provider"] for g in payload["groups"]]
    # lmstudio is empty and inactive here, so its noise group is dropped.
    assert providers == ["opencode", "opencode-zen"]
    assert payload["count"] == 2
    assert payload["groups"][0]["active"] is True


def test_collect_catalog_orders_groups_consistently() -> None:
    payload = collect_catalog(
        FakeAgent(),
        FakeModelCommand(
            lmstudio=[LM_MODEL],
            opencode_go=["opencode/gpt"],
            opencode_zen=["zen/free"],
            llama=["llama-3"],
            openrouter=["or/model"],
            lemonade=["lemonade-model"],
            magnitude=["magnitude/model"],
        ),
    )
    # With every provider populated, the order is exactly GROUP_ORDER.
    assert [g["provider"] for g in payload["groups"]] == list(mc.GROUP_ORDER)


# --------------------------------------------------------------------------
# model_catalog cache
# --------------------------------------------------------------------------


def test_model_catalog_caches_per_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_collect(agent, command=None):
        calls.append(agent.model_name)
        return {"current": agent.model_name, "active_provider": "lmstudio",
                "groups": [], "count": 0}

    monkeypatch.setattr(mc, "collect_catalog", fake_collect)
    agent = FakeAgent()
    model_catalog(agent)
    model_catalog(agent)
    assert len(calls) == 1


def test_model_catalog_fresh_bypasses_the_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def fake_collect(agent, command=None):
        calls.append(agent.model_name)
        return {"current": agent.model_name, "active_provider": "lmstudio",
                "groups": [], "count": 0}

    monkeypatch.setattr(mc, "collect_catalog", fake_collect)
    agent = FakeAgent()
    model_catalog(agent)
    model_catalog(agent, fresh=True)
    assert len(calls) == 2


def test_model_catalog_drops_stale_entries_for_the_same_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        mc,
        "collect_catalog",
        lambda agent, command=None: {"current": agent.model_name,
                                     "active_provider": "lmstudio",
                                     "groups": [], "count": 0},
    )
    agent = FakeAgent()
    model_catalog(agent)
    agent.model_name = "other-model"
    model_catalog(agent)
    assert len(mc._CACHE) == 1


def test_model_catalog_handles_no_agent() -> None:
    payload = model_catalog(None)
    assert payload["groups"] == []
    assert payload["count"] == 0
    assert payload["current"] == ""


def test_model_catalog_rechecks_the_cache_inside_the_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A racing thread may fill the cache between the fast path and the lock.

    The unlock→lock window is the only place the second check can hit, so the
    cache is made to miss once and then hit, with collection stubbed out to
    prove the cached payload is served instead of a second fetch.
    """

    class _RacyCache(dict):
        """Misses the first ``get`` (the unlocked fast path), hits the second."""

        def __init__(self) -> None:
            super().__init__()
            self.get_calls = 0

        def get(self, key, default=None):  # type: ignore[override]
            self.get_calls += 1
            if self.get_calls == 1:
                return None
            return super().get(key, default)

    cached_payload = {"current": "qwen-7b", "active_provider": "lmstudio",
                      "groups": [], "count": 0}

    def fail_collect(agent, command=None):
        raise AssertionError("collect_catalog must not run on a cache hit")

    monkeypatch.setattr(mc, "collect_catalog", fail_collect)

    agent = FakeAgent()
    key = (
        id(agent),
        mc._current_model(agent),
        mc._active_provider(agent),
    )
    cache = _RacyCache()
    cache[key] = (mc.time.monotonic(), cached_payload)
    monkeypatch.setattr(mc, "_CACHE", cache)

    assert model_catalog(agent) is cached_payload
    assert cache.get_calls == 2


# --------------------------------------------------------------------------
# select_model
# --------------------------------------------------------------------------


def test_select_model_requires_a_name() -> None:
    result = select_model(FakeAgent(), "   ")
    assert result["ok"] is False
    assert "model name is required" in result["error"]


def test_select_model_requires_an_llm_client() -> None:
    result = select_model(FakeAgent(llm=False), "qwen-7b")
    assert result["ok"] is False
    assert "no LLM client" in result["error"]


def test_select_model_is_a_noop_for_the_pinned_model() -> None:
    result = select_model(FakeAgent(), "qwen-7b", provider="lmstudio")
    assert result["changed"] is False
    assert result["ok"] is True
    assert result["model"] == "qwen-7b"


def test_select_model_reports_rebuild_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(self, agent, key, provider):
        raise ValueError("bad gateway")

    monkeypatch.setattr(
        "agent_core.commands.model_cmd.ModelCommand._rebuild_provider", boom
    )
    result = select_model(FakeAgent(), "new-model", provider="llama")
    assert result["ok"] is False
    assert "ValueError: bad gateway" in result["error"]


def test_select_model_switches_and_persists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rebuilt: list[tuple] = []
    persisted: list[tuple] = []

    monkeypatch.setattr(
        "agent_core.commands.model_cmd.ModelCommand._rebuild_provider",
        lambda self, agent, key, provider: rebuilt.append((key, provider)),
    )
    monkeypatch.setattr(
        "agent_core.constants.persist_model_choice",
        lambda key, provider="": persisted.append((key, provider)),
    )
    agent = FakeAgent()
    result = select_model(agent, "new-model", provider="llama")

    assert result["ok"] is True
    assert result["changed"] is True
    assert result["persisted"] is True
    assert result["previous"] == "qwen-7b"
    assert result["provider"] == "llama"
    assert agent.llm.model_name == "new-model"
    assert rebuilt == [("new-model", "llama")]
    assert persisted == [("new-model", "llama")]
    assert mc._CACHE == {}  # switching invalidates the cached catalogue


def test_select_model_routes_when_no_provider_is_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "agent_core.llm.provider.provider_for", lambda *a, **k: "openrouter"
    )
    monkeypatch.setattr(
        "agent_core.commands.model_cmd.ModelCommand._rebuild_provider",
        lambda self, agent, key, provider: None,
    )
    monkeypatch.setattr(
        "agent_core.constants.persist_model_choice",
        lambda key, provider="": None,
    )
    result = select_model(FakeAgent(), "or/model")
    assert result["provider"] == "openrouter"


def test_select_model_survives_persist_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "agent_core.commands.model_cmd.ModelCommand._rebuild_provider",
        lambda self, agent, key, provider: None,
    )

    def boom(*a, **k):
        raise OSError("read-only config")

    monkeypatch.setattr("agent_core.constants.persist_model_choice", boom)
    result = select_model(FakeAgent(), "new-model", provider="llama")
    assert result["ok"] is True
    assert result["persisted"] is False


# --------------------------------------------------------------------------
# ModelsCommand
# --------------------------------------------------------------------------


def test_models_command_name_and_help() -> None:
    cmd = ModelsCommand()
    assert cmd.name == "models"
    assert "models - List the available models" in cmd.help_text


def test_models_command_reports_no_reachable_provider(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        mc,
        "model_catalog",
        lambda agent, fresh=False: {"current": "", "active_provider": "",
                                    "groups": [], "count": 0},
    )
    asyncio.run(ModelsCommand().execute([], object()))
    assert "No models found: no provider is reachable." in capsys.readouterr().out


def test_models_command_prints_the_catalogue(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = collect_catalog(
        FakeAgent(),
        FakeModelCommand(lmstudio=[LM_MODEL], llama=["llama-3"]),
    )
    monkeypatch.setattr(mc, "model_catalog", lambda agent, fresh=False: payload)
    asyncio.run(ModelsCommand().execute([], object()))
    out = capsys.readouterr().out
    assert "Current model: qwen-7b" in out
    assert "(provider: lmstudio)" in out
    assert "[LM Studio] 1 model(s)" in out
    assert "qwen-7b  [current, loaded]" in out
    assert "[llama.cpp] 1 model(s)" in out
    assert "     llama-3" in out


def test_models_command_prints_active_provider_hint(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = collect_catalog(FakeAgent(provider="lmstudio"), FakeModelCommand())
    monkeypatch.setattr(mc, "model_catalog", lambda agent, fresh=False: payload)
    asyncio.run(ModelsCommand().execute([], object()))
    out = capsys.readouterr().out
    assert "Current model: qwen-7b" in out
    assert "LM Studio not reachable" in out


def test_models_command_delegates_arguments_to_model_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = collect_catalog(
        FakeAgent(), FakeModelCommand(lmstudio=[LM_MODEL])
    )
    monkeypatch.setattr(mc, "model_catalog", lambda agent, fresh=False: payload)

    seen: list[list[str]] = []

    async def fake_execute(self, args, agent):
        seen.append(list(args))
        return True

    monkeypatch.setattr(
        "agent_core.commands.model_cmd.ModelCommand.execute", fake_execute
    )
    asyncio.run(ModelsCommand().execute(["llama-3"], object()))
    assert seen == [["llama-3"]]


def test_models_command_shows_none_when_no_model_is_pinned(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = collect_catalog(FakeAgent(model_name=""), FakeModelCommand())
    monkeypatch.setattr(mc, "model_catalog", lambda agent, fresh=False: payload)
    asyncio.run(ModelsCommand().execute([], object()))
    assert "Current model: none" in capsys.readouterr().out
