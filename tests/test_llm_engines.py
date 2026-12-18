"""Characterization tests for agent_core.llm.engines."""
from __future__ import annotations


from agent_core.llm.engines import (
    DEVICE_CLOUD,
    DEVICE_IGPU,
    DEVICE_NPU,
    device_for_provider,
    engine_model,
    engine_names,
    resolve_engine,
    resolve_engines,
)


class TestDeviceForProvider:
    """Characterization tests for device_for_provider."""

    def test_lemonade_is_npu(self):
        assert device_for_provider("lemonade") == DEVICE_NPU

    def test_lmstudio_is_igpu(self):
        assert device_for_provider("lmstudio") == DEVICE_IGPU

    def test_llama_is_igpu(self):
        assert device_for_provider("llama") == DEVICE_IGPU

    def test_opencode_is_cloud(self):
        assert device_for_provider("opencode") == DEVICE_CLOUD

    def test_openrouter_is_cloud(self):
        assert device_for_provider("openrouter") == DEVICE_CLOUD

    def test_unknown_provider_defaults_to_cloud(self):
        assert device_for_provider("unknown_provider") == DEVICE_CLOUD

    def test_empty_string_defaults_to_cloud(self):
        assert device_for_provider("") == DEVICE_CLOUD

    def test_none_defaults_to_cloud(self):
        assert device_for_provider(None) == DEVICE_CLOUD

    def test_case_insensitive(self):
        assert device_for_provider("LMStudio") == DEVICE_IGPU


class TestResolveEngine:
    """Characterization tests for resolve_engine."""

    def test_npu_engine(self):
        engine = resolve_engine("npu")
        assert engine is not None
        assert engine.name == "npu"
        assert engine.provider == "lemonade"
        assert engine.device == DEVICE_NPU

    def test_igpu_engine(self):
        engine = resolve_engine("igpu")
        assert engine is not None
        assert engine.name == "igpu"
        assert engine.provider == "lmstudio"
        assert engine.device == DEVICE_IGPU

    def test_llama_engine(self):
        engine = resolve_engine("llama")
        assert engine is not None
        assert engine.name == "llama"
        assert engine.provider == "llama"

    def test_cloud_engine(self):
        engine = resolve_engine("cloud")
        assert engine is not None
        assert engine.name == "cloud"
        assert engine.provider == "opencode"
        assert engine.device == DEVICE_CLOUD

    def test_openrouter_engine(self):
        engine = resolve_engine("openrouter")
        assert engine is not None
        assert engine.name == "openrouter"
        assert engine.provider == "openrouter"

    def test_unknown_engine_returns_none(self):
        assert resolve_engine("nonexistent") is None

    def test_empty_string_returns_none(self):
        assert resolve_engine("") is None

    def test_case_insensitive(self):
        engine = resolve_engine("NPU")
        assert engine is not None
        assert engine.name == "npu"


class TestEngineNames:
    """Characterization tests for engine_names."""

    def test_returns_sorted_list(self):
        names = engine_names()
        assert isinstance(names, list)
        assert names == sorted(names)

    def test_contains_all_engines(self):
        names = engine_names()
        assert "npu" in names
        assert "igpu" in names
        assert "llama" in names
        assert "cloud" in names
        assert "openrouter" in names


class TestEngineModel:
    """Characterization tests for engine_model (probe=False for determinism)."""

    def test_lmstudio_returns_default(self):
        engine = resolve_engine("igpu")
        model = engine_model(engine, probe=False)
        assert model is not None
        assert isinstance(model, str)

    def test_opencode_uses_setting_or_default(self):
        engine = resolve_engine("cloud")
        model = engine_model(engine, probe=False)
        assert model is not None
        assert isinstance(model, str)

    def test_openrouter_uses_setting_or_default(self):
        engine = resolve_engine("openrouter")
        model = engine_model(engine, probe=False)
        assert model is not None
        assert isinstance(model, str)

    def test_llama_returns_none(self):
        engine = resolve_engine("llama")
        model = engine_model(engine, probe=False)
        assert model is None

    def test_lemonade_without_setting_returns_none(self):
        engine = resolve_engine("npu")
        model = engine_model(engine, settings=None, probe=False)
        assert model is None


class TestResolveEngines:
    """Characterization tests for resolve_engines."""

    def test_empty_list(self):
        models, overrides, errors = resolve_engines([], probe=False)
        assert models == []
        assert overrides == {}
        assert errors == []

    def test_unknown_engine_adds_error(self):
        models, overrides, errors = resolve_engines(
            ["nonexistent"], probe=False
        )
        assert len(errors) == 1
        assert "unknown engine" in errors[0]

    def test_igpu_resolves_to_lmstudio_model(self):
        models, overrides, errors = resolve_engines(["igpu"], probe=False)
        assert len(models) == 1
        assert models[0] in overrides
        assert overrides[models[0]] == "lmstudio"

    def test_multiple_engines(self):
        models, overrides, errors = resolve_engines(
            ["igpu", "cloud"], probe=False
        )
        assert len(models) == 2
        assert len(overrides) == 2

    def test_duplicate_model_skipped(self):
        # If two engines resolve to the same model, only one is added
        models, overrides, errors = resolve_engines(["igpu", "igpu"], probe=False)
        assert len(models) == 1
