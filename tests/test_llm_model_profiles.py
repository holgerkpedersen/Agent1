"""Characterization tests for agent_core.llm.model_profiles."""

from __future__ import annotations

import pytest
from agent_core.llm.model_profiles import (
    ProfileMetadata,
    list_profiles,
    get_profile,
    apply_profile,
)


class TestProfileMetadata:
    def test_default_values(self):
        profile = ProfileMetadata(name="test")

        assert profile.name == "test"
        assert profile.description == ""
        assert profile.model == ""
        assert profile.temperature == 0.7
        assert profile.max_tokens == 50000
        assert profile.thinking is None
        assert profile.prompt_cost_per_1m == 0.0
        assert profile.completion_cost_per_1m == 0.0

    def test_as_dict(self):
        profile = ProfileMetadata(
            name="test",
            description="Test profile",
            temperature=0.5,
        )

        d = profile.as_dict()

        assert d["name"] == "test"
        assert d["description"] == "Test profile"
        assert d["temperature"] == 0.5

    def test_from_dict(self):
        data = {
            "name": "test",
            "description": "Test profile",
            "temperature": 0.5,
        }

        profile = ProfileMetadata.from_dict(data)

        assert profile.name == "test"
        assert profile.description == "Test profile"
        assert profile.temperature == 0.5

    def test_from_dict_ignores_unknown_keys(self):
        data = {
            "name": "test",
            "unknown_field": "should be ignored",
        }

        profile = ProfileMetadata.from_dict(data)

        assert profile.name == "test"
        # Unknown field should not cause an error


class TestListProfiles:
    def test_list_profiles_returns_all(self):
        profiles = list_profiles()

        # Should have at least the built-in profiles
        assert len(profiles) >= 3

        # Check that built-in profiles are present
        names = {p.name for p in profiles}
        assert "fast-codegen" in names
        assert "deep-analysis" in names
        assert "precise" in names


class TestGetProfile:
    def test_get_builtin_profile(self):
        profile = get_profile("fast-codegen")

        assert profile.name == "fast-codegen"
        assert profile.temperature == 0.1

    def test_get_unknown_profile_raises(self):
        with pytest.raises(KeyError):
            get_profile("nonexistent-profile")


class TestApplyProfile:
    def test_apply_temperature(self):
        payload = {}
        profile = ProfileMetadata(name="test", temperature=0.3)

        result = apply_profile(payload, profile)

        assert result["temperature"] == 0.3

    def test_apply_max_tokens(self):
        payload = {}
        profile = ProfileMetadata(name="test", max_tokens=1000)

        result = apply_profile(payload, profile)

        assert result["max_tokens"] == 1000

    def test_apply_thinking_enabled(self):
        payload = {}
        profile = ProfileMetadata(name="test", thinking=True)

        result = apply_profile(payload, profile)

        assert result["thinking"] == {"type": "enabled"}

    def test_apply_thinking_disabled(self):
        payload = {}
        profile = ProfileMetadata(name="test", thinking=False)

        result = apply_profile(payload, profile)

        assert result["thinking"] == {"type": "disabled"}

    def test_apply_thinking_none_not_applied(self):
        payload = {}
        profile = ProfileMetadata(name="test", thinking=None)

        result = apply_profile(payload, profile)

        # thinking should not be in payload when None
        assert "thinking" not in result

    def test_apply_preserves_existing_payload(self):
        payload = {"existing": "value"}
        profile = ProfileMetadata(name="test", temperature=0.5)

        result = apply_profile(payload, profile)

        assert result["existing"] == "value"
        assert result["temperature"] == 0.5


class TestBuiltinProfiles:
    def test_fast_codegen_profile(self):
        profile = get_profile("fast-codegen")

        assert profile.temperature == 0.1
        assert profile.max_tokens == 32000
        assert profile.prompt_cost_per_1m == 0.10
        assert profile.completion_cost_per_1m == 0.30

    def test_deep_analysis_profile(self):
        profile = get_profile("deep-analysis")

        assert profile.temperature == 0.7
        assert profile.max_tokens == 50000
        assert profile.prompt_cost_per_1m == 2.50
        assert profile.completion_cost_per_1m == 10.00

    def test_precise_profile(self):
        profile = get_profile("precise")

        assert profile.temperature == 0.3
        assert profile.max_tokens == 50000
        assert profile.prompt_cost_per_1m == 0.50
        assert profile.completion_cost_per_1m == 1.50


class TestSaveAndDeleteProfile:
    """Cover save_profile, delete_profile and the user-profile persistence path."""

    def test_save_and_retrieve_user_profile(self, tmp_path, monkeypatch):
        import agent_core.llm.model_profiles as mp

        fake_file = tmp_path / "profiles.json"
        monkeypatch.setattr(mp, "_PROFILES_FILE", str(fake_file))
        # Reset user profiles so we start clean
        mp._user_profiles.clear()

        profile = ProfileMetadata(
            name="my-custom",
            description="Custom test profile",
            temperature=0.42,
        )
        mp.save_profile(profile)

        # Should be retrievable now
        got = mp.get_profile("my-custom")
        assert got.name == "my-custom"
        assert got.temperature == 0.42

        # Cleanup
        mp.delete_profile("my-custom")

    def test_delete_builtin_returns_false(self, tmp_path, monkeypatch):
        import agent_core.llm.model_profiles as mp

        fake_file = tmp_path / "profiles.json"
        monkeypatch.setattr(mp, "_PROFILES_FILE", str(fake_file))
        mp._user_profiles.clear()

        assert mp.delete_profile("fast-codegen") is False

    def test_delete_nonexistent_returns_false(self, tmp_path, monkeypatch):
        import agent_core.llm.model_profiles as mp

        fake_file = tmp_path / "profiles.json"
        monkeypatch.setattr(mp, "_PROFILES_FILE", str(fake_file))
        mp._user_profiles.clear()

        assert mp.delete_profile("no-such-profile") is False

    def test_save_persists_to_disk(self, tmp_path, monkeypatch):
        import json
        import agent_core.llm.model_profiles as mp

        fake_file = tmp_path / "profiles.json"
        monkeypatch.setattr(mp, "_PROFILES_FILE", str(fake_file))
        mp._user_profiles.clear()

        profile = ProfileMetadata(name="disk-test", temperature=0.9)
        mp.save_profile(profile)

        assert fake_file.exists()
        data = json.loads(fake_file.read_text())
        assert "disk-test" in data
        assert data["disk-test"]["temperature"] == 0.9

        # Cleanup
        mp.delete_profile("disk-test")

    def test_load_user_profiles_handles_missing_file(
        self, tmp_path, monkeypatch
    ):
        import agent_core.llm.model_profiles as mp

        fake_file = tmp_path / "nonexistent.json"
        monkeypatch.setattr(mp, "_PROFILES_FILE", str(fake_file))
        mp._user_profiles.clear()

        # Should not raise; _load_user_profiles sets empty dict on missing file
        mp._load_user_profiles()
        assert mp._user_profiles == {}

    def test_load_user_profiles_handles_bad_json(
        self, tmp_path, monkeypatch
    ):
        import agent_core.llm.model_profiles as mp

        fake_file = tmp_path / "bad.json"
        fake_file.write_text("NOT JSON", encoding="utf-8")
        monkeypatch.setattr(mp, "_PROFILES_FILE", str(fake_file))
        mp._user_profiles.clear()

        mp._load_user_profiles()
        assert mp._user_profiles == {}
