"""Characterization tests for agent_core.llm.model_profiles."""
from __future__ import annotations

import os

import pytest

from agent_core.llm.model_profiles import (
    ProfileMetadata,
    _BUILTIN_PROFILES,
    apply_profile,
    delete_profile,
    get_profile,
    list_profiles,
    save_profile,
)


@pytest.fixture(autouse=True)
def _clean_profiles_file():
    """Ensure profiles.json is clean before and after every test."""
    from agent_core.llm import model_profiles

    # Snapshot state before test
    saved_path = model_profiles._PROFILES_FILE
    had_file = os.path.exists(saved_path)
    original_content = open(saved_path).read() if had_file else None

    yield  # run the test

    # Restore state after test
    if had_file:
        with open(saved_path, "w") as f:
            f.write(original_content)
    elif os.path.exists(saved_path):
        os.remove(saved_path)


class TestProfileMetadata:
    """Characterization tests for ProfileMetadata dataclass."""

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

    def test_custom_values(self):
        profile = ProfileMetadata(
            name="custom",
            description="Custom profile",
            model="gpt-4",
            temperature=0.5,
            max_tokens=10000,
            thinking=True,
            prompt_cost_per_1m=1.0,
            completion_cost_per_1m=2.0,
        )
        assert profile.name == "custom"
        assert profile.temperature == 0.5
        assert profile.max_tokens == 10000
        assert profile.thinking is True

    def test_as_dict(self):
        profile = ProfileMetadata(name="test", temperature=0.3)
        d = profile.as_dict()
        assert isinstance(d, dict)
        assert d["name"] == "test"
        assert d["temperature"] == 0.3

    def test_from_dict(self):
        data = {
            "name": "from-dict",
            "description": "Loaded from dict",
            "temperature": 0.9,
        }
        profile = ProfileMetadata.from_dict(data)
        assert profile.name == "from-dict"
        assert profile.temperature == 0.9

    def test_from_dict_ignores_unknown_fields(self):
        data = {
            "name": "test",
            "unknown_field": "should be ignored",
        }
        profile = ProfileMetadata.from_dict(data)
        assert profile.name == "test"


class TestBuiltinProfiles:
    """Characterization tests for built-in profiles."""

    def test_builtin_profiles_exist(self):
        assert len(_BUILTIN_PROFILES) > 0
        assert "fast-codegen" in _BUILTIN_PROFILES
        assert "deep-analysis" in _BUILTIN_PROFILES
        assert "precise" in _BUILTIN_PROFILES

    def test_fast_codegen_profile(self):
        profile = _BUILTIN_PROFILES["fast-codegen"]
        assert profile.temperature == 0.1
        assert profile.max_tokens == 32000

    def test_deep_analysis_profile(self):
        profile = _BUILTIN_PROFILES["deep-analysis"]
        assert profile.temperature == 0.7
        assert profile.max_tokens == 50000


class TestListProfiles:
    """Characterization tests for list_profiles function."""

    def test_returns_all_builtin_profiles(self):
        profiles = list_profiles()
        assert isinstance(profiles, list)
        assert len(profiles) >= len(_BUILTIN_PROFILES)
        # All built-in names should be present
        names = {p.name for p in profiles}
        for builtin_name in _BUILTIN_PROFILES:
            assert builtin_name in names


class TestGetProfile:
    """Characterization tests for get_profile function."""

    def test_get_builtin_profile(self):
        profile = get_profile("fast-codegen")
        assert profile.name == "fast-codegen"
        assert profile.temperature == 0.1

    def test_get_unknown_profile_raises_keyerror(self):
        with pytest.raises(KeyError) as exc_info:
            get_profile("nonexistent-profile")
        assert "Unknown profile" in str(exc_info.value)


class TestApplyProfile:
    """Characterization tests for apply_profile function."""

    def test_applies_temperature_and_max_tokens(self):
        payload = {"model": "test-model"}
        profile = ProfileMetadata(
            name="test", temperature=0.5, max_tokens=20000
        )
        result = apply_profile(payload, profile)

        assert result["temperature"] == 0.5
        assert result["max_tokens"] == 20000

    def test_applies_thinking_enabled(self):
        payload = {}
        profile = ProfileMetadata(name="test", thinking=True)
        result = apply_profile(payload, profile)

        assert result["thinking"] == {"type": "enabled"}

    def test_applies_thinking_disabled(self):
        payload = {}
        profile = ProfileMetadata(name="test", thinking=False)
        result = apply_profile(payload, profile)

        assert result["thinking"] == {"type": "disabled"}

    def test_thinking_none_not_applied(self):
        payload = {}
        profile = ProfileMetadata(name="test", thinking=None)
        result = apply_profile(payload, profile)

        # Should not add thinking key when None
        assert "thinking" not in result

    def test_preserves_existing_payload_fields(self):
        payload = {"model": "existing-model", "messages": []}
        profile = ProfileMetadata(name="test", temperature=0.3)
        result = apply_profile(payload, profile)

        assert result["model"] == "existing-model"
        assert result["messages"] == []
        assert result["temperature"] == 0.3


class TestSaveAndDeleteProfile:
    """Characterization tests for save_profile and delete_profile functions."""

    def test_save_and_get_user_profile(self):
        profile = ProfileMetadata(
            name="test-user-profile",
            description="Test profile",
            temperature=0.4,
        )
        save_profile(profile)

        retrieved = get_profile("test-user-profile")
        assert retrieved.name == "test-user-profile"
        assert retrieved.temperature == 0.4

        # Clean up
        delete_profile("test-user-profile")

    def test_user_profile_overrides_builtin(self):
        """User profiles with same name as built-in should override."""
        from agent_core.llm.model_profiles import _user_profiles

        # Save a user profile with the same name but different temperature
        override = ProfileMetadata(
            name="fast-codegen",
            description="Override",
            temperature=0.9,
        )
        save_profile(override)

        retrieved = get_profile("fast-codegen")
        assert retrieved.temperature == 0.9

        # Clean up - remove from _user_profiles directly
        _user_profiles.pop("fast-codegen", None)

    def test_delete_builtin_returns_false(self):
        result = delete_profile("fast-codegen")
        assert result is False

    def test_delete_nonexistent_returns_false(self):
        result = delete_profile("nonexistent-profile")
        assert result is False

    def test_delete_user_profile_returns_true(self):
        profile = ProfileMetadata(name="temp-delete-test")
        save_profile(profile)

        result = delete_profile("temp-delete-test")
        assert result is True

        # Should no longer be retrievable
        with pytest.raises(KeyError):
            get_profile("temp-delete-test")


class TestIntegration:
    """Integration tests combining multiple functions."""

    def test_full_profile_lifecycle(self):
        """Create, retrieve, modify, and delete a profile."""
        # Create
        profile = ProfileMetadata(
            name="lifecycle-test",
            description="Testing full lifecycle",
            temperature=0.6,
        )
        save_profile(profile)

        # Retrieve
        retrieved = get_profile("lifecycle-test")
        assert retrieved.temperature == 0.6

        # Modify (save again with different temp)
        modified = ProfileMetadata(
            name="lifecycle-test",
            description="Modified",
            temperature=0.8,
        )
        save_profile(modified)

        # Verify modification
        updated = get_profile("lifecycle-test")
        assert updated.temperature == 0.8

        # Delete
        delete_profile("lifecycle-test")

        # Verify deletion
        with pytest.raises(KeyError):
            get_profile("lifecycle-test")

    def test_apply_profile_to_real_payload(self):
        """Apply a built-in profile to a realistic LLM payload."""
        payload = {
            "model": "claude-3",
            "messages": [{"role": "user", "content": "Hello"}],
        }
        profile = get_profile("deep-analysis")
        result = apply_profile(payload, profile)

        assert result["temperature"] == 0.7
        assert result["max_tokens"] == 50000
        # Original fields preserved
        assert result["model"] == "claude-3"
