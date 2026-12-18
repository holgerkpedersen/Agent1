"""Characterization tests for agent_core.llm.client (LLMClient wrapper).

Hermetic: every test patches the collaborators that ``LLMClient`` imports
lazily inside its methods (``build_provider``, ``load_agent_settings``,
``resolve_model``, ``load_model_json``, ``get_profile``, ``provider_for`` and
the ``llama_server`` helpers), so no real settings file, model.json, provider
or llama-server is touched.
"""
from __future__ import annotations

import asyncio
import logging
import sys

import pytest

from agent_core.llm.client import LLMClient, _suppress_and_log


# ----------------------------------------------------------------------
# Fakes
# ----------------------------------------------------------------------
class FakeProvider:
    """Minimal LLMProvider stand-in recording the calls it receives."""

    def __init__(self, name: str = "fake-model", chat_result: str = "ok"):
        self.model_name = name
        self.chat_result = chat_result
        self.calls: list[tuple] = []
        self.applied_profiles: list[tuple] = []
        self.chat_results: list[str] = []

    async def chat(self, messages, tools=None, **kwargs):
        self.calls.append(("chat", messages, tools, kwargs))
        if self.chat_results:
            return self.chat_results.pop(0)
        return self.chat_result

    async def chat_stream(self, messages):
        self.calls.append(("chat_stream", messages))
        return "streamed"

    async def analyze_code(self, code):
        self.calls.append(("analyze_code", code))
        return "analysis"

    def apply_profile(self, name, temperature, max_tokens):
        self.applied_profiles.append((name, temperature, max_tokens))


def _make_llama_cls():
    """Return a class literally named LlamaProvider (db checked by type name)."""

    class LlamaProvider(FakeProvider):
        def __init__(self, api_url="http://127.0.0.1:8080", name="llama/x"):
            super().__init__(name=name)
            self.api_url = api_url
            self._cached_server_model_id = None

    return LlamaProvider


def _make_failover_cls():
    class FailoverProvider(FakeProvider):
        def __init__(self, providers):
            super().__init__()
            self.providers = providers

    return FailoverProvider


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------
@pytest.fixture()
def patched(monkeypatch):
    """Patch every lazy collaborator; return the recorded state."""
    provider = FakeProvider()

    monkeypatch.setattr("agent_core.constants.resolve_model", lambda x: x or "resolved")
    monkeypatch.setattr("agent_core.config.load_agent_settings", lambda: object())
    monkeypatch.setattr(
        "agent_core.llm.provider.build_provider",
        lambda settings, model, provider_override=None: provider,
    )
    monkeypatch.setattr("agent_core.constants.load_model_json", lambda: {})
    # __init__ calls _reconcile_llama_model; silence it by default.
    monkeypatch.setattr(LLMClient, "_reconcile_llama_model", lambda self, s: None)
    return provider


# ----------------------------------------------------------------------
# _suppress_and_log
# ----------------------------------------------------------------------
class TestSuppressAndLog:
    def test_body_runs_normally(self):
        ran = []
        with _suppress_and_log("noop"):
            ran.append(True)
        assert ran == [True]

    def test_exception_is_swallowed(self):
        with _suppress_and_log("boom"):
            raise RuntimeError("kaboom")

    def test_exception_is_logged_with_label(self, caplog):
        with caplog.at_level(logging.ERROR, logger="agent_core.llm.client"):
            with _suppress_and_log("llama model reconciliation failed"):
                raise ValueError("inner")
        assert "llama model reconciliation failed" in caplog.text
        assert "ValueError" in caplog.text
        assert "inner" in caplog.text

    def test_logs_nothing_when_clean(self, caplog):
        with caplog.at_level(logging.ERROR, logger="agent_core.llm.client"):
            with _suppress_and_log("clean"):
                pass
        assert caplog.text == ""


# ----------------------------------------------------------------------
# __init__
# ----------------------------------------------------------------------
class TestInit:
    def test_uses_provider_from_build_provider(self, patched):
        client = LLMClient(model_name="vendor/model")
        assert client._provider is patched
        assert client.model_name == "vendor/model"

    def test_resolve_model_receives_none(self, patched, monkeypatch):
        seen = []
        monkeypatch.setattr(
            "agent_core.constants.resolve_model", lambda x: seen.append(x) or "def"
        )
        client = LLMClient()
        assert seen == [None]
        assert client.model_name == "def"

    def test_api_key_from_argument(self, patched):
        client = LLMClient(api_key="sk-explicit")
        assert client.api_key == "sk-explicit"

    def test_api_key_from_env(self, patched, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
        client = LLMClient()
        assert client.api_key == "sk-env"

    def test_api_key_defaults_to_empty(self, patched, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        client = LLMClient()
        assert client.api_key == ""

    def test_provider_override_is_forwarded(self, patched, monkeypatch):
        seen = {}
        monkeypatch.setattr(
            "agent_core.llm.provider.build_provider",
            lambda settings, model, provider_override=None: (
                seen.update(
                    {"settings": settings, "model": model, "ov": provider_override}
                )
                or patched
            ),
        )
        LLMClient(model_name="m", provider_override="llama")
        assert seen["ov"] == "llama"
        assert seen["model"] == "m"

    def test_load_agent_settings_failure_becomes_none(self, monkeypatch, patched):
        seen = {}

        def _boom():
            raise OSError("no settings")

        monkeypatch.setattr("agent_core.config.load_agent_settings", _boom)
        monkeypatch.setattr(
            "agent_core.llm.provider.build_provider",
            lambda settings, model, provider_override=None: (
                seen.update({"settings": settings}) or patched
            ),
        )
        LLMClient(model_name="m")
        assert seen["settings"] is None

    def test_profile_not_pinned_without_model_json_entry(self, patched):
        client = LLMClient(model_name="m")
        assert client._profile_name is None
        assert client._profile_pinned is False

    def test_profile_restored_from_model_json(self, patched, monkeypatch):
        class _Profile:
            temperature = 0.3
            max_tokens = 999

        monkeypatch.setattr(
            "agent_core.constants.load_model_json", lambda: {"profile": "cheap"}
        )
        monkeypatch.setattr(
            "agent_core.llm.model_profiles.get_profile", lambda name: _Profile()
        )
        client = LLMClient(model_name="m")
        assert client._profile_name == "cheap"
        assert client._profile_pinned is True  # restored profile counts as pinned
        assert patched.applied_profiles == [("cheap", 0.3, 999)]

    def test_profile_restore_failure_resets_name(self, patched, monkeypatch, caplog):
        monkeypatch.setattr(
            "agent_core.constants.load_model_json", lambda: {"profile": "broken"}
        )

        def _fail(name):
            raise RuntimeError("corrupt model.json")

        monkeypatch.setattr("agent_core.llm.model_profiles.get_profile", _fail)
        with caplog.at_level(logging.ERROR, logger="agent_core.llm.client"):
            client = LLMClient(model_name="m")
        assert client._profile_name is None
        assert "Failed to restore active profile from model.json" in caplog.text

    def test_reconcile_llama_model_is_called(self, monkeypatch, patched):
        calls = []
        monkeypatch.setattr(
            LLMClient,
            "_reconcile_llama_model",
            lambda self, settings: calls.append(settings),
        )
        LLMClient(model_name="m")
        assert len(calls) == 1


# ----------------------------------------------------------------------
# model_name property
# ----------------------------------------------------------------------
class TestModelName:
    def test_getter(self, patched):
        assert LLMClient(model_name="a/b").model_name == "a/b"

    def test_setter_updates_client_and_provider(self, patched):
        client = LLMClient(model_name="a/b")
        client.model_name = "c/d"
        assert client.model_name == "c/d"
        assert patched.model_name == "c/d"

    def test_setter_writes_to_provider_instance(self, patched):
        """The setter assigns unconditionally on the provider instance."""

        class _Bare:
            model_name = "x"

        client = LLMClient(model_name="a/b")
        client._provider = _Bare()
        client.model_name = "new"
        assert client.model_name == "new"
        assert client._provider.model_name == "new"  # instance, not the class


# ----------------------------------------------------------------------
# delegation
# ----------------------------------------------------------------------
class TestDelegation:
    def test_chat_delegates_with_tools_and_kwargs(self, patched):
        client = LLMClient(model_name="m")
        msgs = [{"role": "user", "content": "hi"}]
        tools = [{"name": "read"}]
        out = asyncio.run(client.chat(msgs, tools, temperature=0.2))
        assert out == "ok"
        assert patched.calls[0] == ("chat", msgs, tools, {"temperature": 0.2})

    def test_chat_without_tools_passes_none(self, patched):
        client = LLMClient(model_name="m")
        asyncio.run(client.chat([{"role": "user", "content": "hi"}]))
        assert patched.calls[0][2] is None

    def test_chat_stream_delegates(self, patched):
        client = LLMClient(model_name="m")
        msgs = [{"role": "user", "content": "hi"}]
        assert asyncio.run(client.chat_stream(msgs)) == "streamed"
        assert patched.calls[0] == ("chat_stream", msgs)

    def test_analyze_code_delegates(self, patched):
        client = LLMClient(model_name="m")
        assert asyncio.run(client.analyze_code("x = 1")) == "analysis"
        assert patched.calls[0] == ("analyze_code", "x = 1")


# ----------------------------------------------------------------------
# chat_with_continuation
# ----------------------------------------------------------------------
class TestChatWithContinuation:
    def _client(self, patched, results):
        patched.chat_results = list(results)
        return LLMClient(model_name="m")

    def test_complete_response_returns_immediately(self, patched):
        client = self._client(patched, ["done."])
        out = asyncio.run(client.chat_with_continuation([{"role": "user", "c": "x"}]))
        assert out == "done."
        assert len(patched.calls) == 1

    def test_truncated_response_triggers_continuation(self, patched):
        client = self._client(patched, ["partial cod", "e."])
        out = asyncio.run(client.chat_with_continuation([{"role": "user", "c": "x"}]))
        assert out == "partial code."
        assert len(patched.calls) == 2

    def test_continuation_appends_assistant_and_user_messages(self, patched):
        client = self._client(patched, ["partial", " end."])
        asyncio.run(client.chat_with_continuation([{"role": "user", "content": "go"}]))
        second_msgs = patched.calls[1][1]
        assert second_msgs[-2] == {"role": "assistant", "content": "partial"}
        assert second_msgs[-1]["role"] == "user"
        assert "Continue exactly where you stopped" in second_msgs[-1]["content"]

    def test_original_messages_are_not_mutated(self, patched):
        client = self._client(patched, ["partial", " end."])
        original = [{"role": "user", "content": "go"}]
        asyncio.run(client.chat_with_continuation(original))
        assert original == [{"role": "user", "content": "go"}]

    @pytest.mark.parametrize("suffix", ["```", "}", ")", "]", '"', "'", "."])
    def test_complete_suffixes_stop_the_loop(self, patched, suffix):
        client = self._client(patched, ["body" + suffix])
        out = asyncio.run(client.chat_with_continuation([{"role": "user", "c": "x"}]))
        assert out == "body" + suffix
        assert len(patched.calls) == 1

    def test_trailing_newline_does_not_stop_the_loop(self, patched):
        """The completeness check runs on rstrip()ed text, so a trailing
        newline alone is never a terminator — the loop continues."""
        client = self._client(patched, ["body\n", "more."])
        out = asyncio.run(client.chat_with_continuation([{"role": "user", "c": "x"}]))
        assert out == "body\nmore."
        assert len(patched.calls) == 2

    def test_error_response_short_circuits(self, patched):
        client = self._client(patched, ["[Error] provider down"])
        out = asyncio.run(client.chat_with_continuation([{"role": "user", "c": "x"}]))
        assert out == "[Error] provider down"
        assert len(patched.calls) == 1

    def test_lm_studio_error_short_circuits(self, patched):
        client = self._client(patched, ["[LM Studio] not running"])
        out = asyncio.run(client.chat_with_continuation([{"role": "user", "c": "x"}]))
        assert out == "[LM Studio] not running"
        assert len(patched.calls) == 1

    def test_error_after_partial_returns_accumulated_text(self, patched):
        client = self._client(patched, ["partial", "[Error] boom"])
        out = asyncio.run(client.chat_with_continuation([{"role": "user", "c": "x"}]))
        assert out == "partial"

    def test_empty_response_stops(self, patched):
        client = self._client(patched, [""])
        out = asyncio.run(client.chat_with_continuation([{"role": "user", "c": "x"}]))
        assert out == ""
        assert len(patched.calls) == 1

    def test_max_continues_caps_the_loop(self, patched):
        client = self._client(patched, ["a", "b", "c", "d"])
        out = asyncio.run(
            client.chat_with_continuation([{"role": "user", "c": "x"}], max_continues=2)
        )
        assert out == "ab"
        assert len(patched.calls) == 2

    def test_max_tokens_is_forwarded(self, patched):
        client = self._client(patched, ["done."])
        asyncio.run(
            client.chat_with_continuation(
                [{"role": "user", "c": "x"}], max_tokens=256
            )
        )
        assert patched.calls[0][3] == {"max_tokens": 256}

    def test_whitespace_only_response_stops(self, patched):
        client = self._client(patched, ["   "])
        out = asyncio.run(client.chat_with_continuation([{"role": "user", "c": "x"}]))
        assert out == "   "
        assert len(patched.calls) == 1


# ----------------------------------------------------------------------
# _reconcile_llama_model
# ----------------------------------------------------------------------
class TestReconcileLlamaModel:
    """Branches are selected by ``type(provider).__name__``, so the fakes are
    named LlamaProvider / FailoverProvider."""

    def _client(self, monkeypatch, provider, model_name="llama/x"):
        monkeypatch.setattr(
            "agent_core.constants.resolve_model", lambda x: x or "resolved"
        )
        monkeypatch.setattr("agent_core.config.load_agent_settings", lambda: object())
        monkeypatch.setattr(
            "agent_core.llm.provider.build_provider",
            lambda settings, model, provider_override=None: provider,
        )
        monkeypatch.setattr("agent_core.constants.load_model_json", lambda: {})
        return LLMClient(model_name=model_name)

    def test_non_llama_model_is_noop(self, monkeypatch):
        Llama = _make_llama_cls()
        provider = Llama()
        called = []
        monkeypatch.setattr(
            "agent_core.llm.llama_server.list_served_models",
            lambda url: called.append(url) or [],
        )
        self._client(monkeypatch, provider, model_name="gpt-4o")
        assert called == []

    def test_llama_model_but_other_provider_is_noop(self, monkeypatch):
        provider = FakeProvider(name="llama/x")  # not named LlamaProvider
        called = []
        monkeypatch.setattr(
            "agent_core.llm.provider.provider_for", lambda *a: "llama"
        )
        monkeypatch.setattr(
            "agent_core.llm.llama_server.list_served_models",
            lambda url: called.append(url) or [],
        )
        self._client(monkeypatch, provider, model_name="llama/x")
        assert called == []

    def test_provider_for_not_llama_is_noop(self, monkeypatch):
        Llama = _make_llama_cls()
        provider = Llama()
        called = []
        monkeypatch.setattr(
            "agent_core.llm.provider.provider_for", lambda *a: "lmstudio"
        )
        monkeypatch.setattr(
            "agent_core.llm.llama_server.list_served_models",
            lambda url: called.append(url) or [],
        )
        self._client(monkeypatch, provider, model_name="llama/x")
        assert called == []

    def test_missing_api_url_is_noop(self, monkeypatch):
        Llama = _make_llama_cls()
        provider = Llama(api_url="")
        monkeypatch.setattr("agent_core.llm.provider.provider_for", lambda *a: "llama")
        called = []
        monkeypatch.setattr(
            "agent_core.llm.llama_server.list_served_models",
            lambda url: called.append(url) or [],
        )
        self._client(monkeypatch, provider, model_name="llama/x")
        assert called == []

    def test_already_served_model_only_caches(self, monkeypatch, capsys):
        Llama = _make_llama_cls()
        provider = Llama()
        monkeypatch.setattr("agent_core.llm.provider.provider_for", lambda *a: "llama")
        monkeypatch.setattr(
            "agent_core.llm.llama_server.list_served_models", lambda url: ["x"]
        )
        ensured = []
        monkeypatch.setattr(
            "agent_core.llm.llama_server.ensure_model_served",
            lambda *a, **k: ensured.append(True) or (True, "ok"),
        )
        self._client(monkeypatch, provider, model_name="llama/x")
        assert provider._cached_server_model_id == "x"
        assert ensured == []
        assert "already served by server" in capsys.readouterr().err

    def test_different_served_model_triggers_ensure_and_caches(self, monkeypatch):
        Llama = _make_llama_cls()
        provider = Llama()
        monkeypatch.setattr("agent_core.llm.provider.provider_for", lambda *a: "llama")
        served_seq = [["other"], ["x"]]
        monkeypatch.setattr(
            "agent_core.llm.llama_server.list_served_models",
            lambda url: served_seq.pop(0),
        )
        ensured = []
        monkeypatch.setattr(
            "agent_core.llm.llama_server.ensure_model_served",
            lambda url, model, **k: ensured.append(model) or (True, "ok"),
        )
        self._client(monkeypatch, provider, model_name="llama/x")
        assert ensured == ["llama/x"]
        assert provider._cached_server_model_id == "x"

    def test_ensure_success_but_wrong_model_is_warned(self, monkeypatch, capsys):
        Llama = _make_llama_cls()
        provider = Llama()
        monkeypatch.setattr("agent_core.llm.provider.provider_for", lambda *a: "llama")
        served_seq = [["other"], ["still-other"]]
        monkeypatch.setattr(
            "agent_core.llm.llama_server.list_served_models",
            lambda url: served_seq.pop(0),
        )
        monkeypatch.setattr(
            "agent_core.llm.llama_server.ensure_model_served",
            lambda url, model, **k: (True, "claimed ok"),
        )
        self._client(monkeypatch, provider, model_name="llama/x")
        assert provider._cached_server_model_id is None
        err = capsys.readouterr().err
        assert "WARNING: ensure_model_served reported success" in err

    def test_ensure_failure_is_warned(self, monkeypatch, capsys):
        Llama = _make_llama_cls()
        provider = Llama()
        monkeypatch.setattr("agent_core.llm.provider.provider_for", lambda *a: "llama")
        monkeypatch.setattr(
            "agent_core.llm.llama_server.list_served_models", lambda url: ["other"]
        )
        monkeypatch.setattr(
            "agent_core.llm.llama_server.ensure_model_served",
            lambda url, model, **k: (False, "download failed"),
        )
        self._client(monkeypatch, provider, model_name="llama/x")
        err = capsys.readouterr().err
        assert "WARNING: could not ensure model served: download failed" in err

    def test_nothing_served_path_ensures(self, monkeypatch, capsys):
        Llama = _make_llama_cls()
        provider = Llama()
        monkeypatch.setattr("agent_core.llm.provider.provider_for", lambda *a: "llama")
        monkeypatch.setattr(
            "agent_core.llm.llama_server.list_served_models", lambda url: []
        )
        ensured = []
        monkeypatch.setattr(
            "agent_core.llm.llama_server.ensure_model_served",
            lambda url, model, **k: ensured.append(model) or (True, "pulled"),
        )
        self._client(monkeypatch, provider, model_name="llama/x")
        assert ensured == ["llama/x"]
        err = capsys.readouterr().err
        assert "No model currently served" in err
        assert "Successfully ensured model served: pulled" in err

    def test_nothing_served_and_ensure_fails(self, monkeypatch, capsys):
        Llama = _make_llama_cls()
        provider = Llama()
        monkeypatch.setattr("agent_core.llm.provider.provider_for", lambda *a: "llama")
        monkeypatch.setattr(
            "agent_core.llm.llama_server.list_served_models", lambda url: []
        )
        monkeypatch.setattr(
            "agent_core.llm.llama_server.ensure_model_served",
            lambda url, model, **k: (False, "no such model"),
        )
        self._client(monkeypatch, provider, model_name="llama/x")
        assert "WARNING: could not ensure model served: no such model" in (
            capsys.readouterr().err
        )

    def test_failover_provider_is_unwrapped(self, monkeypatch):
        Llama = _make_llama_cls()
        inner = Llama()
        Failover = _make_failover_cls()
        outer = Failover([FakeProvider(), inner])
        monkeypatch.setattr("agent_core.llm.provider.provider_for", lambda *a: "llama")
        monkeypatch.setattr(
            "agent_core.llm.llama_server.list_served_models", lambda url: ["x"]
        )
        self._client(monkeypatch, outer, model_name="llama/x")
        assert inner._cached_server_model_id == "x"

    def test_diagnostics_go_to_stderr_not_stdout(self, monkeypatch, capsys):
        Llama = _make_llama_cls()
        provider = Llama()
        monkeypatch.setattr("agent_core.llm.provider.provider_for", lambda *a: "llama")
        monkeypatch.setattr(
            "agent_core.llm.llama_server.list_served_models", lambda url: ["x"]
        )
        self._client(monkeypatch, provider, model_name="llama/x")
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "[llama]" in captured.err

    def test_llama_server_import_error_is_swallowed(self, monkeypatch):
        """A missing llama_server module must not break client construction."""
        Llama = _make_llama_cls()
        provider = Llama()
        monkeypatch.setattr(
            "agent_core.constants.resolve_model", lambda x: x or "resolved"
        )
        monkeypatch.setattr("agent_core.config.load_agent_settings", lambda: object())
        monkeypatch.setattr(
            "agent_core.llm.provider.build_provider",
            lambda settings, model, provider_override=None: provider,
        )
        monkeypatch.setattr("agent_core.constants.load_model_json", lambda: {})
        # ``from agent_core.llm import llama_server`` first looks for the
        # attribute on the parent package, so drop it there as well as the
        # sys.modules entry (None -> ImportError). Without both, the import
        # succeeds and the code would talk to a real llama-server.
        monkeypatch.delattr("agent_core.llm.llama_server", raising=False)
        monkeypatch.setitem(sys.modules, "agent_core.llm.llama_server", None)
        # Must not raise.
        LLMClient(model_name="llama/x")
