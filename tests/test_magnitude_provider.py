"""Tests for the local Magnitude provider and its routing/config wiring.

Magnitude is an OpenAI-compatible local inference server for agent workloads
(listener ``http://127.0.0.1:10100/inference/v1`` on the reference machine).
It is wired in exactly like Lemonade: model ids are namespaced
``magnitude/<id>`` so provider resolution / persistence / ``model list`` agree,
and the prefix is stripped only at the HTTP boundary.

Everything here runs offline — ``urlopen`` is patched, so no server is needed.
"""

from __future__ import annotations

import asyncio
import io
import json
import urllib.error
from types import SimpleNamespace
from unittest.mock import patch

from agent_core.llm.magnitude_provider import (
    DEFAULT_API_BASE,
    MagnitudeProvider,
    _format_http_error,
    _http_model_id,
    _postprocess_content,
)
from agent_core.llm.provider import (
    build_provider,
    is_connection_failure,
    provider_for,
)


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _http_error(req, code: int, body: bytes) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(req.full_url, code, "Err", {}, io.BytesIO(body))


def _provider(model: str = "magnitude/local:qwen4-35b-a3b-q8_0:0d7649e60240"):
    prov = MagnitudeProvider(model_name=model, api_url="http://127.0.0.1:10100/v1")
    prov._retry_base_delay = 0.0  # no real sleeping in tests
    return prov


def _capturing_urlopen(payload: bytes, calls: list):
    """Patch target: records each Request and returns *payload*.

    Note that a chat turn also issues one ``GET /models`` probe (the context
    window lookup), so tests that talk about the chat request itself must
    filter :func:`_posts`.
    """

    def fake(req, timeout=None):
        calls.append(req)
        return _FakeResponse(payload)

    return fake


def _posts(calls: list) -> list:
    """The POST (chat/completions) requests out of *calls*."""
    return [r for r in calls if r.get_method() == "POST"]


def _chat_ok(content: str = "hello", **message_extra) -> bytes:
    return json.dumps(
        {
            "choices": [
                {
                    "message": {"content": content, **message_extra},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7},
        }
    ).encode()


def _models_ok(ids_and_ctx: list[tuple[str, int]]) -> bytes:
    return json.dumps(
        {
            "data": [
                {"id": name, "context_length": ctx} for name, ctx in ids_and_ctx
            ]
        }
    ).encode()


# ---------------------------------------------------------------------------
#  Routing and configuration wiring
# ---------------------------------------------------------------------------


class TestRouting:
    def test_magnitude_prefix_routes_to_magnitude(self):
        assert provider_for("magnitude/local:qwen4-35b-a3b-q8_0:0d7649e60240") == (
            "magnitude"
        )

    def test_prefix_beats_family_substring_keys(self):
        """The ROUTER key must sit before the LM Studio family keys."""
        assert provider_for("magnitude/hf:ggml-org/gemma-4-e4b-it") == "magnitude"
        assert provider_for("magnitude/qwen3-4b") == "magnitude"

    def test_persisted_and_setting_select_magnitude(self):
        assert provider_for("model-x", "lmstudio", "magnitude") == "magnitude"
        assert provider_for("model-x", "magnitude") == "magnitude"

    def test_unknown_provider_still_falls_back_to_lmstudio(self):
        assert provider_for("model-x", "nope") == "lmstudio"

    def test_known_providers_includes_magnitude(self):
        from agent_core.llm.provider import KNOWN_PROVIDERS

        assert "magnitude" in KNOWN_PROVIDERS
        # every provider the agent routes to has a type mapping
        from agent_core.llm.provider import _PROVIDER_TYPE_BY_CLASS

        assert "MagnitudeProvider" in _PROVIDER_TYPE_BY_CLASS

    def test_default_base_url_comes_from_the_catalog(self):
        import json

        from agent_core.constants import DEFAULT_MAGNITUDE_API_BASE

        with open("model_catalog.json", encoding="utf-8") as fh:
            catalog = json.load(fh)
        assert DEFAULT_API_BASE == DEFAULT_MAGNITUDE_API_BASE
        assert DEFAULT_MAGNITUDE_API_BASE == (
            catalog["_defaults"]["magnitude_base_url"]
        )
        assert DEFAULT_MAGNITUDE_API_BASE.endswith(":10100/inference/v1")
        assert catalog["_routing"]["magnitude"] == "magnitude"

    def test_settings_expose_magnitude_url_and_model(self, monkeypatch):
        monkeypatch.setenv("MAGNITUDE_API_URL", "http://127.0.0.1:1234/v1")
        monkeypatch.setenv("AGENT_MAGNITUDE_MODEL", "local:abc:def")
        from agent_core.config import AgentSettings

        settings = AgentSettings()
        assert settings.magnitude_api_url == "http://127.0.0.1:1234/v1"
        assert settings.magnitude_model == "local:abc:def"

    def test_magnitude_settings_are_read_from_the_dotenv_file(
        self, tmp_path, monkeypatch
    ):
        """A .env entry must reach the settings, not only the process env.

        Regression: ``load_agent_settings`` builds AgentSettings from the
        parsed .env merged with os.environ, but the magnitude fields used to
        come only from os.environ (default_factory), so writing
        AGENT_MAGNITUDE_MODEL / MAGNITUDE_API_URL into .env had no effect.
        """
        monkeypatch.delenv("AGENT_MAGNITUDE_MODEL", raising=False)
        monkeypatch.delenv("MAGNITUDE_API_URL", raising=False)
        monkeypatch.delenv("AGENT_LLM_PROVIDERS", raising=False)
        env_file = tmp_path / ".env"
        env_file.write_text(
            "AGENT_LLM_PROVIDER=magnitude\n"
            "AGENT_MAGNITUDE_MODEL=local:qwen4-35b-a3b-q8_0:0d7649e60240\n"
            "MAGNITUDE_API_URL=http://127.0.0.1:10100/inference/v1\n",
            encoding="utf-8",
        )
        from agent_core.config import load_agent_settings

        settings = load_agent_settings(env_path=env_file)
        assert settings.llm_provider == "magnitude"
        assert settings.magnitude_model == "local:qwen4-35b-a3b-q8_0:0d7649e60240"
        assert settings.magnitude_api_url == "http://127.0.0.1:10100/inference/v1"

    def test_process_env_wins_over_dotenv_for_magnitude(self, tmp_path, monkeypatch):
        """os.environ must still beat the .env file (same order as siblings)."""
        monkeypatch.setenv("AGENT_MAGNITUDE_MODEL", "local:from-env:1")
        monkeypatch.setenv("MAGNITUDE_API_URL", "http://127.0.0.1:2222/v1")
        monkeypatch.delenv("AGENT_LLM_PROVIDERS", raising=False)
        env_file = tmp_path / ".env"
        env_file.write_text(
            "AGENT_LLM_PROVIDER=magnitude\n"
            "AGENT_MAGNITUDE_MODEL=local:from-dotenv:2\n"
            "MAGNITUDE_API_URL=http://127.0.0.1:1111/v1\n",
            encoding="utf-8",
        )
        from agent_core.config import load_agent_settings

        settings = load_agent_settings(env_path=env_file)
        assert settings.magnitude_model == "local:from-env:1"
        assert settings.magnitude_api_url == "http://127.0.0.1:2222/v1"

    def test_magnitude_is_a_selectable_llm_provider(self):
        from agent_core.config import _LLM_PROVIDERS

        assert "magnitude" in _LLM_PROVIDERS

    def test_engine_mapping_declares_the_igpu_device(self):
        from agent_core.llm.engines import DEVICE_IGPU, _PROVIDER_DEVICE

        assert _PROVIDER_DEVICE["magnitude"] == DEVICE_IGPU


class TestBuildProvider:
    def _settings(self):
        return SimpleNamespace(
            llm_provider="magnitude",
            llm_providers=("magnitude",),
            failover_strategy="ordered",
            magnitude_api_url="http://127.0.0.1:10100/inference/v1",
            magnitude_model="",
        )

    def test_builds_a_magnitude_provider(self):
        prov = build_provider(self._settings(), "magnitude/local:abc:def")
        assert isinstance(prov, MagnitudeProvider)
        assert prov.model_name == "magnitude/local:abc:def"
        assert prov.api_url == "http://127.0.0.1:10100/inference/v1"

    def test_provider_name_without_a_model_uses_the_configured_default(self):
        prov = build_provider(
            self._settings(), "magnitude", provider_override="magnitude"
        )
        assert isinstance(prov, MagnitudeProvider)

    def test_settings_default_model_is_used_when_no_model_is_named(self):
        settings = self._settings()
        settings.magnitude_model = "local:seed:1"
        prov = build_provider(settings, "", provider_override="magnitude")
        assert prov.model_name == "magnitude/local:seed:1"


# ---------------------------------------------------------------------------
#  Model id namespacing
# ---------------------------------------------------------------------------


class TestModelId:
    def test_constructor_adds_the_routing_prefix(self):
        assert _provider("local:abc:def").model_name == "magnitude/local:abc:def"

    def test_constructor_does_not_double_the_prefix(self):
        assert _provider("magnitude/local:abc:def").model_name == (
            "magnitude/local:abc:def"
        )

    def test_http_boundary_strips_the_prefix(self):
        assert _http_model_id("magnitude/local:abc:def") == "local:abc:def"

    def test_http_boundary_keeps_a_bare_id_intact(self):
        assert _http_model_id("local:abc:def") == "local:abc:def"

    def test_only_the_first_prefix_is_stripped(self):
        assert _http_model_id("magnitude/hf:org/gemma") == "hf:org/gemma"


# ---------------------------------------------------------------------------
#  chat()
# ---------------------------------------------------------------------------


class TestChat:
    def test_returns_the_message_content(self):
        calls: list = []
        with patch(
            "urllib.request.urlopen",
            _capturing_urlopen(_chat_ok("the answer"), calls),
        ):
            result = asyncio.run(_provider().chat([{"role": "user", "content": "q"}]))
        assert result == "the answer"
        assert len(_posts(calls)) == 1

    def test_posts_to_chat_completions_with_the_bare_model_id(self):
        calls: list = []
        with patch(
            "urllib.request.urlopen", _capturing_urlopen(_chat_ok(), calls)
        ):
            asyncio.run(_provider().chat([{"role": "user", "content": "q"}]))
        req = _posts(calls)[0]
        assert req.full_url == "http://127.0.0.1:10100/v1/chat/completions"
        body = json.loads(req.data.decode("utf-8"))
        assert body["model"] == "local:qwen4-35b-a3b-q8_0:0d7649e60240"
        assert body["messages"] == [{"role": "user", "content": "q"}]

    def test_no_tools_key_without_tools(self):
        calls: list = []
        with patch(
            "urllib.request.urlopen", _capturing_urlopen(_chat_ok(), calls)
        ):
            asyncio.run(_provider().chat([{"role": "user", "content": "q"}]))
        assert "tools" not in json.loads(_posts(calls)[0].data.decode("utf-8"))

    def test_tools_are_forwarded_and_native_tool_calls_are_json_encoded(self):
        payload = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {"id": "1", "type": "function",
                                 "function": {"name": "run", "arguments": "{}"}}
                            ],
                        }
                    }
                ]
            }
        ).encode()
        calls: list = []
        tools = [{"type": "function", "function": {"name": "run", "parameters": {}}}]
        with patch("urllib.request.urlopen", _capturing_urlopen(payload, calls)):
            result = asyncio.run(
                _provider().chat([{"role": "user", "content": "q"}], tools=tools)
            )
        assert json.loads(_posts(calls)[0].data.decode("utf-8"))["tools"] == tools
        assert json.loads(result)["tool_calls"][0]["function"]["name"] == "run"

    def test_max_tokens_is_capped_at_the_served_context_window(self):
        """A model with a small window must not be sent a huge max_tokens."""
        seen_models = _models_ok([("local:qwen4-35b-a3b-q8_0:0d7649e60240", 4096)])

        calls: list = []

        def fake(req, timeout=None):
            calls.append(req)
            if req.get_method() == "GET":
                return _FakeResponse(seen_models)
            return _FakeResponse(_chat_ok())

        with patch("urllib.request.urlopen", fake):
            asyncio.run(
                _provider().chat([{"role": "user", "content": "q"}], max_tokens=99999)
            )
        chat_bodies = [
            json.loads(r.data.decode("utf-8"))
            for r in calls
            if r.get_method() == "POST"
        ]
        assert chat_bodies[0]["max_tokens"] == 4096

    def test_reasoning_only_answer_is_recovered(self):
        """content:null + reasoning_content with finish_reason=length."""
        payload = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "reasoning_content": "step one, step two",
                        },
                        "finish_reason": "length",
                    }
                ]
            }
        ).encode()
        with patch(
            "urllib.request.urlopen", _capturing_urlopen(payload, [])
        ):
            result = asyncio.run(_provider().chat([{"role": "user", "content": "q"}]))
        assert result == "step one, step two"

    def test_empty_answer_degrades_to_no_output_marker(self):
        payload = json.dumps(
            {"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]}
        ).encode()
        with patch("urllib.request.urlopen", _capturing_urlopen(payload, [])):
            result = asyncio.run(_provider().chat([{"role": "user", "content": "q"}]))
        assert result == "(no output)"

    def test_response_metrics_are_recorded_and_local_cost_is_zero(self):
        prov = _provider()
        with patch(
            "urllib.request.urlopen", _capturing_urlopen(_chat_ok(), [])
        ):
            asyncio.run(prov.chat([{"role": "user", "content": "q"}]))
        metrics = prov.last_response_metrics
        assert metrics is not None
        assert metrics.prompt_tokens == 11
        assert metrics.completion_tokens == 7
        assert metrics.cost == 0.0


# ---------------------------------------------------------------------------
#  Error handling and failover semantics
# ---------------------------------------------------------------------------


class TestErrors:
    def test_connection_failure_carries_the_failover_marker(self):
        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("refused"),
        ):
            result = asyncio.run(
                _provider().chat([{"role": "user", "content": "q"}])
            )
        assert result.startswith("[Error:")
        assert is_connection_failure(result)

    def test_permanent_4xx_is_not_retried_and_does_not_fail_over(self):
        calls: list = []

        def fake(req, timeout=None):
            calls.append(req)
            raise _http_error(req, 401, b"unauthorized")

        with patch("urllib.request.urlopen", fake):
            result = asyncio.run(
                _provider().chat([{"role": "user", "content": "q"}])
            )
        assert len(_posts(calls)) == 1
        assert "401" in result
        assert not is_connection_failure(result)

    def test_transient_503_is_retried_then_succeeds(self):
        calls: list = []
        responses = [503]

        def fake(req, timeout=None):
            calls.append(req)
            if responses:
                responses.pop()
                raise _http_error(req, 503, b"warming up")
            return _FakeResponse(_chat_ok("recovered"))

        with patch("urllib.request.urlopen", fake):
            result = asyncio.run(
                _provider().chat([{"role": "user", "content": "q"}])
            )
        assert result == "recovered"
        assert len(calls) == 2

    def test_retry_budget_is_bounded(self):
        calls: list = []

        def fake(req, timeout=None):
            calls.append(req)
            raise _http_error(req, 503, b"still warming up")

        prov = _provider()
        prov._max_retries = 2
        with patch("urllib.request.urlopen", fake):
            result = asyncio.run(prov.chat([{"role": "user", "content": "q"}]))
        assert len(_posts(calls)) == 3  # first try + 2 retries
        assert "503" in result

    def test_context_length_error_is_explained(self):
        text = _format_http_error(
            400, "the request exceeds the model's maximum context length"
        )
        assert "context" in text.lower()
        assert text.startswith("[Error:")

    def test_missing_model_error_names_the_listing_command(self):
        text = _format_http_error(404, "model not found")
        assert "magnitude models list" in text

    def test_cold_load_error_mentions_the_measured_wait(self):
        text = _format_http_error(503, "model is loading")
        assert "113" in text

    def test_tool_schema_rejection_retries_without_tools(self):
        calls: list = []

        def fake(req, timeout=None):
            calls.append(req)
            body = json.loads(req.data.decode("utf-8"))
            if "tools" in body:
                raise _http_error(req, 400, b"tools are not supported")
            return _FakeResponse(_chat_ok("plain answer"))

        tools = [{"type": "function", "function": {"name": "run", "parameters": {}}}]
        with patch("urllib.request.urlopen", fake):
            result = asyncio.run(
                _provider().chat([{"role": "user", "content": "q"}], tools=tools)
            )
        assert result == "plain answer"
        posts = _posts(calls)
        assert len(posts) == 2
        assert "tools" not in json.loads(posts[1].data.decode("utf-8"))

    def test_missing_choices_is_reported_not_raised(self):
        with patch(
            "urllib.request.urlopen", _capturing_urlopen(b"{}", [])
        ):
            result = asyncio.run(
                _provider().chat([{"role": "user", "content": "q"}])
            )
        assert result == "[Error: magnitude API returned no choices]"


class TestPostprocessContent:
    def test_prefers_real_content(self):
        assert _postprocess_content("answer", "reasoning") == "answer"

    def test_falls_back_to_reasoning_when_content_is_null(self):
        assert _postprocess_content("", "long reasoning") == "long reasoning"

    def test_one_character_reasoning_is_not_an_answer(self):
        assert _postprocess_content("", "x") == ""

    def test_whitespace_only_content_falls_back(self):
        assert _postprocess_content("   ", "reasoning") == "reasoning"


# ---------------------------------------------------------------------------
#  Catalog, context window, health and warm-up
# ---------------------------------------------------------------------------


class TestCatalog:
    def test_list_models_namespaces_every_id(self):
        payload = _models_ok([("local:abc:def", 8192), ("hf:org/gemma", 4096)])
        with patch("urllib.request.urlopen", _capturing_urlopen(payload, [])):
            models = _provider().list_models()
        assert models == ["magnitude/hf:org/gemma", "magnitude/local:abc:def"]

    def test_list_models_never_raises(self):
        with patch(
            "urllib.request.urlopen", side_effect=urllib.error.URLError("down")
        ):
            assert _provider().list_models() == []

    def test_list_models_ignores_rows_without_an_id(self):
        payload = json.dumps({"data": [{"id": ""}, {"id": "local:x:1"}]}).encode()
        with patch("urllib.request.urlopen", _capturing_urlopen(payload, [])):
            assert _provider().list_models() == ["magnitude/local:x:1"]

    def test_context_length_matches_the_bare_id(self):
        payload = _models_ok([("other:model", 999), ("local:abc:def", 32768)])
        with patch("urllib.request.urlopen", _capturing_urlopen(payload, [])):
            prov = _provider("magnitude/local:abc:def")
            assert prov.context_length() == 32768
        assert prov.context_limit == 32768

    def test_context_length_falls_back_to_any_listed_window(self):
        """An aliased id still yields a cap instead of an uncapped request."""
        payload = _models_ok([("resolved-alias", 16384)])
        with patch("urllib.request.urlopen", _capturing_urlopen(payload, [])):
            assert _provider("magnitude/local:abc:def").context_length() == 16384

    def test_context_length_never_raises_when_unreachable(self, monkeypatch):
        monkeypatch.setenv("MAGNITUDE_CTX_SIZE", "2048")
        with patch(
            "urllib.request.urlopen", side_effect=urllib.error.URLError("down")
        ):
            assert _provider().context_length() == 2048

    def test_health_check_reports_reachability(self):
        payload = _models_ok([("local:abc:def", 8192)])
        with patch("urllib.request.urlopen", _capturing_urlopen(payload, [])):
            ok, note = _provider().health_check()
        assert ok is True
        assert "1 models" in note

    def test_health_check_separates_unreachable_from_empty(self):
        with patch(
            "urllib.request.urlopen", side_effect=urllib.error.URLError("refused")
        ):
            ok, note = _provider().health_check()
        assert ok is False
        assert "unreachable" in note

        with patch(
            "urllib.request.urlopen", _capturing_urlopen(b'{"data": []}', [])
        ):
            ok, note = _provider().health_check()
        assert ok is False
        assert "no models" in note

    def test_warm_up_sends_a_one_token_request(self):
        calls: list = []
        with patch(
            "urllib.request.urlopen", _capturing_urlopen(_chat_ok("ok"), calls)
        ):
            ok, note = _provider().warm_up()
        assert ok is True
        assert "warm" in note
        body = json.loads(calls[0].data.decode("utf-8"))
        assert body["max_tokens"] == 1
        assert body["model"] == "local:qwen4-35b-a3b-q8_0:0d7649e60240"

    def test_warm_up_never_raises(self):
        with patch(
            "urllib.request.urlopen", side_effect=urllib.error.URLError("refused")
        ):
            ok, note = _provider().warm_up()
        assert ok is False
        assert "warm-up failed" in note


# ---------------------------------------------------------------------------
#  The `model` command surface
# ---------------------------------------------------------------------------


class TestModelCommand:
    def test_catalog_reads_the_live_server(self):
        from agent_core.commands.model_cmd import ModelCommand

        payload = _models_ok([("local:abc:def", 8192)])
        agent = SimpleNamespace(llm=SimpleNamespace(_provider=None))
        with patch("urllib.request.urlopen", _capturing_urlopen(payload, [])):
            models = ModelCommand()._magnitude_catalog(agent)
        assert models == ["magnitude/local:abc:def"]

    def test_catalog_uses_the_active_provider_and_never_raises(self):
        from agent_core.commands.model_cmd import ModelCommand

        prov = _provider()
        agent = SimpleNamespace(llm=SimpleNamespace(_provider=prov))
        with patch("urllib.request.urlopen", _capturing_urlopen(_models_ok([]), [])):
            assert ModelCommand()._magnitude_catalog(agent) == []

    def test_fuzzy_match_resolves_a_bare_id_to_the_namespaced_one(self):
        from agent_core.commands.model_cmd import ModelCommand

        models = ["magnitude/local:qwen4-35b-a3b-q8_0:0d7649e60240",
                  "magnitude/hf:org/gemma-4-e4b-it"]
        cmd = ModelCommand()
        assert cmd._resolve_magnitude_match("qwen4-35b", models) == models[0]
        assert cmd._resolve_magnitude_match("gemma", models) == models[1]
        assert cmd._resolve_magnitude_match("magnitude/hf:org/gemma-4-e4b-it",
                                            models) == models[1]
        assert cmd._resolve_magnitude_match("zzz", models) is None

    def test_magnitude_group_is_registered_in_the_catalog_view(self):
        from agent_core.commands.model_catalog import (
            GROUP_HINTS,
            GROUP_ORDER,
            GROUP_TITLES,
        )

        assert "magnitude" in GROUP_ORDER
        assert "magnitude" in GROUP_TITLES
        assert "10100" in GROUP_HINTS["magnitude"]
