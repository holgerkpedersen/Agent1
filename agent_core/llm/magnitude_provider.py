"""Magnitude LLM provider — OpenAI-compatible local inference server for agents.

`Magnitude <https://magnitude.ai>`_ is an open-source (Apache 2.0) local
inference server built for agent workloads rather than chat.  It exposes a
standard OpenAI ``/chat/completions`` surface (plus an Anthropic-compatible
one), so the agent talks to it exactly like LM Studio or Lemonade — only the
base URL differs.

Measured on the owner's machine (Ryzen AI MAX+ 395, 127 GB unified memory):

* listener ``http://127.0.0.1:10100/inference/v1`` — NOTE the port, the
  transcript that motivated this provider claimed 11000/11010 and is wrong;
* native Windows support works despite the transcript's "Windows via WSL only";
* ``GET /models`` returns ``id`` + ``context_length`` per model, ids look like
  ``hf:ggml-org/gemma-4-e4b-it-GGUF/gemma-4-E4B-it-Q4_0.gguf`` (HF cache) or
  ``local:<name>:<hash>`` (imported);
* the first request after a cold start took **113 s** to load the model, so the
  chat timeout is generous by default;
* prompt caching works across agent turns (a warm turn reused ~97% of the
  prompt and dropped TTFT from 242 ms to 52 ms);
* concurrent requests run isolated (measured: no cross-talk between 3
  parallel calls);
* a reasoning model can burn its whole budget in ``reasoning_content`` and
  return ``content: null`` with ``finish_reason: length`` — handled here the
  same way the other local providers do (see :func:`_postprocess_content`).

Model ids are namespaced ``magnitude/<id>``.  The routing prefix is kept on
:attr:`model_name` so provider resolution / persistence / ``model list`` agree;
it is stripped at the HTTP boundary (see :func:`_http_model_id`).

Errors are returned as ``[Error: ...]`` strings; transport-level failures
carry a ``(connection error)`` marker so
:func:`~agent_core.llm.provider.is_connection_failure` fails over to the next
provider correctly.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from .provider import ResponseMetrics
from .pricing import estimate_cost
from agent_core.constants import DEFAULT_MAGNITUDE_API_BASE
from agent_core.timeout import (
    DEFAULT_CHAT_TIMEOUT,
    MODEL_LOAD_TIMEOUT,
    MODEL_REFRESH_TIMEOUT,
)

logger = logging.getLogger(__name__)

#: HTTP statuses worth retrying (429 rate limit + the classic transient
#: gateway/server failures).  A cold model load can also surface as a 5xx
#: while the engine warms up, so a single failure must not abort the turn.
_TRANSIENT_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})

DEFAULT_API_BASE = DEFAULT_MAGNITUDE_API_BASE

#: Prefix carried on :attr:`model_name` (agent-side namespace only).
_ROUTING_PREFIX = "magnitude/"


def _http_model_id(model_name: str) -> str:
    """Strip the ``magnitude/`` routing prefix for the request payload.

    Magnitude model ids are bare (``local:qwen4-35b-a3b-q8_0:0d7649e60240``);
    the extra prefix is an agent-side namespace so provider_for() /
    persistence / ``model list`` can tell a Magnitude model apart from an
    LM Studio one.
    """
    if model_name.startswith(_ROUTING_PREFIX):
        return model_name[len(_ROUTING_PREFIX) :]
    return model_name


def _read_http_error_detail(exc: "urllib.error.HTTPError") -> str:
    """Return the server's error detail string from an ``HTTPError``."""
    try:
        body = exc.read().decode("utf-8", "replace").strip()
    except Exception:  # noqa: BLE001 - the fp may already be consumed
        body = ""
    return body or str(exc.reason)


def _format_http_error(code: int, detail: str) -> str:
    """Turn a Magnitude HTTP error into an actionable ``[Error: ...]`` string."""
    lowered = (detail or "").lower()
    if "max length" in lowered or "context length" in lowered or "too long" in lowered:
        return (
            "[Error: magnitude model context is too small for this prompt. "
            "Pick a model with a bigger context window (`model list` shows the "
            f"window reported by the server). ({detail})]"
        )
    if code == 404 and "model" in lowered:
        return (
            "[Error: magnitude model not found — it may not be downloaded or "
            f"loaded. List available models with `magnitude models list`. ({detail})]"
        )
    if "loading" in lowered or "not loaded" in lowered or "not ready" in lowered:
        return (
            "[Error: magnitude model is not loaded yet and the request did not "
            "wait long enough for it (a cold load measured 113 s on this "
            f"machine). Retry, or preload it first. ({detail})]"
        )
    return f"[Error: magnitude API request failed: HTTP Error {code}: {detail}]"


def _postprocess_content(content: str, reasoning: str) -> str:
    """Return usable text, falling back to a pure-reasoning block.

    A reasoning model on this server can spend the whole output budget in
    ``reasoning_content`` and return ``content: null`` with
    ``finish_reason: length`` (measured under concurrent load).  A
    pure-reasoning answer is still useful, so it is recovered instead of
    collapsing the turn to ``(no output)``.
    """
    if content and content.strip():
        return content
    if reasoning and reasoning.strip() and len(reasoning.strip()) > 1:
        return reasoning
    return ""


class MagnitudeProvider:
    """Concrete LLM provider for the local Magnitude inference server."""

    def __init__(
        self,
        model_name: str | None = None,
        api_url: str | None = None,
        max_retries: int | None = None,
        retry_base_delay: float = 2.0,
    ) -> None:
        name = (model_name or "").strip()
        # Keep the routing prefix so provider detection / persistence agree
        # (the bare id is only used at the HTTP boundary).
        if name and not name.startswith(_ROUTING_PREFIX):
            name = f"{_ROUTING_PREFIX}{name}"
        self.model_name = name or _ROUTING_PREFIX
        self.api_url = (
            api_url or os.environ.get("MAGNITUDE_API_URL") or DEFAULT_API_BASE
        ).rstrip("/")
        self.temperature: float = 0.7
        self.max_tokens: int = 50000
        self._profile_name: str | None = None
        self.last_response_metrics: ResponseMetrics | None = None
        self._last_label: str | None = None
        #: A cold model load measured 113 s before the first token, so the
        #: default is the same generous budget the other local providers use.
        #: Override via MAGNITUDE_TIMEOUT.
        self._api_timeout = float(
            os.environ.get("MAGNITUDE_TIMEOUT", str(DEFAULT_CHAT_TIMEOUT))
        )
        self._max_retries = (
            max(0, int(os.environ.get("MAGNITUDE_MAX_RETRIES", "3")))
            if max_retries is None
            else max(0, int(max_retries))
        )
        self._retry_base_delay = max(0.0, float(retry_base_delay))
        #: Real context window (tokens) of the loaded model; filled lazily from
        #: the server's ``/models`` response (``context_length``).
        #: ``MAGNITUDE_CTX_SIZE`` seeds it when the server is unreachable.
        self.context_limit: int | None = None
        seed = os.environ.get("MAGNITUDE_CTX_SIZE")
        if seed:
            try:
                seeded = int(seed)
                if seeded > 0:
                    self.context_limit = seeded
            except ValueError:
                pass

    def apply_profile(self, name: str, temperature: float, max_tokens: int) -> None:
        """Activate *name* with its sampling parameters in one step."""
        self._profile_name = name
        self.temperature = temperature
        self.max_tokens = max_tokens

    # ------------------------------------------------------------------
    # HTTP plumbing
    # ------------------------------------------------------------------

    def _label(self) -> None:
        label = (
            f"[model: {_http_model_id(self.model_name)} | provider=magnitude]"
        )
        if self._profile_name:
            label += f" profile={self._profile_name}"
        if label != self._last_label:
            print(f"  {label}", end="", flush=True)
            self._last_label = label

    def _headers(self, json_body: bool = True) -> dict[str, str]:
        headers: dict[str, str] = {}
        if json_body:
            headers["Content-Type"] = "application/json"
        return headers

    def _request(
        self, method: str, url: str, body: Any = None, timeout: float | None = None
    ) -> Any:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            url, data=data, headers=self._headers(body is not None), method=method
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else None

    async def _with_retry(self, factory: Callable[[], Any], *, label: str) -> Any:
        """Run *factory* with exponential backoff on transient failures.

        The factory performs a BLOCKING urllib call — it is dispatched to a
        worker thread so it never stalls the event loop.
        """
        last_error: BaseException | None = None
        for attempt in range(self._max_retries + 1):
            try:
                return await asyncio.to_thread(factory)
            except urllib.error.HTTPError as exc:
                if exc.code not in _TRANSIENT_HTTP_STATUSES:
                    raise
                last_error = exc
            except (TimeoutError, OSError) as exc:
                last_error = exc
            if attempt < self._max_retries:
                wait = self._retry_base_delay * (2**attempt)
                print(
                    f"  [retry {attempt + 1}/{self._max_retries}] {label}: "
                    f"{last_error}, waiting {wait:.0f}s...",
                    flush=True,
                )
                await asyncio.sleep(wait)
        assert last_error is not None
        raise last_error

    # ------------------------------------------------------------------
    # Chat (OpenAI-compatible, native tool calling)
    # ------------------------------------------------------------------

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        disable_thinking: bool = False,
    ) -> str:
        """Send a chat request to the Magnitude server.

        ``disable_thinking`` is accepted for protocol parity but ignored —
        Magnitude owns per-model reasoning, and the server reports the
        supported ``reasoning_effort`` values in its catalog instead of a
        portable client-side knob.
        """
        self._label()
        from .lmstudio import sanitize_message_roles

        # Cap max_tokens at the model's actual context window to avoid "max
        # length" errors.
        requested_tokens = max_tokens if max_tokens is not None else self.max_tokens
        ctx_limit = self._fetch_context_limit()
        effective_tokens = (
            requested_tokens if ctx_limit is None else min(requested_tokens, ctx_limit)
        )
        payload: dict[str, Any] = {
            "model": _http_model_id(self.model_name),
            "messages": sanitize_message_roles(messages),
            "temperature": self.temperature,
            "max_tokens": effective_tokens,
        }
        if tools:
            payload["tools"] = tools

        started = time.monotonic()
        try:
            result = await self._with_retry(
                lambda: self._request(
                    "POST",
                    f"{self.api_url}/chat/completions",
                    payload,
                    timeout=self._api_timeout,
                ),
                label="magnitude chat/completions",
            )
        except urllib.error.HTTPError as exc:
            detail = _read_http_error_detail(exc)
            # Some backends reject tool schemas; retry without them so a plain
            # chat still succeeds instead of failing the whole turn.
            if exc.code == 400 and tools and "tool" in detail.lower():
                payload.pop("tools", None)
                try:
                    result = await self._with_retry(
                        lambda: self._request(
                            "POST",
                            f"{self.api_url}/chat/completions",
                            payload,
                            timeout=self._api_timeout,
                        ),
                        label="magnitude chat/completions (no tools)",
                    )
                except urllib.error.HTTPError as exc2:
                    return _format_http_error(exc2.code, _read_http_error_detail(exc2))
                except (urllib.error.URLError, TimeoutError, OSError) as exc2:
                    return (
                        "[Error: magnitude API request failed (connection "
                        f"error): {exc2}]"
                    )
                except Exception as exc2:  # noqa: BLE001 - defensive per-turn
                    return f"[Error: magnitude API request failed: {exc2}]"
            else:
                return _format_http_error(exc.code, detail)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            # Transport-level failure — the "(connection error)" marker makes
            # is_connection_failure() fail over to the next provider.
            return f"[Error: magnitude API request failed (connection error): {exc}]"
        except Exception as exc:  # noqa: BLE001 - defensive per-turn
            return f"[Error: magnitude API request failed: {exc}]"

        latency_ms = (time.monotonic() - started) * 1000.0
        choices = result.get("choices") if isinstance(result, dict) else None
        if not choices:
            return "[Error: magnitude API returned no choices]"
        first = choices[0] if isinstance(choices, list) else choices
        message = first.get("message") or {}
        content_raw = message.get("content")
        reasoning_raw = (
            message.get("reasoning_content") or message.get("reasoning") or ""
        )

        tool_calls = message.get("tool_calls")
        usage = result.get("usage") if isinstance(result, dict) else None
        prompt_tokens = (
            int(usage.get("prompt_tokens") or 0) if isinstance(usage, dict) else 0
        )
        completion_tokens = (
            int(usage.get("completion_tokens") or 0) if isinstance(usage, dict) else 0
        )
        # Local inference is free — cost is 0.0 by definition (pricing has no
        # entry for the "magnitude" provider).
        self.last_response_metrics = ResponseMetrics(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            cost=estimate_cost(
                prompt_tokens, completion_tokens, self.model_name, "magnitude"
            ),
        )
        if tool_calls:
            return json.dumps({"content": content_raw, "tool_calls": tool_calls})
        content = _postprocess_content(str(content_raw or ""), str(reasoning_raw or ""))
        return content if content else "(no output)"

    async def chat_stream(self, messages: list[dict[str, Any]]) -> str:
        """No streaming support — return the full text response."""
        return await self.chat(messages)

    async def analyze_code(self, code: str) -> str:
        """Analyze code using the Magnitude model."""
        return await self.chat(
            [
                {
                    "role": "system",
                    "content": "Analyze the following code for bugs and improvements.",
                },
                {"role": "user", "content": code},
            ]
        )

    # ------------------------------------------------------------------
    # model command / health support
    # ------------------------------------------------------------------

    def _fetch_context_limit(self) -> int | None:
        """Learn the served model's context window from ``GET /models``.

        Cached on :attr:`context_limit` after the first successful read so a
        turn pays at most one extra round trip.  Never raises.
        """
        limit = self.context_length()
        return limit if limit is not None else self.context_limit

    def list_models(self) -> list[str]:
        """Live Magnitude catalog (GET /models), namespaced ``magnitude/<id>``.

        Returns ``[]`` on any failure so ``model list`` never crashes.
        """
        try:
            data = self._request(
                "GET", f"{self.api_url}/models", timeout=MODEL_REFRESH_TIMEOUT
            )
        except Exception:  # noqa: BLE001 - listing must never break a turn
            return []
        rows = data.get("data") if isinstance(data, dict) else None
        if not isinstance(rows, list):
            return []
        ids = [
            f"{_ROUTING_PREFIX}{row['id']}"
            for row in rows
            if isinstance(row, dict) and str(row.get("id") or "").strip()
        ]
        return sorted(ids)

    def health_check(self) -> tuple[bool, str]:
        """``(reachable, note)`` — used by preflight/diagnostics."""
        models = self.list_models()
        if models:
            return True, f"magnitude reachable at {self.api_url} ({len(models)} models)"
        # A reachable server with an empty catalog is a different problem from
        # an unreachable one; distinguish them with a bare probe.
        try:
            self._request(
                "GET", f"{self.api_url}/models", timeout=MODEL_REFRESH_TIMEOUT
            )
        except Exception as exc:  # noqa: BLE001
            return False, f"magnitude unreachable at {self.api_url}: {exc}"
        return False, f"magnitude at {self.api_url} returned no models"

    def context_length(self) -> int | None:
        """Context window for :attr:`model_name` from ``GET /models``.

        Matches the served entry by its bare id (the agent-side
        ``magnitude/`` prefix is not part of the server's id).  Falls back to
        :attr:`context_limit` when the server cannot be read.
        """
        bare = _http_model_id(self.model_name)
        try:
            data = self._request(
                "GET", f"{self.api_url}/models", timeout=MODEL_REFRESH_TIMEOUT
            )
        except Exception:  # noqa: BLE001 - never fail a turn on a probe
            return self.context_limit
        rows = data.get("data") if isinstance(data, dict) else None
        if not isinstance(rows, list):
            return self.context_limit
        for row in rows:
            if not isinstance(row, dict):
                continue
            if str(row.get("id") or "") != bare:
                continue
            limit = row.get("context_length")
            try:
                value = int(limit)
            except (TypeError, ValueError):
                break
            if value > 0:
                self.context_limit = value
                return value
            break
        # The model may be listed under a resolved alias: accept the first
        # entry's window rather than sending an uncapped request.
        for row in rows:
            if not isinstance(row, dict):
                continue
            try:
                value = int(row.get("context_length") or 0)
            except (TypeError, ValueError):
                continue
            if value > 0:
                self.context_limit = value
                return value
        return self.context_limit

    def warm_up(self) -> tuple[bool, str]:
        """Best-effort preload probe.

        A cold Magnitude load measured **113 s** before the first token, which
        burns a whole turn's budget when it happens mid-conversation.  This
        sends a one-token request so the load happens on the caller's schedule.
        Unlike the Lemonade/LM Studio probes there is no ``/load`` endpoint to
        call — the server loads on demand — so this is a real (tiny) inference
        call.  Never raises.
        """
        body = {
            "model": _http_model_id(self.model_name),
            "messages": [{"role": "user", "content": "ok"}],
            "max_tokens": 1,
            "temperature": 0.0,
        }
        try:
            self._request(
                "POST",
                f"{self.api_url}/chat/completions",
                body,
                timeout=MODEL_LOAD_TIMEOUT,
            )
        except Exception as exc:  # noqa: BLE001 - a probe must never raise
            return False, f"magnitude warm-up failed: {exc}"
        return True, "magnitude model warm"
