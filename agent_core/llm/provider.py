"""LLM Provider Protocol - abstract interface for LLM backends."""

from __future__ import annotations
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

from agent_core.constants import (
    DEFAULT_LEMONADE_API_BASE,
    DEFAULT_MAGNITUDE_API_BASE,
    DEFAULT_LLAMA_BASE_URL,
    DEFAULT_OPENCODE_API_BASE,
    DEFAULT_OPENCODE_MODEL,
    DEFAULT_OPENCODE_SERVER_URL,
    DEFAULT_OPENROUTER_API_BASE,
    DEFAULT_OPENROUTER_MODEL,
    ROUTER,
)
from agent_core.config import _CHEAPEST_CLOUD_KEYWORD
from .pricing import cheapest_opencode_go_model, cost_per_token

logger = logging.getLogger(__name__)


#: Mapping from concrete provider class names to their routing type.
_PROVIDER_TYPE_BY_CLASS = {
    "LlamaProvider": "llama",
    "LMStudioProvider": "lmstudio",
    "OpencodeProvider": "opencode",
    "OpenRouterProvider": "openrouter",
    "LemonadeProvider": "lemonade",
    "MagnitudeProvider": "magnitude",
}

#: Every provider name the agent can route to.  One list, used by
#: :func:`provider_for` and :func:`build_provider`, so adding a provider does
#: not mean editing five hand-written tuples that can drift apart.
KNOWN_PROVIDERS: tuple[str, ...] = (
    "lmstudio",
    "opencode",
    "llama",
    "openrouter",
    "lemonade",
    "magnitude",
)


def _provider_type(provider: Any) -> str:
    """Best-effort routing type for *provider* (for cost lookups)."""
    return _PROVIDER_TYPE_BY_CLASS.get(type(provider).__name__, "")


def _provider_label(provider: Any) -> str:
    """Human-readable name for *provider*, for user-facing failover messages.

    Prefers the routing type (``"lmstudio"``, ``"opencode"``, ...), then a
    ``name`` attribute, then the de-cased class name — so a provider outside
    :data:`_PROVIDER_TYPE_BY_CLASS` (a test double, or a new provider class)
    still yields something the user can read instead of an empty string.
    """
    label = _provider_type(provider)
    if label:
        return label
    name = getattr(provider, "name", None)
    if isinstance(name, str) and name.strip():
        return name.strip()
    return type(provider).__name__


#: Providers whose ``chat_stream`` really prints tokens to the console as they
#: arrive.  The others implement it as a bare ``return await self.chat(...)``
#: (Opencode/OpenRouter/Lemonade) and print NOTHING.
_STREAMING_PROVIDER_CLASSES = frozenset({"LMStudioProvider", "LlamaProvider"})


def provider_supports_streaming(provider: Any) -> bool:
    """Return True when *provider*'s ``chat_stream`` really prints tokens.

    Callers use this to decide whether the text they got back has ALREADY
    appeared on the console.  Streaming is only a display optimisation, so on a
    provider whose ``chat_stream`` merely delegates to ``chat`` (printing
    nothing) treating the return value as "already shown" would make the caller
    skip its own print and show the user NO answer at all.

    A :class:`FailoverProvider` is judged by the provider that would actually
    serve the stream: its ``chat_stream`` delegates to the FIRST provider only
    (no failover), so that is the one whose capability matters.
    """
    providers = getattr(provider, "_providers", None)
    if providers:
        provider = providers[0]
    return type(provider).__name__ in _STREAMING_PROVIDER_CLASSES


@dataclass(frozen=True)
class ProviderResult:
    """What one transport call returned (the public completion contract).

    A fake/injected transport (e.g. agentic_bench's offline fakes) returns
    this from ``build_transport(agent).complete(prompt)``; the real ChatML
    transports return it too.  It carries everything a runner needs to
    score one turn — content, which model answered, latency and finish
    reason — so callers never touch provider internals.
    """

    content: str = ""
    model: str = ""
    provider: str = ""
    tools_used: int = 0
    latency_ms: float = 0.0
    context_window_used: float = 0.0
    finish_reason: str = "stop"


@dataclass(frozen=True)
class ResponseMetrics:
    """Per-call token/latency/cost accounting (plan ARCH item 14).

    Providers that expose usage data set ``provider.last_response_metrics``
    after every ``chat`` call so callers can report per-turn token/latency/
    cost without changing the ``chat`` return contract (which stays a str).
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cost: float = 0.0
    #: Time to first content token (ms).  0.0 when the transport does not
    #: stream (a non-streaming call has no first-token boundary to measure).
    ttft_ms: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def decode_tps(self) -> float:
        """Decode throughput (tokens/second) over the post-TTFT window.

        Standard TTFT-based TPS: completion tokens divided by the time spent
        actually generating (total latency minus time to first token).  Using
        the whole latency instead would fold prefill into the rate and make a
        fast decoder on a long prompt look slow.  Returns 0.0 when the
        transport did not stream, no completion tokens were reported, or the
        timings are degenerate — callers treat 0.0 as "not measured".
        """
        if self.completion_tokens <= 0 or self.ttft_ms <= 0.0:
            return 0.0
        decode_ms = self.latency_ms - self.ttft_ms
        if decode_ms <= 0.0:
            return 0.0
        return self.completion_tokens / (decode_ms / 1000.0)


class StreamClock:
    """Wall-clock helper for measuring TTFT and total time on a token stream.

    Streaming providers all need the same three numbers — when the request
    started, when the first content token arrived, and when the stream ended.
    Keeping that in one place means every transport reports TTFT/TPS the same
    way, instead of each one re-deriving it (and drifting).

    Usage::

        clock = StreamClock()
        clock.start()
        for chunk in stream:
            if first_content and not clock.has_first_token:
                clock.mark_first_token()
        metrics = clock.metrics(prompt_tokens=..., completion_tokens=...)
    """

    __slots__ = ("_started_at", "_first_token_at")

    def __init__(self) -> None:
        self._started_at: float | None = None
        self._first_token_at: float | None = None

    def start(self) -> None:
        """Start the clock — call immediately before the request is sent."""
        self._started_at = time.monotonic()
        self._first_token_at = None

    def mark_first_token(self) -> None:
        """Record the first content token.  Later calls are ignored, so a
        provider can call this on every delta without guarding."""
        if self._first_token_at is None and self._started_at is not None:
            self._first_token_at = time.monotonic()

    @property
    def has_first_token(self) -> bool:
        return self._first_token_at is not None

    @property
    def ttft_ms(self) -> float:
        if self._started_at is None or self._first_token_at is None:
            return 0.0
        return (self._first_token_at - self._started_at) * 1000.0

    @property
    def elapsed_ms(self) -> float:
        if self._started_at is None:
            return 0.0
        return (time.monotonic() - self._started_at) * 1000.0

    def metrics(
        self,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost: float = 0.0,
    ) -> ResponseMetrics:
        """Freeze the clock into a :class:`ResponseMetrics` snapshot."""
        return ResponseMetrics(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=self.elapsed_ms,
            cost=cost,
            ttft_ms=self.ttft_ms,
        )


#: Attribute name providers set with the last call's metrics.
LAST_METRICS_ATTR = "last_response_metrics"


def estimate_tokens_from_text(text: str) -> int:
    """Rough completion-token count for a server that reports no ``usage``.

    Streamed responses only carry token counts when the server honours
    ``stream_options.include_usage``; llama.cpp builds vary.  A ~4-chars-per-
    token estimate keeps TPS reporting available rather than degrading to 0,
    and it is explicitly an estimate — real usage always wins when present.
    """
    if not text:
        return 0
    return max(1, len(text) // 4)


def get_last_metrics(provider: Any) -> ResponseMetrics | None:
    """Return the provider's last-call metrics, or None when unsupported."""
    if provider is None:
        return None
    metrics = getattr(provider, LAST_METRICS_ATTR, None)
    return metrics if isinstance(metrics, ResponseMetrics) else None


def provider_for(
    model_name: str | None,
    provider_setting: str = "lmstudio",
    persisted_provider: str | None = None,
) -> str:
    """Provider selection (decisions #007/#009/#010).

    Priority: an explicit model prefix wins ("opencode-go/..." or "opencode/..."
    → opencode; known LM Studio prefixes → lmstudio); then the provider the
    user last persisted in model.json (``model`` command writes it) — this
    keeps LM Studio models on LM Studio even when AGENT_LLM_PROVIDER is
    opencode; finally the configured ``llm_provider`` setting; unknown values
    fall back to lmstudio.

    ROUTER keys are matched as substrings (not just prefixes) so that names
    like ``google/gemma-4-26b-a4b`` still route to LM Studio via the "gemma"
    entry instead of falling through to the persisted provider.
    """
    m = (model_name or "").lower()
    for prefix, provider in ROUTER.items():
        if prefix in m:
            return provider
    if persisted_provider in KNOWN_PROVIDERS:
        return persisted_provider
    # A chain entry may carry a per-entry model override ("opencode:model");
    # the provider part is everything before the first colon.
    provider_setting = provider_setting.split(":", 1)[0].strip()
    return provider_setting if provider_setting in KNOWN_PROVIDERS else "lmstudio"


def _split_entry(entry: str) -> tuple[str, str | None]:
    """Split a failover-chain entry into ``(provider, model_or_None)``.

    Supports an optional per-entry model override so the same provider can
    appear twice in different slots — e.g. ``opencode:opencode-go/
    deepseek-v4-flash`` (pinned cloud model) and a bare ``opencode`` entry
    (provider default) are BOTH the ``opencode`` provider.  The model
    is split on the FIRST colon only, so OpenRouter model ids that contain
    ``:free`` are not mangled.  Returns ``(provider, None)`` when no override
    is present.
    """
    entry = entry.strip()
    if ":" in entry:
        provider, _, model = entry.partition(":")
        return provider.strip(), model.strip() or None
    return entry, None


def _provider_part(entry: str) -> str:
    """Return just the provider name from a chain entry (drops any ``:model``)."""
    return entry.split(":", 1)[0].strip()


def _model_mode(model: str | None) -> str:
    """Return ``"zen"`` for free-tier model names, else ``"go"`` (keyed/other)."""
    from agent_core.constants import _ZEN_TIER_PREFIXES

    m = (model or "").lower()
    return "zen" if m.startswith(_ZEN_TIER_PREFIXES) else "go"


def _matches_slot(
    model_name: str,
    entry_provider: str,
    entry_override: str | None,
    persisted_provider: str,
) -> bool:
    """Whether the active *model_name* should drive this failover slot.

    True when the active model routes to the slot's provider, and — when the
    slot carries a per-entry override — when the active model is in the same
    tier (zen vs go) as that override.  This lets a user-selected zen model
    drive the zen slot while the go slot keeps its configured default, and
    vice versa, instead of the override blindly clobbering the selection.
    """
    if provider_for(model_name, entry_provider, persisted_provider) != entry_provider:
        return False
    if entry_override is None:
        return True
    return _model_mode(model_name) == _model_mode(entry_override)


def _effective_model(
    entry_provider: str,
    entry_override: str | None,
    model_name: str,
    persisted_provider: str,
) -> str | None:
    """Resolve the model a single failover slot should use.

    A per-entry override wins, except when the active model targets this slot
    *and* is the same tier (zen/go) as the override — then the active selection
    wins.  With no override, the active model is used when it routes here,
    otherwise the provider falls back to its own default (``None``).
    """
    if entry_override:
        if _matches_slot(
            model_name, entry_provider, entry_override, persisted_provider
        ):
            return model_name
        return entry_override
    if provider_for(model_name, entry_provider, persisted_provider) == entry_provider:
        return model_name
    return None


def build_provider(
    settings: Any,
    model_name: str,
    provider_override: str | None = None,
    *,
    single: bool = False,
) -> "LLMProvider":
    """Configured provider factory (decision #008/#013).

    Builds the concrete provider for the selected provider (LM Studio default,
    #009).  When :attr:`settings.llm_providers` lists more than one provider,
    builds each entry in order and wraps them in a :class:`FailoverProvider`
    so a connectivity loss on the active provider fails over to the next.

    When ``single=True`` the failover chain is IGNORED and exactly ONE concrete
    provider is built, pinned to *model_name* — the mode the Jev decision
    engine uses.  Jev must run on its dedicated small model; a failover chain
    would silently answer with the main/reasoning model when the small one is
    unreachable, which is exactly what Jev must never do.

    Each chain entry may carry a per-entry model override of the form
    ``provider:model`` (split on the first colon).  This lets the same
    provider appear twice with different pinned models — e.g. ``opencode:
    opencode-go/deepseek-v4-flash`` (primary cloud) followed by ``opencode:
    opencode-go/mimo-v2.5`` (alternate).  When an
    entry has no override, the active ``model_name`` is used only if it
    already targets that provider (so a chosen zen model drives the zen slot
    and a chosen go model drives the go slot); otherwise the provider falls
    back to its own configured default model.

    When *provider_override* is given (``"lmstudio"`` or ``"opencode"``) it
    takes precedence over the model-name prefix and the persisted provider —
    this is how the ``model <name> --provider <p>`` command lets the user
    explicitly choose which provider a model name routes to, instead of the
    provider being inferred purely from the model name.
    """
    from agent_core.constants import load_model_json

    persisted = load_model_json()
    persisted_provider = str(persisted.get("provider") or "")

    def _build_one(
        provider_name: str,
        entry_model: str | None,
        user_explicit: bool = False,
    ) -> "LLMProvider":
        # The model each slot actually uses.
        #
        # When the user explicitly chose this provider (via ``-p``), their
        # model always wins — chain per-entry defaults are only fallbacks for
        # slots the user did NOT explicitly select.
        eff: str | None
        if user_explicit:
            eff = model_name
        else:
            # Per-entry override wins, except when the active model targets
            # this slot *and* is the same tier (zen/go) as the override.
            eff = _effective_model(
                provider_name, entry_model, model_name, persisted_provider
            )

        if provider_name == "opencode":
            from .opencode_provider import OpencodeProvider

            opencode_model: str = str(
                eff or getattr(settings, "opencode_model", DEFAULT_OPENCODE_MODEL)
            )
            return OpencodeProvider(
                model_name=opencode_model,
                server_url=getattr(
                    settings, "opencode_server_url", DEFAULT_OPENCODE_SERVER_URL
                ),
                password=getattr(settings, "opencode_password", ""),
                api_url=getattr(
                    settings, "opencode_api_url", DEFAULT_OPENCODE_API_BASE
                ),
                api_key=getattr(settings, "opencode_api_key", ""),
            )
        # llama.cpp (llama-server) OpenAI-compatible provider.
        if provider_name == "llama":
            from .llama_provider import LlamaProvider

            return LlamaProvider(
                model_name=eff,
                api_url=getattr(settings, "llama_base_url", DEFAULT_LLAMA_BASE_URL),
            )

        # OpenRouter hosted gateway (OpenAI-compatible, native tool calling).
        if provider_name == "openrouter":
            from .openrouter_provider import OpenRouterProvider

            openrouter_model: str = str(
                eff or getattr(settings, "openrouter_model", DEFAULT_OPENROUTER_MODEL)
            )
            return OpenRouterProvider(
                model_name=openrouter_model,
                api_url=getattr(
                    settings, "openrouter_api_url", DEFAULT_OPENROUTER_API_BASE
                ),
                api_key=getattr(settings, "openrouter_api_key", ""),
            )

        # AMD Lemonade local server (OpenAI-compatible, NPU/iGPU backends).
        if provider_name == "lemonade":
            from .lemonade_provider import LemonadeProvider

            return LemonadeProvider(
                model_name=eff or getattr(settings, "lemonade_model", "") or None,
                api_url=getattr(
                    settings, "lemonade_api_url", DEFAULT_LEMONADE_API_BASE
                ),
            )

        # Magnitude local inference server (OpenAI-compatible, iGPU/unified
        # memory).  Model ids are namespaced ``magnitude/<id>``.
        if provider_name == "magnitude":
            from .magnitude_provider import MagnitudeProvider

            return MagnitudeProvider(
                model_name=eff or getattr(settings, "magnitude_model", "") or None,
                api_url=getattr(
                    settings, "magnitude_api_url", DEFAULT_MAGNITUDE_API_BASE
                ),
            )

        # Unknown entries fall back to LM Studio (the default provider).
        from .lmstudio import LMStudioProvider

        return LMStudioProvider(model_name=eff)

    chain = tuple(getattr(settings, "llm_providers", ()) or ())
    if not chain:
        chain = (getattr(settings, "llm_provider", "lmstudio"),)

    # The ``cheapest-cloud`` keyword resolves at build time to the cheapest
    # paid ``opencode-go/<id>`` model (see :func:`cheapest_opencode_go_model`),
    # so a chain entry like ``cheapest-cloud`` becomes
    # ``opencode:opencode-go/<cheapest>`` and flows through the normal opencode
    # slot logic below.  Without a priced cloud model it falls back to the
    # configured opencode default so the chain still builds.
    resolved_chain = []
    for entry in chain:
        if _provider_part(entry) == _CHEAPEST_CLOUD_KEYWORD:
            cheapest = cheapest_opencode_go_model()
            if cheapest:
                resolved_chain.append(f"opencode:{cheapest}")
            else:
                resolved_chain.append("opencode")
        else:
            resolved_chain.append(entry)
    chain = tuple(resolved_chain)

    # Single-provider mode: build ONE concrete provider pinned to *model_name*,
    # never a failover chain.  Used by the Jev engine, which must run on its
    # dedicated small model and must NOT drift to the main/reasoning model when
    # the small model is unreachable.
    if single:
        routed = (
            provider_override
            if provider_override in KNOWN_PROVIDERS
            else provider_for(model_name, chain[0], persisted_provider)
        )
        return _build_one(routed, None, user_explicit=True)

    # A single configured provider always yields the concrete provider —
    # routing (persisted/prefix/override) selects WHICH one, it never extends
    # the chain.  Only an explicit multi-provider chain builds a FailoverProvider.
    if len(chain) == 1:
        # An explicit override wins over prefix-based and persisted routing.
        if provider_override in KNOWN_PROVIDERS:
            return _build_one(provider_override, None, user_explicit=True)
        # No override: the model prefix / persisted provider still selects the
        # concrete provider (e.g. an opencode-go name routes to opencode even
        # when llm_provider defaults to lmstudio).
        routed = provider_for(model_name, chain[0], persisted_provider)
        return _build_one(routed, None)

    # Multi-provider failover.  The user's desired cloud-first / local-fallback
    # sequence is preserved, but the slot that carries the user's *explicit*
    # model selection is promoted to the front so it is tried first — the
    # configured chain defaults are only fallbacks for when the selected model
    # is unavailable or fails.  Without an explicit ``-p`` override the active
    # (persisted) model name still routes: a persisted llama/opencode/lmstudio
    # model keeps its slot first instead of the chain default sitting on top.
    #
    # ``explicit_entry`` names the exact chain entry (string) that is promoted
    # and must use the user's model directly; every other slot keeps its own
    # configured default via ``_effective_model``.  It is tracked by entry
    # (not just provider-name) so that a split opencode zen/go chain promotes
    # only the tier that matches the user's model.
    ordered_entries = list(chain)
    explicit_entry: str | None = None
    if provider_override in KNOWN_PROVIDERS:
        matching = [
            e for e in ordered_entries if _provider_part(e) == provider_override
        ]
        rest = [e for e in ordered_entries if _provider_part(e) != provider_override]
        if matching:
            # Keep the matching entry's existing override (e.g. "opencode:…").
            explicit_entry = matching[0]
            ordered_entries = [matching[0], *rest]
        else:
            explicit_entry = provider_override
            ordered_entries = [provider_override, *rest]
    else:
        # No explicit override: promote the chain entry that the active model
        # routes to (and whose tier, for a split opencode zen/go chain, matches
        # the model).  The matching slot becomes the primary and uses the
        # user's model directly.
        routed = provider_for(model_name, chain[0], persisted_provider)
        candidates = []
        for e in ordered_entries:
            if _provider_part(e) != routed:
                continue
            if _matches_slot(
                model_name,
                _provider_part(e),
                _split_entry(e)[1],
                persisted_provider,
            ):
                candidates.append(e)
        if candidates:
            explicit_entry = candidates[0]
            ordered_entries = [
                explicit_entry,
                *(e for e in ordered_entries if e is not explicit_entry),
            ]
        else:
            # The active model routes to a provider the chain does NOT list
            # (e.g. a lemonade/NPU model with a cloud-only chain).  The user's
            # model must be served by ITS OWN provider first, so add a synthetic
            # front entry; without this the chain silently answered with a
            # different provider (multillm ran opencode-go/deepseek instead of
            # the NPU).  The configured chain stays as the fallback order.
            explicit_entry = routed
            ordered_entries = [routed, *ordered_entries]

    providers = [
        _build_one(
            _provider_part(e),
            _split_entry(e)[1],
            user_explicit=(e == explicit_entry),
        )
        for e in ordered_entries
    ]
    return FailoverProvider(
        providers,
        model_name=model_name,
        strategy=getattr(settings, "failover_strategy", "ordered") or "ordered",
    )


# Transport/connectivity failure signals embedded in a provider's returned
# ``[Error: ...]`` string.  Both concrete providers swallow connection
# failures and return them as text instead of raising, so failover keys off
# these phrases rather than exception types.  Matching is case-insensitive.
_CONNECTION_FAILURE_RE = re.compile(
    r"\[Error:\s*(?:"
    r".*(?:unreachable|connection\s*(?:refused|reset|error)|connecterror|"
    r"timeout|timed out|urlerror|nameresolutionerror|failed to resolve|"
    r"getaddrinfo|urlopen error|winerror|http error 5\d\d|"
    r"server_error|engine protocol predict|"
    r"out of memory|bad allocation|failed to allocate|insufficient memory|"
    r"free model \S+ is currently unavailable|"
    r"openrouter free-tier model is rate-limited|"
    # Exhausted free-tier quota is ACCOUNT-wide and permanent for the tier, so
    # the next provider must answer instead of the turn dying on this one.  The
    # gateway reports it as a 429 whose body carries ``FreeUsageLimitError`` /
    # "Free usage limit reached" (opencode-zen, observed live 2026-11-27).
    r"free\s+usage\s+limit\s+reached|freeusagelimiterror|"
    r"quota\s+exhausted|insufficient\s+quota|"
    r"openrouter.*only available on agentic harnesses|"
    r"openrouter.*no endpoints found that support tool|"
    r"model\s+[^\"\]]*\bnot supported|"
    # A model whose LM Studio TOOL path crashes the engine must fail over to a
    # tool-capable one — never be answered with tools dropped (see
    # ``lmstudio._tool_unsupported_error``).
    r"cannot use tools in this setup)"
    r")",
    re.IGNORECASE,
)


def is_connection_failure(text: str) -> bool:
    """Return True if *text* looks like a transport-level connectivity error.

    Providers return ``[Error: ...]`` strings on failure (not exceptions),
    so the failover wrapper uses this to decide whether to try the next
    provider.  We only treat transport/5xx failures as failover-worthy —
    a 4xx/auth error is permanent and must NOT be retried against another
    provider.

    The whole response must BE an error string (it starts with ``[Error:``):
    the markers below are matched with :func:`re.search`, so without that
    anchor a SUCCESSFUL tool-call payload whose arguments mention ``[Error:`` /
    ``timeout`` (e.g. a model writing error-handling code) was misread as an
    outage and triggered a spurious failover to the next provider.
    """
    stripped = str(text).strip()
    if not stripped.startswith("[Error:"):
        return False
    return bool(_CONNECTION_FAILURE_RE.search(stripped))


def is_provider_error(text: str) -> bool:
    """Return True if *text* is a provider failure sentinel, not content.

    Providers RETURN their failures as bracketed strings instead of raising
    (``[Error: ...]`` from most transports, ``[LM Studio stream error: ...]``
    and ``[llama-server stream error: ...]`` from the streaming paths).  Any
    caller that would otherwise treat the response as the model's answer must
    reject these first — otherwise an outage is shown to the user as if it were
    an answer.

    Narrower than :func:`is_connection_failure`, which additionally asks
    whether the failure is worth RETRYING on another provider.  Here the only
    question is "is this content or a failure?", so permanent errors (4xx/auth)
    count too.  Anchored at the start of the response so a successful answer
    that merely *mentions* ``[Error:`` (e.g. code being written about error
    handling) is not misread as a failure.
    """
    stripped = str(text).strip()
    return stripped.startswith(("[Error:", "[LM Studio", "[llama-server"))


class FailoverProvider:
    """Wrap an ordered list of providers with connectivity failover (#013).

    Implements the :class:`LLMProvider` protocol by trying each wrapped
    provider in order for :meth:`chat`.  When a provider returns a
    transport-level failure (see :func:`is_connection_failure`), the next
    provider is tried.  The first non-failure result wins.  If every provider
    fails, the last error text is returned (the agent degrades gracefully
    rather than crashing — callers already handle ``[Error: ...]`` strings).

    ``chat_stream`` and ``analyze_code`` delegate to the FIRST provider only:
    streaming and one-shot analysis don't benefit from failover and this keeps
    their behavior identical to a single provider.
    """

    def __init__(
        self,
        providers: list["LLMProvider"],
        model_name: str,
        strategy: str = "ordered",
    ) -> None:
        if not providers:
            raise ValueError("FailoverProvider requires at least one provider")
        if strategy not in ("ordered", "cheapest"):
            raise ValueError(f"unknown failover strategy: {strategy!r}")
        self._strategy = strategy
        self._providers = list(providers)
        # For the "cheapest" strategy, pre-order the chain by ascending
        # per-token cost; the user's configured order is still the tie-break.
        # Each provider is priced by its OWN model id (providers in a chain
        # often serve different models), falling back to the failover's
        # model_name when a wrapped provider has none.
        if strategy == "cheapest":
            self._providers = sorted(
                self._providers,
                key=lambda p: cost_per_token(
                    getattr(p, "model_name", model_name), _provider_type(p)
                ),
            )
        self.model_name = model_name
        self.temperature = providers[0].temperature
        self.max_tokens = providers[0].max_tokens
        self._profile_name: str | None = getattr(providers[0], "_profile_name", None)
        #: Metrics of whichever provider actually answered (for reporting).
        self.last_response_metrics: ResponseMetrics | None = None
        self.last_reasoning_content: str = ""
        #: Set whenever a failover ACTUALLY happened — a non-first provider
        #: answered after earlier ones were unreachable.  The agent reads this
        #: to tell the user which model answered; a log-only warning is
        #: invisible in the REPL.  Cleared per turn by
        #: :meth:`reset_failover_notice` so a stale record never re-reports.
        self.last_failover: dict[str, Any] | None = None
        #: Providers that failed during the CURRENT chat() call, in order —
        #: drained into ``last_failover`` when a later provider answers.
        self._failures: list[tuple[Any, str]] = []

    @property
    def providers(self) -> list["LLMProvider"]:
        return self._providers

    def reset_failover_notice(self) -> None:
        """Drop any pending failover notice (called once per turn)."""
        self.last_failover = None

    def apply_profile(
        self,
        name: str,
        temperature: float,
        max_tokens: int,
    ) -> None:
        """Activate *name* on every wrapped provider (profile is global)."""
        self._profile_name = name
        self.temperature = temperature
        self.max_tokens = max_tokens
        for provider in self._providers:
            provider.apply_profile(name, temperature, max_tokens)

    async def chat(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        disable_thinking: bool = False,
    ) -> str:
        last_error: str | None = None
        self._failures = []
        for index, provider in enumerate(self._providers):
            try:
                result = await provider.chat(
                    messages,
                    tools=tools,
                    max_tokens=max_tokens,
                    disable_thinking=disable_thinking,
                )
            except Exception as exc:  # noqa: BLE001 - failover on any raise too
                result = f"[Error: {exc}]"
            if not is_connection_failure(result):
                self.last_response_metrics = getattr(
                    provider, "last_response_metrics", None
                )
                self.last_reasoning_content = getattr(
                    provider, "last_reasoning_content", ""
                ) or ""
                if index != 0:
                    logger.warning(
                        "LLM failover: provider %d/%d answered after %d failed",
                        index + 1,
                        len(self._providers),
                        index,
                    )
                    # Record WHAT failed over so the agent can surface it in
                    # the chat (a logger warning is invisible in the REPL).
                    # Best-effort: never let reporting break the answer.
                    try:
                        self.last_failover = {
                            "answered_index": index,
                            "answered_provider": _provider_label(provider),
                            "answered_model": getattr(provider, "model_name", None),
                            "attempted": [
                                {
                                    "provider": _provider_label(p),
                                    "model": getattr(p, "model_name", None),
                                    "error": err,
                                }
                                for p, err in self._failures
                            ],
                        }
                    except Exception:  # noqa: BLE001 - reporting must not break chat
                        logger.debug("failover notice capture failed", exc_info=True)
                    self._failures = []
                    # Persist the working model so subsequent turns start
                    # with the provider that actually answered, instead of
                    # re-promoting the broken one every turn.
                    working_model = getattr(provider, "model_name", None)
                    if working_model:
                        self.model_name = working_model
                        try:
                            from agent_core.constants import persist_model_choice

                            persist_model_choice(
                                working_model,
                                provider=provider_for(working_model, "lmstudio"),
                            )
                        except Exception:
                            pass
                return result
            last_error = result
            self._failures.append((provider, result))
            logger.warning(
                "LLM provider %d/%d unreachable (%s); failing over to next",
                index + 1,
                len(self._providers),
                result,
            )
        # All providers failed — return the last error text so callers treat
        # it exactly like a normal provider failure.
        return (
            last_error
            if last_error is not None
            else "[Error: all LLM providers failed]"
        )

    async def chat_stream(self, messages: list[dict[str, str]]) -> str:
        return await self._providers[0].chat_stream(messages)

    async def analyze_code(self, code: str) -> str:
        return await self._providers[0].analyze_code(code)


class LLMProvider(Protocol):
    """Abstract interface for LLM providers.

    This protocol defines the contract that all LLM providers must implement.
    It enables dependency inversion - Agent depends on this abstraction,
    not on concrete LMStudio implementation.

    Metrics contract: providers with usage data additionally expose
    ``last_response_metrics: ResponseMetrics | None`` after each ``chat``
    (see :func:`get_last_metrics`) — the return type itself stays ``str`` so
    every existing caller keeps working.

    Profile contract: callers never assign provider attributes directly —
    they call :meth:`apply_profile` (implemented by both concrete providers),
    which updates the profile name plus temperature/max-tokens atomically.
    """

    model_name: str
    _profile_name: str | None
    temperature: float
    max_tokens: int

    def apply_profile(
        self,
        name: str,
        temperature: float,
        max_tokens: int,
    ) -> None:
        """Activate *name* with its sampling parameters (see class docstring)."""
        ...

    async def chat(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        disable_thinking: bool = False,
    ) -> str:
        """Send chat request to LLM.

        Args:
            messages: List of message dicts with 'role' and 'content'
            tools: Optional list of OpenAI-format tool schemas
            max_tokens: Optional output token cap for this call
            disable_thinking: If True, send thinking: disabled (reasoning
                models otherwise burn the output budget on reasoning and
                return empty content)

        Returns:
            LLM response text, or JSON string if tools present and tool_calls returned
        """
        ...

    async def chat_stream(self, messages: list[dict[str, str]]) -> str:
        """Chat with real-time token streaming to console.

        Args:
            messages: List of message dicts

        Returns:
            Complete response text
        """
        ...

    async def analyze_code(self, code: str) -> str:
        """Analyze code and return feedback.

        Args:
            code: Source code to analyze

        Returns:
            Analysis text with bugs, improvements, suggestions
        """
        ...
