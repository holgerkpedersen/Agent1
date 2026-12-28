"""Per-provider model catalog fetchers for the ``model`` command.

Split out of :mod:`agent_core.commands.model_cmd` to keep that module under
the 100 KiB source limit.  Each method here asks one provider for its live
model list and namespaces the ids as ``<provider>/<id>``.  Every one returns
``[]`` on any failure, so listing a provider that is down never crashes.

They live on a mixin so ``ModelCommand`` keeps the same method surface
(``cmd._magnitude_catalog(agent)`` and friends) that the catalog collector in
:mod:`agent_core.commands.model_catalog` and the tests already call.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from agent_core.constants import (
    DEFAULT_LEMONADE_API_BASE,
    DEFAULT_LLAMA_BASE_URL,
    DEFAULT_MAGNITUDE_API_BASE,
    DEFAULT_OPENROUTER_API_BASE,
    DEFAULT_OPENROUTER_MODEL,
)

if TYPE_CHECKING:
    from agent import Agent


class CatalogFetchMixin:
    """Live per-provider catalogs, each id namespaced ``<provider>/<id>``."""

    def _llama_catalog(self, agent: "Agent") -> list[str]:
        """Return llama.cpp model ids (namespaced llama/<id>).

        Uses the agent's real LlamaProvider when it is active (so the
        list reflects what chat uses), otherwise a freshly built one from
        settings.llama_base_url.  Returns [] on any failure.
        """
        from agent_core.llm.llama_provider import LlamaProvider

        provider = getattr(getattr(agent, "llm", None), "_provider", None)
        if type(provider).__name__ == "LlamaProvider":
            try:
                return list(provider.list_models())
            except Exception:
                return []
        try:
            from agent_core.config import load_agent_settings

            s = load_agent_settings()
            return list(
                LlamaProvider(
                    api_url=getattr(s, "llama_base_url", DEFAULT_LLAMA_BASE_URL)
                ).list_models()
            )
        except Exception:
            return []

    def _openrouter_catalog(self, agent: "Agent", free_only: bool = True) -> list[str]:
        """Return OpenRouter model ids (namespaced openrouter/<id>).

        Uses the agent's real OpenRouterProvider when it is active (so the
        list reflects what chat uses), otherwise a freshly built one from
        settings.  Returns [] on any failure so listing never crashes.

        *free_only* defaults to True — the owner only uses the free tier, so
        `model list` shows free models only; `model openrouter --all` passes
        False to fetch the complete (paid + free) catalog.
        """
        from agent_core.llm.openrouter_provider import OpenRouterProvider

        provider = getattr(getattr(agent, "llm", None), "_provider", None)
        if type(provider).__name__ == "OpenRouterProvider":
            try:
                return list(provider.list_models(free_only=free_only))
            except Exception:
                return []
        try:
            from agent_core.config import load_agent_settings

            s = load_agent_settings()
            return list(
                OpenRouterProvider(
                    model_name=getattr(s, "openrouter_model", DEFAULT_OPENROUTER_MODEL),
                    api_url=getattr(
                        s, "openrouter_api_url", DEFAULT_OPENROUTER_API_BASE
                    ),
                    api_key=getattr(s, "openrouter_api_key", ""),
                ).list_models(free_only=free_only)
            )
        except Exception:
            return []

    def _lemonade_catalog(self, agent: "Agent") -> list[str]:
        """Return Lemonade/NPU model ids (namespaced ``lemonade/<id>``).

        Uses the agent's real LemonadeProvider when it is active (possibly
        wrapped in a FailoverProvider), otherwise a freshly built one from
        settings.  Returns ``[]`` on any failure so listing never crashes.
        """
        from agent_core.llm.lemonade_provider import LemonadeProvider

        provider = getattr(getattr(agent, "llm", None), "_provider", None)
        if type(provider).__name__ == "FailoverProvider":
            provider = next(
                (
                    p
                    for p in getattr(provider, "providers", [])
                    if type(p).__name__ == "LemonadeProvider"
                ),
                None,
            )
        if type(provider).__name__ == "LemonadeProvider":
            try:
                return list(provider.list_models())
            except Exception:
                return []
        try:
            from agent_core.config import load_agent_settings

            s = load_agent_settings()
            return list(
                LemonadeProvider(
                    api_url=getattr(s, "lemonade_api_url", DEFAULT_LEMONADE_API_BASE),
                ).list_models()
            )
        except Exception:
            return []

    def _magnitude_catalog(self, agent: "Agent") -> list[str]:
        """Return Magnitude model ids (namespaced ``magnitude/<id>``).

        Uses the agent's real MagnitudeProvider when it is active (possibly
        wrapped in a FailoverProvider), otherwise a freshly built one from
        settings.  Returns ``[]`` on any failure so listing never crashes.
        """
        from agent_core.llm.magnitude_provider import MagnitudeProvider

        provider = getattr(getattr(agent, "llm", None), "_provider", None)
        if type(provider).__name__ == "FailoverProvider":
            provider = next(
                (
                    p
                    for p in getattr(provider, "providers", [])
                    if type(p).__name__ == "MagnitudeProvider"
                ),
                None,
            )
        if type(provider).__name__ == "MagnitudeProvider":
            try:
                return list(provider.list_models())
            except Exception:
                return []
        try:
            from agent_core.config import load_agent_settings

            s = load_agent_settings()
            return list(
                MagnitudeProvider(
                    api_url=getattr(s, "magnitude_api_url", DEFAULT_MAGNITUDE_API_BASE),
                ).list_models()
            )
        except Exception:
            return []
