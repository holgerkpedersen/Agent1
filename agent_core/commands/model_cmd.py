"""Model command — list, switch, load, and unload LLM models via LM Studio API."""

from __future__ import annotations

import difflib
import re
import sys
from dataclasses import dataclass

from .base import Command, read_input
from .model_catalogs import CatalogFetchMixin
from agent_core.config import lmstudio_base_url, load_agent_settings
from agent_core.constants import (
    DEFAULT_LEMONADE_API_BASE,
    DEFAULT_LLAMA_BASE_URL,
    DEFAULT_MAGNITUDE_API_BASE,
    DEFAULT_OPENCODE_API_BASE,
    DEFAULT_OPENCODE_SERVER_URL,
    KNOWN_MODELS,
    persist_model_choice,
)
from agent_core.llm import lmstudio as _lms
from agent_core.llm import model_profiles as _profiles
from agent_core.llm.pricing import _is_free_tier

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agent import Agent


def _format_size(bytes_val: int) -> str:
    """Return a human-readable size string."""
    gb = bytes_val / (1024**3)
    if gb >= 1:
        return f"{gb:.1f} GB"
    mb = bytes_val / (1024**2)
    if mb >= 1:
        return f"{mb:.0f} MB"
    return f"{bytes_val} B"


def _fmt_money(value: float | None) -> str:
    """Format a USD-per-1M value, trimming trailing zeros (e.g. 0.5 not 0.50)."""
    if value is None:
        return "-"
    if value == 0:
        return "0"
    if value == int(value):
        return str(int(value))
    return f"{value:.4g}"


def _concrete_llama_provider(provider: Any) -> Any:
    """Return a concrete ``LlamaProvider`` from *provider*.

    ``build_provider`` may wrap the llama provider in a ``FailoverProvider``
    when several ``llm_providers`` are configured.  The llama-server
    reconciliation code needs the concrete ``LlamaProvider`` (it exposes
    ``api_url``); this unwraps a failover wrapper to find it, falling back to
    the original object if no llama provider is present.
    """
    if type(provider).__name__ == "LlamaProvider":
        return provider
    if type(provider).__name__ == "FailoverProvider":
        for wrapped in getattr(provider, "providers", []):
            if type(wrapped).__name__ == "LlamaProvider":
                return wrapped
    return provider


def _live_provider_name(agent: Any) -> str:
    """Provider actually serving the current model, when the Agent knows it."""
    getter = getattr(agent, "_session_provider_name", None)
    if not callable(getter):
        return ""
    try:
        name = getter()
    except Exception:
        return ""
    return name if isinstance(name, str) else ""


def _is_zen_model(model_name: str) -> bool:
    """True when *model_name* belongs to the keyless opencode-zen FREE tier.

    Uses the catalog's ``_zen_free_tier_prefixes`` (``opencode-zen/``,
    ``zen/``) so no concrete model name is hardcoded here.  The listing uses
    this to keep the free-tier block visible when the session is pinned to one
    of its ids, even though the block is hidden by default.
    """
    if not model_name:
        return False
    lowered = str(model_name).strip().lower()
    try:
        from agent_core.constants import _ZEN_TIER_PREFIXES

        return lowered.startswith(tuple(_ZEN_TIER_PREFIXES))
    except Exception:
        return lowered.startswith(("opencode-zen/", "zen/"))


@dataclass
class _PickerEntry:
    """One selectable row in the interactive ``/model`` picker."""

    number: int
    label: str
    provider: str
    value: str
    current: bool = False
    loaded: bool = False
    meta: Any = None


class ModelCommand(CatalogFetchMixin, Command):
    """Manage LLM models via the LM Studio REST API."""

    #: ``/model`` with no arguments shows a numbered picker, but ``_handle_bare``
    #: skips it when there is no TTY and just lists — so the dashboard can still
    #: run it.  Without this the source probe marks the command terminal-only.
    declared_needs_terminal_input = False

    #: One-line note about the keyless zen tier (e.g. quota exhausted), set by
    #: ``_zen_free_catalog`` and printed once below the [opencode-zen] block.
    _zen_note: str = ""

    @property
    def name(self) -> str:
        return "model"

    @property
    def help_text(self) -> str:
        return (
            "model [pick|list|load|unload|reload|provider|profile|jev|zen|"
            "reset-quota] - Show and pick LLM models / manage providers "
            "('model' alone = picker; jev = the dedicated Jev decision model; "
            "zen = also list the keyless opencode-zen free tier, hidden by "
            "default; reset-quota = clear a persisted free-tier quota block)"
        )

    async def execute(self, args: list[str], agent: "Agent") -> bool:
        sub = args[0].strip().lower() if args else ""
        rest = args[1:] if len(args) > 1 else []

        if not args:
            await self._handle_bare(agent)
            return True

        if sub in ("pick", "choose", "select"):
            await self._handle_bare(agent, force_interactive=True)
            return True

        if sub in ("list", "ls"):
            self._list_models(agent)
            return True

        if sub == "provider":
            await self._handle_provider(rest, agent)
            return True

        if sub in ("reset-quota", "reset_quota", "quota"):
            # `model reset-quota` — clear a persisted free-tier quota block.
            # The explicit escape hatch for a user who has since subscribed (or
            # whose cooldown should not be waited out). `model provider <name>`
            # and picking a model already clear it implicitly; this names it.
            self._handle_reset_quota(rest)
            return True

        if sub == "load":
            await self._load_model(rest, agent)
            return True

        if sub == "profile":
            await self._handle_profile(rest, agent)
            return True

        if sub == "unload":
            await self._unload_model(rest, agent)
            return True

        if sub == "reload":
            # Resolve what is actually loaded and sync
            self._sync_with_lmstudio(agent)
            return True

        if sub == "jev":
            # `model jev [<name>]` — show/set the DEDICATED Jev decision model.
            # It is independent of the selected chat model: jev / jev_decide /
            # speculate --judge jev always use it.
            await self._handle_jev(rest, agent)
            return True

        if sub == "openrouter":
            # `model openrouter [--all | --paid]` — list the OpenRouter catalog
            # (free tier by default; full paid+free catalog with --all/--paid).
            show_paid = any(a in ("--all", "--paid") for a in rest)
            self._list_models(
                agent, interactive=True, openrouter_free_only=not show_paid
            )
            return True

        if sub == "zen":
            # `model zen` — show the keyless opencode-zen FREE catalog.
            # Hidden from the default listing on purpose (the tier is gated to
            # the OpenCode app and its quota is account-wide), so this is the
            # explicit opt-in for a Go subscriber who still wants it.  Lists
            # only (no picker prompt), matching `model openrouter`, so piped /
            # non-TTY input can never block here.
            self._list_models(agent, interactive=True, show_zen=True)
            return True

        if sub in ("prices", "price"):
            # `model prices [--refresh]` — show cloud LLM prices (per 1M tokens).
            # Offline by default (24h cache TTL); --refresh forces a web fetch.
            force = any(a in ("--refresh", "-r") for a in rest)
            self._show_prices(agent, force=force)
            return True

        if sub.lstrip("-") in ("cheapest", "cheapest-cloud", "cheap"):
            # `model cheapest [--refresh]` — switch to the cheapest paid
            # opencode-go/<id> cloud model from the price table (this is the
            # answer to "why isn't the cheaper model selected?": the chain only
            # fails over on connectivity failure, it never re-picks by price).
            force = any(a in ("--refresh", "-r") for a in rest)
            await self._switch_to_cheapest(agent, force=force)
            return True

        # Subcommand not matched — treat as model name
        await self._switch_model(args, agent)
        return True

    # ------------------------------------------------------------------
    #  Internal helpers
    # ------------------------------------------------------------------

    def _fetch_models(self) -> tuple[list[dict[str, Any]], list[str]]:
        """Return (all_models, loaded_instance_ids) from the LM Studio API."""
        models = _lms.get_models_status()
        loaded_ids = [
            m["instance_id"] for m in models if m["loaded"] and m["instance_id"]
        ]
        return models, loaded_ids

    def _opencode_catalog(self, agent: "Agent") -> tuple[list[str], list[str], bool]:
        """Return (opencode-go ids, opencode-zen free ids, api_mode).

        The keyed opencode-go catalog uses the agent's real provider when it
        is one (same API-key resolution: OPENCODE_API_KEY / opencode's
        auth.json), or a freshly built provider from settings.  The keyless
        opencode-zen FREE catalog is fetched directly from ZEN_API_BASE and is
        always available without a key.
        """
        from agent_core.llm.opencode_provider import OpencodeProvider

        go_models: list[str] = []
        api_mode = False
        provider = getattr(getattr(agent, "llm", None), "_provider", None)
        # Only reuse the agent's provider for the GO catalog when it is itself
        # a go-mode provider.  A zen-mode provider (current model is e.g.
        # opencode-zen/hy3-free) would call list_models() against ZEN_API_BASE
        # and return opencode-zen/* ids, which must NOT appear under the
        # [opencode] header — that is what caused the duplicate listing.
        if (
            provider is not None
            and type(provider).__name__ == "OpencodeProvider"
            and not getattr(provider, "zen_mode", False)
        ):
            try:
                go_models = list(provider.list_models())
                api_mode = bool(getattr(provider, "api_mode", False))
            except Exception:
                go_models, api_mode = [], bool(getattr(provider, "api_mode", False))
        else:
            try:
                from agent_core.config import load_agent_settings

                s = load_agent_settings()
                # Force a go-mode provider (never zen) so the [opencode] block
                # always reflects the keyed opencode-go catalog, even when the
                # active model is a keyless opencode-zen free model.
                oc = OpencodeProvider(
                    model_name=s.opencode_model,
                    server_url=getattr(
                        s, "opencode_server_url", DEFAULT_OPENCODE_SERVER_URL
                    ),
                    password=getattr(s, "opencode_password", ""),
                    api_url=getattr(s, "opencode_api_url", DEFAULT_OPENCODE_API_BASE),
                    api_key=getattr(s, "opencode_api_key", ""),
                )
                go_models = list(oc.list_models())
                api_mode = bool(oc.api_mode)
            except Exception:
                go_models, api_mode = [], False

        # Keyless free tier — always reachable without a key.
        zen_models = self._zen_free_catalog()
        return go_models, zen_models, api_mode

    def _zen_free_catalog(self) -> list[str]:
        """Return the keyless opencode-zen FREE model ids (no API key needed).

        Fetched live from ZEN_API_BASE using the configurable
        ``settings.zen_free_default`` (or a generic zen-prefixed placeholder
        when settings fail).  Returns an empty list when the catalog is
        unreachable — no model names are hardcoded here.
        """
        # Reset first: a stale note from a previous call must never be shown
        # against a list that is not actually exhausted.
        self._zen_note = ""
        try:
            from agent_core.llm.opencode_provider import (
                OpencodeProvider,
                ZEN_PREFIXES,
            )
            from agent_core.config import load_agent_settings

            try:
                settings = load_agent_settings()
                zen_default = settings.zen_free_default
            except Exception:
                zen_default = ""
            prov = OpencodeProvider(
                zen_default or ZEN_PREFIXES[0] + "free",
                read_store=False,
            )
            live = list(prov.list_models())
            if live:
                # The provider records the exhausted state here (the list stays
                # free of annotations so every row remains selectable).
                self._zen_note = getattr(prov, "zen_catalog_note", "")
                return live
        except Exception:
            pass
        # No hardcoded fallback: surface nothing rather than assume a model
        # exists (the live catalog is the single source of truth).
        return []

    def _get_vram_display(self, models: list[dict[str, Any]]) -> str:
        """Build a one-line VRAM summary string."""
        loaded = [m for m in models if m["loaded"]]
        total_bytes = sum(m["size_bytes"] for m in loaded)
        if not loaded:
            return "VRAM: 0 GB — no models loaded"
        return f"VRAM: {_format_size(total_bytes)} — {len(loaded)} model(s) loaded"

    # ------------------------------------------------------------------
    #  List
    # ------------------------------------------------------------------


    async def _handle_bare(
        self, agent: "Agent", force_interactive: bool = False, show_zen: bool = False
    ) -> None:
        """``/model`` with no arguments — list, then let the user pick.

        Mirrors the opencode chat's ``/model`` UX: the catalog is printed and a
        numbered prompt accepts a selection.  Piped/Batch input (no TTY) skips
        the prompt and only lists, so non-interactive callers and tests never
        block waiting for stdin.  ``model pick`` forces the prompt.
        """
        interactive = force_interactive
        if not interactive:
            try:
                interactive = sys.stdin is not None and sys.stdin.isatty()
            except Exception:
                interactive = False

        if not interactive:
            self._list_models(agent, show_zen=show_zen)
            return

        self._list_models(agent, interactive=True, show_zen=show_zen)
        choice = await self._prompt_model_choice(agent, show_zen=show_zen)
        if choice:
            await self._switch_model([choice], agent)

    def _catalog_entries(
        self,
        agent: "Agent",
        openrouter_free_only: bool = True,
        show_zen: bool = False,
    ) -> list[_PickerEntry]:
        """Numbered rows for the FULL ``/model`` listing (all providers).

        The order matches ``_list_models`` exactly — opencode (go),
        opencode-zen (free), llama, openrouter, lemonade, magnitude,
        lmstudio — so a number printed in the listing is the same number the
        picker accepts and ``model <number>`` resolves against.  Numbers are
        1-based and global (not per-provider).
        """
        current = agent.llm.model_name
        entries: list[_PickerEntry] = []

        # ---- opencode (go tier) ----
        opencode_models, zen_models, _oc_api_mode = self._opencode_catalog(agent)
        for key in opencode_models:
            entries.append(
                _PickerEntry(
                    number=0,
                    label=str(key),
                    provider="opencode",
                    value=str(key),
                    current=str(key) == current,
                )
            )

        # ---- opencode-zen FREE tier ----
        # Hidden unless *show_zen*: the free tier is gated to the OpenCode app
        # and its quota is account-wide (see config.zen_free_default), so
        # offering it in the default picker sends the user into a dead end.
        # ``model zen`` brings it back for a Go subscriber who wants it.
        for key in zen_models if show_zen else ():
            entries.append(
                _PickerEntry(
                    number=0,
                    label=str(key),
                    provider="opencode-zen",
                    value=str(key),
                    current=str(key) == current,
                )
            )

        # ---- llama.cpp ----
        for key in self._llama_catalog(agent):
            entries.append(
                _PickerEntry(
                    number=0,
                    label=str(key),
                    provider="llama",
                    value=str(key),
                    current=str(key) == current,
                )
            )

        # ---- openrouter ----
        for key in self._openrouter_catalog(agent, free_only=openrouter_free_only):
            entries.append(
                _PickerEntry(
                    number=0,
                    label=str(key),
                    provider="openrouter",
                    value=str(key),
                    current=str(key) == current,
                )
            )

        # ---- lemonade (NPU) ----
        for key in self._lemonade_catalog(agent):
            entries.append(
                _PickerEntry(
                    number=0,
                    label=str(key),
                    provider="lemonade",
                    value=str(key),
                    current=str(key) == current,
                )
            )

        # ---- magnitude (local) ----
        for key in self._magnitude_catalog(agent):
            entries.append(
                _PickerEntry(
                    number=0,
                    label=str(key),
                    provider="magnitude",
                    value=str(key),
                    current=str(key) == current,
                )
            )

        # ---- lmstudio ----
        models, _loaded = self._fetch_models()
        for m in models:
            entries.append(
                _PickerEntry(
                    number=0,
                    label=str(m["display_name"]),
                    provider="lmstudio",
                    value=str(m["key"]),
                    current=str(m["key"]) == current,
                    loaded=bool(m["loaded"]),
                    meta=m,
                )
            )

        # Assign global 1-based numbers in listing order.
        for i, entry in enumerate(entries, 1):
            entry.number = i
        return entries

    async def _prompt_model_choice(
        self, agent: "Agent", show_zen: bool = False
    ) -> str | None:
        """Ask for a model number; return the query to hand to ``_switch_model``.

        Accepts a number from the shown listing (any provider), a bare name,
        or a ``provider/name`` key.  Empty input, ``q``/``quit``, EOF and Ctrl+C all
        cancel without switching anything (listing stays read-only).
        """
        entries = self._catalog_entries(agent, show_zen=show_zen)
        hint = "  Pick a model number"
        if entries:
            hint += f" (1-{entries[-1].number})"
        hint += ", or type a name / provider/name  [Enter=keep, q=cancel]: "

        answer = read_input(hint).strip()
        if not answer:
            print("  No change — keeping the current model.")
            return None
        if answer.lower() in ("q", "quit", "exit", "cancel"):
            print("  Cancelled — keeping the current model.")
            return None

        m = re.match(r"^(\d+)\.?$", answer)
        if not m:
            return answer

        idx = int(m.group(1))
        by_number = {e.number: e for e in entries}
        entry = by_number.get(idx)
        if entry is None:
            print(f"  No model number {idx} in the listing.")
            return None
        return entry.value

    def _list_models(
        self,
        agent: "Agent",
        interactive: bool = False,
        openrouter_free_only: bool = True,
        show_zen: bool = False,
    ) -> None:
        """Show available models per LLM provider (LM Studio + opencode).

        READ-ONLY by design (multi-shell safety): listing must never switch
        the session's model or persist a new choice — another ``agent.py``
        shell (or the LM Studio GUI) may have loaded something else, and
        silently adopting it hijacked the running session.  This session
        keeps its pinned model; ``LMStudioProvider`` auto-reloads it on
        demand when a request finds it missing from VRAM.  Adoption of what
        LM Studio currently has loaded is explicit: ``model reload`` or
        ``model <name>``.
        """
        current = agent.llm.model_name
        from agent_core.llm.provider import provider_for
        from agent_core.config import load_agent_settings

        active_provider = _live_provider_name(agent)
        if not active_provider:
            try:
                settings = load_agent_settings()
                from agent_core.constants import load_model_json

                persisted_provider = str(load_model_json().get("provider") or "")
                active_provider = provider_for(
                    current, settings.llm_provider, persisted_provider
                )
            except Exception:
                active_provider = "lmstudio"

        # ---- opencode provider models ----
        # Use the agent's REAL opencode provider when it is one, so `model
        # list` shows exactly the catalog chat is using (same API-key
        # resolution: OPENCODE_API_KEY / opencode's auth.json).  The old code
        # built a placeholder with an empty key, so api_mode was forced off
        # and the hosted catalog was unreachable — opencode models vanished
        # from the list and could not be selected by name.  The keyless
        # opencode-zen FREE tier is always fetched separately (no key).
        # Global 1-based numbers come from the SAME catalog the picker and
        # ``model <number>`` use, so a number printed here selects the same
        # model in every provider section (not just LM Studio).  The listing
        # order is fixed by _catalog_entries: opencode, opencode-zen, llama,
        # openrouter, lemonade, lmstudio.
        entries = self._catalog_entries(
            agent,
            openrouter_free_only=openrouter_free_only,
            show_zen=show_zen,
        )
        _num = {e.value: e.number for e in entries}

        def _row(value: str, tail: str = "") -> str:
            n = _num.get(str(value), 0)
            marker = " *" if str(value) == current else "  "
            return f"  {marker}{n:>3}. {value}{tail}"

        opencode_models, zen_models, oc_api_mode = self._opencode_catalog(agent)

        print(
            f"\n  Providers: lmstudio (active: "
            f"{'*' if active_provider == 'lmstudio' else ' '})  opencode (active: "
            f"{'*' if active_provider == 'opencode' else ' '})  llama (active: "
            f"{'*' if active_provider == 'llama' else ' '})  openrouter "
            f"(active: {'*' if active_provider == 'openrouter' else ' '})  "
            f"lemonade (active: {'*' if active_provider == 'lemonade' else ' '})  "
            f"magnitude (active: {'*' if active_provider == 'magnitude' else ' '})"
        )
        print("  Pick any number below with: model <number>")
        if opencode_models:
            print(f"  [opencode] {len(opencode_models)} model(s) — needs API key:\n")
            for key in opencode_models:
                print(_row(key))
        else:
            hint = (
                "'opencode serve --port 4096'"
                if not oc_api_mode
                else "set OPENCODE_API_KEY to reach the hosted opencode-go API"
            )
            print(f"  [opencode] unreachable — start {hint}")
            print("            (models appear once the connection works)\n")

        # ---- opencode-zen FREE tier (no API key required) ----
        # Hidden by default: the keyless tier is gated to the OpenCode app and
        # its quota is account-wide, so a model picked here is a dead end for
        # Agent1 (see the caveat on ``settings.zen_free_default``).  ``model
        # zen`` shows it again for a Go subscriber.  When the ACTIVE model is a
        # zen id the block stays visible, so the user can always see the row
        # they are pinned to.
        show_zen_block = show_zen or _is_zen_model(current)
        if show_zen_block and zen_models:
            print(f"\n  [opencode-zen] {len(zen_models)} FREE model(s) — no API key:\n")
            for key in zen_models:
                print(_row(key, "  (provider=opencode-zen, free)"))
            note = getattr(self, "_zen_note", "")
            if note:
                # Stated once, below the list: annotating a row would corrupt
                # the number-to-model mapping used by `model <number>`.
                print(f"            {note}")
            print(
                "            (free tier is gated to the OpenCode app — "
                "`model zen` toggles this block)"
            )
        elif show_zen_block:
            print("\n  [opencode-zen] free tier unreachable — check network\n")

        # ---- llama.cpp (llama-server) models ----
        llama_models = self._llama_catalog(agent)
        if llama_models:
            print(f"\n  [llama] {len(llama_models)} model(s) from llama.cpp:\n")
            for key in llama_models:
                print(_row(key, "  (provider=llama)"))
        else:
            try:
                from agent_core.config import load_agent_settings

                _lurl = load_agent_settings().llama_base_url
            except Exception:
                _lurl = DEFAULT_LLAMA_BASE_URL
            print(
                f"\n  [llama] llama.cpp server unreachable "
                f"at {_lurl} - start llama-server"
            )

        # ---- OpenRouter hosted gateway models (FREE tier by default) ----
        # The owner only uses OpenRouter's no-cost models, so `model list`
        # shows the free tier only.  `model openrouter --all` / `--paid` shows
        # the full (paid + free) catalog via _openrouter_catalog(free_only=False).
        openrouter_models = self._openrouter_catalog(
            agent, free_only=openrouter_free_only
        )
        if openrouter_models:
            suffix = " (free tier)" if openrouter_free_only else " (free + paid)"
            print(
                f"\n  [openrouter] {len(openrouter_models)} "
                f"model(s){suffix} — needs API key:\n"
            )
            for key in openrouter_models:
                print(_row(key, "  (provider=openrouter)"))
            if openrouter_free_only:
                print(
                    "            (show the full paid "
                    "catalog with: model openrouter --all)"
                )
        else:
            print(
                "\n  [openrouter] unreachable — set OPENROUTER_API_KEY / check network"
            )

        # ---- AMD Lemonade (NPU / iGPU) models ----
        lemonade_models = self._lemonade_catalog(agent)
        if lemonade_models:
            print(
                f"\n  [lemonade] {len(lemonade_models)} "
                f"model(s) — AMD XDNA NPU via Lemonade:\n"
            )
            for key in lemonade_models:
                print(_row(key, "  (provider=lemonade, NPU)"))
        else:
            try:
                from agent_core.config import load_agent_settings

                _leurl = load_agent_settings().lemonade_api_url
            except Exception:
                _leurl = DEFAULT_LEMONADE_API_BASE
            print(
                f"\n  [lemonade] NPU server unreachable at "
                f"{_leurl} - start it: 'lemonade run <model>'"
            )

        # ---- Magnitude (local) models ----
        # Printed after lemonade and before LM Studio so the terminal listing
        # matches the numbering of ``_catalog_entries`` (which already carries
        # a magnitude section): without this block the rows were numbered but
        # never shown, so magnitude models looked absent from `model list`
        # even though `model <number>` could select them.
        magnitude_models = self._magnitude_catalog(agent)
        if magnitude_models:
            print(
                f"\n  [magnitude] {len(magnitude_models)} "
                f"model(s) — Magnitude (local):\n"
            )
            for key in magnitude_models:
                print(_row(key, "  (provider=magnitude)"))
        else:
            try:
                from agent_core.config import load_agent_settings

                _mgurl = load_agent_settings().magnitude_api_url
            except Exception:
                _mgurl = DEFAULT_MAGNITUDE_API_BASE
            print(
                f"\n  [magnitude] local server unreachable at "
                f"{_mgurl} - start it: 'magnitude start'"
            )

        # ---- LM Studio models ----
        models, loaded_ids = self._fetch_models()

        if not models:
            print(
                f"  [lmstudio] LM Studio server not reachable at {lmstudio_base_url()}"
            )
            print("  [lmstudio] Developer tab > Start Server, or 'lms server start'")
            self._list_known_only(agent)
            return

        print(f"\n  [lmstudio] {self._get_vram_display(models)}\n")
        for m in models:
            key = m["key"]
            name = m["display_name"]
            params = m["params_string"] or "?"
            size = _format_size(m["size_bytes"]) if m["size_bytes"] else "?"
            loaded = m["loaded"]
            is_current = key == current

            markers = []
            if loaded:
                markers.append("loaded")
            if is_current:
                markers.append("current")

            marker_str = f"  [{', '.join(markers)}]" if markers else ""
            prefix = " *" if is_current else "  "
            n = _num.get(str(key), 0)
            print(
                f" {prefix}{n:>3}. {name:<40} {params:<10} "
                f"{size:<8}  [lmstudio]{marker_str}"
            )

        kinfo = KNOWN_MODELS.get(current, {})
        active_profile = agent.llm._provider._profile_name
        profile_info = f" | profile={active_profile}" if active_profile else ""
        print(f"\n  Current model: {current}{profile_info}  ({kinfo.get('desc', '')})")
        print(f"  {len(models)} models available from LM Studio API")

        # Advisory only — never switch or persist here (multi-shell safety).
        # A concurrent agent.py shell may have loaded another model; stealing
        # it (and overwriting model.json) broke the running session.  The
        # pinned model auto-reloads on demand at request time; adopting what
        # LM Studio has loaded is an explicit `model reload` / `model <name>`.
        if active_provider == "lmstudio":
            loaded_keys = [m["key"] for m in models if m["loaded"]]
            if loaded_keys and current not in loaded_keys:
                print(
                    f"\n  ⚠ {current} is not in VRAM right now "
                    f"(loaded: {', '.join(loaded_keys)})."
                )
                print(
                    f"  This session keeps {current} — it will be reloaded "
                    "automatically on the next request."
                )
                print(
                    "  To adopt a loaded model instead, run: "
                    f"model {loaded_keys[0]}   (or: model reload)"
                )
            elif not loaded_keys and current:
                print(
                    "\n  ⚠ No models loaded in LM Studio. This session stays "
                    f"pinned to: {current} (auto-reloads on next request)."
                )
        elif current:
            print(f"\n  [{active_provider}] {current} — no LM Studio sync needed.")

    def _show_prices(self, agent: "Agent", force: bool = False) -> None:
        """Show cloud LLM prices (per 1M tokens), optionally refreshing from web.

        Offline by default (24h cache TTL).  ``--refresh`` forces a web fetch
        from the opencode.ai docs price table (allowlisted host) with a DDG
        snippet fallback.  Local (LM Studio / llama) and opencode-zen FREE
        tiers are free (0.0) by definition and are not listed here.
        """
        from agent_core.llm import pricing

        table = pricing.fetch_cloud_prices(fetch=force, force=force)
        cloud = {
            k: v
            for k, v in table.items()
            if k.startswith("opencode-go/") and not _is_free_tier(k)
        }
        if not cloud:
            print("\n  No cloud prices available. Run `model prices --refresh`.")
            return

        print("\n  Cloud LLM prices (USD per 1M tokens)")
        print("  " + "-" * 72)
        print(f"  {'model':<34} {'in':>8} {'out':>8} {'cached_r':>9}  source")
        print("  " + "-" * 72)
        for key in sorted(cloud):
            e = cloud[key]
            p = e.get("prompt_per_1m")
            c = e.get("completion_per_1m")
            cr = e.get("cached_read_per_1m")
            src = e.get("source", "?")
            print(
                f"  {key:<34} {(_fmt_money(p)):>8} {(_fmt_money(c)):>8} "
                f"{(_fmt_money(cr) if cr is not None else '-'):>9}  {src}"
            )
        print()
        print(
            "  Local (LM Studio / llama) and opencode-zen "
            "FREE tiers are 0.0 by definition."
        )
        if not force:
            print("  Cached (≤24h). Re-fetch from the web with: model prices --refresh")

    async def _switch_to_cheapest(self, agent: "Agent", force: bool = False) -> None:
        """Switch to the cheapest paid ``opencode-go/<id>`` cloud model.

        This is the direct answer to "why isn't the cheaper model selected?":
        the failover chain only re-tries a *different* provider on connectivity
        failure — it never re-picks by price.  This command reads the price
        table (optionally refreshed from the web with ``--refresh``) and swaps
        the active model to the lowest blended-cost opencode-go model.
        """
        from agent_core.llm import pricing
        from agent_core.llm.provider import build_provider

        if force:
            pricing.fetch_cloud_prices(fetch=True, force=True)

        cheapest = pricing.cheapest_opencode_go_model()
        if not cheapest:
            print(
                "\n  No priced opencode-go model "
                "available. Run `model cheapest --refresh`."
            )
            return

        old = agent.llm.model_name
        if cheapest == old:
            print(f"  Already using the cheapest cloud model: {cheapest}")
            return

        settings = load_agent_settings()
        agent.llm._provider = build_provider(
            settings, cheapest, provider_override="opencode"
        )
        agent.llm.model_name = cheapest
        persist_model_choice(cheapest, provider="opencode")
        print(
            f"  Switched to cheapest cloud model: "
            f"{old} -> {cheapest}  (provider=opencode)"
        )
        e = pricing.load_prices().get(cheapest, {})
        p = e.get("prompt_per_1m")
        c = e.get("completion_per_1m")
        print(f"  Price (USD/1M): in={_fmt_money(p)} out={_fmt_money(c)}")

    def _list_known_only(self, agent: "Agent") -> None:
        """Fallback: show the catalog from model_catalog.json."""
        current = agent.llm.model_name
        for name, info in sorted(KNOWN_MODELS.items()):
            marker = " <- current" if name == current else ""
            print(f"    {name}{marker}\n      {info['desc']}")
        print()

    # ------------------------------------------------------------------
    #  Switch
    # ------------------------------------------------------------------

    async def _switch_model(self, args: list[str], agent: "Agent") -> None:
        """Switch the model — provider-aware.

        ``opencode-go/...`` names select the opencode provider directly;
        everything else goes through the LM Studio fuzzy match.

        An explicit ``--provider <lmstudio|opencode>`` (or ``-p <p>``) flag
        overrides the model-name-based routing, so e.g. ``model laguna-s-2.1
        --provider opencode`` routes a name that would normally be LM Studio
        to the opencode provider, and ``model opencode-zen/laguna-s-2.1-free
        --provider lmstudio`` does the reverse.  Without the flag, routing is
        unchanged (prefix-based + fuzzy match).
        """
        # A user picking a model is the documented escape hatch from a persisted
        # quota block (e.g. after subscribing): re-selecting a tier must be able
        # to probe it again, otherwise `quota_state.json` blocks it across
        # restarts with no way out.  Deliberately NOT in the automatic failover
        # path (`llm/provider.py` persists the model that answered) — that would
        # silently un-quarantine a dead tier on every successful failover.
        try:
            from agent_core.llm.quota_guard import reset_quota_guard

            reset_quota_guard()
        except Exception:  # noqa: BLE001 - never block a model switch
            pass

        args, provider_override = self._parse_provider_flag(args)
        if provider_override is not None:
            await self._switch_model_with_provider(args, agent, provider_override)
            return

        query = " ".join(args).strip()
        lowered = query.lower()

        # A bare number ("3" / "3.") selects the Nth row of the FULL
        # `model list` — any provider, not just LM Studio.  The catalog order
        # is identical to the listing, so the printed number and this lookup
        # agree.  An out-of-range number falls through to the name resolvers.
        _bare = re.match(r"^(\d+)\.?$", query)
        if _bare:
            _idx = int(_bare.group(1))
            _by_number = {e.number: e for e in self._catalog_entries(agent)}
            _picked = _by_number.get(_idx)
            if _picked is not None:
                query = _picked.value
                lowered = query.lower()

        if lowered.startswith("opencode-go/") or lowered.startswith("opencode/"):
            old = agent.llm.model_name
            if query == old:
                print(f"  Already using: {query}")
                return
            from agent_core.config import load_agent_settings
            from agent_core.llm.provider import build_provider

            settings = load_agent_settings()
            agent.llm._provider = build_provider(
                settings, query, provider_override="opencode"
            )
            agent.llm.model_name = query
            persist_model_choice(query, provider="opencode")
            print(f"  Switched: {old} -> {query}  (provider=opencode)")
            return

        # Keyless opencode-zen FREE tier (e.g. "opencode-zen/hy3-free",
        # "model nemotron-3.5-lightning-free").  No API key needed.
        if lowered.startswith("opencode-zen/") or lowered.startswith("zen/"):
            q = (
                query
                if lowered.startswith("opencode-zen/")
                else f"opencode-zen/{query}"
            )
            old = agent.llm.model_name
            if q == old:
                print(f"  Already using: {q}")
                return
            from agent_core.config import load_agent_settings
            from agent_core.llm.provider import build_provider

            settings = load_agent_settings()
            agent.llm._provider = build_provider(
                settings, q, provider_override="opencode"
            )
            agent.llm.model_name = q
            persist_model_choice(q, provider="opencode")
            print(f"  Switched: {old} -> {q}  (provider=opencode-zen, free)")
            return

        # llama.cpp (llama-server) models, e.g. "llama/qwen3.8-flash-next".
        if lowered.startswith("llama/"):
            old = agent.llm.model_name
            if query == old:
                print(f"  Already using: {query}")
                return
            from agent_core.config import load_agent_settings
            from agent_core.llm.provider import build_provider

            settings = load_agent_settings()
            provider = build_provider(settings, query, provider_override="llama")
            # Reconciliation needs the concrete LlamaProvider (it exposes
            # api_url); unwrap a possible FailoverProvider wrapper.
            llama_provider = _concrete_llama_provider(provider)
            # Make the server actually serve the requested model: if the
            # running llama-server is a router it dynamically loads it (and
            # unloads the old one); otherwise we relaunch the router with
            # --models-dir so local GGUFs resolve.  This is what lets `model
            # llama/Bonsai -p llama` use Bonsai directly instead of silently
            # falling back to whatever GGUF the pre-started server loaded.
            from agent_core.llm import llama_server

            ok, msg = llama_server.ensure_model_served(llama_provider.api_url, query)
            if not ok:
                print(f"  [llama] WARNING: could not ensure model served: {msg}")
            # Pin model_name to the id the server now serves so list/switch
            # and chat agree.  Falls back to the routing label if the server
            # is unreachable (chat self-heals on the first 400).
            resolved = self._resolve_llama_server_model(llama_provider, query)
            # Pin the concrete LlamaProvider (not a possible FailoverProvider
            # wrapper) so chat targets the llama-server directly.
            agent.llm._provider = llama_provider
            agent.llm.model_name = resolved
            persist_model_choice(resolved, provider="llama")
            if resolved != query:
                print(f"  Switched: {old} -> {resolved}  (provider=llama)")
                print(f"  llama-server now serves '{resolved}'.")
            else:
                print(f"  Switched: {old} -> {resolved}  (provider=llama)")
            return

        # Lemonade / AMD NPU models, e.g. "lemonade/qwen3.5-4b-FLM".
        # The model id is namespaced with "lemonade/" so provider routing /
        # persistence agree; the prefix is stripped at the HTTP boundary.
        if lowered.startswith("lemonade/"):
            old = agent.llm.model_name
            if query == old:
                print(f"  Already using: {query}")
                return
            from agent_core.config import load_agent_settings
            from agent_core.llm.provider import build_provider

            settings = load_agent_settings()
            agent.llm._provider = build_provider(
                settings, query, provider_override="lemonade"
            )
            agent.llm.model_name = query
            persist_model_choice(query, provider="lemonade")
            print(f"  Switched: {old} -> {query}  (provider=lemonade, NPU)")
            return

        # Magnitude local models, e.g. "magnitude/ggml-org/gemma-4-e4b-it".
        # The model id is namespaced with "magnitude/" so provider routing /
        # persistence agree; the prefix is stripped at the HTTP boundary.
        if lowered.startswith("magnitude/"):
            old = agent.llm.model_name
            if query == old:
                print(f"  Already using: {query}")
                return
            from agent_core.config import load_agent_settings
            from agent_core.llm.provider import build_provider

            settings = load_agent_settings()
            agent.llm._provider = build_provider(
                settings, query, provider_override="magnitude"
            )
            agent.llm.model_name = query
            persist_model_choice(query, provider="magnitude")
            print(f"  Switched: {old} -> {query}  (provider=magnitude)")
            return

        # OpenRouter hosted models, e.g. "openrouter/anthropic/claude-3.5-haiku".
        # The openrouter-go/ prefix is also accepted as an alias for openrouter/.
        if lowered.startswith("openrouter/") or lowered.startswith("openrouter-go/"):
            q = (
                query
                if lowered.startswith("openrouter/")
                else f"openrouter/{query[len('openrouter-go/') :]}"
            )
            old = agent.llm.model_name
            if q == old:
                print(f"  Already using: {q}")
                return
            from agent_core.config import load_agent_settings
            from agent_core.llm.provider import build_provider

            settings = load_agent_settings()
            agent.llm._provider = build_provider(
                settings, q, provider_override="openrouter"
            )
            agent.llm.model_name = q
            persist_model_choice(q, provider="openrouter")
            print(f"  Switched: {old} -> {q}  (provider=openrouter)")
            return

        models, loaded_ids = self._fetch_models()

        # Opencode catalog models (go tier + keyless zen free tier) are fetched
        # lazily — only needed if the query does NOT resolve to an LM Studio
        # model.  The opencode catalog uses the agent's real provider (with the
        # resolved API key), so it reflects what chat uses.
        #
        # Precedence for a bare query (no opencode-go/ or opencode-zen/ prefix):
        #   1. A leading number index ("8" / "8.") selects the Nth LM Studio
        #      model shown by `model list` — unambiguous, never hijacked by a
        #      catalog substring.
        #   2. A unique strong LM Studio match (exact / substring on key,
        #      display name, params).  This prevents "model 8. Laguna S 2.1 UD"
        #      or "model laguna" from being hijacked to an opencode-zen
        #      substring such as "opencode-zen/laguna-s-2.1-free".
        #   3. Fall back to the opencode catalogs (zen first, then go) so
        #      partial names like "nemotron-3.5-lightning-free" still resolve
        #      to opencode-zen — difflib fuzz is NOT allowed to hijack them to
        #      a similarly-named LM Studio model.
        #   4. As a last resort, difflib against LM Studio models.
        lmstudio_match = self._resolve_lmstudio(query, models)

        if lmstudio_match is None and not models:
            print("  LM Studio not reachable — trying catalog list.")
            await self._switch_known(query, agent)
            return

        if lmstudio_match:
            current = agent.llm.model_name
            if lmstudio_match == current:
                print(f"  Already using: {lmstudio_match}")
                return

            target = next((m for m in models if m["key"] == lmstudio_match), None)
            if target and not target["loaded"]:
                print(f"  Loading {lmstudio_match} ...")
                ok, msg = self._try_load_or_unload(lmstudio_match)
                if not ok:
                    print(f"  Could not load: {msg}")
                    return
                print(f"  {msg}")

            info = KNOWN_MODELS.get(lmstudio_match, {})
            old = agent.llm.model_name
            agent.llm.model_name = lmstudio_match
            persist_model_choice(lmstudio_match, provider="lmstudio")
            # Rebuild the provider: a previously selected opencode provider must
            # not keep receiving LM Studio models (it would 401 on the hosted
            # API).  Pass the override so chain defaults don't clobber the
            # user's explicit LM Studio selection.
            self._rebuild_provider(agent, lmstudio_match, provider_override="lmstudio")
            print(f"  Switched: {old} -> {lmstudio_match}  ({info.get('desc', '')})")
            return

        # No LM Studio match — try the opencode catalogs.
        opencode_models, zen_models, _ = self._opencode_catalog(agent)
        # The keyless free tier is checked first so "model nemotron-3.5-
        # lightning-free" resolves to opencode-zen, not a paid opencode-go
        # substring or an LM Studio model.
        zen_match = self._resolve_opencode_match(query, zen_models)
        if zen_match:
            old = agent.llm.model_name
            if zen_match == old:
                print(f"  Already using: {zen_match}")
                return
            from agent_core.config import load_agent_settings
            from agent_core.llm.provider import build_provider

            settings = load_agent_settings()
            agent.llm._provider = build_provider(
                settings, zen_match, provider_override="opencode"
            )
            agent.llm.model_name = zen_match
            persist_model_choice(zen_match, provider="opencode")
            print(f"  Switched: {old} -> {zen_match}  (provider=opencode-zen, free)")
            return
        oc_match = self._resolve_opencode_match(query, opencode_models)
        if oc_match:
            old = agent.llm.model_name
            if oc_match == old:
                print(f"  Already using: {oc_match}")
                return
            from agent_core.config import load_agent_settings
            from agent_core.llm.provider import build_provider

            settings = load_agent_settings()
            agent.llm._provider = build_provider(
                settings, oc_match, provider_override="opencode"
            )
            agent.llm.model_name = oc_match
            persist_model_choice(oc_match, provider="opencode")
            print(f"  Switched: {old} -> {oc_match}  (provider=opencode)")
            return

        # AMD Lemonade (NPU) models: a bare id like "qwen3.5-4b-FLM" resolves
        # against the live NPU catalog before falling back to difflib on LM
        # Studio names (the NPU server may be the only place that model exists).
        lemonade_models = self._lemonade_catalog(agent)
        le_match = self._resolve_lemonade_match(query, lemonade_models)
        if le_match:
            old = agent.llm.model_name
            if le_match == old:
                print(f"  Already using: {le_match}")
                return
            from agent_core.config import load_agent_settings
            from agent_core.llm.provider import build_provider

            settings = load_agent_settings()
            agent.llm._provider = build_provider(
                settings, le_match, provider_override="lemonade"
            )
            agent.llm.model_name = le_match
            persist_model_choice(le_match, provider="lemonade")
            print(f"  Switched: {old} -> {le_match}  (provider=lemonade, NPU)")
            return

        # Last resort: difflib against LM Studio models (no catalog match).
        lmstudio_fuzzy = self._resolve_lmstudio_fuzzy(query, models)
        if lmstudio_fuzzy:
            current = agent.llm.model_name
            if lmstudio_fuzzy == current:
                print(f"  Already using: {lmstudio_fuzzy}")
                return
            target = next((m for m in models if m["key"] == lmstudio_fuzzy), None)
            if target and not target["loaded"]:
                print(f"  Loading {lmstudio_fuzzy} ...")
                ok, msg = self._try_load_or_unload(lmstudio_fuzzy)
                if not ok:
                    print(f"  Could not load: {msg}")
                    return
                print(f"  {msg}")
            info = KNOWN_MODELS.get(lmstudio_fuzzy, {})
            old = agent.llm.model_name
            agent.llm.model_name = lmstudio_fuzzy
            persist_model_choice(lmstudio_fuzzy, provider="lmstudio")
            self._rebuild_provider(agent, lmstudio_fuzzy, provider_override="lmstudio")
            print(f"  Switched: {old} -> {lmstudio_fuzzy}  ({info.get('desc', '')})")
            return

        # No LM Studio match and no opencode match — nothing resolves.
        print(f"  No model matching '{query}'")
        self._list_models(agent)
        return

    def _parse_provider_flag(self, args: list[str]) -> tuple[list[str], str | None]:
        """Strip an optional ``--provider <p>`` / ``-p <p>`` flag from *args*.

        Returns ``(remaining_args, provider_override)`` where *provider_override*
        is ``"lmstudio"``, ``"opencode"``, ``"llama"`` or ``"openrouter"``
        (lower-cased) when present, else ``None``.  Validation of the value
        happens in the caller so we can print a friendly error.
        """
        remaining: list[str] = []
        override: str | None = None
        i = 0
        while i < len(args):
            token = args[i]
            if token in ("--provider", "-p"):
                if i + 1 < len(args):
                    override = args[i + 1].strip().lower()
                    i += 2
                    continue
                # Flag with no value — leave it in `remaining` so the caller
                # reports the missing value, and don't set an override.
                remaining.append(token)
                i += 1
                continue
            # Also accept the joined form ``--provider=opencode``.
            if token.startswith("--provider="):
                override = token.split("=", 1)[1].strip().lower()
                i += 1
                continue
            remaining.append(token)
            i += 1
        return remaining, override

    async def _switch_model_with_provider(
        self, args: list[str], agent: "Agent", provider: str
    ) -> None:
        """Switch model with an explicitly chosen provider.

        Bypasses the model-name prefix routing: the user said which provider
        to use, so we honor it instead of inferring from the name.  The model
        name is matched against the appropriate catalog (LM Studio API for
        ``lmstudio``, opencode catalogs for ``opencode``) and persisted with
        the explicit provider.
        """
        query = " ".join(args).strip()
        if not query:
            print(
                "  Specify a model name, e.g. `model "
                "<name> --provider <lmstudio|opencode>`."
            )
            return

        from agent_core.llm.provider import KNOWN_PROVIDERS

        if provider not in KNOWN_PROVIDERS:
            print(
                f"  Unknown provider '{provider}'. Options: "
                f"{', '.join(KNOWN_PROVIDERS)}."
            )
            return

        from agent_core.config import load_agent_settings
        from agent_core.llm.provider import build_provider

        settings = load_agent_settings()

        if provider == "openrouter":
            # Match against the live OpenRouter catalog (exact id, or a bare
            # vendor/model name that resolves to an openrouter/<id>).
            or_models = self._openrouter_catalog(agent)
            q = self._resolve_openrouter_match(query, or_models)
            if q is None:
                # Bare name — treat as an openrouter/<id> directly (OpenRouter
                # ids are already vendor/model).  Only do this when the query
                # does not contain a slash, so a typo'd vendor/model still
                # fails clearly instead of being force-namespaced.
                q = query if query.startswith("openrouter/") else f"openrouter/{query}"
            old = agent.llm.model_name
            if q == old:
                print(f"  Already using: {q}")
                return
            agent.llm._provider = build_provider(
                settings, q, provider_override="openrouter"
            )
            agent.llm.model_name = q
            persist_model_choice(q, provider="openrouter")
            print(f"  Switched: {old} -> {q}  (provider=openrouter)")
            return

        if provider == "opencode":
            # Match against the opencode catalogs (zen free first, then go).
            opencode_models, zen_models, _ = self._opencode_catalog(agent)
            zen_match = self._resolve_opencode_match(query, zen_models)
            if zen_match:
                old = agent.llm.model_name
                if zen_match == old:
                    print(f"  Already using: {zen_match}")
                    return
                agent.llm._provider = build_provider(
                    settings, zen_match, provider_override="opencode"
                )
                agent.llm.model_name = zen_match
                persist_model_choice(zen_match, provider="opencode")
                print(
                    f"  Switched: {old} -> {zen_match}  (provider=opencode-zen, free)"
                )
                return
            oc_match = self._resolve_opencode_match(query, opencode_models)
            if oc_match:
                old = agent.llm.model_name
                if oc_match == old:
                    print(f"  Already using: {oc_match}")
                    return
                agent.llm._provider = build_provider(
                    settings, oc_match, provider_override="opencode"
                )
                agent.llm.model_name = oc_match
                persist_model_choice(oc_match, provider="opencode")
                print(f"  Switched: {old} -> {oc_match}  (provider=opencode)")
                return
            # Bare name — treat as an opencode-go model id directly.
            q = query if query.startswith("opencode-go/") else f"opencode-go/{query}"
            old = agent.llm.model_name
            if q == old:
                print(f"  Already using: {q}")
                return
            agent.llm._provider = build_provider(
                settings, q, provider_override="opencode"
            )
            agent.llm.model_name = q
            persist_model_choice(q, provider="opencode")
            print(f"  Switched: {old} -> {q}  (provider=opencode)")
            return

        # provider == "llama" - build the llama.cpp provider directly.
        # No catalog match is needed: the model id is whatever the
        # llama-server serves (e.g. "llama/qwen3.8-flash-next").
        if provider == "llama":
            # Store the routing-prefixed id so model list / routing agree; the
            # provider strips the prefix at the HTTP boundary.
            name = query if query.startswith("llama/") else f"llama/{query}"
            old = agent.llm.model_name
            if name == old:
                print(f"  Already using: {name}")
                return
            provider = build_provider(settings, name, provider_override="llama")
            # Reconciliation needs the concrete LlamaProvider (it exposes
            # api_url); unwrap a possible FailoverProvider wrapper.
            llama_provider = _concrete_llama_provider(provider)
            # Make the server actually serve the requested model (router
            # load/unload, or relaunch with --models-dir), then pin model_name
            # to the id the server now serves.
            from agent_core.llm import llama_server

            ok, msg = llama_server.ensure_model_served(llama_provider.api_url, name)
            if not ok:
                print(f"  [llama] WARNING: could not ensure model served: {msg}")
            resolved = self._resolve_llama_server_model(llama_provider, name)
            # Pin the concrete LlamaProvider (not a possible FailoverProvider
            # wrapper) so chat targets the llama-server directly.
            agent.llm._provider = llama_provider
            agent.llm.model_name = resolved
            persist_model_choice(resolved, provider="llama")
            if resolved != name:
                print(f"  Switched: {old} -> {resolved}  (provider=llama)")
                print(f"  llama-server now serves '{resolved}'.")
            else:
                print(f"  Switched: {old} -> {resolved}  (provider=llama)")
            return

        # provider == "magnitude" — match against the live Magnitude catalog.
        if provider == "magnitude":
            mg_models = self._magnitude_catalog(agent)
            q = self._resolve_magnitude_match(query, mg_models)
            if q is None:
                # Bare name — treat as a magnitude/<id> directly when it does not
                # already carry the prefix (so a not-yet-listed model still works).
                q = query if query.startswith("magnitude/") else f"magnitude/{query}"
            old = agent.llm.model_name
            if q == old:
                print(f"  Already using: {q}")
                return
            agent.llm._provider = build_provider(
                settings, q, provider_override="magnitude"
            )
            agent.llm.model_name = q
            persist_model_choice(q, provider="magnitude")
            print(f"  Switched: {old} -> {q}  (provider=magnitude)")
            return

        # provider == "lemonade" — match against the live Lemonade (NPU) catalog.
        if provider == "lemonade":
            le_models = self._lemonade_catalog(agent)
            q = self._resolve_lemonade_match(query, le_models)
            if q is None:
                # Bare name — treat as a lemonade/<id> directly when it does not
                # already carry the prefix (so a not-yet-listed model still works).
                q = query if query.startswith("lemonade/") else f"lemonade/{query}"
            old = agent.llm.model_name
            if q == old:
                print(f"  Already using: {q}")
                return
            agent.llm._provider = build_provider(
                settings, q, provider_override="lemonade"
            )
            agent.llm.model_name = q
            persist_model_choice(q, provider="lemonade")
            print(f"  Switched: {old} -> {q}  (provider=lemonade, NPU)")
            return

        # provider == "lmstudio" — match against the LM Studio API.
        models, _ = self._fetch_models()
        if not models:
            print("  LM Studio not reachable — trying hardcoded list.")
            await self._switch_known(query, agent)
            return

        lmstudio_match = self._resolve_lmstudio(query, models)
        if lmstudio_match is None:
            lmstudio_match = self._resolve_lmstudio_fuzzy(query, models)
        if not lmstudio_match:
            print(f"  No LM Studio model matching '{query}'")
            self._list_models(agent)
            return

        current = agent.llm.model_name
        if lmstudio_match == current:
            print(f"  Already using: {lmstudio_match}")
            return

        target = next((m for m in models if m["key"] == lmstudio_match), None)
        if target and not target["loaded"]:
            print(f"  Loading {lmstudio_match} ...")
            ok, msg = self._try_load_or_unload(lmstudio_match)
            if not ok:
                print(f"  Could not load: {msg}")
                return
            print(f"  {msg}")

        info = KNOWN_MODELS.get(lmstudio_match, {})
        old = agent.llm.model_name
        agent.llm.model_name = lmstudio_match
        persist_model_choice(lmstudio_match, provider="lmstudio")
        self._rebuild_provider(agent, lmstudio_match, provider_override="lmstudio")
        print(f"  Switched: {old} -> {lmstudio_match}  ({info.get('desc', '')})")
        return

    def _rebuild_provider(
        self,
        agent: "Agent",
        model_name: str,
        provider_override: str | None = None,
    ) -> None:
        """Rebuild the agent's LLM provider for *model_name* (provider-aware).

        When *provider_override* is given it is forwarded to
        :func:`~agent_core.llm.provider.build_provider` so the user's explicit
        ``-p <provider>`` selection (or catalog-path routing) is preserved
        instead of being overwritten by chain defaults.
        """
        from agent_core.config import load_agent_settings
        from agent_core.llm.provider import build_provider

        agent.llm._provider = build_provider(
            load_agent_settings(),
            model_name,
            provider_override=provider_override,
        )

    def _resolve_llama_server_model(self, provider: Any, routing_label: str) -> str:
        """Resolve the llama-server's REAL served model id for a switch.

        The user types a routing label (e.g. ``llama/oss-20b``) but the
        llama-server was started with a specific ``--model`` and registered it
        under that exact id.  We ask the server (``GET /v1/models``) which id
        it serves and pin ``model_name`` to that, so the chat ``model`` field
        and ``model list`` agree with reality.  Returns *routing_label* if the
        server is unreachable (chat will lazily refresh on the first 400).
        """
        try:
            server_id = provider.refresh_server_model_id()
        except Exception:
            server_id = None
        if not server_id:
            return routing_label
        # Keep the routing prefix so provider routing / persistence agree.
        return f"llama/{server_id}" if not server_id.startswith("llama/") else server_id

    async def _handle_provider(self, args: list[str], agent: "Agent") -> None:
        """`model provider [lmstudio|opencode]` — show or switch the provider."""
        from agent_core.llm.provider import KNOWN_PROVIDERS

        if not args:
            from agent_core.config import load_agent_settings
            from agent_core.llm.provider import provider_for
            from agent_core.constants import load_model_json

            settings = load_agent_settings()
            persisted_provider = str(load_model_json().get("provider") or "")
            current = _live_provider_name(agent) or provider_for(
                agent.llm.model_name, settings.llm_provider, persisted_provider
            )
            print(f"  Provider: {current}  (model: {agent.llm.model_name})")
            print(f"  Persisted provider: {persisted_provider or '(auto)'}")
            print(f"  Providers: {' | '.join(KNOWN_PROVIDERS)}")
            print("  Switch: model provider <name>  |  model <name> -p <name>")
            return

        target = args[0].strip().lower()
        if target not in KNOWN_PROVIDERS:
            print(f"  Unknown provider '{target}'.")
            print(f"  Options: {', '.join(KNOWN_PROVIDERS)}")
            return

        from agent_core.constants import load_model_json, persist_model_choice
        from agent_core.config import load_agent_settings
        from agent_core.llm.provider import build_provider, provider_for

        # Same escape hatch as `model <name>`: an explicit provider switch is a
        # user decision to re-try a quarantined tier (see _switch_model).
        try:
            from agent_core.llm.quota_guard import reset_quota_guard

            reset_quota_guard()
        except Exception:  # noqa: BLE001 - never block a provider switch
            pass

        settings = load_agent_settings()
        from agent_core.constants import load_model_json

        persisted_provider = str(load_model_json().get("provider") or "")
        current = provider_for(
            agent.llm.model_name, settings.llm_provider, persisted_provider
        )
        if target == current:
            print(f"  Already on provider '{target}'.")
            return

        if target == "lemonade":
            le_models = self._lemonade_catalog(agent)
            model = (
                le_models[0]
                if le_models
                else (
                    f"lemonade/{settings.lemonade_model}"
                    if settings.lemonade_model
                    else ""
                )
            )
            if not model:
                print(
                    "  No Lemonade/NPU models available — start the server "
                    "(`lemonade run <model>`) or set AGENT_LEMONADE_MODEL."
                )
                return
        elif target == "magnitude":
            mg_models = self._magnitude_catalog(agent)
            model = (
                mg_models[0]
                if mg_models
                else (
                    f"magnitude/{settings.magnitude_model}"
                    if settings.magnitude_model
                    else ""
                )
            )
            if not model:
                print(
                    "  No Magnitude models available — start the server "
                    "(`magnitude status`) or set AGENT_MAGNITUDE_MODEL."
                )
                return
        elif target == "opencode":
            model = settings.opencode_model
        elif target == "openrouter":
            model = settings.openrouter_model
        else:
            from agent_core.constants import DEFAULT_MODEL

            persisted = load_model_json()
            model = str(persisted.get("model") or DEFAULT_MODEL)
            if model.startswith("opencode") or model.startswith("openrouter"):
                model = DEFAULT_MODEL

        agent.llm._provider = build_provider(settings, model, provider_override=target)
        agent.llm.model_name = model
        persist_model_choice(model, provider=target)
        print(f"  Provider switched: {current} -> {target}  (model: {model})")

    def _handle_reset_quota(self, rest: list[str]) -> None:
        """``model reset-quota [<tier>]`` — clear a persisted quota block.

        Picking a model or running ``model provider <name>`` already clears the
        block implicitly.  This names the escape hatch explicitly, so a user who
        has just subscribed (or who does not want to wait out a cooldown) can
        re-probe a quarantined tier without changing their selection.  Without
        it the only documented way out was ``reset()``, which no REPL verb
        called.
        """
        from agent_core.llm.opencode_provider import ZEN_QUOTA_TIER
        from agent_core.llm.quota_guard import quota_guard

        guard = quota_guard()
        tier = rest[0].strip().lower() if rest else None

        if tier is not None:
            was_blocked = guard.is_exhausted(tier)
            guard.reset(tier)
            if was_blocked:
                print(f"  Cleared the '{tier}' quota block.")
                print("  The next request will probe that tier again.")
            else:
                print(f"  '{tier}' was not blocked — nothing to clear.")
            return

        remaining = guard.remaining(ZEN_QUOTA_TIER)
        guard.reset()
        if remaining > 0:
            print(
                f"  Cleared the {ZEN_QUOTA_TIER} quota block "
                f"({remaining:.0f}s of cooldown left)."
            )
        else:
            print(f"  No {ZEN_QUOTA_TIER} quota block to clear.")
        print("  The next request will probe the tier again.")

    async def _handle_jev(self, rest: list[str], agent: "Agent") -> None:
        """``model jev [<name>]`` — show or set the dedicated Jev model.

        The Jev model is INDEPENDENT of the selected chat model: ``jev``,
        ``jev_decide`` and ``speculate --judge jev`` resolve it from
        ``AGENT_JEV_MODEL`` / model.json ``jev_model`` / the catalog, never
        from ``agent.llm``.  Setting it persists to model.json and .env so
        every future session auto-selects it.
        """
        from agent_core.config import load_agent_settings
        from agent_core.constants import persist_jev_model
        from agent_core.jev_engine import build_jev_engine

        if not rest:
            settings = load_agent_settings()
            try:
                engine = build_jev_engine(settings=settings)
            except Exception as exc:  # noqa: BLE001 - show the error, don't crash
                print(f"  Jev model: {settings.jev_model or '(none configured)'}")
                print(f"  Error building the Jev engine: {exc}")
                return
            provider = type(engine.provider).__name__
            print(f"  Jev model: {engine.model_name}  (provider={provider})")
            print("  Independent of the selected chat model.")
            if provider == "LMStudioProvider":
                from agent_core.llm.lmstudio import get_models_status

                status = get_models_status()
                if not status:
                    print("  Status: LM Studio unreachable.")
                else:
                    match = next(
                        (m for m in status if str(m.get("key")) == engine.model_name),
                        None,
                    )
                    if match is None:
                        print(
                            f"  Status: '{engine.model_name}' is NOT in LM Studio — "
                            "download/load it there."
                        )
                    elif match.get("loaded"):
                        print("  Status: loaded in LM Studio.")
                    else:
                        print(
                            "  Status: available in LM Studio "
                            "(auto-loads on first use)."
                        )
            print("  Set a different one with: model jev <name>")
            return

        name = " ".join(rest).strip().strip('"').strip("'")
        if not name:
            print("  Usage: model jev <model-name>")
            return
        try:
            engine = build_jev_engine(model_name=name)
        except Exception as exc:  # noqa: BLE001 - a bad name must not crash
            print(f"  Could not configure Jev model '{name}': {exc}")
            return
        persist_jev_model(name)
        print(
            f"  Jev model set: {engine.model_name} "
            f"(provider={type(engine.provider).__name__})"
        )
        print(
            "  Persisted to model.json + .env (AGENT_JEV_MODEL); it is used "
            "by jev / jev_decide / speculate --judge jev automatically."
        )
        if type(engine.provider).__name__ == "LMStudioProvider":
            from agent_core.llm.lmstudio import get_models_status

            status = get_models_status()
            if status and not any(
                str(m.get("key")) == engine.model_name for m in status
            ):
                print(
                    f"  Warning: '{engine.model_name}' is not in LM Studio — "
                    "download/load it there or the Jev calls will abstain."
                )

    async def _switch_known(self, query: str, agent: "Agent") -> None:
        """Fallback switch using hardcoded KNOWN_MODELS."""
        current = agent.llm.model_name
        if query == current:
            print(f"  Already using: {current}")
            return
        if query in KNOWN_MODELS:
            agent.llm.model_name = query
            self._persist_model(query)
            self._rebuild_provider(agent, query, provider_override="lmstudio")
            print(f"  Switched: {current} -> {query}")
            return
        sub_matches = [m for m in KNOWN_MODELS if query.lower() in m.lower()]
        if sub_matches:
            best = sub_matches[0]
            agent.llm.model_name = best
            self._persist_model(best)
            self._rebuild_provider(agent, best, provider_override="lmstudio")
            print(f"  Switched: {current} -> {best}")
            return
        close = difflib.get_close_matches(query, KNOWN_MODELS.keys(), n=1, cutoff=0.3)
        if close:
            agent.llm.model_name = close[0]
            self._persist_model(close[0])
            self._rebuild_provider(agent, close[0], provider_override="lmstudio")
            print(f"  Switched: {current} -> {close[0]}")
            return
        print(f"  No match for '{query}'")

    # ------------------------------------------------------------------
    #  Sync (reload)
    # ------------------------------------------------------------------

    def _sync_with_lmstudio(self, agent: "Agent") -> None:
        """Check what LM Studio has loaded and align agent's model_name.

        Only meaningful when the active provider is lmstudio: an opencode
        model never needs LM Studio loading, so sync must not replace the
        user's chosen model with the LM Studio-loaded one.
        """
        current = agent.llm.model_name
        active_provider = _live_provider_name(agent)
        if not active_provider:
            try:
                from agent_core.config import load_agent_settings
                from agent_core.constants import load_model_json
                from agent_core.llm.provider import provider_for

                settings = load_agent_settings()
                persisted_provider = str(load_model_json().get("provider") or "")
                active_provider = provider_for(
                    current, settings.llm_provider, persisted_provider
                )
            except Exception:
                active_provider = "lmstudio"
        if active_provider != "lmstudio":
            print(
                f"  {current} is an {active_provider} model — no LM Studio sync needed."
            )
            return

        models, loaded_ids = self._fetch_models()
        current = agent.llm.model_name

        if not models:
            print("  LM Studio not reachable.")
            return

        loaded = [m for m in models if m["loaded"]]
        if not loaded:
            print(f"  No models loaded in LM Studio. Agent is set to: {current}")
            return

        active = loaded[0]
        active_key = active["key"]

        if active_key == current:
            print(
                f"  Agent matches LM Studio: {current}  "
                f"({_format_size(active['size_bytes'])})"
            )
        else:
            print(f"  Agent: {current}  |  LM Studio has: {active_key}")
            print("  Syncing agent to match LM Studio...")
            agent.llm.model_name = active_key
            self._persist_model(active_key)
            self._rebuild_provider(agent, active_key, provider_override="lmstudio")
            print(f"  Done: {active_key}")

    def _persist_model(self, model_name: str) -> None:
        """Persist the active model choice to disk (LM Studio sync path)."""
        persist_model_choice(model_name, provider="lmstudio")

    # ------------------------------------------------------------------
    #  Load / Unload
    # ------------------------------------------------------------------

    def _unload_current_if_needed(
        self, models: list[dict[str, Any]], new_key: str
    ) -> None:
        """Unload currently loaded models to free VRAM before loading a new one."""
        loaded = [m for m in models if m["loaded"] and m["key"] != new_key]
        for m in loaded:
            ok, msg = _lms.unload_model(m["instance_id"])
            if ok:
                print(f"    Freed {_format_size(m['size_bytes'])} — {msg}")

    def _try_load_or_unload(self, model_key: str) -> tuple[bool, str]:
        """Try to load *model_key*.  If it fails with a space/memory error,
        unload current models and retry once.
        """
        ok, msg = _lms.load_model(model_key)
        if ok:
            return True, msg

        if any(
            kw in msg.lower()
            for kw in ("space", "memory", "vram", "failed to load", "allocation")
        ):
            models, _ = self._fetch_models()
            loaded = [m for m in models if m["loaded"] and m["key"] != model_key]
            if loaded:
                print(f"    Not enough VRAM — unloading {len(loaded)} model(s) first")
                self._unload_current_if_needed(models, model_key)
                return _lms.load_model(model_key)

        return False, msg

    async def _load_model(self, rest: list[str], agent: "Agent") -> None:
        """Load a model and switch to it.

        ``model load`` is the LM Studio loader, but a namespaced id belongs to a
        different provider (Lemonade/NPU, opencode, OpenRouter, llama.cpp) and
        must NOT be fuzzy-matched against the LM Studio catalog — that once
        loaded the unrelated ``qwen/qwen3.5-9b`` for
        ``model load lemonade/qwen3.5-4b-FLM``.  Delegating to
        :meth:`_switch_model` lets each provider own its loading (Lemonade
        auto-loads on first request; llama.cpp reconciles the server).
        """
        query = " ".join(rest).strip()
        if not query:
            print("  Usage: model load <name>")
            return

        lowered = query.lower()
        provider_prefixes = (
            "lemonade/",
            "opencode/",
            "opencode-go/",
            "opencode-zen/",
            "zen/",
            "openrouter/",
            "openrouter-go/",
            "llama/",
        )
        if any(lowered.startswith(p) for p in provider_prefixes):
            await self._switch_model([query], agent)
            return

        resolved = _lms.resolve_model_name(query)
        if not resolved:
            # Try hardcoded
            matches = difflib.get_close_matches(
                query, KNOWN_MODELS.keys(), n=1, cutoff=0.3
            )
            resolved = matches[0] if matches else query

        # Check if already loaded — skip API call if so
        models, loaded_ids = self._fetch_models()
        if not models:
            # LM Studio is unreachable — let the provider-aware resolver try the
            # other catalogs (opencode / Lemonade NPU) instead of "loading" a
            # phantom LM Studio model.
            await self._switch_model([query], agent)
            return
        loaded_keys = [m["key"] for m in models if m["loaded"]]
        if resolved in loaded_keys:
            print(f"  Already loaded: {resolved}")
            agent.llm.model_name = resolved
            self._persist_model(resolved)
            self._rebuild_provider(agent, resolved, provider_override="lmstudio")
            print(f"  Switched to: {resolved}")
            return

        print(f"  Loading: {resolved} ...")
        ok, msg = self._try_load_or_unload(resolved)
        if ok:
            print(f"  {msg}")
            # Auto-switch to the loaded model
            agent.llm.model_name = resolved
            self._persist_model(resolved)
            self._rebuild_provider(agent, resolved, provider_override="lmstudio")
            print(f"  Switched to: {resolved}")
        else:
            print(f"  Error: {msg}")

    async def _handle_profile(self, rest: list[str], agent: "Agent") -> None:
        """model profile [list|save|delete|name] — manage model profiles."""
        sub = rest[0].strip().lower() if rest else "list"
        args = rest[1:] if len(rest) > 1 else []

        if sub == "list":
            profiles = _profiles.list_profiles()
            if not profiles:
                print("  No profiles.")
                return
            current_profile = getattr(agent.llm, "_profile_name", None)
            print(f"\n  Profiles ({len(profiles)}):")
            for p in sorted(profiles, key=lambda x: x.name):
                marker = " *" if p.name == current_profile else "  "
                print(
                    f" {marker} {p.name:<20} temp={p.temperature} "
                    f" max_tok={p.max_tokens}  {p.description}"
                )
            print()
            return

        if sub == "save":
            name = args[0].strip().lower() if args else ""
            if not name:
                print(
                    "  Usage: model profile save <name> [--temp "
                    '0.3] [--max-tokens 8000] [--desc "text"]'
                )
                return
            model = agent.llm.model_name
            temp = 0.7
            max_tok = 50000
            desc = ""
            for i, a in enumerate(args):
                if a == "--temp" and i + 1 < len(args):
                    temp = float(args[i + 1])
                if a == "--max-tokens" and i + 1 < len(args):
                    max_tok = int(args[i + 1])
                if a == "--desc" and i + 1 < len(args):
                    desc = args[i + 1]
            profile = _profiles.ProfileMetadata(
                name=name,
                description=desc,
                model=model,
                temperature=temp,
                max_tokens=max_tok,
            )
            _profiles.save_profile(profile)
            print(f"  Saved: {name} (model={model}, temp={temp}, max_tok={max_tok})")
            return

        if sub == "delete":
            name = args[0].strip().lower() if args else ""
            if not name:
                print("  Usage: model profile delete <name>")
                return
            if _profiles.delete_profile(name):
                print(f"  Deleted: {name}")
            else:
                print(f"  Cannot delete built-in profile: {name}")
            return

        if sub == "use":
            name = args[0].strip().lower() if args else ""
            if not name:
                print("  Usage: model profile use <name>")
                return
            try:
                profile = _profiles.get_profile(name)
            except KeyError:
                print(f"  No profile: {name}")
                return
            agent.llm._profile_name = name
            # User pin (plan B2): suppresses the meta-policy profile
            # suggestion for the rest of the session.
            agent.llm._profile_pinned = True
            agent.llm._provider.apply_profile(
                name,
                profile.temperature,
                profile.max_tokens,
            )
            persist_model_choice(agent.llm.model_name)
            # Persist profile name in model.json
            from agent_core.constants import load_model_json, save_model_json

            data = load_model_json()
            data["profile"] = name
            save_model_json(data)
            print(f"  Profile active: {name} ({profile.description})")
            return

        # Default: show specific profile
        try:
            profile = _profiles.get_profile(sub)
            print(f"  {profile.name}: {profile.description}")
            print(
                f"    model={profile.model or '(any)'}  "
                f"temp={profile.temperature}  max_tok={profile.max_tokens}"
            )
        except KeyError:
            print(f"  No profile: {sub}")

    async def _unload_llama_model(self, rest: list[str], agent: "Agent") -> None:
        """Unload the current model from the llama-server process.

        llama-server loads exactly one model at startup (via ``--model`` on
        the command line) and has no per-model unload API.  The only way to
        unload is to shut the server down via ``POST /shutdown``.
        """
        provider = agent.llm._provider
        if provider is None or not hasattr(provider, "shutdown"):
            print("  Current llama provider has no shutdown method.")
            return

        query = " ".join(rest).strip()
        if query:
            print(f"  llama-server holds a single model; ignoring target '{query}'.")
        print(f"  Shutting down llama-server (unloading {agent.llm.model_name}) ...")
        ok, msg = provider.shutdown()
        print(f"  {msg}")

    async def _unload_model(self, rest: list[str], agent: "Agent") -> None:
        """Unload a model from LM Studio or llama-server, depending on provider."""
        from agent_core.llm.provider import provider_for
        from agent_core.constants import load_model_json

        settings = load_agent_settings()
        persisted_provider = str(load_model_json().get("provider") or "")
        current_provider = _live_provider_name(agent) or provider_for(
            agent.llm.model_name, settings.llm_provider, persisted_provider
        )

        # --- llama provider: shut down the llama-server process ---
        if current_provider == "llama":
            await self._unload_llama_model(rest, agent)
            return

        # --- LM Studio provider (default path) ---
        query = " ".join(rest).strip()
        models, loaded_ids = self._fetch_models()

        if not loaded_ids:
            print("  No models loaded in LM Studio.")
            return

        if not query or query in ("--all", "-a"):
            print(f"  Unloading all ({len(loaded_ids)} model(s)) ...")
            for lid in loaded_ids:
                ok, msg = _lms.unload_model(lid)
                print(f"    {msg}")
            return

        # Fuzzy-match against loaded instance IDs
        matches = difflib.get_close_matches(query, loaded_ids, n=1, cutoff=0.3)
        if not matches:
            sub = [lid for lid in loaded_ids if query.lower() in lid.lower()]
            if sub:
                matches = [sub[0]]
        if not matches:
            # Try matching model keys
            keys = [m["key"] for m in models if m["loaded"]]
            key_match = difflib.get_close_matches(query, keys, n=1, cutoff=0.3)
            if key_match:
                target = next((m for m in models if m["key"] == key_match[0]), None)
                if target and target["instance_id"]:
                    matches = [target["instance_id"]]

        if not matches:
            print(f"  No loaded model matching '{query}'")
            print(f"  Loaded: {', '.join(loaded_ids)}")
            return

        print(f"  Unloading: {matches[0]} ...")
        ok, msg = _lms.unload_model(matches[0])
        print(f"  {msg}")

    # ------------------------------------------------------------------
    #  Helpers
    # ------------------------------------------------------------------

    def _resolve_opencode_match(
        self, query: str, opencode_models: list[str]
    ) -> str | None:
        """Fuzzy-match *query* against the opencode model catalog.

        Mirrors the LM Studio fuzzy logic (exact, substring, then difflib) but
        against the opencode id list so partial names like
        ``nemotron-3.5-lightning-free`` resolve to ``opencode-go/...`` instead
        of being silently switched to an LM Studio model.
        """
        if not query or not opencode_models:
            return None
        qlo = query.lower()

        # Exact (also accept an unprefixed id, e.g. "deepseek-v4-flash")
        for m in opencode_models:
            if qlo == m.lower() or qlo == m.lower().split("/")[-1]:
                return str(m)
        # Substring on the full id
        sub = [m for m in opencode_models if qlo in m.lower()]
        if len(sub) == 1:
            return str(sub[0])
        # Substring on the unprefixed tail
        sub_tail = [m for m in opencode_models if qlo in m.lower().split("/")[-1]]
        if len(sub_tail) == 1:
            return str(sub_tail[0])
        # difflib on full ids
        matches = difflib.get_close_matches(query, opencode_models, n=1, cutoff=0.3)
        if matches:
            return str(matches[0])
        # difflib on unprefixed tails
        tails = [m.split("/")[-1] for m in opencode_models]
        matches = difflib.get_close_matches(query, tails, n=1, cutoff=0.3)
        if matches:
            for m in opencode_models:
                if m.split("/")[-1] == matches[0]:
                    return str(m)
        return None

    def _resolve_openrouter_match(
        self, query: str, openrouter_models: list[str]
    ) -> str | None:
        """Fuzzy-match *query* against the OpenRouter catalog.

        Same precedence as the opencode matcher (exact, substring, difflib)
        but against OpenRouter ids (e.g. ``openrouter/anthropic/claude-3.5-
        haiku``), so a partial name like ``claude-3.5`` resolves correctly.
        """
        if not query or not openrouter_models:
            return None
        qlo = query.lower()

        # Exact (also accept an unprefixed id, e.g. "anthropic/claude-3.5-haiku")
        for m in openrouter_models:
            if qlo == m.lower() or qlo == m.lower().split("/", 1)[-1]:
                return str(m)
        # Substring on the full id
        sub = [m for m in openrouter_models if qlo in m.lower()]
        if len(sub) == 1:
            return str(sub[0])
        # Substring on the unprefixed tail (after the openrouter/ prefix)
        sub_tail = [m for m in openrouter_models if qlo in m.lower().split("/", 1)[-1]]
        if len(sub_tail) == 1:
            return str(sub_tail[0])
        # difflib on full ids
        matches = difflib.get_close_matches(query, openrouter_models, n=1, cutoff=0.3)
        if matches:
            return str(matches[0])
        # difflib on unprefixed tails
        tails = [m.split("/", 1)[-1] for m in openrouter_models]
        matches = difflib.get_close_matches(query, tails, n=1, cutoff=0.3)
        if matches:
            for m in openrouter_models:
                if m.split("/", 1)[-1] == matches[0]:
                    return str(m)
        return None

    def _resolve_lemonade_match(
        self, query: str, lemonade_models: list[str]
    ) -> str | None:
        """Fuzzy-match *query* against the Lemonade (NPU) catalog.

        Same precedence as the opencode/openrouter matchers (exact, substring,
        difflib) but against ``lemonade/<id>`` names, so a bare NPU model name
        like ``qwen3.5-4b-FLM`` resolves to the namespaced id.
        """
        if not query or not lemonade_models:
            return None
        qlo = query.strip().lower()
        if qlo.startswith("lemonade/"):
            qlo = qlo[len("lemonade/") :]

        # Exact on the bare id
        for m in lemonade_models:
            if qlo == m.lower() or qlo == m.lower().split("/", 1)[-1]:
                return str(m)
        # Substring on the bare id
        sub = [m for m in lemonade_models if qlo in m.lower().split("/", 1)[-1]]
        if len(sub) == 1:
            return str(sub[0])
        # difflib on bare ids
        tails = [m.split("/", 1)[-1] for m in lemonade_models]
        matches = difflib.get_close_matches(query, tails, n=1, cutoff=0.3)
        if matches:
            for m in lemonade_models:
                if m.split("/", 1)[-1] == matches[0]:
                    return str(m)
        return None

    def _resolve_magnitude_match(
        self, query: str, magnitude_models: list[str]
    ) -> str | None:
        """Fuzzy-match *query* against the Magnitude catalog.

        Same precedence as the lemonade/openrouter matchers (exact, substring,
        difflib) but against ``magnitude/<id>`` names, so a bare Magnitude id
        resolves to the namespaced one.
        """
        if not query or not magnitude_models:
            return None
        qlo = query.strip().lower()
        if qlo.startswith("magnitude/"):
            qlo = qlo[len("magnitude/") :]

        # Exact on the bare id
        for m in magnitude_models:
            if qlo == m.lower() or qlo == m.lower().split("/", 1)[-1]:
                return str(m)
        # Substring on the bare id
        sub = [m for m in magnitude_models if qlo in m.lower().split("/", 1)[-1]]
        if len(sub) == 1:
            return str(sub[0])
        # difflib on bare ids
        tails = [m.split("/", 1)[-1] for m in magnitude_models]
        matches = difflib.get_close_matches(query, tails, n=1, cutoff=0.3)
        if matches:
            for m in magnitude_models:
                if m.split("/", 1)[-1] == matches[0]:
                    return str(m)
        return None

    def _resolve_match(self, query: str, models: list[dict[str, Any]]) -> str | None:
        """Fuzzy-match *query* against model keys and display names."""
        if not query:
            return None
        # Strong matches first (exact / substring on key, name, params).
        strong = self._resolve_match_strong(query, models)
        if strong:
            return strong

        # difflib on keys
        keys = [m["key"] for m in models]
        matches = difflib.get_close_matches(query, keys, n=1, cutoff=0.3)
        if matches:
            return str(matches[0])

        # difflib on display names
        names = [m["display_name"] for m in models]
        matches = difflib.get_close_matches(query, names, n=1, cutoff=0.3)
        if matches:
            for m in models:
                if m["display_name"] == matches[0]:
                    return str(m["key"])

        return None

    def _resolve_match_strong(
        self, query: str, models: list[dict[str, Any]]
    ) -> str | None:
        """Exact / substring match against LM Studio model keys, display names
        and params — no difflib fuzz.  Used to decide LM Studio precedence
        over the opencode catalogs without spurious fuzzy collisions."""
        if not query or not models:
            return None
        qlo = query.lower()

        # Search keys and display names (return the key)
        for m in models:
            if qlo == m["key"].lower() or qlo == m["display_name"].lower():
                return str(m["key"])

        # Substring match on keys
        sub_keys = [m for m in models if qlo in m["key"].lower()]
        if len(sub_keys) == 1:
            return str(sub_keys[0]["key"])

        # Substring match on display names
        sub_disp = [m for m in models if qlo in m["display_name"].lower()]
        if len(sub_disp) == 1:
            return str(sub_disp[0]["key"])

        # Substring match on params (e.g. "9b", "27b")
        sub_params = [
            m
            for m in models
            if m["params_string"] and qlo in m["params_string"].lower()
        ]
        if len(sub_params) == 1:
            return str(sub_params[0]["key"])

        return None

    def _resolve_lmstudio(self, query: str, models: list[dict[str, Any]]) -> str | None:
        """Resolve *query* to an LM Studio model key, or ``None``.

        A bare query has two kinds of LM Studio references:

        * A leading number index — ``8`` or ``8.`` — selects the Nth model in
          the ``model list`` output.  This is the unambiguous, position-based
          selector and is checked FIRST so that e.g.
          ``model 8. Laguna S 2.1 UD`` selects LM Studio item #8 rather than
          being hijacked by an opencode-zen substring match
          (``opencode-zen/laguna-s-2.1-free``).
        * Otherwise the query is matched (exact / substring only, no difflib)
          against LM Studio keys / display names / params.  Difflib fuzz is
          intentionally excluded here so a partial opencode name like
          ``nemotron-3.5-lightning-free`` is not hijacked to a similarly-named
          LM Studio model — it should resolve to the opencode catalog instead.

        Returns ``None`` when the query is not a strong LM Studio reference.
        """
        if not query or not models:
            return None

        stripped = query.strip()
        m = re.match(r"^(\d+)\.?\s*(.*)$", stripped)
        if m and not m.group(2).strip():
            # Bare number index: "8", "8.", " 8." — 1-based position in the
            # `model list` output.  An out-of-range bare number is not an LM
            # Studio reference.
            idx = int(m.group(1))
            if 1 <= idx <= len(models):
                return str(models[idx - 1]["key"])
            return None

        # Full-query strong match (exact / substring on key, display, params).
        # This catches "9b" (params), "laguna" (display name), etc. BEFORE the
        # number-stripping below, so a query like "9b" is never read as
        # "model #9".
        full = self._resolve_match_strong(query, models)
        if full:
            return full

        # Numbered reference: "8. Laguna S 2.1 UD" — the "8." is the listing
        # position, the remainder is the model name.  A numbered reference is
        # an LM Studio listing reference, so the remainder is matched only
        # against LM Studio models (never the opencode catalogs).
        if m:
            rest = m.group(2).strip()
            if rest:
                return self._resolve_match_strong(rest, models)

        return None

    def _resolve_lmstudio_fuzzy(
        self, query: str, models: list[dict[str, Any]]
    ) -> str | None:
        """Difflib-only fallback for LM Studio — used only when neither a strong
        LM Studio match nor an opencode catalog match was found."""
        if not query or not models:
            return None
        # difflib on keys
        keys = [m["key"] for m in models]
        matches = difflib.get_close_matches(query, keys, n=1, cutoff=0.3)
        if matches:
            return str(matches[0])
        # difflib on display names
        names = [m["display_name"] for m in models]
        matches = difflib.get_close_matches(query, names, n=1, cutoff=0.3)
        if matches:
            for m in models:
                if m["display_name"] == matches[0]:
                    return str(m["key"])
        return None
