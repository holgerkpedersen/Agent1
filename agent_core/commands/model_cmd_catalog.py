"""Per-provider model listing printer for ``model list``.

Split out of :mod:`agent_core.commands.model_cmd` to keep that module under
the 100 KiB source limit.  ``ModelCommand._list_models`` remains the public
entry point; this module owns the provider-row rendering.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agent import Agent


def print_model_listing(
    command: Any,
    agent: "Agent",
    *,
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
    from agent_core.llm.provider import provider_for
    from agent_core.config import load_agent_settings
    from agent_core.constants import (
        DEFAULT_LEMONADE_API_BASE,
        DEFAULT_LLAMA_BASE_URL,
        DEFAULT_MAGNITUDE_API_BASE,
        KNOWN_MODELS,
    )
    from agent_core.config import lmstudio_base_url
    from .model_cmd import _format_size, _is_zen_model, _live_provider_name

    current = agent.llm.model_name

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
    entries = command._catalog_entries(
        agent,
        openrouter_free_only=openrouter_free_only,
        show_zen=show_zen,
    )
    _num = {e.value: e.number for e in entries}

    def _row(value: str, tail: str = "") -> str:
        n = _num.get(str(value), 0)
        marker = " *" if str(value) == current else "  "
        return f"  {marker}{n:>3}. {value}{tail}"

    opencode_models, zen_models, oc_api_mode = command._opencode_catalog(agent)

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
        note = getattr(command, "_zen_note", "")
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
    llama_models = command._llama_catalog(agent)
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
    openrouter_models = command._openrouter_catalog(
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
    lemonade_models = command._lemonade_catalog(agent)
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
    magnitude_models = command._magnitude_catalog(agent)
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
    models, loaded_ids = command._fetch_models()

    if not models:
        print(
            f"  [lmstudio] LM Studio server not reachable at {lmstudio_base_url()}"
        )
        print("  [lmstudio] Developer tab > Start Server, or 'lms server start'")
        command._list_known_only(agent)
        return

    print(f"\n  [lmstudio] {command._get_vram_display(models)}\n")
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
