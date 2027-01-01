"""Regression test: the model listing printer lives in its own module.

The per-provider catalog printer is the split candidate for the oversized
``model_cmd.py``.  This test pins the delegation boundary so the command keeps
the same public method signature while the printing implementation stays in
``agent_core/commands/model_cmd_catalog.py``.
"""

from __future__ import annotations

import importlib
import importlib.util


def test_model_list_delegates_to_provider_catalog_printer(monkeypatch):
    module_name = "agent_core.commands.model_cmd_catalog"
    assert importlib.util.find_spec(module_name) is not None, (
        "agent_core/commands/model_cmd_catalog.py is missing"
    )
    catalog = importlib.import_module(module_name)

    from agent_core.commands.model_cmd import ModelCommand

    calls: list[tuple[object, object, bool, bool, bool]] = []

    def fake_print(
        command: object,
        agent: object,
        *,
        interactive: bool = False,
        openrouter_free_only: bool = True,
        show_zen: bool = False,
    ) -> None:
        calls.append((command, agent, interactive, openrouter_free_only, show_zen))

    monkeypatch.setattr(catalog, "print_model_listing", fake_print)

    command = ModelCommand()
    agent = object()
    command._list_models(
        agent,
        interactive=True,
        openrouter_free_only=False,
        show_zen=True,
    )

    assert calls == [(command, agent, True, False, True)]
