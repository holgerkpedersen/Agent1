"""Regression tests for the grouped command listing shared by the banner,
``help`` and the dashboard catalogue.

Before this, three places described the same 43 commands and each did it its
own way: the startup banner printed one flat synopsis per registered command
(42 lines before the first prompt, which scrolled the workspace/model header
away), ``help`` kept a hand-written copy of ``_register_commands`` that had
already fallen behind, and the dashboard read ``command_catalog``.  The
grouping now lives in ``agent_core.commands.catalog`` so every surface reads
the same order and the same words.

Pinned here:

1. every registered command lands in exactly one group (nothing is dropped);
2. group order follows ``COMMAND_GROUPS`` and unknown names fall back to
   ``Other`` instead of disappearing;
3. the banner no longer dumps the flat list, and ``help`` renders headings;
4. the dashboard catalogue still reports one entry per registered command.
"""

from __future__ import annotations

import inspect

import pytest

from agent_core.cli import interactive
from agent_core.commands.catalog import (
    COMMAND_GROUPS,
    command_catalog,
    command_groups,
    group_of,
    grouped_rows,
)


@pytest.fixture(scope="module")
def registry():
    return interactive._build_registry()


# ---------------------------------------------------------------------------
# 1. Grouping is total: no command is lost
# ---------------------------------------------------------------------------


def test_every_registered_command_is_grouped(registry) -> None:
    grouped = {
        entry["name"]
        for _key, _heading, members in command_groups(command_catalog(registry))
        for entry in members
    }
    assert grouped == registry.names()


def test_every_registered_command_has_a_group_entry(registry) -> None:
    """``other`` is a safety net, not the normal home of a real command."""
    ungrouped = sorted(n for n in registry.names() if group_of(n) == "other")
    assert ungrouped == ["help"], f"commands missing from _GROUP_OF: {ungrouped}"


def test_grouped_rows_carry_a_known_group(registry) -> None:
    known = {key for key, _ in COMMAND_GROUPS}
    for name, summary, key in grouped_rows(registry):
        assert key in known, f"{name} got unknown group {key!r}"
        assert summary, f"{name} has no synopsis"


# ---------------------------------------------------------------------------
# 2. Order and bucketing
# ---------------------------------------------------------------------------


def test_groups_follow_declared_order(registry) -> None:
    keys = [key for key, _heading, _m in command_groups(command_catalog(registry))]
    declared = [key for key, _ in COMMAND_GROUPS if key in keys]
    assert keys == declared


def test_unknown_group_sorts_last() -> None:
    from agent_core.rich_render import _sorted_by_group

    rows = [("zzz", "x", "mystery"), ("read", "Read a file", "files")]
    ordered = _sorted_by_group(rows, ["files", "code"])
    assert [r[0] for r in ordered] == ["read", "zzz"]


def test_group_of_is_case_and_space_insensitive() -> None:
    assert group_of("  READ ") == "files"
    assert group_of("nope") == "other"
    assert group_of("") == "other"


# ---------------------------------------------------------------------------
# 3. The terminal surfaces
# ---------------------------------------------------------------------------


def test_banner_hint_does_not_dump_every_synopsis() -> None:
    """The banner used to print one line per command; it now prints a hint."""
    source = inspect.getsource(interactive.run_interactive)
    assert "_commands_hint(" in source
    assert "for name in sorted(registry.names()):" not in source, (
        "the banner must not print one line per command again"
    )


def test_commands_hint_names_the_count_and_the_entry_points() -> None:
    hint = interactive._commands_hint(43)
    assert "43 commands" in hint
    assert "help" in hint


def test_registry_is_registered_once_by_the_banner(registry) -> None:
    """``run_interactive`` registered the commands twice (build, then again)."""
    source = inspect.getsource(interactive.run_interactive)
    assert source.count("_register_commands(") == 0
    assert "_build_registry()" in source
    assert len(registry.names()) == len(set(registry.names()))


# ---------------------------------------------------------------------------
# 4. The dashboard shares the same source of truth
# ---------------------------------------------------------------------------


def test_catalog_for_agent_reports_the_same_commands(registry) -> None:
    from agent_core.commands.catalog import catalog_for_agent

    class _Agent:
        model_name = "test-model"

    payload = catalog_for_agent(_Agent())
    assert payload["model"] == "test-model"
    assert {e["name"] for e in payload["commands"]} == registry.names()
    assert payload["count"] == len(registry.names())
