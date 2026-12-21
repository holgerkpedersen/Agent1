"""Edge tests for scripts/seed_kg.py — the defensive branches.

The main suite (``tests/test_kg_seed.py``) covers the curate/merge/check happy
paths.  These tests pin the failures that suite never reaches: a bare checkout
with no ``agent_core`` on ``sys.path``, a broken command registry, a corrupt
memory file, a write that fails partway, and the ``--check`` / ``--budget``
drift reports.  All paths resolve lazily, so tests patch ``seed_kg.MEMORY_PATH``
and never touch the real ``agent_memory.json``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import types

import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "seed_kg_edges_under_test",
    os.path.join(_REPO, "scripts", "seed_kg.py"),
)
seed_kg = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(seed_kg)

if _REPO not in sys.path:
    sys.path.insert(0, _REPO)


# -- _live_repl_command_tag ---------------------------------------------------


def test_tag_inserts_repo_root_when_sys_path_lost_it(monkeypatch) -> None:
    """A bare checkout has no repo root on sys.path: the tag re-adds it."""
    monkeypatch.setattr(seed_kg.sys, "path", ["/nowhere"])
    assert seed_kg.REPO_ROOT not in sys.path
    tag = seed_kg._live_repl_command_tag()
    assert isinstance(tag, str)
    assert seed_kg.REPO_ROOT in sys.path


def test_tag_is_empty_when_registry_yields_no_names(monkeypatch) -> None:
    """A registry that reports zero commands must not emit '0 commands'."""

    class _Empty:
        def names(self) -> list[str]:
            return []

    fake = types.ModuleType("agent_core.cli.interactive")
    fake._build_registry = lambda: _Empty()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "agent_core.cli.interactive", fake)
    assert seed_kg._live_repl_command_tag() == ""


def test_tag_is_empty_when_registry_build_raises(monkeypatch) -> None:
    """A broken registry degrades to the empty tag, never to an exception."""

    def boom():
        raise RuntimeError("registry exploded")

    fake = types.ModuleType("agent_core.cli.interactive")
    fake._build_registry = boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "agent_core.cli.interactive", fake)
    assert seed_kg._live_repl_command_tag() == ""


def test_build_seed_drops_the_repl_commands_placeholder(monkeypatch) -> None:
    """Without a generated tag the placeholder key is removed, not left blank."""
    monkeypatch.setattr(seed_kg, "_live_repl_command_tag", lambda: "")
    seed = seed_kg.build_seed()
    assert "repl-commands" not in seed.get("tags", {})


# -- oversized_entries / dropped_entries -------------------------------------


def test_oversized_entries_reports_a_value_the_prompt_would_cut() -> None:
    """A value past MAX_KG_ENTRY_CHARS is listed with its rendered width."""
    seed = {"facts": {"long": "x" * 300}}
    found = seed_kg.oversized_entries(seed)
    assert found == [("facts/long", len("facts/long: " + "x" * 300))]


def test_dropped_entries_flags_an_entry_that_is_too_long() -> None:
    """Reason precedence: an oversized entry is 'too-long' even at index 0."""
    seed = {"facts": {"big": "x" * 300}}
    assert seed_kg.dropped_entries(seed) == [("facts/big", "too-long")]


def test_dropped_entries_flags_entries_past_the_line_cap() -> None:
    """Entries beyond MAX_KG_BLOCK_LINES are the tail the model never sees."""
    seed = {"facts": {f"k{i}": "v" for i in range(45)}}
    dropped = seed_kg.dropped_entries(seed)
    line_capped = [label for label, reason in dropped if reason == "line-cap"]
    assert len(line_capped) == 5
    assert "facts/k40" in line_capped


def test_dropped_entries_flags_entries_past_the_char_cap() -> None:
    """Wide (but not too-long) entries exhaust the char cap under the line cap."""
    seed = {"facts": {f"k{i}": "x" * 180 for i in range(30)}}
    dropped = seed_kg.dropped_entries(seed)
    char_capped = [label for label, reason in dropped if reason == "char-cap"]
    assert char_capped
    assert len(dropped) == len(char_capped)  # nothing else violated first


# -- save_graph failure paths -------------------------------------------------


def test_save_graph_replaces_a_corrupt_memory_file(tmp_path) -> None:
    """A memory file that is not JSON is replaced cleanly, not read forever."""
    path = tmp_path / "agent_memory.json"
    path.write_text("{ not json", encoding="utf-8")
    graph = {"facts": {"k": {"value": "v", "ts": "2024-01-01T00:00:00+00:00"}}}
    seed_kg.save_graph(graph, str(path))
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["knowledge_graph"] == graph


def test_save_graph_cleans_up_the_temp_file_when_the_write_fails(
    tmp_path, monkeypatch
) -> None:
    """A failed write must not leave a stray .agent_memory*.tmp behind."""
    path = tmp_path / "agent_memory.json"
    path.write_text(json.dumps({"other": 1}), encoding="utf-8")

    def fail_dump(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(seed_kg.json, "dump", fail_dump)
    with pytest.raises(OSError):
        seed_kg.save_graph({"facts": {}}, str(path))
    leftovers = [p for p in os.listdir(tmp_path) if p.startswith(".agent_memory")]
    assert leftovers == []
    # The original file survives the failed write untouched.
    assert json.loads(path.read_text(encoding="utf-8")) == {"other": 1}


# -- live_agent_owners fail-open paths ---------------------------------------


def test_live_agent_owners_is_empty_when_session_listing_fails(
    tmp_path, monkeypatch
) -> None:
    """Fail-open: a broken session store reports no live owners."""
    from agent_core.session import store

    def boom():
        raise RuntimeError("store down")

    monkeypatch.setattr(store, "list_sessions", boom)
    assert seed_kg.live_agent_owners(str(tmp_path / "agent_memory.json")) == []


def test_live_agent_owners_skips_a_session_whose_paths_fail(
    tmp_path, monkeypatch
) -> None:
    """One bad session must not abort the scan of the others."""

    class _Meta:
        id = "broken-session"

    def bad_paths(session_id):
        raise RuntimeError("unresolvable session")

    from agent_core.session import store

    monkeypatch.setattr(store, "list_sessions", lambda: [_Meta()])
    monkeypatch.setattr(store, "paths_for", bad_paths)
    assert seed_kg.live_agent_owners(str(tmp_path / "agent_memory.json")) == []


def test_live_agent_owners_skips_our_own_pid(tmp_path, monkeypatch) -> None:
    """The seeding process never warns about itself."""
    target = tmp_path / "agent_memory.json"

    class _Meta:
        id = "own-session"

    class _Paths:
        agent_memory_path = str(target)

    from agent_core.session import lock, store

    monkeypatch.setattr(store, "list_sessions", lambda: [_Meta()])
    monkeypatch.setattr(store, "paths_for", lambda session_id: _Paths())
    monkeypatch.setattr(lock, "probe_owner", lambda paths: {"pid": os.getpid()})
    assert seed_kg.live_agent_owners(str(target)) == []


# -- CLI --check / --budget drift reports ------------------------------------


def _write_memory(tmp_path, graph: dict) -> str:
    path = tmp_path / "agent_memory.json"
    path.write_text(
        json.dumps({"knowledge_graph": graph}), encoding="utf-8"
    )
    return str(path)


def _as_stored(seed: dict) -> dict:
    return {
        section: {
            key: {"value": value, "ts": "2024-01-01T00:00:00+00:00"}
            for key, value in items.items()
        }
        for section, items in seed.items()
    }


def test_cli_check_reports_missing_entries(tmp_path, capsys, monkeypatch) -> None:
    """An empty store reports every seeded key as MISSING and exits 1."""
    memory_path = _write_memory(tmp_path, {})
    monkeypatch.setattr(seed_kg, "MEMORY_PATH", memory_path)
    rc = seed_kg.main(["--check"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "MISSING:" in out
    assert "drift detected" in out


def test_cli_check_reports_an_over_budget_stored_graph(
    tmp_path, capsys, monkeypatch
) -> None:
    """A stored value that grew past the entry cap is called out as OVER BUDGET."""
    seed = seed_kg.build_seed()
    graph = _as_stored(seed)
    graph["facts"]["kg-command"]["value"] = "x" * 300
    memory_path = _write_memory(tmp_path, graph)
    monkeypatch.setattr(seed_kg, "MEMORY_PATH", memory_path)
    rc = seed_kg.main(["--check"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "STALE: facts/kg-command" in out
    assert "OVER BUDGET" in out


def test_cli_budget_reports_too_long_and_too_many(capsys, monkeypatch) -> None:
    """--budget names each entry the prompt cuts and the count past the line cap."""
    oversized = {f"k{i}": "x" * 300 if i == 0 else "v" for i in range(45)}
    monkeypatch.setattr(
        seed_kg, "build_seed", lambda: {"facts": oversized, "files": {},
                                        "symbols": {}, "tags": {}}
    )
    rc = seed_kg.main(["--budget"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "TOO LONG: facts/k0" in out
    assert "TOO MANY:" in out
    assert "OVER BUDGET" in out
