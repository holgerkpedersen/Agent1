"""Regression: ``kg reload`` makes an out-of-band seed visible to a live session.

Bug: ``scripts/seed_kg.py`` writes ``agent_memory.json`` while a REPL is
running. The REPL's in-memory graph was loaded before the seed and stayed
empty, so ``kg show`` reported zero entries until a session switch. The fix
re-reads only the ``knowledge_graph`` key via ``reload_kg``.
"""

import json
from types import SimpleNamespace

import pytest

import agent_core.memory.persistence as persistence
from agent_core.commands.kg_cmd import KGCommand


class _StubAgent:
    def __init__(self) -> None:
        self._knowledge_graph: dict = {}
        self._kg_load_baseline: dict = {}
        self.save_count = 0

    def _save_memory(self) -> None:
        self.save_count += 1


@pytest.fixture
def memory_file(tmp_path, monkeypatch):
    path = tmp_path / "agent_memory.json"
    monkeypatch.setattr(
        persistence,
        "current_paths",
        lambda: SimpleNamespace(agent_memory_path=str(path)),
    )
    return path


def _seed(path, graph: dict) -> None:
    path.write_text(
        json.dumps({"files_read": [], "knowledge_graph": graph}), encoding="utf-8"
    )


def test_reload_kg_reads_seeded_graph_into_live_agent(memory_file) -> None:
    _seed(
        memory_file,
        {
            "facts": {"a": {"value": "x", "ts": "2026-12-11T13:00:00"}},
            "tags": {"b": {"value": "y", "ts": "2026-12-11T13:00:00"}},
        },
    )
    agent = _StubAgent()
    assert persistence.reload_kg(agent) == 2
    assert set(agent._knowledge_graph) == {"facts", "tags"}
    assert agent._kg_load_baseline == agent._knowledge_graph


def test_reload_kg_missing_file_gives_empty_graph(memory_file) -> None:
    agent = _StubAgent()
    agent._knowledge_graph = {"facts": {"stale": {"value": 1, "ts": "t"}}}
    assert persistence.reload_kg(agent) == 0
    assert agent._knowledge_graph == {}


@pytest.mark.asyncio
async def test_kg_reload_subcommand_shows_seeded_entries(memory_file, capsys) -> None:
    _seed(memory_file, {"facts": {"a": {"value": "x", "ts": "t"}}})
    agent = _StubAgent()
    cmd = KGCommand()
    assert await cmd.execute(["reload"], agent) is True
    assert "reloaded 1 entries" in capsys.readouterr().out
    assert agent.save_count == 0

    capsys.readouterr()
    await cmd.execute(["show"], agent)
    assert "a: x" in capsys.readouterr().out
