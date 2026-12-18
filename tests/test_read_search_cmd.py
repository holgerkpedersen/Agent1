"""Characterization tests for the `read` and `search` REPL commands.

Both commands are registered in ``cli/interactive.py`` and share one shape::

    if len(args) < 1:
        self.error("Usage: ...")
        return True
    result = await agent.<method>(args[0])
    print(result)
    return True

Before this file only ``name``/``help_text`` were touched (via the module
surface test); the ``execute`` bodies sat at 47% coverage.  The contract pinned
here:

* no arguments -> ``Error: Usage: ...`` on stdout and ``True`` (the REPL keeps
  running, it does not exit or raise);
* exactly one argument is forwarded to the agent method, verbatim;
* the agent method is awaited and its return value is printed as-is;
* extra arguments are ignored (only ``args[0]`` is used) — an accidental
  behaviour, but one that must not silently become "join all args" without a
  deliberate change;
* ``execute`` always returns ``True``.
"""

from __future__ import annotations

import asyncio

from agent_core.commands.read_cmd import ReadCommand
from agent_core.commands.search_cmd import SearchCommand


class _Agent:
    """Minimal agent stand-in recording the delegation calls."""

    def __init__(self, result: str = "RESULT"):
        self.result = result
        self.calls: list[str] = []
        self.awaited = False

    async def read_file(self, path: str) -> str:
        await asyncio.sleep(0)  # a real await, so the flag proves it
        self.awaited = True
        self.calls.append(path)
        return self.result

    async def search_file(self, query: str) -> str:
        await asyncio.sleep(0)
        self.awaited = True
        self.calls.append(query)
        return self.result


def _run(cmd, args, agent=None):
    agent = agent or _Agent()
    out = asyncio.run(cmd.execute(args, agent))
    return out, agent


# ── registration surface ────────────────────────────────────────────────


def test_names_and_help_texts():
    assert ReadCommand().name == "read"
    assert SearchCommand().name == "search"
    assert "read <path>" in ReadCommand().help_text
    assert "search <query>" in SearchCommand().help_text


# ── read ────────────────────────────────────────────────────────────────


def test_read_without_path_prints_usage_and_keeps_running(capsys):
    out, agent = _run(ReadCommand(), [])
    assert out is True
    assert "Error: Usage: read <path>" in capsys.readouterr().out
    assert agent.calls == []


def test_read_forwards_the_path_awaits_and_prints_the_result(capsys):
    agent = _Agent(result="file body")
    out, _ = _run(ReadCommand(), ["agent_core/agent.py"], agent)
    assert out is True
    assert agent.awaited is True
    assert agent.calls == ["agent_core/agent.py"]
    assert "file body" in capsys.readouterr().out


def test_read_ignores_extra_arguments(capsys):
    agent = _Agent()
    _run(ReadCommand(), ["only_this.py", "ignored.py"], agent)
    assert agent.calls == ["only_this.py"]


def test_read_prints_the_result_verbatim(capsys):
    agent = _Agent(result="line1\nline2\n")
    _run(ReadCommand(), ["x.txt"], agent)
    assert "line1\nline2" in capsys.readouterr().out


# ── search ──────────────────────────────────────────────────────────────


def test_search_without_query_prints_usage_and_keeps_running(capsys):
    out, agent = _run(SearchCommand(), [])
    assert out is True
    assert "Error: Usage: search <query>" in capsys.readouterr().out
    assert agent.calls == []


def test_search_forwards_the_query_awaits_and_prints_the_result(capsys):
    agent = _Agent(result="agent.py:12: hit")
    out, _ = _run(SearchCommand(), ["hit"], agent)
    assert out is True
    assert agent.awaited is True
    assert agent.calls == ["hit"]
    assert "agent.py:12: hit" in capsys.readouterr().out


def test_search_ignores_extra_arguments(capsys):
    agent = _Agent()
    _run(SearchCommand(), ["needle", "second", "third"], agent)
    assert agent.calls == ["needle"]


def test_search_prints_the_result_verbatim(capsys):
    agent = _Agent(result="no matches")
    _run(SearchCommand(), ["zzz"], agent)
    assert "no matches" in capsys.readouterr().out
