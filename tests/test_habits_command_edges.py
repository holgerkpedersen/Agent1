"""Edge-path coverage for ``agent_core/commands/habits_cmd.py``.

The happy paths of ``habits pin|forget|mine|off`` are covered by
``tests/test_habits.py``.  This file covers the paths that only run on bad
input or a broken environment, because those are the ones that must never
kill the REPL:

1. ``name`` / ``help_text`` metadata.
2. ``pin`` with no text, ``forget`` with a non-integer or missing index —
   each prints usage and leaves the ledger byte-unchanged.
3. The default ``list`` rendering: the empty-workspace hint, the numbered
   ``[n] text (seen Nx, category)`` rows, and the defensive non-dict row.
4. ``_trace_records``: blank lines, invalid JSON and non-object records are
   skipped; an unreadable file and an unreadable directory are swallowed.
5. ``habits off`` / ``habits on`` when the preference store raises — the
   failure is reported and the command still returns ``True`` (REPL alive).
"""

from __future__ import annotations

import asyncio
import pathlib
from pathlib import Path

import agent as agent_mod
from agent_core.commands import habits_cmd as habits_cmd_mod
from agent_core.commands.habits_cmd import HabitsCommand, _trace_records
from agent_core.habits import load_habits, save_habits
from agent_core.llm import workspace_prefs


def _make_agent(workspace: Path, tmp_path: Path, monkeypatch) -> "agent_mod.Agent":
    """Build a real Agent whose state files land in *tmp_path*."""
    workspace.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        agent_mod, "CHAT_HISTORY_JSON_PATH", str(tmp_path / "chat_history.json")
    )
    monkeypatch.setattr(
        agent_mod, "AGENT_MEMORY_JSON_PATH", str(tmp_path / "agent_memory.json")
    )
    monkeypatch.delenv("AGENT_DISPLAY_MODE", raising=False)
    monkeypatch.chdir(tmp_path)
    return agent_mod.Agent(workspace=str(workspace))


def _run(args: list[str], bot) -> bool:
    return asyncio.run(HabitsCommand().execute(args, bot))


# ---------------------------------------------------------------------------
# 1. Command metadata
# ---------------------------------------------------------------------------


def test_command_name_and_help_text() -> None:
    cmd = HabitsCommand()
    assert cmd.name == "habits"
    help_text = cmd.help_text
    # Every documented sub-command must be advertised, or the REPL help lies.
    for token in ("pin", "forget", "mine", "off", "on"):
        assert token in help_text, f"{token!r} missing from help_text"


# ---------------------------------------------------------------------------
# 2. Usage errors: no ledger mutation, REPL keeps going
# ---------------------------------------------------------------------------


def test_pin_without_text_prints_usage_and_writes_nothing(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    ws = tmp_path / "ws_pin_empty"
    bot = _make_agent(ws, tmp_path, monkeypatch)

    assert _run(["pin"], bot) is True
    out = capsys.readouterr().out
    assert 'Usage: habits pin "<text>"' in out
    assert not (ws / ".habits.json").exists(), "usage error must not create a ledger"

    # Whitespace-only text is rejected by the same guard.
    assert _run(["pin", "   ", ""], bot) is True
    assert 'Usage: habits pin "<text>"' in capsys.readouterr().out
    assert not (ws / ".habits.json").exists()


def test_forget_with_bad_index_prints_usage_and_keeps_ledger(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    ws = tmp_path / "ws_forget_bad"
    bot = _make_agent(ws, tmp_path, monkeypatch)
    save_habits(ws, [{"text": "keep answers short", "count": 3, "category": "style"}])
    before = (ws / ".habits.json").read_text(encoding="utf-8")

    for args in (["forget"], ["forget", "not-a-number"]):
        capsys.readouterr()
        assert _run(args, bot) is True
        assert "Usage: forget <n>" in capsys.readouterr().out

    assert (
        ws / ".habits.json"
    ).read_text(encoding="utf-8") == before, "usage errors must not rewrite the ledger"
    assert len(load_habits(ws)) == 1

    # Trailing arguments after the index are ignored (only args[1] is read).
    capsys.readouterr()
    assert _run(["forget", "0", "extra"], bot) is True
    assert "Forgot: keep answers short" in capsys.readouterr().out
    assert load_habits(ws) == []

    # A negative index is valid Python indexing: it removes the last habit
    # rather than corrupting the file.
    save_habits(
        ws,
        [
            {"text": "first habit", "count": 2, "category": "style"},
            {"text": "second habit", "count": 2, "category": "style"},
        ],
    )
    capsys.readouterr()
    assert _run(["forget", "-1"], bot) is True
    assert "Forgot: second habit" in capsys.readouterr().out
    assert [h["text"] for h in load_habits(ws)] == ["first habit"]


# ---------------------------------------------------------------------------
# 3. Default list rendering
# ---------------------------------------------------------------------------


def test_list_on_empty_workspace_points_at_mine(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    ws = tmp_path / "ws_list_empty"
    bot = _make_agent(ws, tmp_path, monkeypatch)

    assert _run([], bot) is True  # no args => default "list"
    out = capsys.readouterr().out
    assert "No habits yet" in out
    assert "habits mine" in out


def test_list_renders_numbered_rows_with_count_and_category(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    ws = tmp_path / "ws_list_rows"
    bot = _make_agent(ws, tmp_path, monkeypatch)
    save_habits(
        ws,
        [
            {"text": "keep answers short", "count": 3, "category": "style"},
            {"text": "run the test suite (pytest)", "count": 5, "category": "command"},
        ],
    )

    assert _run(["list"], bot) is True
    out = capsys.readouterr().out
    assert "Habits (2" in out, "the header must state how many habits are shown"
    assert "[0] keep answers short" in out
    assert "[1] run the test suite (pytest)" in out
    assert "seen 3\u00d7, style" in out
    assert "seen 5\u00d7, command" in out


def test_list_tolerates_a_non_dict_entry(tmp_path: Path, monkeypatch, capsys) -> None:
    """A hand-edited ledger entry must render, not crash the list command."""
    ws = tmp_path / "ws_list_mixed"
    bot = _make_agent(ws, tmp_path, monkeypatch)
    monkeypatch.setattr(
        habits_cmd_mod, "load_habits", lambda *_a, **_k: ["raw string habit", None]
    )

    assert _run([], bot) is True
    out = capsys.readouterr().out
    assert "[0] raw string habit" in out
    assert "[1] None" in out


# ---------------------------------------------------------------------------
# 4. _trace_records: malformed input never raises
# ---------------------------------------------------------------------------


def test_trace_records_missing_directory_is_empty(tmp_path: Path) -> None:
    assert _trace_records(tmp_path) == []


def test_trace_records_skips_boundary_lines_and_non_object_json(
    tmp_path: Path,
) -> None:
    traces = tmp_path / "reports" / "traces"
    traces.mkdir(parents=True)
    (traces / "session.jsonl").write_text(
        "\n"
        "   \n"
        "{ this is not json\n"
        "[1, 2, 3]\n"
        '"a bare string"\n'
        '{"event": "turn", "n": 1}\n'
        '{"event": "turn", "n": 2}\n',
        encoding="utf-8",
    )

    records = _trace_records(tmp_path)
    assert [r["n"] for r in records] == [1, 2], "only JSON objects are records"

    # Both *.jsonl files are read, in sorted filename order.
    (traces / "aaa_first.jsonl").write_text('{"n": 0}\n', encoding="utf-8")
    assert [r["n"] for r in _trace_records(tmp_path)] == [0, 1, 2]

    # Non-.jsonl files are ignored.
    (traces / "notes.txt").write_text('{"n": 99}\n', encoding="utf-8")
    assert [r["n"] for r in _trace_records(tmp_path)] == [0, 1, 2]


def test_trace_records_swallows_unreadable_file(tmp_path: Path) -> None:
    """A directory named *.jsonl makes Path.open raise OSError: skip it."""
    traces = tmp_path / "reports" / "traces"
    traces.mkdir(parents=True)
    (traces / "broken.jsonl").mkdir()  # open() on a directory -> OSError
    (traces / "good.jsonl").write_text('{"n": 7}\n', encoding="utf-8")

    assert [r["n"] for r in _trace_records(tmp_path)] == [7]


def test_trace_records_swallows_unreadable_directory(
    tmp_path: Path, monkeypatch
) -> None:
    traces = tmp_path / "reports" / "traces"
    traces.mkdir(parents=True)
    (traces / "session.jsonl").write_text('{"n": 1}\n', encoding="utf-8")

    real_glob = pathlib.Path.glob

    def failing_glob(self, pattern):
        if self.name == "traces":
            raise PermissionError("trace directory is unreadable")
        return real_glob(self, pattern)

    monkeypatch.setattr(pathlib.Path, "glob", failing_glob)
    assert _trace_records(tmp_path) == [], "an unreadable traces dir must not raise"


def test_habits_mine_counts_trace_records(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """The 'mine' summary reports the trace records it actually parsed."""
    ws = tmp_path / "ws_mine_traces"
    bot = _make_agent(ws, tmp_path, monkeypatch)
    traces = ws / "reports" / "traces"
    traces.mkdir(parents=True)
    (traces / "session.jsonl").write_text(
        '{"event": "turn"}\n{"event": "turn"}\n', encoding="utf-8"
    )
    bot._chat_history = []

    assert _run(["mine"], bot) is True
    out = capsys.readouterr().out
    assert "0 message(s) + 2 trace record(s)" in out


# ---------------------------------------------------------------------------
# 5. off/on when the preference store fails: report, do not crash
# ---------------------------------------------------------------------------


def test_toggle_reports_a_failing_pref_write_and_keeps_repl_alive(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    ws = tmp_path / "ws_pref_fail"
    bot = _make_agent(ws, tmp_path, monkeypatch)

    def boom(*_a, **_k):
        raise workspace_prefs.WorkspacePrefsError("disk on fire")

    monkeypatch.setattr(workspace_prefs, "set_pref", boom)

    assert _run(["off"], bot) is True, "'habits off' must not kill the REPL"
    out = capsys.readouterr().out
    assert "Could not update the habits_enabled preference." in out
    assert "Habits disabled" not in out, "no success message on a failed write"

    assert _run(["on"], bot) is True
    assert (
        "Could not update the habits_enabled preference."
        in capsys.readouterr().out
    )


def test_toggle_writes_the_pref_and_announces_the_effect(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    ws = tmp_path / "ws_pref_ok"
    bot = _make_agent(ws, tmp_path, monkeypatch)
    save_habits(ws, [{"text": "keep answers short", "count": 3, "category": "style"}])

    assert _run(["off"], bot) is True
    out = capsys.readouterr().out
    assert "Habits disabled." in out
    assert "Prompt block suppressed." in out
    assert (
        workspace_prefs.get_pref(ws, "habits_enabled") is False
    ), "'habits off' must persist habits_enabled=False"

    assert _run(["on"], bot) is True
    out = capsys.readouterr().out
    assert "Habits enabled." in out
    assert "Prompt block restored next turn." in out
    assert workspace_prefs.get_pref(ws, "habits_enabled") is True
    assert load_habits(ws), "the mined habits survive the round trip"
