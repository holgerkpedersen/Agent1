"""Tests for agent_core/commands/reconstruct_cmd.py.

Covers the JSONL trace parsing helpers, the ReplaySession state machine
(file-state re-derivation, navigation, event rendering) and the
``reconstruct`` / ``reconstruct replay`` command surfaces.
"""

from __future__ import annotations

import json
import os
import pathlib

import pytest

from agent_core.commands.reconstruct_cmd import (
    ReconstructCommand,
    ReplaySession,
    _apply_edit,
    _collect_files,
    _is_applied_file_mut,
    _is_file_mut_tool,
    _parse_args,
    _parse_trace,
    _read_events,
    _resolve_range,
    _resolve_task_path,
    _shorten,
)


# ── trace fixtures ────────────────────────────────────────────────────────


def _rec(kind: str, tool: str | None = None, **extra) -> dict:
    """Build a trace record.  ``tool`` is omitted entirely unless given, so
    non-tool events stay free of a spurious empty ``tool`` key."""
    rec: dict = {"kind": kind}
    if tool is not None:
        rec["tool"] = tool
    rec.update(extra)
    return rec


def _write_trace(path, *records) -> None:
    path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )


def _write_op(ts=1.0, p="a.py", content="hello", basename="t.jsonl"):
    return {
        "kind": "tool_result",
        "tool": "write",
        "ts": ts,
        "affected_files": [p],
        "args_hash": json.dumps({"path": p, "content": content}),
    }


def _edit_op(ts=2.0, p="a.py", old_text="hello", new_text="world"):
    return {
        "kind": "tool_result",
        "tool": "edit",
        "ts": ts,
        "affected_files": [p],
        "args_hash": json.dumps(
            {"path": p, "old_text": old_text, "new_text": new_text}
        ),
    }


# ── _apply_edit ───────────────────────────────────────────────────────────


def test_apply_edit_replaces_first_occurrence_only():
    content, ok = _apply_edit("aa", "a", "b")
    assert (content, ok) == ("ba", True)


def test_apply_edit_leaves_content_unchanged_when_old_text_absent():
    content, ok = _apply_edit("hello", "nope", "x")
    assert (content, ok) == ("hello", False)


# ── _shorten ──────────────────────────────────────────────────────────────


def test_shorten_passes_through_short_text_and_strips_crlf():
    assert _shorten("  a\r\nb  ", 10) == "a\nb"


def test_shorten_truncates_with_marker_at_cap():
    out = _shorten("abcdefghij", 4)
    assert out == "abcd ..."


def test_shorten_handles_none():
    assert _shorten(None, 5) == ""


# ── _parse_args ───────────────────────────────────────────────────────────


def test_parse_args_accepts_dict_str_and_defaults():
    assert _parse_args({"args_hash": {"path": "x"}}) == {"path": "x"}
    assert _parse_args({"args_hash": '{"path": "y"}'}) == {"path": "y"}
    assert _parse_args({}) == {}


def test_parse_args_returns_empty_on_malformed_json():
    assert _parse_args({"args_hash": "{not json"}) == {}


# ── mutation predicates ───────────────────────────────────────────────────


def test_only_tool_result_write_edit_counts_as_applied_mut():
    assert _is_applied_file_mut(_rec("tool_result", "write"))
    assert _is_applied_file_mut(_rec("tool_result", "edit"))
    # a call or an error means the write never landed on disk
    assert not _is_applied_file_mut(_rec("tool_call", "write"))
    assert not _is_applied_file_mut(_rec("tool_error", "write"))
    assert not _is_applied_file_mut(_rec("tool_result", "read"))


def test_is_file_mut_tool_matches_any_write_edit_event():
    assert _is_file_mut_tool(_rec("tool_call", "write"))
    assert _is_file_mut_tool(_rec("tool_error", "edit"))
    assert not _is_file_mut_tool(_rec("tool_result", "read"))


# ── _parse_trace ──────────────────────────────────────────────────────────


def test_parse_trace_extracts_write_and_edit_ops(tmp_path):
    fp = tmp_path / "t.jsonl"
    _write_trace(
        fp,
        _rec("task_begin", task_id="T1"),
        _write_op(ts=1.0),
        _edit_op(ts=2.0),
        _rec("tool_result", "read", args_hash="{}"),  # not a file mut
    )

    ops = _parse_trace(str(fp))
    assert [(o.kind, o.path, o.ts) for o in ops] == [
        ("write", "a.py", 1.0),
        ("edit", "a.py", 2.0),
    ]
    assert ops[0].content == "hello"
    assert (ops[1].old_text, ops[1].new_text) == ("hello", "world")
    assert all(o.source == "t.jsonl" for o in ops)


def test_parse_trace_normalises_backslash_paths(tmp_path):
    fp = tmp_path / "t.jsonl"
    _write_trace(fp, _write_op(p="src\\mod.py"))
    assert _parse_trace(str(fp))[0].path == "src/mod.py"


@pytest.mark.parametrize(
    "record",
    [
        _rec("tool_result", "write", affected_files=[]),  # no affected files
        _rec("tool_result", "write", args_hash="{bad"),  # malformed args
        _rec("tool_result", "write", args_hash="{}"),  # no path
        _rec("tool_call", "write", args_hash='{"path": "a.py"}'),  # not a result
    ],
)
def test_parse_trace_skips_incomplete_records(tmp_path, record):
    fp = tmp_path / "t.jsonl"
    _write_trace(fp, record)
    assert _parse_trace(str(fp)) == []


def test_parse_trace_tolerates_blank_and_malformed_lines(tmp_path):
    fp = tmp_path / "t.jsonl"
    fp.write_text(
        "\n\n{not json}\n" + json.dumps(_write_op()) + "\n", encoding="utf-8"
    )
    assert len(_parse_trace(str(fp))) == 1


def test_parse_trace_warns_and_returns_empty_on_unreadable_file(capsys):
    missing = os.path.join("no_such_dir_xyz", "t.jsonl")
    assert _parse_trace(missing) == []
    assert "could not read" in capsys.readouterr().out


# ── _collect_files / _resolve_range ───────────────────────────────────────


def test_collect_files_returns_empty_for_missing_dir(tmp_path):
    assert _collect_files(str(tmp_path / "nope")) == []


def test_collect_files_filters_to_jsonl_sorted_by_mtime(tmp_path):
    (tmp_path / "b.jsonl").write_text("", encoding="utf-8")
    a = tmp_path / "a.jsonl"
    a.write_text("", encoding="utf-8")
    os.utime(a, (1, 1))
    (tmp_path / "ignore.txt").write_text("", encoding="utf-8")

    names = [os.path.basename(p) for p in _collect_files(str(tmp_path))]
    assert names == ["a.jsonl", "b.jsonl"]


def test_resolve_range_without_bounds_returns_everything(tmp_path):
    files = ["a.jsonl", "b.jsonl", "c.jsonl"]
    assert _resolve_range(files, None, None) == files


def test_resolve_range_slices_inclusive_by_basename():
    files = ["a.jsonl", "b.jsonl", "c.jsonl"]
    assert _resolve_range(files, "b.jsonl", "c.jsonl") == ["b.jsonl", "c.jsonl"]


def test_resolve_range_matches_by_prefix():
    files = ["task-01.jsonl", "task-02.jsonl", "task-03.jsonl"]
    assert _resolve_range(files, "task-02", "task-03") == [
        "task-02.jsonl",
        "task-03.jsonl",
    ]


def test_resolve_range_warns_and_falls_back_on_unknown_bound(capsys):
    files = ["a.jsonl", "b.jsonl"]
    assert _resolve_range(files, "zzz", None) == files
    assert "start file 'zzz' not found" in capsys.readouterr().out


def test_resolve_range_warns_on_unknown_end(capsys):
    files = ["a.jsonl", "b.jsonl"]
    assert _resolve_range(files, None, "zzz") == files
    assert "end file 'zzz' not found" in capsys.readouterr().out


# ── _read_events / _resolve_task_path ─────────────────────────────────────


def test_read_events_skips_blank_and_non_dict_lines(tmp_path):
    fp = tmp_path / "t.jsonl"
    fp.write_text(
        "\n[1,2]\n{bad}\n" + json.dumps(_rec("task_begin")) + "\n", encoding="utf-8"
    )
    assert _read_events(str(fp)) == [{"kind": "task_begin"}]


def test_read_events_warns_on_unreadable_path(capsys):
    assert _read_events(os.path.join("nope_xyz", "t.jsonl")) == []
    assert "could not read" in capsys.readouterr().out


def test_resolve_task_path_accepts_absolute_jsonl(tmp_path):
    fp = tmp_path / "t.jsonl"
    fp.write_text("", encoding="utf-8")
    assert _resolve_task_path(str(tmp_path), str(fp)) == str(fp)


def test_resolve_task_path_matches_basename_in_traces_dir(tmp_path):
    (tmp_path / "task7.jsonl").write_text("", encoding="utf-8")
    assert _resolve_task_path(str(tmp_path), "task7.jsonl") == os.path.join(
        str(tmp_path), "task7.jsonl"
    )


def test_resolve_task_path_matches_by_stem_prefix(tmp_path):
    (tmp_path / "task7_run2.jsonl").write_text("", encoding="utf-8")
    assert _resolve_task_path(str(tmp_path), "task7").endswith("task7_run2.jsonl")


def test_resolve_task_path_returns_none_when_absent(tmp_path):
    assert _resolve_task_path(str(tmp_path), "nope") is None


def test_resolve_task_path_handles_missing_traces_dir(tmp_path):
    assert _resolve_task_path(str(tmp_path / "gone"), "x") is None


# ── ReplaySession: meta ───────────────────────────────────────────────────


def _session(tmp_path, *records) -> ReplaySession:
    fp = tmp_path / "t.jsonl"
    _write_trace(fp, *records)
    return ReplaySession(str(fp))


def test_session_meta_reads_task_begin_event(tmp_path):
    s = _session(
        tmp_path,
        _rec("task_begin", task_id="T9", model="m1", profile="p1", user_input="do it"),
    )
    assert (s.task_id, s.model, s.profile, s.prompt) == ("T9", "m1", "p1", "do it")


def test_session_task_id_falls_back_to_first_event(tmp_path):
    s = _session(tmp_path, _rec("step_start", task_id="from-first"))
    assert s.task_id == "from-first"


def test_session_meta_defaults_are_empty_strings(tmp_path):
    s = _session(tmp_path, _rec("step_start"))
    assert (s.task_id, s.model, s.profile, s.prompt, s.outcome) == ("", "", "", "", "")


def test_session_outcome_reads_last_loop_end(tmp_path):
    s = _session(
        tmp_path,
        _rec("loop_end", outcome="first"),
        _rec("step_start"),
        _rec("loop_end", outcome="last"),
    )
    assert s.outcome == "last"


def test_session_affected_files_preserves_order_and_dedupes(tmp_path):
    s = _session(
        tmp_path,
        {
            "kind": "tool_result",
            "tool": "write",
            "affected_files": ["b.py", "", "a.py"],
        },
        {"kind": "tool_result", "tool": "edit", "affected_files": ["a.py", "c.py"]},
    )
    assert s.affected_files == ["b.py", "a.py", "c.py"]


# ── ReplaySession: navigation ─────────────────────────────────────────────


def test_navigation_next_prev_and_bounds(tmp_path):
    s = _session(tmp_path, _rec("a"), _rec("b"), _rec("c"))
    assert s.next() and s.cursor == 1
    assert s.next() and s.cursor == 2
    assert not s.next() and s.cursor == 2  # clamped at end
    assert s.prev() and s.cursor == 1
    while s.prev():
        pass
    assert not s.prev() and s.cursor == 0


def test_goto_clamps_into_range(tmp_path):
    s = _session(tmp_path, _rec("a"), _rec("b"))
    s.goto(99)
    assert s.cursor == 1
    s.goto(-5)
    assert s.cursor == 0


def test_goto_on_empty_trace_keeps_cursor_at_zero():
    class Empty(ReplaySession):
        def __init__(self):
            self.events = []
            self.cursor = 0
            self._meta = {}

    s = Empty()
    s.goto(3)
    assert s.cursor == 0


def test_current_event_returns_none_when_out_of_range(tmp_path):
    s = _session(tmp_path, _rec("a"))
    assert s.current_event() == {"kind": "a"}
    s.cursor = 42
    assert s.current_event() is None


def test_current_event_on_empty_trace_is_none():
    class Empty(ReplaySession):
        def __init__(self):
            self.events = []
            self.cursor = 0
            self._meta = {}

    assert Empty().current_event() is None


# ── ReplaySession: state derivation ───────────────────────────────────────


def test_file_state_at_cursor_reflects_only_events_up_to_cursor(tmp_path):
    s = _session(tmp_path, _write_op(ts=1.0), _edit_op(ts=2.0))
    # cursor starts at 0, so event 0 (the write) is already in scope
    assert s.file_state_at_cursor("a.py") == "hello"
    s.next()
    assert s.file_state_at_cursor("a.py") == "world"


def test_file_state_at_cursor_is_none_for_unrelated_path(tmp_path):
    s = _session(tmp_path, _write_op(p="a.py"))
    assert s.file_state_at_cursor("other.py") is None


def test_file_state_at_cursor_normalises_backslashes(tmp_path):
    s = _session(tmp_path, _write_op(p="src\\mod.py"))
    assert s.file_state_at_cursor("src/mod.py") == "hello"


def test_edit_before_any_write_is_ignored(tmp_path):
    s = _session(tmp_path, _edit_op(old_text="nope", new_text="x"))
    assert s.file_state_at_cursor("a.py") is None


def test_failed_edit_leaves_content_unchanged(tmp_path):
    s = _session(
        tmp_path, _write_op(content="hello"), _edit_op(old_text="absent", new_text="x")
    )
    s.goto(1)
    assert s.file_state_at_cursor("a.py") == "hello"


def test_next_file_event_previews_upcoming_mutation(tmp_path):
    s = _session(
        tmp_path,
        _write_op(p="a.py"),
        _rec("llm_response", text="thinking"),
        _edit_op(p="b.py"),
        _write_op(p="b.py"),
    )
    assert s.next_file_event()["tool"] == "edit"
    assert _parse_args(s.next_file_event("b.py"))["path"] == "b.py"
    s.goto(3)
    assert s.next_file_event() is None


def test_final_state_replays_writes_then_edits(tmp_path):
    s = _session(
        tmp_path,
        _write_op(p="a.py", content="hello"),
        _edit_op(p="a.py", old_text="hello", new_text="world"),
        _write_op(p="b.py", content="B"),
    )
    assert s.final_state() == {"a.py": "world", "b.py": "B"}


def test_final_state_ignores_edit_for_unseen_file(tmp_path):
    s = _session(tmp_path, _edit_op(p="ghost.py"))
    assert s.final_state() == {}


# ── ReplaySession.describe ────────────────────────────────────────────────


@pytest.mark.parametrize(
    "event,expected",
    [
        ({"kind": "write_result"}, "[0] write_result"),  # unknown kind -> header only
        (_rec("step_start", iteration=3), "step_start iteration=3"),
        (_rec("loop_end", outcome="ok"), "loop_end outcome=ok"),
        (_rec("llm_response", text="thinking hard"), "> thinking hard"),
        (_rec("tool_call", tool="read", args_hash='{"path": "a.py"}'), "-> call read"),
        (_rec("tool_result", tool="read", result="done"), "<- read result: done"),
        (_rec("tool_error", tool="read", error="boom"), "! read error: boom"),
        (
            _rec("guard_triggered", guard="budget", note="too many"),
            "! guard budget: too many",
        ),
    ],
)
def test_describe_renders_each_event_kind(tmp_path, event, expected):
    s = _session(tmp_path, event)
    assert expected in s.describe(s.events[0])


def test_describe_write_shows_byte_count_and_content(tmp_path):
    s = _session(tmp_path, _write_op(content="hello"))
    out = s.describe(s.events[0])
    assert "write a.py (5 bytes)" in out
    assert "| hello" in out


def test_describe_write_can_omit_content(tmp_path):
    s = _session(tmp_path, _write_op(content="hello"))
    out = s.describe(s.events[0], show_content=False)
    assert "write a.py (5 bytes)" in out
    assert "| hello" not in out


def test_describe_edit_shows_minus_and_plus_lines(tmp_path):
    s = _session(tmp_path, _edit_op(old_text="old", new_text="new"))
    out = s.describe(s.events[0])
    assert "edit a.py" in out
    assert "- old" in out and "+ new" in out


def test_describe_edit_can_omit_content(tmp_path):
    s = _session(tmp_path, _edit_op(old_text="old", new_text="new"))
    out = s.describe(s.events[0], show_content=False)
    assert "edit a.py" in out
    assert "- old" not in out


def test_describe_task_begin_shows_model_profile_and_prompt(tmp_path):
    s = _session(
        tmp_path,
        _rec("task_begin", task_id="T1", model="m1", profile="p1", user_input="go"),
    )
    out = s.describe(s.events[0])
    assert "model=m1" in out and "profile=p1" in out and "prompt: go" in out


def test_describe_indexes_event_within_trace(tmp_path):
    s = _session(tmp_path, _rec("a"), _rec("b"))
    assert "[1]" in s.describe(s.events[1])


# ── command surface ───────────────────────────────────────────────────────


class _FakeAgent:
    """Minimal agent stand-in: reconstruct only needs ``workspace``."""

    def __init__(self, workspace: str) -> None:
        self.workspace = str(workspace)


def _cmd() -> ReconstructCommand:
    return ReconstructCommand()


async def _run(args, agent):
    return await _cmd().execute(args, agent)


def _traces(ws) -> str:
    d = ws / "reports" / "traces"
    d.mkdir(parents=True, exist_ok=True)
    return str(d)


# ── execute(): argument handling ──────────────────────────────────────────


def test_name_and_help_text_are_advertised():
    cmd = _cmd()
    assert cmd.name == "reconstruct"
    assert "reconstruct replay <task>" in cmd.help_text


@pytest.mark.asyncio
async def test_execute_rejects_unknown_flag(tmp_path, capsys):
    agent = _FakeAgent(tmp_path)
    assert await _run(["--bogus"], agent) is True
    assert "Unknown flag: --bogus" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_execute_reports_missing_traces_dir(tmp_path, capsys):
    agent = _FakeAgent(tmp_path)
    assert await _run([], agent) is True
    assert "Traces directory not found" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_execute_reports_no_trace_files(tmp_path, capsys):
    _traces(tmp_path)  # empty dir
    agent = _FakeAgent(tmp_path)
    assert await _run([], agent) is True
    assert "No .jsonl trace files found." in capsys.readouterr().out


@pytest.mark.asyncio
async def test_execute_reports_no_operations(tmp_path, capsys):
    d = _traces(tmp_path)
    (pathlib.Path(d) / "t.jsonl").write_text(
        json.dumps(_rec("task_begin", task_id="T1")), encoding="utf-8"
    )
    agent = _FakeAgent(tmp_path)
    assert await _run([], agent) is True
    assert "No write/edit operations found" in capsys.readouterr().out


# ── execute(): reconstruction ─────────────────────────────────────────────


@pytest.mark.asyncio
async def test_execute_writes_reconstructed_file(tmp_path, capsys):
    d = _traces(tmp_path)
    _write_trace(pathlib.Path(d) / "t.jsonl", _write_op(content="hello"), _edit_op())
    agent = _FakeAgent(tmp_path)

    assert await _run([], agent) is True
    out = capsys.readouterr().out
    assert "WRITTEN:" in out and "1 file(s)" in out
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "world"


@pytest.mark.asyncio
async def test_execute_dry_run_writes_nothing(tmp_path, capsys):
    d = _traces(tmp_path)
    _write_trace(pathlib.Path(d) / "t.jsonl", _write_op(content="hello"))
    agent = _FakeAgent(tmp_path)

    assert await _run(["--dry-run"], agent) is True
    out = capsys.readouterr().out
    assert "DRY-RUN: would write" in out and "no files were written" in out
    assert not (tmp_path / "a.py").exists()


@pytest.mark.asyncio
async def test_execute_skips_edits_only_file(tmp_path, capsys):
    d = _traces(tmp_path)
    _write_trace(pathlib.Path(d) / "t.jsonl", _edit_op())
    agent = _FakeAgent(tmp_path)

    assert await _run([], agent) is True
    out = capsys.readouterr().out
    assert "SKIP:" in out and "no write operation" in out
    assert not (tmp_path / "a.py").exists()


@pytest.mark.asyncio
async def test_execute_warns_on_unmatched_edit(tmp_path, capsys):
    d = _traces(tmp_path)
    _write_trace(
        pathlib.Path(d) / "t.jsonl",
        _write_op(content="hello"),
        _edit_op(old_text="absent", new_text="x"),
    )
    agent = _FakeAgent(tmp_path)

    assert await _run([], agent) is True
    out = capsys.readouterr().out
    assert "old_text not found, skipped" in out and "1 warning(s)" in out


@pytest.mark.asyncio
async def test_execute_reports_unchanged_when_content_matches(tmp_path, capsys):
    d = _traces(tmp_path)
    _write_trace(pathlib.Path(d) / "t.jsonl", _write_op(content="hello"))
    (tmp_path / "a.py").write_text("hello", encoding="utf-8")
    agent = _FakeAgent(tmp_path)

    assert await _run([], agent) is True
    assert "UNCHANGED:" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_execute_overwrites_with_force(tmp_path, capsys):
    d = _traces(tmp_path)
    _write_trace(pathlib.Path(d) / "t.jsonl", _write_op(content="new"))
    (tmp_path / "a.py").write_text("old", encoding="utf-8")
    agent = _FakeAgent(tmp_path)

    assert await _run(["--force"], agent) is True
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "new"


@pytest.mark.asyncio
async def test_execute_creates_missing_parent_dirs(tmp_path, capsys):
    d = _traces(tmp_path)
    _write_trace(pathlib.Path(d) / "t.jsonl", _write_op(p="src/deep/a.py"))
    agent = _FakeAgent(tmp_path)

    assert await _run([], agent) is True
    assert (tmp_path / "src" / "deep" / "a.py").read_text(encoding="utf-8") == "hello"


@pytest.mark.asyncio
async def test_execute_search_filter_and_empty_match(tmp_path, capsys):
    d = _traces(tmp_path)
    _write_trace(
        pathlib.Path(d) / "t.jsonl",
        _write_op(p="keep.py"),
        _write_op(ts=2.0, p="drop.py"),
    )
    agent = _FakeAgent(tmp_path)

    assert await _run(["--search", "keep"], agent) is True
    out = capsys.readouterr().out
    assert "Found 1 write/edit operation(s)." in out
    assert (tmp_path / "keep.py").exists() and not (tmp_path / "drop.py").exists()

    capsys.readouterr()
    assert await _run(["--search", "nothing"], agent) is True
    assert "No operations match 'nothing'." in capsys.readouterr().out


@pytest.mark.asyncio
async def test_execute_honours_start_and_end_range(tmp_path, capsys):
    d = pathlib.Path(_traces(tmp_path))
    _write_trace(d / "a_first.jsonl", _write_op(p="a.py"))
    _write_trace(d / "b_second.jsonl", _write_op(ts=2.0, p="b.py"))

    agent = _FakeAgent(tmp_path)
    assert await _run(["--start", "b_second"], agent) is True
    assert (tmp_path / "b.py").exists() and not (tmp_path / "a.py").exists()


@pytest.mark.asyncio
async def test_execute_workspace_flag_redirects_target(tmp_path, capsys):
    other = tmp_path / "elsewhere"
    d = _traces(other)  # traces must live under the *target* workspace
    _write_trace(pathlib.Path(d) / "t.jsonl", _write_op(content="hello"))

    assert await _run(["--workspace", str(other)], agent=_FakeAgent(tmp_path)) is True
    assert (other / "a.py").read_text(encoding="utf-8") == "hello"


# ── replay: argument handling ─────────────────────────────────────────────


@pytest.mark.asyncio
async def test_replay_requires_task_argument(tmp_path, capsys):
    _traces(tmp_path)
    assert await _run(["replay"], _FakeAgent(tmp_path)) is True
    assert "Usage: reconstruct replay <task>" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_replay_rejects_unknown_flag(tmp_path, capsys):
    _traces(tmp_path)
    assert await _run(["replay", "t", "--bogus"], _FakeAgent(tmp_path)) is True
    assert "Unknown replay flag: --bogus" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_replay_rejects_non_integer_from(tmp_path, capsys):
    _traces(tmp_path)
    assert await _run(["replay", "t", "--from", "abc"], _FakeAgent(tmp_path)) is True
    assert "--from expects an integer" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_replay_reports_missing_traces_dir(tmp_path, capsys):
    assert await _run(["replay", "t"], _FakeAgent(tmp_path)) is True
    assert "Traces directory not found" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_replay_reports_unknown_task(tmp_path, capsys):
    _traces(tmp_path)
    assert await _run(["replay", "nope"], _FakeAgent(tmp_path)) is True
    assert "Trace not found for task" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_replay_reports_trace_without_events(tmp_path, capsys):
    d = _traces(tmp_path)
    (pathlib.Path(d) / "t.jsonl").write_text("", encoding="utf-8")
    assert await _run(["replay", "t"], _FakeAgent(tmp_path)) is True
    assert "No events in trace" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_replay_reports_unknown_event_filter(tmp_path, capsys):
    d = _traces(tmp_path)
    _write_trace(pathlib.Path(d) / "t.jsonl", _rec("step_start"), _write_op())
    assert await _run(["replay", "t", "--event", "nope"], _FakeAgent(tmp_path)) is True
    assert "No event of kind 'nope'" in capsys.readouterr().out


# ── replay: non-interactive dump (stdin not a tty) ────────────────────────


@pytest.fixture
def non_tty(monkeypatch):
    """Force the piped/CI branch so output stays deterministic."""
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)


@pytest.mark.asyncio
async def test_replay_dumps_timeline_when_not_a_tty(tmp_path, capsys, non_tty):
    d = _traces(tmp_path)
    _write_trace(
        pathlib.Path(d) / "t.jsonl",
        _rec("task_begin", task_id="T1", model="m1", profile="p1", user_input="go"),
        _write_op(content="hello"),
        _edit_op(),
        _rec("loop_end", outcome="ok"),
    )

    assert await _run(["replay", "t"], _FakeAgent(tmp_path)) is True
    out = capsys.readouterr().out
    assert "== REPLAY T1 ==" in out
    assert "model=m1 profile=p1 outcome=ok" in out
    assert "prompt: go" in out
    assert "- a.py" in out  # affected files listed
    assert "-- timeline (non-interactive dump) --" in out
    assert "End of replay (4 events)." in out


@pytest.mark.asyncio
async def test_replay_event_filter_limits_dump(tmp_path, capsys, non_tty):
    d = _traces(tmp_path)
    _write_trace(
        pathlib.Path(d) / "t.jsonl", _rec("step_start"), _write_op(), _rec("step_start")
    )
    assert (
        await _run(["replay", "t", "--event", "step_start"], _FakeAgent(tmp_path))
        is True
    )
    out = capsys.readouterr().out
    assert "step_start iteration" not in out  # no iteration key -> header only
    assert out.count("step_start (") == 2


@pytest.mark.asyncio
async def test_replay_apply_in_non_interactive_mode(
    tmp_path, capsys, non_tty, monkeypatch
):
    d = _traces(tmp_path)
    _write_trace(pathlib.Path(d) / "t.jsonl", _write_op(p="a.py", content="hello"))

    saved = []
    monkeypatch.setattr(
        "agent_core.commands.reconstruct_cmd.save_file_py",
        lambda p, c, auto_yes=True: saved.append((p, c)) or True,
    )

    assert await _run(["replay", "t", "--apply"], _FakeAgent(tmp_path)) is True
    out = capsys.readouterr().out
    assert "--apply: writing 1 reconstructed file(s)" in out
    assert saved == [(os.path.join(str(tmp_path), "a.py"), "hello")]


@pytest.mark.asyncio
async def test_replay_apply_with_save_prefix_stages_under_prefix(
    tmp_path, capsys, non_tty, monkeypatch
):
    d = _traces(tmp_path)
    _write_trace(pathlib.Path(d) / "t.jsonl", _write_op(p="src/a.py", content="hello"))
    prefix = tmp_path / "staged"

    saved = []
    monkeypatch.setattr(
        "agent_core.commands.reconstruct_cmd.save_file_py",
        lambda p, c, auto_yes=True: saved.append((p, c)) or True,
    )

    assert (
        await _run(
            ["replay", "t", "--apply", "--save-prefix", str(prefix)],
            _FakeAgent(tmp_path),
        )
        is True
    )
    # staged under the prefix by basename, not written in place
    assert saved == [(os.path.join(str(prefix), "a.py"), "hello")]


@pytest.mark.asyncio
async def test_replay_apply_reports_nothing_to_reconstruct(
    tmp_path, capsys, non_tty, monkeypatch
):
    d = _traces(tmp_path)
    # edits only -> no final state
    _write_trace(pathlib.Path(d) / "t.jsonl", _edit_op())

    called = []
    monkeypatch.setattr(
        "agent_core.commands.reconstruct_cmd.save_file_py",
        lambda *a, **k: called.append(a) or True,
    )

    assert await _run(["replay", "t", "--apply"], _FakeAgent(tmp_path)) is True
    assert "nothing to reconstruct." in capsys.readouterr().out
    assert called == []


# ── replay: interactive loop ──────────────────────────────────────────────


@pytest.fixture
def tty(monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)


def _feed(monkeypatch, *responses):
    """Queue interactive responses for read_input()."""
    queue = list(responses)

    def fake_read(prompt=""):
        return queue.pop(0) if queue else "s"

    monkeypatch.setattr("agent_core.commands.reconstruct_cmd.read_input", fake_read)


@pytest.mark.asyncio
async def test_replay_interactive_steps_and_quits(tmp_path, capsys, tty, monkeypatch):
    d = _traces(tmp_path)
    _write_trace(pathlib.Path(d) / "t.jsonl", _write_op(), _edit_op())
    _feed(monkeypatch, "p", "", "s")

    assert await _run(["replay", "t"], _FakeAgent(tmp_path)) is True
    out = capsys.readouterr().out
    assert "Step controls:" in out
    assert "(start of trace)" in out  # prev at cursor 0
    assert "Replay ended." in out


@pytest.mark.asyncio
async def test_replay_interactive_reports_end_of_trace(
    tmp_path, capsys, tty, monkeypatch
):
    d = _traces(tmp_path)
    _write_trace(pathlib.Path(d) / "t.jsonl", _write_op())
    _feed(monkeypatch, "", "", "")

    assert await _run(["replay", "t"], _FakeAgent(tmp_path)) is True
    assert "(end of trace)" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_replay_interactive_goto_forms(tmp_path, capsys, tty, monkeypatch):
    d = _traces(tmp_path)
    _write_trace(pathlib.Path(d) / "t.jsonl", _rec("a"), _rec("b"), _rec("c"))

    # "g 2" -> parts ["g","2"]; bare "1"; bad arg; too many args
    _feed(monkeypatch, "g 2", "1", "g x", "g 1 2", "s")
    assert await _run(["replay", "t"], _FakeAgent(tmp_path)) is True
    out = capsys.readouterr().out
    assert out.count("usage: g <n>") == 2


@pytest.mark.asyncio
async def test_replay_interactive_ledger_and_unknown_command(
    tmp_path, capsys, tty, monkeypatch
):
    d = _traces(tmp_path)
    _write_trace(pathlib.Path(d) / "t.jsonl", _rec("task_begin", task_id="T1"))
    _feed(monkeypatch, "l", "zzz", "s")

    assert await _run(["replay", "t"], _FakeAgent(tmp_path)) is True
    out = capsys.readouterr().out
    assert "ledger: review show T1" in out
    assert "unknown: n/p/g/f/d/l/s" in out


@pytest.mark.asyncio
async def test_replay_show_file_requires_path(tmp_path, capsys):
    s = _session(tmp_path, _write_op())
    _cmd()._replay_show_file(s, "")
    assert "usage: f <path-or-stem>" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_replay_show_file_reports_unknown_path(tmp_path, capsys):
    s = _session(tmp_path, _write_op(p="a.py"))
    _cmd()._replay_show_file(s, "ghost.py")
    assert "no such file in trace: ghost.py" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_replay_show_file_matches_by_basename_and_prints_content(
    tmp_path, capsys
):
    s = _session(tmp_path, _write_op(p="src/a.py", content="hello"))
    _cmd()._replay_show_file(s, "a.py")
    out = capsys.readouterr().out
    assert "src/a.py (5 bytes)" in out and "| hello" in out


@pytest.mark.asyncio
async def test_replay_show_file_reports_not_yet_written(tmp_path, capsys):
    s = _session(tmp_path, _write_op(p="a.py", content="hello"), _edit_op())
    s.goto(0)  # only the write is in scope; nothing else to show
    _cmd()._replay_show_file(s, "a.py")
    assert "(5 bytes)" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_replay_show_diff_without_upcoming_mutation(tmp_path, capsys):
    s = _session(tmp_path, _write_op())
    s.goto(0)
    _cmd()._replay_show_diff(s, "")
    assert "no upcoming file mutation" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_replay_show_diff_for_upcoming_write(tmp_path, capsys):
    s = _session(
        tmp_path,
        _write_op(p="a.py", content="old"),
        _write_op(ts=2.0, p="a.py", content="new"),
    )
    _cmd()._replay_show_diff(s, "a.py")
    out = capsys.readouterr().out
    assert "upcoming write -> a.py (3 bytes)" in out


@pytest.mark.asyncio
async def test_replay_show_diff_for_applicable_edit(tmp_path, capsys):
    s = _session(
        tmp_path,
        _write_op(p="a.py", content="hello"),
        _edit_op(old_text="hello", new_text="world"),
    )
    _cmd()._replay_show_diff(s, "a.py")
    assert "upcoming edit -> a.py" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_replay_show_diff_for_edit_with_absent_old_text(tmp_path, capsys):
    s = _session(
        tmp_path, _write_op(p="a.py", content="hello"), _edit_op(old_text="absent")
    )
    _cmd()._replay_show_diff(s, "a.py")
    assert "old_text not present at cursor" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_replay_apply_writes_via_save_file_py(tmp_path, monkeypatch):
    s = _session(tmp_path, _write_op(p="a.py", content="hello"))

    saved = []
    monkeypatch.setattr(
        "agent_core.commands.reconstruct_cmd.save_file_py",
        lambda p, c, auto_yes=True: saved.append((p, c, auto_yes)) or True,
    )
    _cmd()._replay_apply(s, str(tmp_path), _FakeAgent(tmp_path))

    # prefix == workspace -> written in place under the workspace, still behind
    # a y/N confirm (relative path resolved against workspace, not the cwd)
    assert saved == [(os.path.join(str(tmp_path), "a.py"), "hello", False)]
