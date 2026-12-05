"""Prompt history: the ``prompts`` command and its data layer.

Two records describe what a user asked in a session:

* ``turn_log.jsonl`` — one line per finished turn, keeps only the last 200
  chars of the prompt (``user_input_tail``) but survives history trimming;
* ``chat_history.json`` — the full text, but only for the window the
  compactor keeps (older prompts become a ``[context compaction]`` note).

These tests pin the join between them, the table rendering and the argument
parsing, using real session directories on disk (no mocks of the readers).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from agent_core.commands.catalog import needs_terminal_input
from agent_core.commands.prompts_cmd import DEFAULT_LIMIT, PromptsCommand, _parse_args
from agent_core.prompt_history import (
    PromptEntry,
    clip_cell,
    format_summary,
    format_table,
    normalize_session_id,
    prompts_for_session,
    session_prompt_table,
)
from agent_core.session import reset


class FakeAgent:
    def __init__(self, session_id: str = "default") -> None:
        self.session_id = session_id


@pytest.fixture(autouse=True)
def session_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point the session layer at a throwaway root and clean globals after."""
    root = tmp_path / "sessions"
    root.mkdir()
    monkeypatch.setenv("AGENT_SESSION_ROOT", str(root))
    reset()
    yield root
    reset()


def _write_session(root: Path, sid: str, prompts: list[str], *, turns: bool = True):
    """Create a session dir holding chat history and a matching turn log."""
    sdir = root / sid
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "session.json").write_text(
        json.dumps({"id": sid, "title": sid}), encoding="utf-8"
    )
    history = [{"role": "system", "content": "sys"}]
    history += [{"role": "user", "content": text} for text in prompts]
    (sdir / "chat_history.json").write_text(json.dumps(history), encoding="utf-8")
    if turns:
        lines = [
            json.dumps({"ts": f"2026-12-0{i + 1}T10:00:00",
                        "user_input_tail": text[-200:]})
            for i, text in enumerate(prompts)
        ]
        (sdir / "turn_log.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sdir


def _run(args: list[str], agent: FakeAgent) -> str:
    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        asyncio.run(PromptsCommand().execute(args, agent))
    return buf.getvalue()


# ── data layer ─────────────────────────────────────────────────────────────


def test_turn_log_order_and_full_text_from_history(session_root: Path) -> None:
    _write_session(session_root, "work", ["first question", "second question"])
    entries = prompts_for_session("work")
    assert [e.text for e in entries] == ["first question", "second question"]
    assert all(e.full for e in entries)
    assert [e.index for e in entries] == [1, 2]


def test_compacted_window_still_lists_every_prompt(session_root: Path) -> None:
    """The log knows all prompts; a trimmed history only restores the newest.

    Regression guard for the alignment: the log keeps the OLD prompt as a tail
    while the history holds only the NEW one, so a forward walk would pair them
    wrongly and claim the old prompt was fully known.
    """
    sdir = _write_session(session_root, "work", ["old prompt that was trimmed"])
    long_new = "new prompt " + "x" * 400
    with open(sdir / "turn_log.jsonl", "a", encoding="utf-8") as fh:
        fh.write(
            json.dumps({"ts": "2026-12-09T11:00:00",
                        "user_input_tail": long_new[-200:]})
            + "\n"
        )
    (sdir / "chat_history.json").write_text(
        json.dumps(
            [
                {"role": "user",
                 "content": "[context compaction] 1 earlier message(s)"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": long_new},
            ]
        ),
        encoding="utf-8",
    )
    entries = prompts_for_session("work")
    assert len(entries) == 2
    assert entries[0].text == "old prompt that was trimmed"
    assert entries[0].full is False, "the trimmed prompt is only a recorded tail"
    assert entries[1].text == long_new
    assert entries[1].full is True


def test_compaction_note_is_never_a_prompt(session_root: Path) -> None:
    sdir = _write_session(session_root, "work", [], turns=False)
    (sdir / "chat_history.json").write_text(
        json.dumps(
            [
                {"role": "user", "content": "[context compaction] 70 dropped"},
                {"role": "assistant", "content": "hi"},
                {"role": "user", "content": "real prompt"},
            ]
        ),
        encoding="utf-8",
    )
    texts = [e.text for e in prompts_for_session("work")]
    assert texts == ["real prompt"]


def test_history_fallback_when_turn_log_is_absent(session_root: Path) -> None:
    _write_session(session_root, "work", ["a", "b"], turns=False)
    entries = prompts_for_session("work")
    assert [e.text for e in entries] == ["a", "b"]
    assert all(e.full for e in entries)


def test_broken_and_blank_lines_are_skipped(session_root: Path) -> None:
    sdir = _write_session(session_root, "work", [], turns=False)
    (sdir / "turn_log.jsonl").write_text(
        '{"ts": "t1", "user_input_tail": "kept"}\n\n{not json\n',
        encoding="utf-8",
    )
    assert [e.text for e in prompts_for_session("work")] == ["kept"]


def test_missing_session_yields_no_prompts(session_root: Path) -> None:
    assert prompts_for_session("never-existed") == []


def test_session_prompt_table_limits_per_session(session_root: Path) -> None:
    _write_session(session_root, "one", ["a1", "a2", "a3"])
    _write_session(session_root, "two", ["b1", "b2", "b3"])
    rows = session_prompt_table(["one", "two"], limit=1)
    assert [e.text for e in rows] == ["a3", "b3"]
    everything = session_prompt_table(["one", "two"], limit=0)
    assert len(everything) == 6


def test_normalize_session_id_slugs_names() -> None:
    assert normalize_session_id("My Work") == "my-work"
    assert normalize_session_id("") == "default"
    assert normalize_session_id("default") == "default"


# ── rendering ──────────────────────────────────────────────────────────────


def test_clip_cell_flattens_and_marks_truncation() -> None:
    assert clip_cell("a\n b\tc", 20) == "a b c"
    assert clip_cell("abcdef", 4).endswith("…")
    assert len(clip_cell("abcdef", 4)) == 4
    assert clip_cell("abcdef", 0) == "abcdef", "width 0 means no cap"


def test_format_table_has_header_and_aligned_columns() -> None:
    entries = [
        PromptEntry("work", 1, "2026-12-05T13:06:49", "hello", full=True),
        PromptEntry("work", 2, "2026-12-05T14:00:00", "x" * 200, full=False),
    ]
    lines = format_table(entries, max_cell=20)
    assert lines[0].split()[:2] == ["#", "TIME"]
    assert "PROMPT" in lines[0] and "FILES" in lines[0]
    assert "SESSION" not in lines[0]
    body = lines[2:]
    assert len(body) == 2
    assert "hello" in body[0]
    assert "…" in body[1], "an over-long prompt must be cut, not wrapped"
    # Every row must start its prompt column at the same offset (alignment).
    prompt_col = lines[0].index("PROMPT")
    assert body[0][prompt_col:].startswith("hello")
    assert body[1][prompt_col:].startswith("x" * 19 + "…")
    assert format_table([]) == []


def test_time_label_is_compact_and_total() -> None:
    assert PromptEntry("s", 1, "2026-12-05T13:06:49", "x").time_label == "12-05 13:06"
    assert PromptEntry("s", 1, "", "x").time_label == "-"


def test_format_summary_explains_the_per_session_limit() -> None:
    line = format_summary(4, 10, label="session 'w'", limit=4)
    assert "4 of 10" in line and "--limit 0" in line


# ── command ────────────────────────────────────────────────────────────────


def test_command_prints_table_for_current_session(session_root: Path) -> None:
    _write_session(session_root, "work", ["find the bug", "fix it"])
    out = _run([], FakeAgent("work"))
    assert "#" in out and "PROMPT" in out
    assert "find the bug" in out
    assert "fix it" in out


def test_command_named_session(session_root: Path) -> None:
    _write_session(session_root, "work", ["only work prompt"])
    _write_session(session_root, "other", ["other prompt"])
    out = _run(["work"], FakeAgent("other"))
    assert "only work prompt" in out
    assert "other prompt" not in out


def test_command_all_adds_the_session_column(session_root: Path) -> None:
    _write_session(session_root, "one", ["from one"])
    _write_session(session_root, "two", ["from two"])
    out = _run(["all"], FakeAgent("one"))
    assert "SESSION" in out
    assert "from one" in out and "from two" in out


def test_command_show_prints_the_full_prompt(session_root: Path) -> None:
    long = "y" * 300
    _write_session(session_root, "work", [long])
    out = _run(["work", "show", "1"], FakeAgent("work"))
    assert long in out, "show must not truncate"


def test_command_unknown_session_lists_known_ones(session_root: Path) -> None:
    _write_session(session_root, "work", ["a"])
    out = _run(["nope"], FakeAgent("work"))
    assert "Unknown session 'nope'" in out and "work" in out


def test_command_empty_session_says_so(session_root: Path) -> None:
    _write_session(session_root, "work", [])
    out = _run([], FakeAgent("work"))
    assert "No prompts recorded" in out


def test_command_rejects_bad_limit(session_root: Path) -> None:
    _write_session(session_root, "work", ["a"])
    assert "--limit needs a number" in _run(["--limit"], FakeAgent("work"))
    assert "not a number" in _run(["--limit", "abc"], FakeAgent("work"))
    assert "cannot be negative" in _run(["--limit=-2"], FakeAgent("work"))


def test_command_errors_on_extra_argument(session_root: Path) -> None:
    _write_session(session_root, "work", ["a"])
    out = _run(["work", "extra"], FakeAgent("work"))
    assert "Unexpected argument 'extra'" in out


def test_parse_args_pairs_show_with_its_number() -> None:
    parsed = _parse_args(["tester", "show", "2"])
    assert parsed.positionals == ["tester"]
    assert parsed.show == "2"
    assert parsed.show_requested is True
    assert _parse_args([]).limit == DEFAULT_LIMIT
    assert _parse_args(["--full"]).full is True
    assert _parse_args(["--limit", "5"]).limit == 5
    assert _parse_args(["--limit=7"]).limit == 7


def test_command_is_registered_and_browser_safe() -> None:
    from agent_core.cli.interactive import _build_registry
    from agent_core.commands.slash import OFFLINE_COMMANDS

    registry = _build_registry()
    command = registry.get("prompts")
    assert command is not None
    assert not needs_terminal_input(command)
    assert "prompts" in OFFLINE_COMMANDS
