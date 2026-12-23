"""Comprehensive tests for agent_core/prompt_history.py."""

from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import MagicMock, patch

import pytest

from agent_core.prompt_history import (
    PromptEntry,
    _COMPACTION_MARKER,
    _GAP,
    _column_widths,
    _load_turn_rows,
    _load_user_texts,
    _recover_full_text,
    clip_cell,
    format_summary,
    format_table,
    normalize_session_id,
    prompts_for_session,
    session_prompt_table,
)


# ─── PromptEntry.time_label ─────────────────────────────────────────────────


class TestPromptEntryTimeLabel:
    def test_full_iso_timestamp(self):
        e = PromptEntry(session="s", index=1, ts="2026-12-05T13:06:49+00:00", text="hi")
        assert e.time_label == "12-05 13:06"

    def test_iso_timestamp_shorter_than_16(self):
        # len < 16 after partition on T, so falls through to raw[:16] or "-"
        e = PromptEntry(session="s", index=1, ts="2026-12T13", text="hi")
        # "2026-12T13" has T and len >= 16? No: len("2026-12T13") = 10 < 16
        # So falls to raw[:16] or "-"
        assert e.time_label == "2026-12T13"

    def test_no_T_separator(self):
        e = PromptEntry(session="s", index=1, ts="2026-12-05 13:06:49", text="hi")
        # No T in raw, so raw[:16]
        assert e.time_label == "2026-12-05 13:06"

    def test_empty_ts(self):
        e = PromptEntry(session="s", index=1, ts="", text="hi")
        assert e.time_label == "-"

    def test_none_ts(self):
        e = PromptEntry(session="s", index=1, ts=None, text="hi")  # type: ignore[arg-type]
        assert e.time_label == "-"

    def test_whitespace_only_ts(self):
        e = PromptEntry(session="s", index=1, ts="   ", text="hi")
        assert e.time_label == "-"

    def test_iso_with_T_but_len_exactly_16(self):
        # "2026-12-05T13:06" -> len 16, has T
        e = PromptEntry(session="s", index=1, ts="2026-12-05T13:06", text="hi")
        # date = "2026-12-05", clock = "13:06"
        assert e.time_label == "12-05 13:06"

    def test_iso_with_T_len_17(self):
        e = PromptEntry(session="s", index=1, ts="2026-12-05T13:064", text="hi")
        # date[-5:] = "12-05", clock[:5] = "13:06"
        assert e.time_label == "12-05 13:06"


# ─── normalize_session_id ───────────────────────────────────────────────────


class TestNormalizeSessionId:
    def test_empty_string_returns_default(self):
        assert normalize_session_id("") == "default"

    def test_none_returns_default(self):
        assert normalize_session_id(None) == "default"  # type: ignore[arg-type]

    def test_whitespace_only_returns_default(self):
        assert normalize_session_id("   ") == "default"

    def test_already_default(self):
        assert normalize_session_id("default") == "default"

    def test_normal_name_slugified(self):
        result = normalize_session_id("My Session!")
        # slugify lowercases, replaces non-alnum with -, strips leading/trailing -._
        assert result == "my-session"

    def test_already_slugified(self):
        assert normalize_session_id("my-session") == "my-session"


# ─── _load_turn_rows ────────────────────────────────────────────────────────


class TestLoadTurnRows:
    def test_nonexistent_file(self, tmp_path):
        result = _load_turn_rows(tmp_path / "no_such.jsonl")
        assert result == []

    def test_empty_file(self, tmp_path):
        p = tmp_path / "turn_log.jsonl"
        p.write_text("", encoding="utf-8")
        assert _load_turn_rows(p) == []

    def test_valid_jsonl(self, tmp_path):
        p = tmp_path / "turn_log.jsonl"
        lines = [
            json.dumps({"user_input_tail": "hello", "ts": "2024-01-01T00:00:00Z"}),
            json.dumps({"user_input_tail": "world", "ts": "2024-01-01T00:01:00Z"}),
        ]
        p.write_text("\n".join(lines), encoding="utf-8")
        rows = _load_turn_rows(p)
        assert len(rows) == 2
        assert rows[0]["user_input_tail"] == "hello"

    def test_skips_blank_lines(self, tmp_path):
        p = tmp_path / "turn_log.jsonl"
        content = '{"a":1}\n\n\n{"b":2}\n'
        p.write_text(content, encoding="utf-8")
        rows = _load_turn_rows(p)
        assert len(rows) == 2

    def test_skips_broken_json(self, tmp_path):
        p = tmp_path / "turn_log.jsonl"
        content = '{"a":1}\nNOT JSON\n{"b":2}\n'
        p.write_text(content, encoding="utf-8")
        rows = _load_turn_rows(p)
        assert len(rows) == 2

    def test_skips_non_dict_json(self, tmp_path):
        p = tmp_path / "turn_log.jsonl"
        content = '{"a":1}\n[1,2,3]\n"hello"\n'
        p.write_text(content, encoding="utf-8")
        rows = _load_turn_rows(p)
        assert len(rows) == 1
        assert rows[0] == {"a": 1}


# ─── _load_user_texts ───────────────────────────────────────────────────────


class TestLoadUserTexts:
    def test_nonexistent_file(self, tmp_path):
        result = _load_user_texts(tmp_path / "no_such.json")
        assert result == []

    def test_invalid_json(self, tmp_path):
        p = tmp_path / "chat_history.json"
        p.write_text("NOT JSON", encoding="utf-8")
        assert _load_user_texts(p) == []

    def test_non_list_json(self, tmp_path):
        p = tmp_path / "chat_history.json"
        p.write_text('{"role":"user"}', encoding="utf-8")
        assert _load_user_texts(p) == []

    def test_extracts_user_messages(self, tmp_path):
        p = tmp_path / "chat_history.json"
        data = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
            {"role": "user", "content": "How are you?"},
        ]
        p.write_text(json.dumps(data), encoding="utf-8")
        texts = _load_user_texts(p)
        assert texts == ["Hello", "How are you?"]

    def test_skips_empty_content(self, tmp_path):
        p = tmp_path / "chat_history.json"
        data = [
            {"role": "user", "content": ""},
            {"role": "user", "content": "   "},
            {"role": "user", "content": "Real prompt"},
        ]
        p.write_text(json.dumps(data), encoding="utf-8")
        texts = _load_user_texts(p)
        assert texts == ["Real prompt"]

    def test_skips_compaction_marker(self, tmp_path):
        p = tmp_path / "chat_history.json"
        data = [
            {"role": "user", "content": "[context compaction] older messages removed"},
            {"role": "user", "content": "Real prompt"},
        ]
        p.write_text(json.dumps(data), encoding="utf-8")
        texts = _load_user_texts(p)
        assert texts == ["Real prompt"]

    def test_skips_non_dict_messages(self, tmp_path):
        p = tmp_path / "chat_history.json"
        data = [
            "not a dict",
            {"role": "user", "content": "Valid"},
            42,
        ]
        p.write_text(json.dumps(data), encoding="utf-8")
        texts = _load_user_texts(p)
        assert texts == ["Valid"]

    def test_missing_content_key(self, tmp_path):
        p = tmp_path / "chat_history.json"
        data = [{"role": "user"}, {"role": "user", "content": "Has content"}]
        p.write_text(json.dumps(data), encoding="utf-8")
        texts = _load_user_texts(p)
        assert texts == ["Has content"]


# ─── _recover_full_text ─────────────────────────────────────────────────────


class TestRecoverFullText:
    def test_basic_recovery(self):
        entries = [
            PromptEntry(session="s", index=1, ts="", text="world", full=False),
            PromptEntry(session="s", index=2, ts="", text="hello world", full=False),
        ]
        texts = ["Hello World!", "Say hello world"]
        _recover_full_text(entries, texts)
        # entries[1] (last) should match texts[-1]
        # ("Say hello world") ends with "hello world"
        assert entries[1].full is True
        assert entries[1].text == "Say hello world"
        # entries[0] tail="world" does NOT match texts[0]="Hello World!" because
        # endswith is case-sensitive ("World!" != "world").  The algorithm
        # correctly skips non-matching candidates.
        assert entries[0].full is False
        assert entries[0].text == "world"

    def test_no_match_keeps_original(self):
        entries = [
            PromptEntry(session="s", index=1, ts="", text="xyz", full=False),
        ]
        texts = ["completely different"]
        _recover_full_text(entries, texts)
        assert entries[0].full is False
        assert entries[0].text == "xyz"

    def test_empty_texts(self):
        entries = [
            PromptEntry(session="s", index=1, ts="", text="hello", full=False),
        ]
        _recover_full_text(entries, [])
        assert entries[0].full is False

    def test_empty_entries(self):
        entries: list[PromptEntry] = []
        texts = ["some text"]
        _recover_full_text(entries, texts)
        # no error, no change
        assert entries == []

    def test_partial_recovery(self):
        """Only the last entry matches; earlier ones don't."""
        entries = [
            PromptEntry(session="s", index=1, ts="", text="old prompt", full=False),
            PromptEntry(session="s", index=2, ts="", text="new message", full=False),
        ]
        texts = ["A new message"]
        _recover_full_text(entries, texts)
        assert entries[1].full is True
        assert entries[1].text == "A new message"
        assert entries[0].full is False

    def test_tail_is_empty(self):
        """If the entry's text is empty/whitespace, it won't match."""
        entries = [
            PromptEntry(session="s", index=1, ts="", text="   ", full=False),
        ]
        texts = ["some text"]
        _recover_full_text(entries, texts)
        assert entries[0].full is False


# ─── clip_cell ──────────────────────────────────────────────────────────────


class TestClipCell:
    def test_short_text_no_clip(self):
        assert clip_cell("hello", 10) == "hello"

    def test_exact_width(self):
        assert clip_cell("hello", 5) == "hello"

    def test_clipped_with_ellipsis(self):
        result = clip_cell("hello world", 6)
        assert result == "hello…"
        assert len(result) == 6

    def test_width_one(self):
        assert clip_cell("hello", 1) == "h"

    def test_width_zero_returns_flat(self):
        # width <= 0 returns flat (no clipping)
        assert clip_cell("hello world", 0) == "hello world"

    def test_negative_width_returns_flat(self):
        assert clip_cell("hello world", -5) == "hello world"

    def test_flattens_newlines(self):
        result = clip_cell("line1\nline2\nline3", 100)
        assert result == "line1 line2 line3"

    def test_flattens_tabs_and_extra_spaces(self):
        result = clip_cell("a\t\tb   c", 100)
        assert result == "a b c"

    def test_empty_string(self):
        assert clip_cell("", 10) == ""

    def test_none_input(self):
        assert clip_cell(None, 10) == ""  # type: ignore[arg-type]

    def test_width_two_with_long_text(self):
        result = clip_cell("abcdef", 2)
        assert result == "a…"
        assert len(result) == 2


# ─── _column_widths ─────────────────────────────────────────────────────────


class TestColumnWidths:
    def test_basic(self):
        header = ["A", "BB"]
        rows = [["x", "yyy"], ["zzz", "a"]]
        widths = _column_widths(header, rows)
        # col0: max(len("A"), len("x"), len("zzz")) = 3
        # col1: max(len("BB"), len("yyy"), len("a")) = 3
        assert widths == [3, 3]

    def test_single_column(self):
        header = ["LONGHEADER"]
        rows = [["a"], ["bb"]]
        widths = _column_widths(header, rows)
        assert widths == [10]

    def test_empty_rows(self):
        header = ["X", "Y"]
        rows: list[list[str]] = []
        widths = _column_widths(header, rows)
        # max over just header values
        assert widths == [1, 1]


# ─── format_table ───────────────────────────────────────────────────────────


class TestFormatTable:
    def test_empty_entries(self):
        assert format_table([]) == []

    def test_single_entry_no_session(self):
        entries = [
            PromptEntry(
                session="s1",
                index=1,
                ts="2024-01-01T12:00:00Z",
                text="hello",
                files=("a.py",),
            ),
        ]
        lines = format_table(entries)
        assert len(lines) == 3  # header + separator + row
        # Header should contain "#", "TIME", "PROMPT", "FILES"
        assert "#" in lines[0]
        assert "TIME" in lines[0]
        assert "PROMPT" in lines[0]
        assert "FILES" in lines[0]
        assert "SESSION" not in lines[0]

    def test_single_entry_with_session(self):
        entries = [
            PromptEntry(
                session="my-session",
                index=1,
                ts="2024-01-01T12:00:00Z",
                text="hi",
            ),
        ]
        lines = format_table(entries, show_session=True)
        assert "SESSION" in lines[0]
        assert "my-session" in lines[2]

    def test_max_cell_truncates(self):
        entries = [
            PromptEntry(
                session="s", index=1, ts="2024-01-01T00:00:00Z", text="A" * 200
            ),
        ]
        lines = format_table(entries, max_cell=10)
        # The prompt column should be clipped to 10 chars (9 + ellipsis)
        row_line = lines[2]
        assert "…" in row_line

    def test_prefix_applied(self):
        entries = [
            PromptEntry(session="s", index=1, ts="2024-01-01T00:00:00Z", text="x"),
        ]
        lines = format_table(entries, prefix=">>")
        for line in lines:
            assert line.startswith(">>")

    def test_files_shows_count(self):
        entries = [
            PromptEntry(
                session="s", index=1, ts="", text="x", files=("a.py", "b.py", "c.py")
            ),
        ]
        lines = format_table(entries)
        # FILES column should show "3"
        assert "3" in lines[2]

    def test_no_files_shows_dash(self):
        entries = [
            PromptEntry(session="s", index=1, ts="", text="x", files=()),
        ]
        lines = format_table(entries)
        # FILES column should show "-"
        assert "-" in lines[2]

    def test_multiple_entries_ordered(self):
        entries = [
            PromptEntry(session="s", index=1, ts="", text="first"),
            PromptEntry(session="s", index=2, ts="", text="second"),
        ]
        lines = format_table(entries)
        assert len(lines) == 4  # header + separator + 2 rows


# ─── format_summary ─────────────────────────────────────────────────────────


class TestFormatSummary:
    def test_basic_no_limit_hint(self):
        result = format_summary(5, 5, label="session-a", limit=0)
        assert "5 of 5 prompt(s)" in result
        assert "session-a" in result
        # No limit hint when limit <= 0
        assert "--limit" not in result

    def test_with_limit_hint(self):
        result = format_summary(3, 10, label="my-session", limit=20)
        assert "3 of 10 prompt(s)" in result
        assert "my-session" in result
        assert "--limit 0" in result
        assert "newest 20 per session" in result

    def test_limit_zero_no_hint(self):
        result = format_summary(2, 8, label="s", limit=0)
        assert "--limit" not in result

    def test_shown_equals_total_with_limit(self):
        # total == shown -> no hint even if limit > 0
        result = format_summary(5, 5, label="s", limit=10)
        assert "--limit" not in result

    def test_negative_limit_no_hint(self):
        result = format_summary(2, 8, label="s", limit=-1)
        assert "--limit" not in result


# ─── prompts_for_session (integration with mocked I/O) ──────────────────────


class TestPromptsForSession:
    @patch("agent_core.prompt_history.paths_for")
    @patch("agent_core.prompt_history._load_turn_rows")
    @patch("agent_core.prompt_history._load_user_texts")
    def test_basic_with_turn_log(self, mock_texts, mock_rows, mock_paths):
        from agent_core.session.models import SessionPaths

        paths = MagicMock(spec=SessionPaths)
        paths.turn_log_path = "/fake/turn_log.jsonl"
        paths.chat_history_path = "/fake/chat_history.json"
        mock_paths.return_value = paths

        mock_rows.return_value = [
            {
                "user_input_tail": "hello",
                "ts": "2024-01-01T00:00:00Z",
                "mutated_files": ["a.py"],
            },
            {
                "user_input_tail": "world",
                "ts": "2024-01-01T00:01:00Z",
                "mutated_files": [],
            },
        ]
        mock_texts.return_value = []

        entries = prompts_for_session("my-session")
        assert len(entries) == 2
        assert entries[0].index == 1
        assert entries[0].text == "hello"
        assert entries[0].files == ("a.py",)
        assert entries[1].index == 2
        assert entries[1].text == "world"

    @patch("agent_core.prompt_history.paths_for")
    @patch("agent_core.prompt_history._load_turn_rows")
    @patch("agent_core.prompt_history._load_user_texts")
    def test_fallback_to_chat_history(self, mock_texts, mock_rows, mock_paths):
        from agent_core.session.models import SessionPaths

        paths = MagicMock(spec=SessionPaths)
        paths.turn_log_path = "/fake/turn_log.jsonl"
        paths.chat_history_path = "/fake/chat_history.json"
        mock_paths.return_value = paths

        mock_rows.return_value = []  # no turn log
        mock_texts.return_value = ["prompt one", "prompt two"]

        entries = prompts_for_session("my-session")
        assert len(entries) == 2
        assert entries[0].text == "prompt one"
        assert entries[0].full is True
        assert entries[1].index == 2

    @patch("agent_core.prompt_history.paths_for")
    @patch("agent_core.prompt_history._load_turn_rows")
    @patch("agent_core.prompt_history._load_user_texts")
    def test_skips_metadata_only_lines(self, mock_texts, mock_rows, mock_paths):
        from agent_core.session.models import SessionPaths

        paths = MagicMock(spec=SessionPaths)
        paths.turn_log_path = "/fake/turn_log.jsonl"
        paths.chat_history_path = "/fake/chat_history.json"
        mock_paths.return_value = paths

        # A line with no user_input_tail and no files -> skipped
        mock_rows.return_value = [
            {"user_input_tail": "", "ts": "2024-01-01T00:00:00Z", "mutated_files": []},
            {
                "user_input_tail": "real prompt",
                "ts": "2024-01-01T00:01:00Z",
                "mutated_files": [],
            },
        ]
        mock_texts.return_value = []

        entries = prompts_for_session("my-session")
        assert len(entries) == 1
        assert entries[0].text == "real prompt"

    @patch("agent_core.prompt_history.paths_for")
    @patch("agent_core.prompt_history._load_turn_rows")
    @patch("agent_core.prompt_history._load_user_texts")
    def test_recovers_full_text(self, mock_texts, mock_rows, mock_paths):
        from agent_core.session.models import SessionPaths

        paths = MagicMock(spec=SessionPaths)
        paths.turn_log_path = "/fake/turn_log.jsonl"
        paths.chat_history_path = "/fake/chat_history.json"
        mock_paths.return_value = paths

        mock_rows.return_value = [
            {"user_input_tail": "the end", "ts": "2024-01-01T00:00:00Z"},
        ]
        mock_texts.return_value = ["This is the end"]

        entries = prompts_for_session("my-session")
        assert entries[0].full is True
        assert entries[0].text == "This is the end"

    @patch("agent_core.prompt_history.paths_for")
    @patch("agent_core.prompt_history._load_turn_rows")
    @patch("agent_core.prompt_history._load_user_texts")
    def test_empty_session(self, mock_texts, mock_rows, mock_paths):
        from agent_core.session.models import SessionPaths

        paths = MagicMock(spec=SessionPaths)
        paths.turn_log_path = "/fake/turn_log.jsonl"
        paths.chat_history_path = "/fake/chat_history.json"
        mock_paths.return_value = paths

        mock_rows.return_value = []
        mock_texts.return_value = []

        entries = prompts_for_session("empty-session")
        assert entries == []


# ─── session_prompt_table (integration with mocked I/O) ─────────────────────


class TestSessionPromptTable:
    @patch("agent_core.prompt_history.prompts_for_session")
    def test_explicit_ids(self, mock_prompts):
        e1 = PromptEntry(session="a", index=1, ts="2024-01-01T00:00:00Z", text="x")
        e2 = PromptEntry(session="b", index=1, ts="2024-01-02T00:00:00Z", text="y")
        mock_prompts.side_effect = [[e1], [e2]]

        result = session_prompt_table(["a", "b"])
        assert len(result) == 2
        # sorted by ts
        assert result[0].session == "a"
        assert result[1].session == "b"

    @patch("agent_core.prompt_history.prompts_for_session")
    def test_limit_per_session(self, mock_prompts):
        entries = [
            PromptEntry(
                session="s",
                index=i,
                ts=f"2024-01-0{i+1}T00:00:00Z",
                text=f"p{i}",
            )
            for i in range(1, 6)
        ]
        mock_prompts.return_value = entries

        result = session_prompt_table(["s"], limit=3)
        assert len(result) == 3
        # Should be the newest 3 (last 3 of the list)
        assert result[0].index == 3
        assert result[1].index == 4
        assert result[2].index == 5

    @patch("agent_core.prompt_history.prompts_for_session")
    def test_limit_zero_means_all(self, mock_prompts):
        entries = [
            PromptEntry(
                session="s",
                index=i,
                ts=f"2024-01-0{i+1}T00:00:00Z",
                text=f"p{i}",
            )
            for i in range(1, 6)
        ]
        mock_prompts.return_value = entries

        result = session_prompt_table(["s"], limit=0)
        assert len(result) == 5

    @patch("agent_core.prompt_history.list_sessions")
    @patch("agent_core.prompt_history.prompts_for_session")
    def test_none_ids_uses_list_sessions(self, mock_prompts, mock_list):
        meta1 = MagicMock()
        meta1.id = "sess1"
        meta2 = MagicMock()
        meta2.id = "sess2"
        mock_list.return_value = [meta1, meta2]

        e1 = PromptEntry(session="sess1", index=1, ts="2024-01-01T00:00:00Z", text="a")
        e2 = PromptEntry(session="sess2", index=1, ts="2024-01-02T00:00:00Z", text="b")
        mock_prompts.side_effect = [[e1], [e2]]

        result = session_prompt_table(None)
        assert len(result) == 2

    @patch("agent_core.prompt_history.prompts_for_session")
    def test_sorting_by_ts_then_session_then_index(self, mock_prompts):
        e_late = PromptEntry(
            session="b", index=1,
            ts="2024-06-01T00:00:00Z", text="late",
        )
        e_early = PromptEntry(
            session="a", index=1,
            ts="2024-01-01T00:00:00Z", text="early",
        )
        mock_prompts.side_effect = [[e_late], [e_early]]

        result = session_prompt_table(["b", "a"])
        assert result[0].text == "early"
        assert result[1].text == "late"

    @patch("agent_core.prompt_history.prompts_for_session")
    def test_empty_ts_sorts_first(self, mock_prompts):
        e_no_ts = PromptEntry(session="a", index=1, ts="", text="no time")
        e_with_ts = PromptEntry(
            session="b", index=1,
            ts="2024-01-01T00:00:00Z", text="has time",
        )
        mock_prompts.side_effect = [[e_no_ts], [e_with_ts]]

        result = session_prompt_table(["a", "b"])
        assert result[0].text == "no time"
        assert result[1].text == "has time"


# ─── PromptEntry dataclass basics ───────────────────────────────────────────


class TestPromptEntryDataclass:
    def test_frozen(self):
        e = PromptEntry(session="s", index=1, ts="", text="t")
        with pytest.raises(AttributeError):
            e.text = "new"  # type: ignore[misc]

    def test_defaults(self):
        e = PromptEntry(session="s", index=1, ts="2024-01-01T00:00:00Z", text="t")
        assert e.full is False
        assert e.files == ()

    def test_replace_works(self):
        e = PromptEntry(session="s", index=1, ts="", text="old")
        e2 = replace(e, text="new", full=True)
        assert e2.text == "new"
        assert e2.full is True
        assert e.text == "old"  # original unchanged

    def test_equality(self):
        e1 = PromptEntry(session="s", index=1, ts="", text="t")
        e2 = PromptEntry(session="s", index=1, ts="", text="t")
        assert e1 == e2

    def test_inequality(self):
        e1 = PromptEntry(session="s", index=1, ts="", text="t")
        e2 = PromptEntry(session="s", index=2, ts="", text="t")
        assert e1 != e2


# ─── Module-level constants ─────────────────────────────────────────────────


class TestConstants:
    def test_compaction_marker(self):
        assert _COMPACTION_MARKER == "[context compaction]"

    def test_gap(self):
        assert _GAP == "  "
