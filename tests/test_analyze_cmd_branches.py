"""Coverage for the ``agent_core/commands/analyze_cmd.py`` branch surface.

``tests/test_analyze_helpers.py`` covers the two regex helpers and the
quoted-path / output-clobber rules.  This suite covers the rest of the module:
the bounded directory sampler, the ``--desc`` / ``--deep`` / ``--stdin`` flag
handling, the whole-workspace default, the invalid-output guard and the
iterative ``_deep_analyze`` loop (import following, cache hits, read failures
and reference rounds).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import agent_core.commands.analyze_cmd as analyze_cmd
from agent_core.commands.analyze_cmd import (
    AnalyzeCommand,
    _collect_directory_files,
    _parse_file_refs,
)


class _FakeLLM:
    """Records ``chat`` / ``analyze_code`` calls and replays canned replies."""

    def __init__(
        self,
        chat_reply: str | list[str] = "LLM analysis",
        analyze_reply: str = "code analysis",
    ) -> None:
        self._chat_replies = (
            list(chat_reply) if isinstance(chat_reply, list) else [chat_reply]
        )
        self.analyze_reply = analyze_reply
        self.chat_calls: list[list[dict[str, Any]]] = []
        self.analyze_calls: list[str] = []

    async def chat(self, messages: list[dict[str, Any]]) -> str:
        self.chat_calls.append(messages)
        if len(self._chat_replies) > 1:
            return self._chat_replies.pop(0)
        return self._chat_replies[0]

    async def analyze_code(self, content: str) -> str:
        self.analyze_calls.append(content)
        return self.analyze_reply


class _FakeAgent:
    """Minimal stand-in for ``Agent``: real disk reads plus failure injection."""

    def __init__(
        self,
        ws: Path,
        *,
        llm: _FakeLLM | None = None,
        overrides: dict[str, str] | None = None,
        errors: dict[str, Exception] | None = None,
    ) -> None:
        self.workspace = str(ws)
        self.llm = llm or _FakeLLM()
        self.read_calls: list[str] = []
        self._overrides = dict(overrides or {})
        self._errors = dict(errors or {})

    async def read_file(self, path: str, track_read: bool = True) -> str:
        self.read_calls.append(path)
        if path in self._errors:
            raise self._errors[path]
        if path in self._overrides:
            return self._overrides[path]
        p = Path(path)
        if p.is_file():
            return p.read_text(encoding="utf-8")
        return f"File not found: {path}"


def _run(args: list[str], agent: _FakeAgent) -> bool:
    return asyncio.run(AnalyzeCommand().execute(args, agent))


class TestMetadata:
    def test_name_is_analyze(self) -> None:
        assert AnalyzeCommand().name == "analyze"

    def test_help_text_names_the_flags_and_default(self) -> None:
        text = AnalyzeCommand().help_text
        assert text.startswith("analyze <file|dir>")
        assert "--desc" in text
        assert "--stdin" in text
        assert "--deep" in text
        assert "no path = whole workspace" in text


class TestBacktickRefs:
    def test_backtick_wrapped_path_is_extracted(self) -> None:
        refs = _parse_file_refs("See `agent_core/commands/fix_cmd.py` for details.")
        assert "agent_core/commands/fix_cmd.py" in refs


class TestCollectDirectoryFiles:
    def test_skips_dot_dirs_skip_dirs_and_binary_suffixes(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "keep.py").write_text("x = 1\n", encoding="utf-8")
        (tmp_path / "skip.pyc").write_text("binary", encoding="utf-8")
        hidden = tmp_path / ".hidden"
        hidden.mkdir()
        (hidden / "inside.py").write_text("x = 1\n", encoding="utf-8")
        cache = tmp_path / "__pycache__"
        cache.mkdir()
        (cache / "mod.py").write_text("x = 1\n", encoding="utf-8")

        files = _collect_directory_files(str(tmp_path))

        names = [Path(f).name for f in files]
        assert names == ["keep.py"]

    def test_caps_the_sample_at_the_file_limit(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setattr(analyze_cmd, "_ANALYZE_MAX_FILES", 1)
        (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
        (tmp_path / "b.py").write_text("y = 2\n", encoding="utf-8")

        files = _collect_directory_files(str(tmp_path))

        assert len(files) == 1


class TestDescDeepFlags:
    def test_desc_question_switches_to_deep_analysis(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        target = tmp_path / "mod.py"
        target.write_text("x = 1\n", encoding="utf-8")
        agent = _FakeAgent(tmp_path)

        rc = _run([str(target), "--desc", "why is x 1?"], agent)

        assert rc is True
        assert len(agent.llm.chat_calls) == 1
        user = agent.llm.chat_calls[0][1]["content"]
        assert "why is x 1?" in user
        assert agent.llm.analyze_calls == []

    def test_trailing_desc_without_value_is_ignored(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """``--desc`` at the end has no value: the flag is dropped, the plain
        ``analyze_code`` path runs and no deep pass starts."""
        monkeypatch.chdir(tmp_path)
        target = tmp_path / "mod.py"
        target.write_text("x = 1\n", encoding="utf-8")
        agent = _FakeAgent(tmp_path)

        rc = _run([str(target), "--desc"], agent)

        assert rc is True
        assert agent.llm.chat_calls == []
        assert agent.llm.analyze_calls == ["x = 1\n"]

    def test_deep_flag_alone_runs_deep_analysis(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        target = tmp_path / "mod.py"
        target.write_text("x = 1\n", encoding="utf-8")
        agent = _FakeAgent(tmp_path)

        rc = _run([str(target), "--deep"], agent)

        assert rc is True
        assert len(agent.llm.chat_calls) == 1
        assert "Analyze thoroughly." in agent.llm.chat_calls[0][1]["content"]


class TestStdinMode:
    def test_stdin_text_is_analyzed_with_the_default_question(
        self, monkeypatch, capsys
    ) -> None:
        monkeypatch.setattr(analyze_cmd, "read_stdin", lambda *a, **k: "some text")
        agent = _FakeAgent(Path.cwd())

        rc = _run(["--stdin"], agent)

        assert rc is True
        assert len(agent.llm.chat_calls) == 1
        user = agent.llm.chat_calls[0][1]["content"]
        assert "some text" in user
        assert "Analyze the text above thoroughly." in user
        assert "LLM analysis" in capsys.readouterr().out

    def test_stdin_with_desc_uses_the_desc_as_question(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(analyze_cmd, "read_stdin", lambda *a, **k: "some text")
        agent = _FakeAgent(Path.cwd())

        _run(["--stdin", "--desc", "what changed?"], agent)

        assert "what changed?" in agent.llm.chat_calls[0][1]["content"]

    def test_empty_stdin_reports_and_never_calls_the_llm(
        self, monkeypatch, capsys
    ) -> None:
        monkeypatch.setattr(analyze_cmd, "read_stdin", lambda *a, **k: "   \n")
        agent = _FakeAgent(Path.cwd())

        rc = _run(["--stdin"], agent)

        assert rc is True
        assert agent.llm.chat_calls == []
        assert "Error: No text provided." in capsys.readouterr().out


class TestDefaultAndDirectory:
    def test_no_path_analyzes_the_whole_workspace(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
        agent = _FakeAgent(tmp_path)

        rc = _run([], agent)

        assert rc is True
        user = agent.llm.chat_calls[0][1]["content"]
        assert "## Directory:" in user
        assert "app.py" in user

    def test_directory_target_lists_files_and_skips_binaries(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        sub = tmp_path / "pkg"
        sub.mkdir()
        (sub / "mod.py").write_text("x = 1\n", encoding="utf-8")
        (sub / "mod.pyc").write_text("binary", encoding="utf-8")
        agent = _FakeAgent(tmp_path)

        rc = _run(["pkg"], agent)

        assert rc is True
        user = agent.llm.chat_calls[0][1]["content"]
        assert "## Files (1):" in user
        assert "pkg\\mod.py" in user or "pkg/mod.py" in user
        assert "mod.pyc" not in user

    def test_directory_with_nothing_analyzable_reports_it(
        self, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        monkeypatch.chdir(tmp_path)
        sub = tmp_path / "empty"
        sub.mkdir()
        (sub / "only.pyc").write_text("binary", encoding="utf-8")
        agent = _FakeAgent(tmp_path)

        rc = _run(["empty"], agent)

        assert rc is True
        assert agent.llm.chat_calls == []
        assert "No analyzable files found under empty." in capsys.readouterr().out

    def test_directory_skips_unreadable_files(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        sub = tmp_path / "pkg"
        sub.mkdir()
        good = sub / "good.py"
        good.write_text("x = 1\n", encoding="utf-8")
        bad = sub / "bad.py"
        bad.write_text("y = 2\n", encoding="utf-8")
        agent = _FakeAgent(tmp_path, overrides={str(bad): "File not found: gone"})

        _run(["pkg"], agent)

        user = agent.llm.chat_calls[0][1]["content"]
        assert "# === pkg\\good.py ===" in user or "# === pkg/good.py ===" in user
        assert "y = 2" not in user

    def test_directory_stops_at_the_character_budget(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(analyze_cmd, "_ANALYZE_MAX_CHARS", 10)
        sub = tmp_path / "pkg"
        sub.mkdir()
        (sub / "mod.py").write_text("x = 1\n", encoding="utf-8")
        agent = _FakeAgent(tmp_path)

        rc = _run(["pkg", "--desc", "what does it do?"], agent)

        assert rc is True
        user = agent.llm.chat_calls[0][1]["content"]
        # The listing is present but the over-budget chunk was dropped.
        assert "## Files (1):" in user
        assert "x = 1" not in user
        assert "## Question:\nwhat does it do?" in user


class TestFileTargetBranches:
    def test_missing_file_prints_the_reader_error_without_llm(
        self, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        monkeypatch.chdir(tmp_path)
        agent = _FakeAgent(tmp_path)

        rc = _run(["nope.py"], agent)

        assert rc is True
        assert agent.llm.analyze_calls == []
        assert "File not found: nope.py" in capsys.readouterr().out

    def test_single_char_output_name_is_rejected(
        self, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        monkeypatch.chdir(tmp_path)
        target = tmp_path / "mod.py"
        target.write_text("x = 1\n", encoding="utf-8")
        agent = _FakeAgent(tmp_path)

        rc = _run([str(target), "x"], agent)

        assert rc is True
        out = capsys.readouterr().out
        assert "Invalid output filename: 'x'" in out
        assert not (tmp_path / "x").exists()

    def test_output_name_with_illegal_char_is_rejected(
        self, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        monkeypatch.chdir(tmp_path)
        target = tmp_path / "mod.py"
        target.write_text("x = 1\n", encoding="utf-8")
        agent = _FakeAgent(tmp_path)

        rc = _run([str(target), "bad?.md"], agent)

        assert rc is True
        assert "Invalid output filename: 'bad?.md'" in capsys.readouterr().out


class TestOutputFile:
    def test_analysis_is_written_with_a_header(
        self, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        monkeypatch.chdir(tmp_path)
        target = tmp_path / "mod.py"
        target.write_text("x = 1\n", encoding="utf-8")
        agent = _FakeAgent(tmp_path)

        rc = _run([str(target), "report.md"], agent)

        assert rc is True
        out = tmp_path / "report.md"
        body = out.read_text(encoding="utf-8")
        assert body.startswith("# Analysis of ")
        assert "code analysis" in body
        assert "Analysis written to report.md" in capsys.readouterr().out

    def test_output_conflict_refuses_and_keeps_the_source_intact(
        self, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        """A bare output name that IS the analysed file passes the invalid-name
        check and must be stopped by the input-clobber rule instead."""
        monkeypatch.chdir(tmp_path)
        target = tmp_path / "mod.py"
        target.write_text("x = 1\n", encoding="utf-8")
        agent = _FakeAgent(tmp_path)

        rc = _run([str(target), "mod.py"], agent)

        assert rc is True
        assert target.read_text(encoding="utf-8") == "x = 1\n"
        out = capsys.readouterr().out
        assert "Refusing to write analysis:" in out
        assert "Pick a different output path." in out


class TestDeepAnalyzeGrowth:
    def _workspace(self, tmp_path: Path) -> Path:
        pkg = tmp_path / "agent_core"
        pkg.mkdir()
        (pkg / "target.py").write_text("x = 1\n", encoding="utf-8")
        return tmp_path

    def test_import_following_stops_after_five_candidates(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        ws = self._workspace(tmp_path)
        imports = []
        for i in range(7):
            (ws / "agent_core" / f"helper{i}.py").write_text(
                f"h{i} = {i}\n", encoding="utf-8"
            )
            imports.append(f"from agent_core.helper{i} import h{i}\n")
        (ws / "agent_core" / "target.py").write_text(
            "".join(imports), encoding="utf-8"
        )
        agent = _FakeAgent(ws)

        rc = _run(["agent_core/target.py", "--deep"], agent)

        assert rc is True
        user = agent.llm.chat_calls[0][1]["content"]
        followed = [i for i in range(7) if f"# === agent_core/helper{i}.py ===" in user]
        assert len(followed) == 5

    def test_duplicate_import_candidate_reuses_the_read_cache(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """``_parse_imports`` de-duplicates, but the read loop still guards a
        repeat candidate with the cache instead of re-reading the file."""
        monkeypatch.chdir(tmp_path)
        ws = self._workspace(tmp_path)
        (ws / "agent_core" / "helper.py").write_text("thing = 1\n", encoding="utf-8")
        monkeypatch.setattr(
            analyze_cmd,
            "_parse_imports",
            lambda _src: ["agent_core/helper.py", "agent_core/helper.py"],
        )
        agent = _FakeAgent(ws)

        rc = _run(["agent_core/target.py", "--deep"], agent)

        assert rc is True
        helper = str(ws / "agent_core" / "helper.py")
        assert agent.read_calls.count(helper) == 1

    def test_reference_following_caps_each_round_at_four_candidates(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """The cap is per ROUND: round 2 follows 4 refs, round 3 the rest."""
        monkeypatch.chdir(tmp_path)
        ws = self._workspace(tmp_path)
        refs = []
        for i in range(6):
            (ws / "agent_core" / f"ref{i}.py").write_text(
                f"r{i} = {i}\n", encoding="utf-8"
            )
            refs.append(f"`agent_core/ref{i}.py`")
        llm = _FakeLLM(chat_reply="Refs: " + ", ".join(refs))
        agent = _FakeAgent(ws, llm=llm)

        rc = _run(["agent_core/target.py", "--deep"], agent)

        assert rc is True
        marker = " (referenced in previous answer) ==="
        round2 = llm.chat_calls[1][1]["content"]
        followed2 = [
            i for i in range(6) if f"# === agent_core/ref{i}.py{marker}" in round2
        ]
        assert followed2 == [0, 1, 2, 3]
        round3 = llm.chat_calls[2][1]["content"]
        followed3 = [
            i for i in range(6) if f"# === agent_core/ref{i}.py{marker}" in round3
        ]
        assert followed3 == [0, 1, 2, 3, 4, 5]
        assert len(llm.chat_calls) == 3

    def test_directory_on_another_drive_falls_back_to_the_root(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import os as _os

        monkeypatch.chdir(tmp_path)
        sub = tmp_path / "pkg"
        sub.mkdir()
        (sub / "mod.py").write_text("x = 1\n", encoding="utf-8")
        agent = _FakeAgent(tmp_path)
        real_relpath = _os.path.relpath
        root = _os.path.normpath(str(sub))

        def fake_relpath(path, start=None):
            if _os.path.normpath(str(path)) == root:
                raise ValueError("path is on mount 'D:', start on mount 'C:'")
            return real_relpath(path, start)

        monkeypatch.setattr(analyze_cmd.os.path, "relpath", fake_relpath)

        rc = _run(["pkg"], agent)

        assert rc is True
        user = agent.llm.chat_calls[0][1]["content"]
        assert f"## Directory: {sub}" in user

    def test_missing_deep_target_returns_the_reader_error(
        self, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        monkeypatch.chdir(tmp_path)
        agent = _FakeAgent(tmp_path)

        _run(["missing.py", "--deep"], agent)

        assert agent.llm.chat_calls == []
        assert "File not found: missing.py" in capsys.readouterr().out

    def test_follows_a_local_import_in_round_zero(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        ws = self._workspace(tmp_path)
        (ws / "agent_core" / "target.py").write_text(
            "from agent_core.helper import thing\n", encoding="utf-8"
        )
        (ws / "agent_core" / "helper.py").write_text("thing = 1\n", encoding="utf-8")
        agent = _FakeAgent(ws)

        rc = _run(["agent_core/target.py", "--deep"], agent)

        assert rc is True
        user = agent.llm.chat_calls[0][1]["content"]
        assert "# === agent_core/helper.py ===" in user
        assert "thing = 1" in user

    def test_absolute_deep_path_is_tracked_as_absolute(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        ws = self._workspace(tmp_path)
        target = ws / "agent_core" / "target.py"
        agent = _FakeAgent(ws)

        rc = _run([str(target), "--deep"], agent)

        assert rc is True
        assert agent.read_calls == [str(target)]
        assert len(agent.llm.chat_calls) == 1

    def test_import_read_failure_warns_and_continues(
        self, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        monkeypatch.chdir(tmp_path)
        ws = self._workspace(tmp_path)
        (ws / "agent_core" / "target.py").write_text(
            "from agent_core.helper import thing\n", encoding="utf-8"
        )
        (ws / "agent_core" / "helper.py").write_text("thing = 1\n", encoding="utf-8")
        helper = str(ws / "agent_core" / "helper.py")
        agent = _FakeAgent(ws, errors={helper: OSError("disk on fire")})

        rc = _run(["agent_core/target.py", "--deep"], agent)

        assert rc is True
        assert "Warning: failed to read agent_core/helper.py: disk on fire" in (
            capsys.readouterr().out
        )
        assert len(agent.llm.chat_calls) == 1

    def test_erroring_import_is_cached_and_skipped_on_reference(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """Round 0 caches an erroring import (it never joins ``read_paths``);
        a round-1 answer that references it hits the cache branch and is
        skipped again."""
        monkeypatch.chdir(tmp_path)
        ws = self._workspace(tmp_path)
        (ws / "agent_core" / "target.py").write_text(
            "from agent_core.helper import thing\n", encoding="utf-8"
        )
        (ws / "agent_core" / "helper.py").write_text("thing = 1\n", encoding="utf-8")
        helper = str(ws / "agent_core" / "helper.py")
        llm = _FakeLLM(chat_reply="See `agent_core/helper.py` for details.")
        agent = _FakeAgent(ws, llm=llm, overrides={helper: "Error: boom"})

        rc = _run(["agent_core/target.py", "--deep"], agent)

        assert rc is True
        # Cache hit: the failing file was read once (round 0) and re-checked
        # from the cache in round 2 — never re-read from the agent.
        assert agent.read_calls.count(helper) == 1
        assert len(llm.chat_calls) == 1

    def test_round_two_reference_growth_triggers_a_second_answer(
        self, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        monkeypatch.chdir(tmp_path)
        ws = self._workspace(tmp_path)
        (ws / "agent_core" / "extra.py").write_text("y = 2\n", encoding="utf-8")
        llm = _FakeLLM(
            chat_reply=["See `agent_core/extra.py` for details.", "Final analysis."]
        )
        agent = _FakeAgent(ws, llm=llm)

        rc = _run(["agent_core/target.py", "--deep"], agent)

        assert rc is True
        out = capsys.readouterr().out
        assert "Round 2: followed references — agent_core/extra.py" in out
        assert "Final analysis." in out
        assert len(llm.chat_calls) == 2
        second = llm.chat_calls[1][1]["content"]
        assert "referenced in previous answer" in second
        assert "y = 2" in second

    def test_reference_read_failure_warns_and_ends_the_loop(
        self, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        monkeypatch.chdir(tmp_path)
        ws = self._workspace(tmp_path)
        (ws / "agent_core" / "boom.py").write_text("z = 3\n", encoding="utf-8")
        boom = str(ws / "agent_core" / "boom.py")
        llm = _FakeLLM(chat_reply="Also agent_core/boom.py matters.")
        agent = _FakeAgent(ws, llm=llm, errors={boom: OSError("read denied")})

        rc = _run(["agent_core/target.py", "--deep"], agent)

        assert rc is True
        assert "Warning: failed to read agent_core/boom.py: read denied" in (
            capsys.readouterr().out
        )
        assert len(llm.chat_calls) == 1

    def test_round_two_skips_already_read_references(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """A reference to the target itself is already in ``read_paths`` and
        must not be re-read or counted as new."""
        monkeypatch.chdir(tmp_path)
        ws = self._workspace(tmp_path)
        llm = _FakeLLM(chat_reply="The file `agent_core/target.py` is fine.")
        agent = _FakeAgent(ws, llm=llm)

        rc = _run(["agent_core/target.py", "--deep"], agent)

        assert rc is True
        assert len(llm.chat_calls) == 1
        assert len(agent.read_calls) == 1
