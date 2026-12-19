"""Tests for ``agent_core/commands/self_heal_cmd.py`` coverage gaps.

The existing ``tests/unit/test_self_heal_cmd.py`` exercises the happy path
(parse failing files, one LLM patch, revert).  This suite covers the
remaining branches: the ``--rounds`` / ``--yes`` argument loop, the
unhappy ``_fix_file`` paths (unreadable file, LLM error, missing or empty
``[PATCH:]`` block, unanchored patch, non-compiling patch, write failure)
and the multi-round heal loop including the revert-on-no-improvement and
green-after-heal branches.
"""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from types import SimpleNamespace


import agent_core.commands.self_heal_cmd as self_heal_cmd
from agent_core.commands.self_heal_cmd import SelfHealCommand


def _agent(reply: str = "never") -> SimpleNamespace:
    async def chat(messages, **kwargs):
        chat.calls.append(messages)  # type: ignore[attr-defined]
        if isinstance(chat.reply, Exception):  # type: ignore[attr-defined]
            raise chat.reply  # type: ignore[attr-defined]
        return chat.reply  # type: ignore[attr-defined]

    chat.calls = []  # type: ignore[attr-defined]
    chat.reply = reply  # type: ignore[attr-defined]
    return SimpleNamespace(llm=SimpleNamespace(chat=chat))


class TestSelfHealMetadata:
    def test_name_is_self_heal(self) -> None:
        assert SelfHealCommand().name == "self_heal"

    def test_help_text_documents_the_flags(self) -> None:
        text = SelfHealCommand().help_text
        assert text.startswith("self_heal [path] [--rounds N] [--yes]")
        assert "patch failing tests" in text


class TestRunPytestTimeout:
    def test_timeout_returns_minus_one_and_message(self, monkeypatch) -> None:
        def boom(*_args, **_kwargs):
            raise subprocess.TimeoutExpired(cmd="pytest", timeout=900)

        monkeypatch.setattr(self_heal_cmd.subprocess, "run", boom)
        rc, output = SelfHealCommand._run_pytest(".")
        assert rc == -1
        assert "timed out" in output


class TestFixFileFailurePaths:
    def test_unreadable_file_reports_and_returns_false(
        self, tmp_path: Path, capsys
    ) -> None:
        missing = tmp_path / "ghost.py"
        ok = asyncio.run(
            SelfHealCommand()._fix_file(_agent(), str(missing), "failure")
        )
        assert ok is False
        assert "cannot read" in capsys.readouterr().out

    def test_llm_exception_reports_and_returns_false(
        self, tmp_path: Path, capsys
    ) -> None:
        target = tmp_path / "a.py"
        target.write_text("x = 1\n", encoding="utf-8")
        agent = _agent()
        agent.llm.chat.reply = RuntimeError("provider down")
        ok = asyncio.run(
            SelfHealCommand()._fix_file(agent, str(target), "failure")
        )
        assert ok is False
        assert "LLM call failed" in capsys.readouterr().out

    def test_error_prefixed_response_returns_false(
        self, tmp_path: Path, capsys
    ) -> None:
        target = tmp_path / "a.py"
        target.write_text("x = 1\n", encoding="utf-8")
        ok = asyncio.run(
            SelfHealCommand()._fix_file(
                _agent("[Error] quota exhausted"), str(target), "failure"
            )
        )
        assert ok is False
        assert "LLM error" in capsys.readouterr().out

    def test_missing_patch_block_returns_false(
        self, tmp_path: Path, capsys
    ) -> None:
        target = tmp_path / "a.py"
        target.write_text("x = 1\n", encoding="utf-8")
        ok = asyncio.run(
            SelfHealCommand()._fix_file(
                _agent("I cannot help with that."), str(target), "failure"
            )
        )
        assert ok is False
        assert "no [PATCH:] block" in capsys.readouterr().out

    def test_empty_patch_returns_false(self, tmp_path: Path, capsys) -> None:
        target = tmp_path / "a.py"
        target.write_text("x = 1\n", encoding="utf-8")
        ok = asyncio.run(
            SelfHealCommand()._fix_file(
                _agent("[PATCH: a.py]\n```\n```\n"), str(target), "failure"
            )
        )
        assert ok is False
        assert "empty patch" in capsys.readouterr().out

    def test_unanchorable_patch_reports_and_keeps_file(
        self, tmp_path: Path, capsys
    ) -> None:
        target = tmp_path / "a.py"
        original = "x = 1\n"
        target.write_text(original, encoding="utf-8")
        patch = "@@ -1,1 +1,1 @@\n-nothing like this line\n+nope\n"
        ok = asyncio.run(
            SelfHealCommand()._fix_file(
                _agent(f"[PATCH: a.py]\n{patch}"), str(target), "failure"
            )
        )
        assert ok is False
        assert "could not be applied" in capsys.readouterr().out
        assert target.read_text(encoding="utf-8") == original

    def test_non_compiling_patch_is_rejected(
        self, tmp_path: Path, capsys, monkeypatch
    ) -> None:
        """The command's own compile() guard, independent of patch_utils.

        ``apply_patch`` already refuses syntax-breaking patches, so the guard
        is exercised by making the patcher hand back non-compiling source.
        """
        target = tmp_path / "a.py"
        original = "x = 1\n"
        target.write_text(original, encoding="utf-8")
        monkeypatch.setattr(
            "agent_core.patch_utils.apply_patch",
            lambda patch, lines: (True, "def broken(:\n"),
        )
        ok = asyncio.run(
            SelfHealCommand()._fix_file(
                _agent("[PATCH: a.py]\n@@ -1,1 +1,1 @@\n-x = 1\n+def broken(:\n"),
                str(target),
                "failure",
            )
        )
        assert ok is False
        assert "does not compile" in capsys.readouterr().out
        assert target.read_text(encoding="utf-8") == original

    def test_syntax_breaking_patch_is_refused_before_writing(
        self, tmp_path: Path, capsys
    ) -> None:
        target = tmp_path / "a.py"
        original = "def broken(:\n"
        target.write_text(original, encoding="utf-8")
        patch = "@@ -1,1 +1,1 @@\n-def broken(:\n+def broken(:\n"
        ok = asyncio.run(
            SelfHealCommand()._fix_file(
                _agent(f"[PATCH: a.py]\n{patch}"), str(target), "failure"
            )
        )
        assert ok is False
        assert "could not be applied" in capsys.readouterr().out
        assert target.read_text(encoding="utf-8") == original

    def test_write_failure_returns_false(
        self, tmp_path: Path, capsys, monkeypatch
    ) -> None:
        target = tmp_path / "a.py"
        target.write_text("x = 1\n", encoding="utf-8")
        patch = "@@ -1,1 +1,1 @@\n-x = 1\n+x = 2\n"

        def boom(*_args, **_kwargs):
            raise OSError("read-only filesystem")

        monkeypatch.setattr(self_heal_cmd.shutil, "copyfile", boom)
        ok = asyncio.run(
            SelfHealCommand()._fix_file(
                _agent(f"[PATCH: a.py]\n{patch}"), str(target), "failure"
            )
        )
        assert ok is False
        assert "write failed" in capsys.readouterr().out

    def test_anchored_fallback_is_used_when_plain_patch_fails(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        target = tmp_path / "a.py"
        target.write_text("x = 1\n", encoding="utf-8")
        calls: list[str] = []

        def fake_apply(patch, lines):
            calls.append("apply_patch")
            return False, "cannot apply"

        def fake_anchored(patch, lines):
            calls.append("apply_anchored_patch")
            return True, "x = 2\n"

        monkeypatch.setattr(
            "agent_core.patch_utils.apply_patch", fake_apply
        )
        monkeypatch.setattr(
            "agent_core.patch_utils.apply_anchored_patch", fake_anchored
        )
        ok = asyncio.run(
            SelfHealCommand()._fix_file(
                _agent("[PATCH: a.py]\n@@ -1,1 +1,1 @@\n-x = 1\n+x = 2\n"),
                str(target),
                "failure",
            )
        )
        assert ok is True
        assert calls == ["apply_patch", "apply_anchored_patch"]
        assert target.read_text(encoding="utf-8") == "x = 2\n"


class TestRevertAllNoBackups:
    def test_noop_without_backups(self, capsys) -> None:
        cmd = SelfHealCommand()
        assert cmd.backups == {}
        cmd._revert_all()
        assert capsys.readouterr().out == ""
        assert cmd.backups == {}


class TestExecuteArgumentParsing:
    def test_rounds_and_yes_flags_are_parsed(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        seen: dict[str, object] = {}
        monkeypatch.setattr(
            SelfHealCommand,
            "_run_pytest",
            staticmethod(lambda target: seen.setdefault("target", target) and (0, "")),
        )
        ok = asyncio.run(
            SelfHealCommand().execute(
                ["--rounds", "5", "--yes", str(tmp_path)], _agent()
            )
        )
        assert ok is True
        assert seen["target"] == str(tmp_path)

    def test_invalid_rounds_value_is_silenced(
        self, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        monkeypatch.setattr(
            SelfHealCommand,
            "_run_pytest",
            staticmethod(lambda target: (0, "")),
        )
        ok = asyncio.run(
            SelfHealCommand().execute(
                ["--rounds", "abc", str(tmp_path)], _agent()
            )
        )
        assert ok is True
        assert "Silenced exception" in capsys.readouterr().out

    def test_force_is_accepted_as_yes(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr(
            SelfHealCommand,
            "_run_pytest",
            staticmethod(lambda target: (0, "")),
        )
        ok = asyncio.run(
            SelfHealCommand().execute(["--force", str(tmp_path)], _agent())
        )
        assert ok is True


class TestExecuteHealLoop:
    def _patch_run(self, monkeypatch, results: list[tuple[int, str]]):
        seq = list(results)
        targets: list[str] = []

        def fake(target: str):
            targets.append(target)
            return seq.pop(0) if seq else (0, "")

        monkeypatch.setattr(
            SelfHealCommand, "_run_pytest", staticmethod(fake)
        )
        return targets

    def test_green_baseline_reports_nothing_to_heal(
        self, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        self._patch_run(monkeypatch, [(0, "3 passed")])
        ok = asyncio.run(
            SelfHealCommand().execute([str(tmp_path)], _agent())
        )
        assert ok is True
        assert "already green" in capsys.readouterr().out

    def test_green_after_patch_reports_success(
        self, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        target = tmp_path / "a.py"
        target.write_text("x = 1\n", encoding="utf-8")
        failing = "FAILED tests/test_a.py::test_one - AssertionError"
        self._patch_run(monkeypatch, [(1, failing), (0, "1 passed")])

        fixed: list[str] = []

        async def fake_fix(self, agent, path, info):
            fixed.append(path)
            return True

        monkeypatch.setattr(SelfHealCommand, "_fix_file", fake_fix)
        ok = asyncio.run(
            SelfHealCommand().execute(
                ["--yes", str(tmp_path)], _agent("[PATCH: a.py]\n")
            )
        )
        assert ok is True
        out = capsys.readouterr().out
        assert "Suite GREEN after healing" in out
        assert fixed == ["tests/test_a.py"]

    def test_no_improvement_reverts_patches(
        self, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        target = tmp_path / "a.py"
        target.write_text("x = 1\n", encoding="utf-8")
        failing = "FAILED tests/test_a.py::test_one - AssertionError"
        self._patch_run(monkeypatch, [(1, failing), (1, failing)])

        reverted: list[bool] = []

        async def fake_fix(self, agent, path, info):
            return True

        def fake_revert(self):
            reverted.append(True)
            self.backups = {}

        monkeypatch.setattr(SelfHealCommand, "_fix_file", fake_fix)
        monkeypatch.setattr(SelfHealCommand, "_revert_all", fake_revert)
        ok = asyncio.run(
            SelfHealCommand().execute(["--yes", str(tmp_path)], _agent("x"))
        )
        assert ok is True
        out = capsys.readouterr().out
        assert "No improvement" in out
        assert reverted == [True]

    def test_multi_round_budget_exhausted_reports_remaining(
        self, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        first = (
            "FAILED tests/test_a.py::test_one - AssertionError\n"
            "FAILED tests/test_b.py::test_two - AssertionError"
        )
        second = "FAILED tests/test_a.py::test_one - AssertionError"
        self._patch_run(monkeypatch, [(1, first), (1, second)])

        async def fake_fix(self, agent, path, info):
            return False

        monkeypatch.setattr(SelfHealCommand, "_fix_file", fake_fix)
        ok = asyncio.run(
            SelfHealCommand().execute(
                ["--rounds", "1", "--yes", str(tmp_path)], _agent("x")
            )
        )
        assert ok is True
        out = capsys.readouterr().out
        assert "Not fully green" in out
        assert "tests/test_a.py" in out

    def test_empty_failure_list_breaks_loop_early(
        self, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        # Non-zero rc but the summary names no FAILED ...:: lines.
        self._patch_run(monkeypatch, [(2, "ERROR: collection failed")])

        async def fake_fix(self, agent, path, info):
            raise AssertionError("must not patch without failing files")

        monkeypatch.setattr(SelfHealCommand, "_fix_file", fake_fix)
        ok = asyncio.run(
            SelfHealCommand().execute(["--yes", str(tmp_path)], _agent("x"))
        )
        assert ok is True
        out = capsys.readouterr().out
        assert "0 failing file(s)" in out

    def test_declined_choice_skips_fix(
        self, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        failing = "FAILED tests/test_a.py::test_one - AssertionError"
        self._patch_run(monkeypatch, [(1, failing), (1, failing)])

        async def fake_fix(self, agent, path, info):
            raise AssertionError("declined choice must not fix")

        monkeypatch.setattr(SelfHealCommand, "_fix_file", fake_fix)

        def fake_choice(prompt: str) -> bool:
            print(prompt, end="")
            return False

        monkeypatch.setattr(self_heal_cmd, "read_choice", fake_choice)
        ok = asyncio.run(
            SelfHealCommand().execute([str(tmp_path)], _agent("x"))
        )
        assert ok is True
        out = capsys.readouterr().out
        assert "Heal tests/test_a.py?" in out

    def test_stop_requested_breaks_before_first_round(
        self, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        failing = "FAILED tests/test_a.py::test_one - AssertionError"
        self._patch_run(monkeypatch, [(1, failing)])
        monkeypatch.setattr(self_heal_cmd, "stop_requested", lambda: True)

        async def fake_fix(self, agent, path, info):
            raise AssertionError("stop_requested must break the loop")

        monkeypatch.setattr(SelfHealCommand, "_fix_file", fake_fix)
        ok = asyncio.run(
            SelfHealCommand().execute(["--yes", str(tmp_path)], _agent("x"))
        )
        assert ok is True
        assert "Round 1" not in capsys.readouterr().out


class TestRemainingBranches:
    def test_refuse_non_python_target_prints_refusal(
        self, capsys
    ) -> None:
        """The refusal text and decision tag are printed, and True returned."""
        cmd = SelfHealCommand()
        assert cmd.refuse_non_python_target("docs/PLAN.md") is True
        out = capsys.readouterr().out
        assert "docs/PLAN.md" in out
        assert "Refused before running pytest (decision #124)" in out

    def test_refuse_non_python_target_passes_python_file(
        self, capsys
    ) -> None:
        cmd = SelfHealCommand()
        assert cmd.refuse_non_python_target("tests/test_a.py") is False
        assert capsys.readouterr().out == ""

    def test_run_pytest_concatenates_stdout_and_stderr(
        self, monkeypatch
    ) -> None:
        class _Proc:
            returncode = 1
            stdout = "OUT"
            stderr = "ERR"

        monkeypatch.setattr(
            self_heal_cmd.subprocess, "run", lambda *a, **k: _Proc()
        )
        rc, output = SelfHealCommand._run_pytest(".")
        assert rc == 1
        assert output == "OUTERR"

    def test_run_pytest_tolerates_none_streams(self, monkeypatch) -> None:
        class _Proc:
            returncode = 0
            stdout = None
            stderr = None

        monkeypatch.setattr(
            self_heal_cmd.subprocess, "run", lambda *a, **k: _Proc()
        )
        rc, output = SelfHealCommand._run_pytest(".")
        assert rc == 0
        assert output == ""

    def test_revert_all_restores_existing_backup_and_clears(
        self, tmp_path: Path, capsys
    ) -> None:
        target = tmp_path / "a.py"
        backup = str(target) + ".heal_bak"
        Path(backup).write_text("x = 0\n", encoding="utf-8")
        target.write_text("x = 1\n", encoding="utf-8")
        cmd = SelfHealCommand()
        cmd.backups = {str(target): (backup, "x = 0\n")}
        cmd._revert_all()
        assert target.read_text(encoding="utf-8") == "x = 0\n"
        assert "reverted" in capsys.readouterr().out
        assert cmd.backups == {}

    def test_revert_all_skips_missing_backup(
        self, tmp_path: Path, capsys
    ) -> None:
        target = tmp_path / "a.py"
        target.write_text("x = 1\n", encoding="utf-8")
        cmd = SelfHealCommand()
        cmd.backups = {str(target): (str(tmp_path / "gone.bak"), "x = 0\n")}
        cmd._revert_all()
        assert target.read_text(encoding="utf-8") == "x = 1\n"
        assert capsys.readouterr().out == ""
        assert cmd.backups == {}

    def test_execute_refuses_non_python_target_before_pytest(
        self, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        def boom(_target: str):
            raise AssertionError("pytest must not run on a document")

        monkeypatch.setattr(
            SelfHealCommand, "_run_pytest", staticmethod(boom)
        )
        ok = asyncio.run(
            SelfHealCommand().execute(["docs/PLAN.md"], _agent("x"))
        )
        assert ok is True
        out = capsys.readouterr().out
        assert "Refused before running pytest" in out
        assert "Running pytest on" not in out
