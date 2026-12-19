"""Tests for implement_cmd safety helpers: filename guards and auto-repair."""

import os
import tempfile
from pathlib import Path


from agent_core.commands.implement_cmd import (
    _is_dangerous_filename,
    _find_safe_subpackage,
    _shadowing_stdlib_dir,
    _unwired_closure,
    _prune_empty_dirs,
    _check_planned_duplicates,
    _filter_duplicate_planned,
    _suggest_consumers,
    _ensure_package_inits,
    _extract_file_context,
    _extract_task_line,
)


class TestFilterDuplicatePlanned:
    def test_duplicates_dropped_rest_kept(self) -> None:
        remaining, blocked = _filter_duplicate_planned(
            ["a.py", "b.py", "c.py"],
            [
                "b.py — duplicates existing module(s): allowlist.py",
                "c.py — duplicates existing module(s): sanitizer.py",
            ],
        )
        assert remaining == ["a.py"]
        assert blocked == ["b.py", "c.py"]

    def test_no_duplicates_unchanged(self) -> None:
        remaining, blocked = _filter_duplicate_planned(["a.py", "b.py"], [])
        assert remaining == ["a.py", "b.py"]
        assert blocked == []


class TestSuggestConsumers:
    def test_token_based_and_concept_map(self, tmp_path) -> None:
        (tmp_path / "agent.py").write_text("x = 1\n", encoding="utf-8")
        (tmp_path / "agent_core").mkdir()
        (tmp_path / "agent_core" / "tool_schemas.py").write_text(
            "X = 1\n", encoding="utf-8"
        )

        suggestions = _suggest_consumers(
            ["agent_core/nlp/tool_schema.py", "agent_core/nlp/chain_limiter.py"],
            str(tmp_path),
        )
        assert any(
            "tool_schemas.py" in s for s in suggestions["agent_core/nlp/tool_schema.py"]
        )
        assert "agent.py" in suggestions["agent_core/nlp/chain_limiter.py"]

    def test_fallback_is_agent_py(self, tmp_path) -> None:
        (tmp_path / "agent.py").write_text("x = 1\n", encoding="utf-8")
        suggestions = _suggest_consumers(["agent_core/nlp/oddball.py"], str(tmp_path))
        assert suggestions["agent_core/nlp/oddball.py"] == ["agent.py"]


class TestPlannedDuplicates:
    """Planned NEW modules that duplicate existing ones must be flagged before
    any generation happens."""

    def test_flags_near_duplicate_planned_modules(self, tmp_path):
        (tmp_path / "agent_core").mkdir(parents=True)
        (tmp_path / "agent_core" / "security").mkdir()
        (tmp_path / "agent_core" / "security" / "allowlist.py").write_text(
            '"""Command allow-list."""\nSAFE = set()\n',
            encoding="utf-8",
        )
        (tmp_path / "agent_core" / "security" / "sanitizer.py").write_text(
            '"""Input sanitizer."""\nX = 1\n',
            encoding="utf-8",
        )

        reasons = _check_planned_duplicates(
            [
                "agent_core/security/shell_allowlist.py",
                "agent_core/security/sanitizer_fix.py",
                "agent_core/nlp/output_sanitizer.py",
                "agent_core/nlp/chain_limiter.py",
            ],
            str(tmp_path),
        )

        text = "\n".join(reasons)
        assert "shell_allowlist.py" in text and "allowlist.py" in text
        assert "sanitizer_fix.py" in text and "sanitizer.py" in text
        assert "output_sanitizer.py" in text and "sanitizer.py" in text
        assert "chain_limiter.py" not in text  # no existing counterpart

    def test_distinct_planned_modules_pass(self, tmp_path):
        (tmp_path / "agent_core" / "security").mkdir(parents=True)
        (tmp_path / "agent_core" / "security" / "allowlist.py").write_text(
            '"""Command allow-list."""\nSAFE = set()\n',
            encoding="utf-8",
        )
        reasons = _check_planned_duplicates(
            ["agent_core/commands/reporting_cmd.py"],
            str(tmp_path),
        )
        assert reasons == []

    def test_semantic_layer_fires_through_gate(self, tmp_path):
        """The geometric layer must flag a planned module whose DESCRIPTION
        matches an existing module semantically — even when no name token is
        shared."""
        (tmp_path / "agent_core" / "security").mkdir(parents=True)
        (tmp_path / "agent_core" / "security" / "sanitizer.py").write_text(
            '"""Input sanitizer stripping shell-injection '
            'payloads before re-injection."""\nX = 1\n',
            encoding="utf-8",
        )
        taskplan = (
            "1. `agent_core/nlp/safe_text.py` — Sanitize text with the input sanitizer "
            "before re-injection into the model\n"
        )
        reasons = _check_planned_duplicates(
            ["agent_core/nlp/safe_text.py"],
            str(tmp_path),
            taskplan,
        )
        assert any("TF-IDF" in r for r in reasons), reasons

    def test_planned_test_file_never_flagged(self, tmp_path):
        """A planned test file mirrors its target by design — the duplicate
        gate must not flag it, even when it names the covered module
        (observed: test_agent_chat_nlp.py vs agent.py)."""
        (tmp_path / "agent.py").write_text(
            '"""Agent — chat loop."""\ndef chat_nlp():\n    return 1\n',
            encoding="utf-8",
        )
        reasons = _check_planned_duplicates(
            ["tests/unit/test_agent_chat_nlp.py"],
            str(tmp_path),
            "1. `tests/unit/test_agent_chat_nlp.py` — cover chat_nlp loop\n",
        )
        assert reasons == []

    def test_mixed_planned_only_production_flagged(self, tmp_path):
        (tmp_path / "agent_core" / "security").mkdir(parents=True)
        (tmp_path / "agent_core" / "security" / "allowlist.py").write_text(
            '"""Command allow-list."""\nSAFE = set()\n',
            encoding="utf-8",
        )
        reasons = _check_planned_duplicates(
            [
                "tests/unit/test_allowlist.py",
                "agent_core/security/shell_allowlist.py",
            ],
            str(tmp_path),
        )
        assert any("shell_allowlist.py" in r for r in reasons)
        assert not any("test_allowlist.py" in r for r in reasons)

    def test_reasons_are_console_encodable(self, tmp_path):
        """Regression: reason strings must print on the default Windows
        console codec (cp1252). A non-ASCII arrow (U+2192) previously crashed
        ``print()`` in the duplicate gate (UnicodeEncodeError)."""
        (tmp_path / "agent_core" / "security").mkdir(parents=True)
        (tmp_path / "agent_core" / "security" / "sanitizer.py").write_text(
            '"""Input sanitizer stripping shell-injection '
            'payloads before re-injection."""\nX = 1\n',
            encoding="utf-8",
        )
        taskplan = (
            "1. `agent_core/nlp/safe_text.py` — Sanitize text with the input sanitizer "
            "before re-injection into the model\n"
        )
        reasons = _check_planned_duplicates(
            ["agent_core/nlp/safe_text.py"],
            str(tmp_path),
            taskplan,
        )
        assert reasons, "expected at least one duplicate reason"
        for reason in reasons:
            # cp1252 is what the Windows console uses; encode must not raise.
            reason.encode("cp1252")
            assert "→" not in reason, "non-ASCII arrow must not appear in reasons"


class TestUnwiredClosure:
    """'y' on the review delete prompt must remove the whole orphaned
    component, not just the directly-flagged files."""

    def test_closure_cascades_to_sibling_orphans(self, tmp_path):
        # a -> b -> c : only 'a' is unwired initially (b/c are referenced),
        # but deleting 'a' orphans b, which orphans c — all three must go.
        (tmp_path / "a.py").write_text("from b import x\n", encoding="utf-8")
        (tmp_path / "b.py").write_text("from c import y\n", encoding="utf-8")
        (tmp_path / "c.py").write_text("y = 1\n", encoding="utf-8")
        py_new = ["a.py", "b.py", "c.py"]

        delete_set = _unwired_closure(py_new, str(tmp_path), {"a.py"})
        assert delete_set == {"a.py", "b.py", "c.py"}

    def test_closure_never_deletes_files_imported_by_real_code(self, tmp_path):
        # main.py (existing code) imports a; only b is flagged. Deleting b
        # orphans c, but a must survive because real code references it.
        (tmp_path / "main.py").write_text("from a import z\n", encoding="utf-8")
        (tmp_path / "a.py").write_text("from b import x\nz = 1\n", encoding="utf-8")
        (tmp_path / "b.py").write_text("from c import y\n", encoding="utf-8")
        (tmp_path / "c.py").write_text("y = 1\n", encoding="utf-8")
        py_new = ["a.py", "b.py", "c.py"]

        delete_set = _unwired_closure(py_new, str(tmp_path), {"b.py"})
        assert delete_set == {"b.py", "c.py"}
        assert "a.py" not in delete_set


class TestPruneEmptyDirs:
    def test_removes_package_left_empty_by_deletion(self, tmp_path):
        pkg = tmp_path / "agent_core" / "nlp"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").touch()
        mod = pkg / "chain_limiter.py"
        mod.write_text("x = 1\n", encoding="utf-8")
        mod.unlink()  # the delete loop removed the module

        _prune_empty_dirs(str(tmp_path), {"agent_core/nlp/chain_limiter.py"})

        assert not mod.exists()
        assert not (pkg / "__init__.py").exists()
        assert not pkg.exists()

    def test_keeps_package_with_other_content(self, tmp_path):
        pkg = tmp_path / "agent_core" / "nlp"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").touch()
        (pkg / "output_sanitizer.py").write_text("x = 1\n", encoding="utf-8")
        deleted = pkg / "chain_limiter.py"
        deleted.write_text("y = 1\n", encoding="utf-8")
        deleted.unlink()  # the delete loop removed the module

        _prune_empty_dirs(str(tmp_path), {"agent_core/nlp/chain_limiter.py"})

        assert not deleted.exists()
        assert (pkg / "__init__.py").exists()
        assert (pkg / "output_sanitizer.py").exists()


class TestIsDangerousFilename:
    def test_bare_filename_at_root_is_dangerous(self):
        ws = Path(os.getcwd())
        dangerous, reason = _is_dangerous_filename("types.py", ws)
        assert dangerous
        assert "bare workspace-root" in reason

    def test_bare_filename_evaluator_is_dangerous(self):
        ws = Path(os.getcwd())
        dangerous, reason = _is_dangerous_filename("evaluator.py", ws)
        assert dangerous
        assert "bare workspace-root" in reason

    def test_sub_package_path_is_not_dangerous(self):
        ws = Path(os.getcwd())
        dangerous, _ = _is_dangerous_filename("agent1/types.py", ws)
        assert not dangerous

    def test_src_sub_package_is_not_dangerous(self):
        ws = Path(os.getcwd())
        dangerous, _ = _is_dangerous_filename("src/agent1/memory.py", ws)
        assert not dangerous

    def test_agent_core_sub_path_is_not_dangerous(self):
        ws = Path(os.getcwd())
        dangerous, _ = _is_dangerous_filename("agent_core/commands/new_cmd.py", ws)
        assert not dangerous

    def test_init_at_workspace_root_is_dangerous_even_in_subpackage_check(self):
        # __init__.py is caught by either the explicit init check or bare filename check
        ws = Path(os.getcwd())
        dangerous, reason = _is_dangerous_filename("__init__.py", ws)
        assert dangerous
        assert "workspace root" in reason.lower()  # Caught by either check

    def test_init_in_sub_package_is_not_dangerous(self):
        ws = Path(os.getcwd())
        dangerous, _ = _is_dangerous_filename("agent1/__init__.py", ws)
        assert not dangerous

    def test_empty_name_is_dangerous(self):
        ws = Path(os.getcwd())
        dangerous, _ = _is_dangerous_filename("", ws)
        assert dangerous

    def test_invalid_name_is_dangerous(self):
        ws = Path(os.getcwd())
        dangerous, _ = _is_dangerous_filename("/", ws)
        assert dangerous

    def test_all_common_bare_names_are_dangerous(self):
        ws = Path(os.getcwd())
        for name in [
            "config.py",
            "logger.py",
            "utils.py",
            "memory.py",
            "agent.py",
            "model.py",
            "cache.py",
            "tools.py",
        ]:
            dangerous, reason = _is_dangerous_filename(name, ws)
            assert dangerous, f"{name} should be dangerous but wasn't: {reason}"

    def test_different_workspace_root_detects_correctly(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            dangerous, _ = _is_dangerous_filename("types.py", ws)
            assert dangerous


class TestShadowingStdlibDir:
    """A path segment only 'shadows' when the directory does NOT already
    exist in the workspace — an existing package like ``agent_core/utils/``
    is a deliberate project choice and must not be renamed."""

    def test_existing_dir_is_not_a_shadow(self, tmp_path):
        (tmp_path / "agent_core" / "utils").mkdir(parents=True)
        assert _shadowing_stdlib_dir("agent_core/utils/lint_guard.py", tmp_path) == ""
        assert (
            _shadowing_stdlib_dir("agent_core/utils/module_similarity.py", tmp_path)
            == ""
        )

    def test_new_dir_is_a_shadow(self, tmp_path):
        assert _shadowing_stdlib_dir("logging/log.py", tmp_path) == "logging"

    def test_bare_name_is_not_a_shadow(self, tmp_path):
        assert _shadowing_stdlib_dir("constants.py", tmp_path) == ""

    def test_dangerous_filename_ignores_existing_project_package(self, tmp_path):
        (tmp_path / "agent_core" / "utils").mkdir(parents=True)
        dangerous, _ = _is_dangerous_filename(
            "agent_core/utils/lint_guard.py", tmp_path
        )
        assert not dangerous

    def test_dangerous_filename_flags_new_stdlib_dir(self, tmp_path):
        dangerous, reason = _is_dangerous_filename("logging/log.py", tmp_path)
        assert dangerous
        assert "shadows stdlib" in reason


class TestModifyMode:
    """--modify merges generated content into existing compile-OK modules as
    a reviewed diff instead of skipping them (default) or overwriting them
    wholesale (--force)."""

    @staticmethod
    def _run(tmp_path, stub_content, extra_args=(), auto="y", modify=True):
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import patch
        from agent_core.commands.implement_cmd import ImplementCommand

        pkg = tmp_path / "pkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        target = pkg / "mod_me.py"
        target.write_text("def foo():\n    return 1\n", encoding="utf-8")
        (tmp_path / "tasks.md").write_text(
            "1. `pkg/mod_me.py` — extend foo\n", encoding="utf-8"
        )

        async def chat(messages, **kwargs):
            return f"[FILE: pkg/mod_me.py]\n```python\n{stub_content}```\n"

        agent = SimpleNamespace(workspace=str(tmp_path), llm=SimpleNamespace(chat=chat))
        with patch("agent_core.commands.implement_cmd.auto_choice", return_value=auto):
            args = [str(tmp_path / "tasks.md"), *extra_args]
            if modify:
                args.insert(1, "--modify")
            ok = asyncio.run(ImplementCommand().execute(args, agent))
        return ok, target

    def test_applies_diff_after_approval(self, tmp_path):
        ok, target = self._run(tmp_path, "def foo():\n    return 2\n")
        assert ok is True
        assert target.read_text(encoding="utf-8") == "def foo():\n    return 2\n"

    def test_declines_without_approval(self, tmp_path):
        ok, target = self._run(tmp_path, "def foo():\n    return 2\n", auto="n")
        assert ok is True
        assert target.read_text(encoding="utf-8") == "def foo():\n    return 1\n"

    def test_unchanged_content_skipped(self, tmp_path):
        ok, target = self._run(tmp_path, "def foo():\n    return 1\n")
        assert ok is True
        assert target.read_text(encoding="utf-8") == "def foo():\n    return 1\n"

    def test_wholesale_rewrite_rejected_without_allow_rewrite(self, tmp_path):
        ok, target = self._run(
            tmp_path,
            "def totally_different_interface():\n    return [i for i in range(50)]\n",
        )
        assert ok is True
        assert target.read_text(encoding="utf-8") == "def foo():\n    return 1\n"

    def test_wholesale_rewrite_applies_with_allow_rewrite(self, tmp_path):
        ok, target = self._run(
            tmp_path,
            "def totally_different_interface():\n    return [i for i in range(50)]\n",
            extra_args=["--allow-rewrite"],
        )
        assert ok is True
        assert target.read_text(encoding="utf-8").startswith(
            "def totally_different_interface"
        )

    def test_keep_mode_still_applies_modify_diff(self, tmp_path):
        """--keep + --modify must NOT short-circuit: existing compile-OK
        modules are modify targets, not skips (observed: keep-mode run
        reported "already exists, compile OK" and did nothing)."""
        ok, target = self._run(
            tmp_path, "def foo():\n    return 2\n", extra_args=["--keep"]
        )
        assert ok is True
        assert target.read_text(encoding="utf-8") == "def foo():\n    return 2\n"

    def test_keep_without_modify_still_skips(self, tmp_path):
        ok, target = self._run(
            tmp_path,
            "def foo():\n    return 2\n",
            extra_args=["--keep"],
            modify=False,
        )
        assert ok is True
        assert target.read_text(encoding="utf-8") == "def foo():\n    return 1\n"


class TestFindSafeSubpackage:
    def setup_method(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name)

    def teardown_method(self):
        self._tmp.cleanup()

    def test_creates_agent1_if_none_exist(self):
        result = _find_safe_subpackage(self.ws)
        assert result == "agent1"
        assert (self.ws / "agent1").is_dir()
        assert (self.ws / "agent1" / "__init__.py").exists()

    def test_returns_existing_agent1(self):
        (self.ws / "agent1").mkdir(parents=True)
        (self.ws / "agent1" / "__init__.py").touch()
        result = _find_safe_subpackage(self.ws)
        assert result == "agent1"

    def test_returns_src_agent1_if_agent1_missing(self):
        (self.ws / "src").mkdir()
        (self.ws / "src" / "agent1").mkdir()
        result = _find_safe_subpackage(self.ws)
        assert result == "src/agent1"


class TestEnsurePackageInits:
    """Package-init touch loop must NOT packageify tests/ or src/ trees
    (observed: the run created tests/__init__.py + tests/unit/__init__.py,
    which break pytest implicit-sibling imports, and src/__init__.py +
    src/agent1/__init__.py noise)."""

    def test_creates_inits_for_normal_packages(self, tmp_path):
        (tmp_path / "pkg" / "sub").mkdir(parents=True)
        _ensure_package_inits(tmp_path / "pkg" / "sub", tmp_path)
        assert (tmp_path / "pkg" / "sub" / "__init__.py").exists()
        assert (tmp_path / "pkg" / "__init__.py").exists()

    def test_skips_tests_tree(self, tmp_path):
        (tmp_path / "tests" / "unit").mkdir(parents=True)
        _ensure_package_inits(tmp_path / "tests" / "unit", tmp_path)
        assert not (tmp_path / "tests" / "__init__.py").exists()
        assert not (tmp_path / "tests" / "unit" / "__init__.py").exists()

    def test_skips_src_tree(self, tmp_path):
        (tmp_path / "src" / "agent1" / "core").mkdir(parents=True)
        _ensure_package_inits(tmp_path / "src" / "agent1" / "core", tmp_path)
        assert not (tmp_path / "src" / "__init__.py").exists()
        assert not (tmp_path / "src" / "agent1" / "__init__.py").exists()
        assert not (tmp_path / "src" / "agent1" / "core" / "__init__.py").exists()

    def test_mixed_tree_only_normal_part_touched(self, tmp_path):
        (tmp_path / "tests").mkdir()
        (tmp_path / "app").mkdir()
        _ensure_package_inits(tmp_path / "app", tmp_path)
        _ensure_package_inits(tmp_path / "tests", tmp_path)
        assert (tmp_path / "app" / "__init__.py").exists()
        assert not (tmp_path / "tests" / "__init__.py").exists()

    def test_preserves_nonempty_init(self, tmp_path):
        (tmp_path / "pkg").mkdir()
        (tmp_path / "pkg" / "__init__.py").write_text("X = 1\n", encoding="utf-8")
        _ensure_package_inits(tmp_path / "pkg", tmp_path)
        assert (tmp_path / "pkg" / "__init__.py").read_text(
            encoding="utf-8"
        ) == "X = 1\n"


class TestDependencyCascadeSafety:
    """The post-loop dependency cleanup must NEVER delete a pre-existing file
    this run did not write (observed: an untouched agent.py was unlinked
    because it imported a wholesale-rewrite-rejected tool_loop.py)."""

    @staticmethod
    def _setup_workspace(tmp_path):
        pkg = tmp_path / "pkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "sibling.py").write_text(
            "def sibling_impl():\n    return 1\n", encoding="utf-8"
        )
        (pkg / "mod_me.py").write_text(
            "from pkg.sibling import sibling_impl\n\n"
            "def foo():\n    return sibling_impl()\n",
            encoding="utf-8",
        )
        (tmp_path / "tasks.md").write_text(
            "1. `pkg/mod_me.py` — extend foo\n"
            "2. `pkg/sibling.py` — extend sibling_impl\n",
            encoding="utf-8",
        )

    def test_rejected_modify_targets_never_deleted(self, tmp_path):
        """Regression: mod_me.py imports sibling.py; both generated contents
        are wholesale rewrites and get rejected.  Neither original may be
        touched, and a backup of both must exist under backups/."""
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import patch
        from agent_core.commands.implement_cmd import ImplementCommand

        self._setup_workspace(tmp_path)
        original_mod = (tmp_path / "pkg" / "mod_me.py").read_text(encoding="utf-8")
        original_sib = (tmp_path / "pkg" / "sibling.py").read_text(encoding="utf-8")

        async def chat(messages, **kwargs):
            last_user = messages[-1]["content"] if messages else ""
            if "pkg/sibling.py" in last_user:
                return (
                    "[FILE: pkg/sibling.py]\n```python\ndef "
                    "sibling_v2():\n    return 2\n```\n"
                )
            return (
                "[FILE: pkg/mod_me.py]\n```python\ndef mod_v2():\n    return 3\n```\n"
            )

        agent = SimpleNamespace(workspace=str(tmp_path), llm=SimpleNamespace(chat=chat))
        with patch("agent_core.commands.implement_cmd.auto_choice", return_value="n"):
            ok = asyncio.run(
                ImplementCommand().execute(
                    [str(tmp_path / "tasks.md"), "--modify"], agent
                )
            )

        assert ok is True
        # The two untouched originals must survive the dependency cascade.
        assert (tmp_path / "pkg" / "mod_me.py").read_text(
            encoding="utf-8"
        ) == original_mod
        assert (tmp_path / "pkg" / "sibling.py").read_text(
            encoding="utf-8"
        ) == original_sib
        # Pre-run backups of the existing targets exist.
        backups = list((tmp_path / "backups").glob("*.py"))
        assert len(backups) >= 2
        assert any("sibling_impl" in b.read_text(encoding="utf-8") for b in backups)

    def test_keep_mode_existing_file_importing_rejected_kept(self, tmp_path, capsys):
        """Without --modify, an existing compile-OK file is skipped; a NEW
        planned file that gets rejected must not cause the existing one to be
        deleted just because it imports the new module."""
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import patch
        from agent_core.commands.implement_cmd import ImplementCommand

        pkg = tmp_path / "pkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "existing.py").write_text(
            "from pkg.new_helper import helper\n\ndef foo():\n    return helper()\n",
            encoding="utf-8",
        )
        (tmp_path / "tasks.md").write_text(
            "1. `pkg/existing.py` — keep existing\n"
            "2. `pkg/new_helper.py` — add helper module\n",
            encoding="utf-8",
        )

        async def chat(messages, **kwargs):
            # Oversized content → rejected by the 50KB guard.
            blob = "x = 1\n" * 12000
            return f"[FILE: pkg/new_helper.py]\n```python\n{blob}```\n"

        agent = SimpleNamespace(workspace=str(tmp_path), llm=SimpleNamespace(chat=chat))
        with patch("agent_core.commands.implement_cmd.auto_choice", return_value="n"):
            ok = asyncio.run(
                ImplementCommand().execute(
                    [str(tmp_path / "tasks.md"), "--keep"], agent
                )
            )

        assert ok is True
        # new_helper was rejected (>50KB); the existing importer survives the
        # dependency cascade because it was never written this run.
        assert (tmp_path / "pkg" / "existing.py").exists()
        assert not (tmp_path / "pkg" / "new_helper.py").exists()
        assert (
            "KEPT: pkg/existing.py imports rejected module pkg/new_helper.py"
            in capsys.readouterr().out
        )

    def test_batch_filename_mismatch_ignored(self, tmp_path, capsys):
        """A [FILE:] name outside the planned batch must be ignored, not
        accepted (observed: the secrets.py batch returned a sanitizer.py
        block, silently dropping the planned file)."""
        import asyncio
        from types import SimpleNamespace
        from agent_core.commands.implement_cmd import ImplementCommand

        (tmp_path / "pkg").mkdir()
        (tmp_path / "tasks.md").write_text(
            "1. `pkg/newmod.py` — add module\n",
            encoding="utf-8",
        )

        async def chat(messages, **kwargs):
            return "[FILE: pkg/wrong_name.py]\n```python\ndef w():\n    return 1\n```\n"

        agent = SimpleNamespace(workspace=str(tmp_path), llm=SimpleNamespace(chat=chat))
        ok = asyncio.run(
            ImplementCommand().execute([str(tmp_path / "tasks.md")], agent)
        )

        assert ok is True
        assert not (tmp_path / "pkg" / "newmod.py").exists()
        assert not (tmp_path / "pkg" / "wrong_name.py").exists()
        out = capsys.readouterr().out
        assert "WARNING: [FILE: pkg/wrong_name.py] is not in the planned batch" in out


class TestFixBlockParsing:
    """Regression tests for fix-loop [PATCH:]/[FILE:] extraction.

    The 2026-08-23 incident: ``_RE_5.search(fixed, re.DOTALL)`` passed flags
    as the compiled pattern's *pos* argument (re.DOTALL == 16), so parsing
    skipped the first 16 characters -- every single-block response starting
    with "[PATCH: file.py]" was silently discarded and reported as
    "No [PATCH:] or [FILE:] found" even though the LLM returned valid code.
    """

    def test_patch_block_at_start_matches(self) -> None:
        from agent_core.commands.implement_cmd import _find_patch_block

        resp = (
            "[PATCH: tool_router.py]\n@@ -316,7 +316,7 @@\n-                prev = "
            "range(len(s2) + 1)\n+                prev = list(range(len(s2) + 1))\n"
        )
        m = _find_patch_block(resp)
        assert m is not None, "patch at position 0 must be found (pos=16 bug)"
        assert m.group(1).strip() == "tool_router.py"
        assert "prev = list(range" in m.group(2)

    def test_file_block_at_start_matches(self) -> None:
        from agent_core.commands.implement_cmd import _find_file_block

        resp = "[FILE: agent.py]\n```python\nimport os\n\ndef f():\n    return 1\n```\n"
        m = _find_file_block(resp)
        assert m is not None, "file block at position 0 must be found (pos=16 bug)"
        assert "def f():" in m.group(2)

    def test_patch_block_after_prose_matches(self) -> None:
        from agent_core.commands.implement_cmd import _find_patch_block

        resp = "Here is the minimal fix:\n[PATCH: x.py]\n@@ -1,1 +1,1 @@\n-old\n+new\n"
        m = _find_patch_block(resp)
        assert m is not None
        assert "+new" in m.group(2)

    def test_short_response_without_blocks_returns_none(self) -> None:
        from agent_core.commands.implement_cmd import (
            _find_patch_block,
            _find_file_block,
        )

        assert _find_patch_block("no code here") is None
        assert _find_file_block("no code here") is None

    def test_file_block_without_closing_fence_captures_to_end(self) -> None:
        from agent_core.commands.implement_cmd import _find_file_block

        resp = "[FILE: a.py]\n```python\ndef g():\n    return 2\n"
        m = _find_file_block(resp)
        assert m is not None
        assert "return 2" in m.group(2)


class TestBlockTargetMatches:
    """Invariant #3 in the fix loop: foreign block names must be rejected."""

    def test_exact_match(self) -> None:
        from agent_core.commands.implement_cmd import _block_target_matches

        assert _block_target_matches("agent.py", "agent.py")

    def test_backslash_normalization(self) -> None:
        from agent_core.commands.implement_cmd import _block_target_matches

        assert _block_target_matches(
            "agent_core\\llm\\provider.py", "agent_core/llm/provider.py"
        )

    def test_basename_fallback(self) -> None:
        from agent_core.commands.implement_cmd import _block_target_matches

        assert _block_target_matches("provider.py", "agent_core/llm/provider.py")

    def test_foreign_name_rejected(self) -> None:
        from agent_core.commands.implement_cmd import _block_target_matches

        assert not _block_target_matches("sanitizer.py", "secrets.py")

    def test_empty_capture_accepted(self) -> None:
        from agent_core.commands.implement_cmd import _block_target_matches

        assert _block_target_matches("", "agent.py")


class TestHoistedRegexes:
    """_CLASS_DEF_RE/_DEF_PARAMS_RE previously lost their flags to the pos
    argument (^class only matched at offset 0; def scan started at char 16)."""

    def test_class_def_found_mid_file(self) -> None:
        from agent_core.commands.implement_cmd import _CLASS_DEF_RE

        src = '"""Docstring."""\n\nimport os\n\nclass Widget:\n    pass\n'
        assert _CLASS_DEF_RE.findall(src) == ["Widget"]

    def test_class_def_at_file_start(self) -> None:
        from agent_core.commands.implement_cmd import _CLASS_DEF_RE

        assert _CLASS_DEF_RE.findall("class A:\n    pass\n") == ["A"]

    def test_def_params_on_short_line(self) -> None:
        from agent_core.commands.implement_cmd import _DEF_PARAMS_RE

        m = _DEF_PARAMS_RE.search("def f(a):")
        assert m is not None
        assert m.group(1) == "a"

    def test_trace_variable_source_survives_short_def(self) -> None:
        from agent_core.commands.implement_cmd import _trace_variable_source

        lines = ["def f(x):", "    return x"]
        out = _trace_variable_source(
            'y.py:1: Argument 1 to "f" has type "int"', lines, 1
        )
        assert isinstance(out, str)


class TestConsumeFixBlocks:
    """Consolidated fix-block application (root-cause + downstream share it)."""

    def _write(self, tmp_path, name="mod.py", text="a = 1\nb = 2\n"):
        p = tmp_path / name
        p.write_text(text, encoding="utf-8")
        return str(p)

    def test_try_patch_block_applies_hunk(self, tmp_path) -> None:
        from agent_core.commands.implement_cmd import _try_patch_block

        fpath = self._write(tmp_path)
        patch = "@@ -1,2 +1,2 @@\n-a = 1\n+a = 10\n b = 2"
        ok, note = _try_patch_block(patch, fpath, "a = 1\nb = 2\n")
        assert ok, note
        assert (tmp_path / "mod.py").read_text(encoding="utf-8").startswith("a = 10")

    def test_consume_file_block_success(self, tmp_path) -> None:
        from agent_core.commands.implement_cmd import _consume_fix_blocks

        fpath = self._write(tmp_path)
        resp = "[FILE: mod.py]\n```python\nimport os\n\na = 5\n```\n"
        ok, note = _consume_fix_blocks(
            resp, "mod.py", fpath, "a = 1\nb = 2\n", file_first=True
        )
        assert ok, note
        assert (tmp_path / "mod.py").read_text(encoding="utf-8") == "import os\n\na = 5"

    def test_consume_rolls_back_invalid_python(self, tmp_path) -> None:
        from agent_core.commands.implement_cmd import _consume_fix_blocks

        original = "a = 1\nb = 2\n"
        fpath = self._write(tmp_path, text=original)
        resp = "[FILE: mod.py]\n```python\ndef broken(:\n```\n"
        ok, note = _consume_fix_blocks(resp, "mod.py", fpath, original, file_first=True)
        assert not ok
        assert "rolled back" in note or "compile error" in note
        assert (tmp_path / "mod.py").read_text(encoding="utf-8") == original

    def test_consume_falls_back_to_patch_when_file_fails(self, tmp_path) -> None:
        from agent_core.commands.implement_cmd import _consume_fix_blocks

        fpath = self._write(tmp_path)
        resp = (
            "[FILE: mod.py]\n```python\ndef broken(:\n```\n"
            "\n[PATCH: mod.py]\n@@ -2,1 +2,1 @@\n-b = 2\n+b = 20\n"
        )
        ok, note = _consume_fix_blocks(
            resp, "mod.py", fpath, "a = 1\nb = 2\n", file_first=False
        )
        assert ok, note
        body = (tmp_path / "mod.py").read_text(encoding="utf-8")
        assert "b = 20" in body

    def test_consume_reports_missing_blocks(self, tmp_path) -> None:
        from agent_core.commands.implement_cmd import _consume_fix_blocks

        fpath = self._write(tmp_path)
        ok, note = _consume_fix_blocks(
            "I cannot fix this.", "mod.py", fpath, "", file_first=True
        )
        assert not ok
        assert "no [PATCH:] or [FILE:]" in note

    def test_consume_guards_foreign_filenames(self, tmp_path) -> None:
        from agent_core.commands.implement_cmd import _consume_fix_blocks

        fpath = self._write(tmp_path)
        (tmp_path / "other.py").write_text("x = 0\n", encoding="utf-8")
        resp = "[FILE: other.py]\n```python\nimport os\nx = 1\n```\n"
        ok, note = _consume_fix_blocks(
            resp, "mod.py", fpath, "a = 1\n", file_first=True
        )
        assert not ok
        assert (tmp_path / "other.py").read_text(encoding="utf-8") == "x = 0\n"


class TestChatFixTextRetries:
    """Single implementation of LLM round-trips shared by both fix paths."""

    def _agent(self, replies):
        from types import SimpleNamespace

        class FakeLLM:
            def __init__(self):
                self.replies = list(replies)
                self.prompts = []

            async def chat(self, msgs, **kw):
                self.prompts.append(msgs)
                return self.replies.pop(0)

        return SimpleNamespace(llm=FakeLLM())

    def test_tool_call_response_triggers_retry(self) -> None:
        import asyncio

        from agent_core.commands.implement_cmd import _chat_fix_text

        agent = self._agent(
            [
                '<tool_call>\n{"name": "edit"}\n</tool_call>',
                "[PATCH: mod.py]\n@@ -1,1 +1,1 @@\n-a\n+b",
            ]
        )
        out = asyncio.run(
            _chat_fix_text(agent, [{"role": "user", "content": "fix"}], "mod.py", "err")
        )
        assert "[PATCH:" in out
        assert len(agent.llm.prompts) == 2

    def test_blockless_response_gets_one_reminder(self) -> None:
        import asyncio

        from agent_core.commands.implement_cmd import _chat_fix_text

        agent = self._agent(
            [
                "Let me explain the issue in prose.",
                "[FILE: mod.py]\n```python\nimport os\nx = 1\n```",
            ]
        )
        out = asyncio.run(
            _chat_fix_text(agent, [{"role": "user", "content": "fix"}], "mod.py", "err")
        )
        assert "[FILE:" in out
        assert len(agent.llm.prompts) == 2

    def test_error_passthrough_skips_retries(self) -> None:
        import asyncio

        from agent_core.commands.implement_cmd import _chat_fix_text

        agent = self._agent(["[Error: gateway down]"])
        out = asyncio.run(
            _chat_fix_text(agent, [{"role": "user", "content": "fix"}], "mod.py", "err")
        )
        assert out.startswith("[Error")
        assert len(agent.llm.prompts) == 1


class TestNaturalLanguageMisuseGuard:
    """`implement <prose description>` must steer the user to `workflow` rather
    than raising a cryptic FileNotFoundError on the first word."""

    def test_prose_description_reports_hint(self, tmp_path, monkeypatch) -> None:
        import asyncio
        from types import SimpleNamespace

        from agent_core.commands.implement_cmd import ImplementCommand

        captured = {}

        def fake_error(self, msg):
            captured["msg"] = msg

        monkeypatch.setattr(ImplementCommand, "error", fake_error)

        agent = SimpleNamespace(workspace=str(tmp_path))
        ok = asyncio.run(
            ImplementCommand().execute(["a", "Openrouter", "LLM", "Provider"], agent)
        )
        assert ok is True
        assert "workflow" in captured["msg"]
        assert "File not found" not in captured["msg"]


class TestConftestRedirectOutsideTestWorkspace:
    """Regression: the autouse conftest fixture must NOT place harnessfix
    redirect copies inside the per-test ``tmp_path``.

    ``_suggest_consumers`` and ``_unwired_closure`` walk the workspace
    treating every ``.py`` as a real project module.  The fixture in
    ``conftest.py`` redirects ``harnessfix.repairs.*._TARGET`` (the real
    ``agent_core/llm/tool_loop.py``) to a per-test copy so repair tests
    don't mutate the real tree.  Earlier the copy lived inside
    ``tmp_path``; the real ``tool_loop.py`` is ~900 lines of Python full
    of the letters ``b`` and ``c`` (every other Python file is), so every
    generated file with a ``b``/``c`` token in its name got pinned as
    'referenced' and ``_unwired_closure`` refused to cascade.  The fix
    moves the redirect target into a ``tmp_path_factory``-provided dir
    that the walkers never see; this test pins that contract.
    """

    def test_redirect_target_lives_outside_per_test_workspace(
        self, tmp_path: Path
    ) -> None:
        # The autouse fixture has already redirected the modules' _TARGET
        # by the time this test body runs (this test IS subject to the
        # autouse fixture).  We inspect the live _TARGET values to pin
        # the contract: they must NOT be under the per-test tmp_path.
        import harnessfix.repairs.abandonment_resume as abandonment_resume
        import harnessfix.repairs.stuck_repeat as stuck_repeat
        import harnessfix.repairs.tool_interface as tool_interface

        tmp_resolved = tmp_path.resolve()
        for mod in (stuck_repeat, tool_interface, abandonment_resume):
            target = mod._TARGET
            # If the file does not exist locally the fixture skipped it
            # (real target not present in this checkout), so the
            # original path is left intact and the assertion below is
            # vacuous — only assert when the fixture actually redirected.
            if not target.exists():
                continue
            try:
                target.resolve().relative_to(tmp_resolved)
            except ValueError:
                pass  # good: lives outside tmp_path
            else:
                raise AssertionError(
                    f"{mod.__name__}._TARGET was redirected INSIDE the per-test "
                    f"workspace ({tmp_resolved}); this causes "
                    f"_suggest_consumers / _unwired_closure to see harnessfix "
                    f"internals as 'project code'. Target: {target}"
                )


class TestProposeMode:
    """`implement --propose` / `propose` generate + validate in memory and emit
    a bundle but NEVER write the working tree (stronger than a git-stash
    checkpoint)."""

    @staticmethod
    def _run(tmp_path, stub_content, extra_args=(), auto="y"):
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import patch
        from agent_core.commands.implement_cmd import ImplementCommand

        pkg = tmp_path / "pkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        target = pkg / "mod_me.py"
        target.write_text("def foo():\n    return 1\n", encoding="utf-8")
        (tmp_path / "tasks.md").write_text(
            "1. `pkg/mod_me.py` — extend foo\n", encoding="utf-8"
        )

        # The LLM returns a [FILE:] block; propose mode must NOT apply it.
        async def chat(messages, **kwargs):
            return f"[FILE: pkg/mod_me.py]\n```python\n{stub_content}```\n"

        agent = SimpleNamespace(workspace=str(tmp_path), llm=SimpleNamespace(chat=chat))
        with patch("agent_core.commands.implement_cmd.auto_choice", return_value=auto):
            args = [str(tmp_path / "tasks.md"), "--propose", *extra_args]
            ok = asyncio.run(ImplementCommand().execute(args, agent))
        return ok, target

    def test_propose_never_writes_tree(self, tmp_path):
        ok, target = self._run(tmp_path, "def foo():\n    return 2\n")
        assert ok is True
        # The existing file is byte-identical — propose did not touch it.
        assert target.read_text(encoding="utf-8") == "def foo():\n    return 1\n"

    def test_propose_emits_bundle(self, tmp_path):
        ok, target = self._run(
            tmp_path,
            "def foo():\n    return 2\n",
            extra_args=["--out", str(tmp_path / "bundle")],
        )
        assert ok is True
        base = tmp_path / "bundle"
        assert (base / "proposal.md").exists()
        assert (base / "proposal.patch").exists()
        patch = (base / "proposal.patch").read_text()
        # git-apply-compatible unified diff for the proposed change.
        assert "--- a/pkg/mod_me.py" in patch
        assert "+++ b/pkg/mod_me.py" in patch
        assert "+    return 2" in patch

    def test_propose_rejects_broken_syntax_in_bundle(self, tmp_path):
        """A generated file that does not compile is recorded as rejected,
        not written or silently dropped."""
        ok, target = self._run(
            tmp_path,
            "def foo(:\n    return 2\n",
            extra_args=["--out", str(tmp_path / "bundle2")],
        )
        assert ok is True
        md = (tmp_path / "bundle2" / "proposal.md").read_text()
        assert "## REJECTED" in md
        # Still never touched the tree.
        assert target.read_text(encoding="utf-8") == "def foo():\n    return 1\n"


class TestExtractFileContext:
    """``_extract_file_context`` pulls the paragraphs naming a target file."""

    def test_returns_empty_for_missing_inputs(self) -> None:
        assert _extract_file_context("", "a.py") == ""
        assert _extract_file_context("some text", "") == ""

    def test_returns_empty_when_file_is_not_mentioned(self) -> None:
        assert _extract_file_context("nothing about it here", "a.py") == ""

    def test_matches_on_basename_not_full_path(self) -> None:
        source = "The module mod.py holds the parser."
        context = _extract_file_context(source, "pkg/mod.py")
        assert context == source

    def test_snippets_are_deduplicated(self) -> None:
        # Two mentions inside one window collapse to a single snippet.
        source = "mod.py " * 2 + "tail"
        context = _extract_file_context(source, "mod.py", radius=200)
        assert "..." not in context
        assert context == source.strip()

    def test_at_most_three_distinct_snippets_are_joined(self) -> None:
        # Five DISTINCT windows around five mentions; only the first three
        # survive the ``parts[:3]`` cap.
        source = "\n\n".join(
            f"{tag} mod.py {tag}" for tag in ("AAA", "BBB", "CCC", "DDD", "EEE")
        )
        context = _extract_file_context(source, "mod.py", radius=5)
        assert context.count("mod.py") == 3
        assert context.count("\n\n...\n\n") == 2

    def test_identical_windows_collapse_to_one_snippet(self) -> None:
        filler = "x" * 50
        source = " ".join(f"{filler} mod.py {filler}" for _ in range(5))
        context = _extract_file_context(source, "mod.py", radius=5)
        assert context.count("mod.py") == 1
        assert context == "xxxx mod.py xxxx"


class TestExtractTaskLine:
    """``_extract_task_line`` finds the task-plan line for one file."""

    def test_prefers_the_full_path_over_the_basename(self) -> None:
        plan = "\n".join(
            [
                "1. `agent.py` — root agent",
                "2. `agent_core/agent.py` — package agent",
            ]
        )
        assert _extract_task_line(plan, "agent_core/agent.py") == (
            "2. `agent_core/agent.py` — package agent"
        )

    def test_falls_back_to_the_basename(self) -> None:
        plan = "3. `mod.py` — the module"
        assert _extract_task_line(plan, "pkg/mod.py") == "3. `mod.py` — the module"

    def test_numbered_line_without_backticks_is_not_a_hit(self) -> None:
        # The last-resort tier still requires the ``N. ` `` task-plan shape.
        plan = "12. mod.py — no backticks here"
        assert _extract_task_line(plan, "mod.py") == ""

    def test_last_resort_tier_matches_a_backticked_path_containing_the_name(
        self,
    ) -> None:
        # Lenient third tier: asked for ``agent.py`` it accepts the
        # ``agent_core/agent.py`` line because that is the only line naming it.
        plan = "1. `agent_core/agent.py` — package only"
        assert _extract_task_line(plan, "agent.py") == plan

    def test_returns_empty_when_the_plan_does_not_mention_the_file(self) -> None:
        assert _extract_task_line("1. `other.py` — unrelated", "mod.py") == ""
        assert _extract_task_line("", "mod.py") == ""
