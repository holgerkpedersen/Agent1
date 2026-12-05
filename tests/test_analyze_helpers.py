"""Tests for analyze_cmd helpers: import parsing and file reference extraction."""

import asyncio
from unittest.mock import AsyncMock

from agent_core.commands.analyze_cmd import (
    AnalyzeCommand,
    _parse_imports,
    _parse_file_refs,
)


class TestParseImports:
    def test_parses_standard_imports(self):
        src = """
from agent_core.commands.fix_cmd import FixCommand, extract_signatures
from agent_core.commands.registry import CommandRegistry
from agent_core.constants import KNOWN_MODELS
import os
import json
"""
        result = _parse_imports(src)
        assert "agent_core/commands/fix_cmd.py" in result
        assert "agent_core/commands/registry.py" in result
        assert "agent_core/constants.py" in result

    def test_excludes_stdlib_imports(self):
        src = (
            "import os\nimport json\nfrom typing "
            "import Optional\nfrom pathlib import Path"
        )
        result = _parse_imports(src)
        assert result == []

    def test_excludes_relative_imports(self):
        src = "from .base import Command\nfrom .registry import CommandRegistry"
        result = _parse_imports(src)
        assert result == []

    def test_top_level_package_import_resolves_to_init(self):
        src = "from agent_core import to_windows_path"
        result = _parse_imports(src)
        assert "agent_core/__init__.py" in result

    def test_includes_src_agent1_imports(self):
        src = "from src.agent1.core.embedding_service import EmbeddingService"
        result = _parse_imports(src)
        assert "src/agent1/core/embedding_service.py" in result

    def test_includes_tests_imports(self):
        src = "from tests.test_tool_router import TestToolRouter"
        result = _parse_imports(src)
        assert "tests/test_tool_router.py" in result

    def test_resolves_deeply_nested_imports(self):
        src = "from agent_core.llm.lmstudio import LMStudioProvider"
        result = _parse_imports(src)
        assert "agent_core/llm/lmstudio.py" in result

    def test_deduplicates_duplicate_imports(self):
        src = (
            "from agent_core.commands.fix_cmd import FixCommand\nfrom "
            "agent_core.commands.fix_cmd import extract_signatures"
        )
        result = _parse_imports(src)
        assert result.count("agent_core/commands/fix_cmd.py") == 1

    def test_excludes_non_project_third_party(self):
        src = (
            "from httpx import get\nfrom pydantic "
            "import BaseModel\nfrom numpy import array"
        )
        result = _parse_imports(src)
        assert result == []


class TestParseFileRefs:
    def test_extracts_explicit_paths(self):
        text = """
The fix command is in agent_core/commands/fix_cmd.py.
It extends Command from agent_core/commands/base.py.
It also references agent_core/exceptions.py for error types.
"""
        result = _parse_file_refs(text)
        assert "agent_core/commands/fix_cmd.py" in result
        assert "agent_core/commands/base.py" in result
        assert "agent_core/exceptions.py" in result

    def test_deduplicates(self):
        text = (
            "agent_core/commands/fix_cmd.py appears "
            "twice. agent_core/commands/fix_cmd.py again."
        )
        result = _parse_file_refs(text)
        assert result.count("agent_core/commands/fix_cmd.py") == 1

    def test_extracts_src_paths(self):
        text = "The memory module is in src/agent1/core/memory_store.py."
        result = _parse_file_refs(text)
        assert "src/agent1/core/memory_store.py" in result

    def test_extracts_tests_paths(self):
        text = "See tests/test_tool_router.py for test examples."
        result = _parse_file_refs(text)
        assert "tests/test_tool_router.py" in result

    def test_ignores_non_project_paths(self):
        text = (
            "stdlib has functools.py and pathlib.py, "
            "and pip installs site-packages/numpy/core.py"
        )
        result = _parse_file_refs(text)
        assert "functools.py" not in result
        assert "pathlib.py" not in result

    def test_empty_string_returns_empty(self):
        assert _parse_file_refs("") == []

    def test_extracts_agent1_paths(self):
        text = "Generated code goes into agent1/logger.py or agent1/memory.py."
        result = _parse_file_refs(text)
        assert "agent1/logger.py" in result
        assert "agent1/memory.py" in result


class TestQuotedPositionalPaths:
    """Regression: the REPL tokenizes with ``shlex.split(..., posix=False)``,
    which KEEPS the quotes, so ``analyze "C:\\dir\\a.py"`` handed the literal
    ``'"C:\\dir\\a.py"'`` to the file reader ("File not found", and on Windows
    ``OSError: [Errno 22] Invalid argument`` for write targets)."""

    def _agent(self, ws) -> AsyncMock:
        agent = AsyncMock()
        agent.workspace = str(ws)
        agent.read_file = AsyncMock(return_value="x = 1\n")
        agent.llm.analyze_code = AsyncMock(return_value="looks fine")
        return agent

    def test_analyze_reads_unquoted_path(self, tmp_path) -> None:
        target = tmp_path / "a module.py"  # space forces real quoting
        target.write_text("x = 1\n", encoding="utf-8")
        agent = self._agent(tmp_path)

        rc = asyncio.run(AnalyzeCommand().execute([f'"{target}"'], agent))

        assert rc is True
        assert agent.read_file.await_args.args[0] == str(target)
        assert agent.llm.analyze_code.await_count == 1

    def test_analyze_strips_quotes_from_output_file(
        self, tmp_path, monkeypatch
    ) -> None:
        # ``analyze``'s <output> arg must be a bare filename (paths with a
        # separator are rejected by design), so run from the tmp workspace.
        monkeypatch.chdir(tmp_path)
        target = tmp_path / "a module.py"
        target.write_text("x = 1\n", encoding="utf-8")
        agent = self._agent(tmp_path)

        rc = asyncio.run(
            AnalyzeCommand().execute([f'"{target}"', '"analysis_out.md"'], agent)
        )

        assert rc is True
        out = tmp_path / "analysis_out.md"
        assert out.is_file()
        assert "looks fine" in out.read_text(encoding="utf-8")
        # No quote-laden file may be created anywhere in the workspace.
        assert not list(tmp_path.glob('"*'))

    def test_analyze_refuses_to_overwrite_the_analysed_file(
        self, tmp_path, monkeypatch
    ) -> None:
        """Regression: ``analyze`` opens the output with ``open(..., "w")`` and
        had no guard, so ``analyze a.py a.py`` truncated the source file to an
        analysis report.  The input-clobber rule must stop it."""
        monkeypatch.chdir(tmp_path)
        target = tmp_path / "keep_me.py"
        target.write_text("x = 1\n", encoding="utf-8")
        agent = self._agent(tmp_path)

        rc = asyncio.run(AnalyzeCommand().execute([str(target), "keep_me.py"], agent))

        assert rc is True
        # Source intact — the analysis was printed, not written over it.
        assert target.read_text(encoding="utf-8") == "x = 1\n"

    def test_analyze_still_reruns_over_its_own_previous_output(
        self, tmp_path, monkeypatch
    ) -> None:
        """The clobber rule must NOT break the normal re-run: replacing an
        earlier analysis report is exactly what the command is for."""
        monkeypatch.chdir(tmp_path)
        target = tmp_path / "a module.py"
        target.write_text("x = 1\n", encoding="utf-8")
        (tmp_path / "analysis_out.md").write_text("old report", encoding="utf-8")
        agent = self._agent(tmp_path)

        rc = asyncio.run(
            AnalyzeCommand().execute([str(target), "analysis_out.md"], agent)
        )

        assert rc is True
        assert "looks fine" in (tmp_path / "analysis_out.md").read_text(
            encoding="utf-8"
        )
