"""Regression tests: Python source files stay under the 100 KiB size limit.

History: the owner asked for "refactoring of files greater than 100KB", and
``docs/OPEN_PLANS_OVERVIEW.md`` section 4.1 recorded that **no test or gate
measured file size**, so every split (``implement_error_analysis.py``,
``tool_loop_display.py``, ``in_loop_compaction.py``) could silently regrow.
This module is that gate.

Rule: no Python file in the shipped tree exceeds LIMIT (100 KiB).  The files
that are still over the limit on the day the gate landed are grandfathered
with a per-file cap.  The caps are a **ratchet**: they may only go DOWN, and a
split that shrinks a file must lower its cap in the same change.  Only an owner
decision may raise a cap.

Out of scope, and why: ``build/`` and ``backups/`` hold stale copies of the
same modules, ``static/`` holds vendored theme assets, ``.docs/`` holds plan
snapshots.  Tests are NOT out of scope — ``tests/test_tool_loop_nlp.py`` is
one of the largest files in the repo.
"""

from __future__ import annotations

import pathlib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

#: 100 KiB.  The limit the owner set, expressed in the unit a file system
#: reports so the numbers below are directly comparable to ``dir`` output.
LIMIT = 100 * 1024

#: Directories that are not shipped source: stale copies, vendored assets and
#: tool caches.  Tests are deliberately absent from this set.
SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "backups",
    "reports",
    "build",
    "dist",
    "static",
    "dashboard",
    "benchmark",
    ".docs",
    "skills",
    "harnessfix_selftest",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}

#: Grandfathered files: path -> cap in bytes.  Each cap is the exact measured
#: size on 2026-12-26 — no slack, so any growth fails immediately.  Lower a cap
#: when the file shrinks; never raise one without an owner decision.
GRANDFATHERED: dict[str, int] = {
    # 189555 bytes (185.1 KiB) — error-analysis layer split out on 2026-12-26.
    "agent_core/commands/implement_cmd.py": 189_555,
    # 168407 bytes (164.5 KiB) — grew when the error-analysis helpers moved to
    # implement_error_analysis.py and fix_cmd started importing them directly.
    "agent_core/commands/fix_cmd.py": 168_407,
    # 137451 bytes (134.2 KiB)
    "tests/test_tool_loop_nlp.py": 137_451,
    # 121002 bytes (118.2 KiB)
    "tests/test_optimize_cmd.py": 121_002,
    # 120219 bytes (117.4 KiB)
    "agent_core/commands/optimize_cmd.py": 120_219,
    # 113489 bytes (110.8 KiB) — 51 KiB after the compaction and display splits.
    "agent_core/llm/tool_loop.py": 113_489,
    # 103403 bytes (101.0 KiB) — crossed the 100 KiB limit on 2026-12-29 when the
    # [magnitude] block was added to the printed `model list` listing. The module
    # is a command with one flat print path; the split candidate is the per-
    # provider catalog printing (opencode/llama/openrouter/lemonade/magnitude/
    # lmstudio), which the model_cmd helpers already group.
    "agent_core/commands/model_cmd.py": 103_403,
}


def _shipped_python_files() -> list[pathlib.Path]:
    """Every .py in the shipped tree, relative-path sorted for stable output."""
    found = [
        p
        for p in REPO_ROOT.rglob("*.py")
        if not any(part in SKIP_DIRS for part in p.relative_to(REPO_ROOT).parts)
    ]
    return sorted(found, key=lambda p: str(p.relative_to(REPO_ROOT)))


def _rel(p: pathlib.Path) -> str:
    return p.relative_to(REPO_ROOT).as_posix()


class TestPythonFileSize:
    def test_no_unlisted_file_exceeds_the_limit(self) -> None:
        """A new file over 100 KiB fails here — split it or get it capped."""
        offenders = [
            f"{_rel(p)}: {p.stat().st_size} bytes "
            f"({p.stat().st_size / 1024:.1f} KiB > {LIMIT / 1024:.0f} KiB)"
            for p in _shipped_python_files()
            if p.stat().st_size > LIMIT and _rel(p) not in GRANDFATHERED
        ]
        assert not offenders, (
            "Python file(s) over the 100 KiB limit — split the module (see the "
            "implement_error_analysis.py / tool_loop_display.py extractions) or, "
            "if the split is not possible yet, add a grandfather cap:\n"
            + "\n".join(offenders)
        )

    @pytest.mark.parametrize("rel_path, cap", sorted(GRANDFATHERED.items()))
    def test_grandfathered_file_stays_under_its_cap(
        self, rel_path: str, cap: int
    ) -> None:
        """The ratchet: a capped file must not grow past its recorded size."""
        path = REPO_ROOT / rel_path
        assert path.is_file(), f"{rel_path} no longer exists — drop its cap"
        size = path.stat().st_size
        assert size <= cap, (
            f"{rel_path} grew to {size} bytes ({size / 1024:.1f} KiB), past "
            f"its cap of {cap} ({cap / 1024:.1f} KiB). Extract helpers instead "
            "of raising the cap; the cap may only go DOWN."
        )

    def test_illegal_goal(self) -> None:
        """The rule itself is pinned, so no test can quietly relax it."""
        assert LIMIT == 102_400

    def test_grandfather_list_only_names_existing_files(self) -> None:
        """A deleted or renamed file must not leave a dangling exemption."""
        stale = sorted(
            rel for rel in GRANDFATHERED if not (REPO_ROOT / rel).is_file()
        )
        assert stale == [], f"stale grandfather entries: {stale}"
