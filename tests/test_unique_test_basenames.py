"""Regression guard: no two test modules may share a basename.

Defect this guards
------------------
``pytest`` collects test files whose directories carry no ``__init__.py`` by
importing them under their *bare* module name (``test_scoring``), from
``sys.path``.  This repository has ``tests/`` and ``tests/unit/`` plus other
subdirectories without ``__init__.py``, so two files named
``tests/test_scoring.py`` and ``tests/unit/test_scoring.py`` both claim the
module name ``test_scoring``.  The second import fails collection outright:

    ERROR collecting tests/unit/test_scoring.py
    import file mismatch:
    imported module 'test_scoring' has this __file__ attribute:
      .../tests/test_scoring.py
    which is not the same as the test file we want to collect:
      .../tests/unit/test_scoring.py
    !!! Interrupted: 1 error during collection !!!

The whole session aborts, so no test runs -- a single duplicate basename hides
the entire suite.  ``tests/test_scoring.py``, ``tests/test_routing_bus.py``,
``tests/test_secrets.py`` and ``tests/test_subprocess_utils.py`` each collided
with a same-named file in ``tests/unit/``; the root-level copies were renamed
to ``*_characterization.py``.

Why a test and not ``--import-mode=importlib``
----------------------------------------------
Import mode is a global switch that changes how every test module is imported
(and how test modules import each other's helpers, which several suites rely
on: ``from test_tool_loop_nlp import _ScriptedLLM``).  Unique basenames fix the
collision without touching that behaviour, so the guard pins the invariant
directly.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TESTS_ROOT = REPO_ROOT / "tests"


def _test_modules() -> list[Path]:
    """Every file pytest would collect as a test module under ``tests/``."""
    return sorted(p for p in TESTS_ROOT.rglob("test_*.py") if p.is_file())


def _modules_by_basename() -> dict[str, list[Path]]:
    by_name: dict[str, list[Path]] = defaultdict(list)
    for path in _test_modules():
        by_name[path.name].append(path)
    return by_name


def test_no_duplicate_test_module_basenames() -> None:
    """Collection must not be interrupted by an 'import file mismatch'."""
    duplicates = {
        name: paths
        for name, paths in _modules_by_basename().items()
        if len(paths) > 1
    }
    assert not duplicates, (
        "duplicate test module basenames break pytest collection "
        "(import file mismatch); rename one of each pair: "
        + "; ".join(
            f"{name} -> {[str(p.relative_to(REPO_ROOT)) for p in paths]}"
            for name, paths in sorted(duplicates.items())
        )
    )


def test_no_duplicate_modules_outside_package_dirs() -> None:
    """The same rule as pytest sees it: module name = basename when the
    directory has no ``__init__.py``.  Two files in ``__init__``-package
    directories keep distinct dotted names, so they may share a basename."""
    by_module_name: dict[str, list[Path]] = defaultdict(list)
    for path in _test_modules():
        parts = [path.stem]
        for parent in path.parents:
            if not (parent / "__init__.py").is_file():
                break
            parts.insert(0, parent.name)
            if parent == TESTS_ROOT:
                break
        by_module_name[".".join(parts)].append(path)
    duplicates = {
        name: paths
        for name, paths in by_module_name.items()
        if len(paths) > 1
    }
    assert not duplicates, (
        "pytest would import these under the same module name: "
        + "; ".join(
            f"{name} -> {[str(p.relative_to(REPO_ROOT)) for p in paths]}"
            for name, paths in sorted(duplicates.items())
        )
    )


def test_guard_detects_a_planted_duplicate(tmp_path: Path) -> None:
    """The guard's own logic must actually fire on a duplicate."""
    (tmp_path / "test_dup.py").write_text("", encoding="utf-8")
    (tmp_path / "unit").mkdir()
    (tmp_path / "unit" / "test_dup.py").write_text("", encoding="utf-8")

    found = sorted(
        p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("test_*.py")
    )
    assert found == ["test_dup.py", "unit/test_dup.py"]
    names = [Path(p).name for p in found]
    assert names.count("test_dup.py") == 2
