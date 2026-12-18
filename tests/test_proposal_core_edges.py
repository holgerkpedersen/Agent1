"""Edge-case suite for propose mode: the gate branches, the validation hooks
and the bundle/emit paths that ``tests/test_propose.py`` never executed.

``tests/test_propose.py`` locks the happy paths (clean accept, syntax reject,
wholesale-rewrite reject, auto-repair of a bare root name, bundle + patch
emission, the never-write invariant).  This file covers what that suite left
dark:

* ``gate_file`` — the *skipped* outcome (auto-repair target already exists),
  the stdlib-shadow directory repair (``argparse/x.py`` -> ``argparse_utils/``),
  the near-duplicate-function gate, the 50KB size gate, the "empty response"
  gate, the near-duplicate-module gate, and the accepted-with-good-similarity
  rewrite path for an existing file;
* ``in_memory_apply_patch`` — the "no existing text", anchored-fallback and
  "patch produced no change" errors;
* ``run_proposal_tests`` — the no-``tests/`` shortcut and a real temp-workspace
  pytest overlay run (pass and fail);
* ``run_proposal_security`` — the reused fast security gate;
* ``build_bundle`` / ``emit_proposal`` — meta blocks (tests, security, dirty
  git status), rationale, the "no diff" marker, and the default output dir;
* ``ProposeCommand`` — ``--propose`` forwarding (prepended once, never twice).
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from agent_core.commands import proposal_core as pc
from agent_core.commands.propose_cmd import ProposeCommand


def _write_tree(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


# --------------------------------------------------------------------------- #
# gate_file — skipped outcome
# --------------------------------------------------------------------------- #
def test_gate_skips_when_autorepair_target_already_exists(tmp_path: Path) -> None:
    """A bare root name is repaired into agent1/ — but only into a *free* slot.

    If agent1/foo.py already exists with real content (>100 bytes), the gate
    must return ``skipped`` (never overwrite), and report the original name as
    the effective one.
    """
    _write_tree(tmp_path, {"agent1/foo.py": "x = 1\n" * 40})

    status, reason, eff = pc.gate_file(
        "foo.py", "def q():\n    return 1\n", str(tmp_path)
    )

    assert status == "skipped"
    assert "already exists" in reason
    assert eff == "foo.py"


# --------------------------------------------------------------------------- #
# gate_file — stdlib shadow repair
# --------------------------------------------------------------------------- #
def test_gate_repairs_stdlib_shadow_directory(tmp_path: Path) -> None:
    """`argparse/mod.py` would shadow stdlib argparse -> renamed argparse_utils/."""
    status, _, eff = pc.gate_file(
        "argparse/mod.py", "def q():\n    return 1\n", str(tmp_path)
    )

    assert status == "accepted"
    assert eff == "argparse_utils/mod.py"


# --------------------------------------------------------------------------- #
# gate_file — content size / empty / near-duplicate functions
# --------------------------------------------------------------------------- #
def test_gate_rejects_empty_response(tmp_path: Path) -> None:
    status, reason, _ = pc.gate_file("pkg/mod.py", "x=1", str(tmp_path))

    assert status == "rejected"
    assert "empty response" in reason


def test_gate_rejects_oversized_module(tmp_path: Path) -> None:
    huge = "x = 1\n" * 9000  # ~54KB, above the 50KB ceiling

    status, reason, _ = pc.gate_file("pkg/mod.py", huge, str(tmp_path))

    assert status == "rejected"
    assert "max 50KB" in reason


def test_gate_rejects_many_near_duplicate_functions(tmp_path: Path) -> None:
    """>20 defs where >10 share a prefix is a copy-paste module, not code."""
    defs = "".join(f"def dup_{i}():\n    return {i}\n" for i in range(1, 12))
    extra = "".join(f"def other{i}():\n    return {i}\n" for i in range(10))
    content = defs + extra
    assert content.count("def ") > 20

    status, reason, _ = pc.gate_file("pkg/mod.py", content, str(tmp_path))

    assert status == "rejected"
    assert "near-duplicate functions" in reason


def test_gate_accepts_few_repeated_functions(tmp_path: Path) -> None:
    """The near-duplicate gate must not fire on an ordinary helper module."""
    content = "".join(f"def dup_{i}():\n    return {i}\n" for i in range(1, 6))

    status, _, _ = pc.gate_file("pkg/mod.py", content, str(tmp_path))

    assert status == "accepted"


# --------------------------------------------------------------------------- #
# gate_file — near-duplicate module gate
# --------------------------------------------------------------------------- #
def test_gate_rejects_near_duplicate_of_existing_module(tmp_path: Path) -> None:
    _write_tree(tmp_path, {"path_utils.py": "def helper():\n    return 1\n"})

    status, reason, _ = pc.gate_file(
        "pkg/path_guard.py", "def guard():\n    return 2\n", str(tmp_path)
    )

    assert status == "rejected"
    assert "near-duplicate of existing module" in reason


# --------------------------------------------------------------------------- #
# gate_file — rewrite similarity + non-python passthrough
# --------------------------------------------------------------------------- #
def test_gate_accepts_high_similarity_rewrite(tmp_path: Path) -> None:
    """A small edit to an existing file is a normal diff, not a rewrite."""
    _write_tree(tmp_path, {"pkg/keep.py": "A = 1\nB = 2\nC = 3\n"})

    status, reason, _ = pc.gate_file(
        "pkg/keep.py", "A = 1\nB = 2\nC = 3\nD = 4\n", str(tmp_path)
    )

    assert status == "accepted", reason


def test_gate_force_mode_skips_the_rewrite_guard(tmp_path: Path) -> None:
    _write_tree(tmp_path, {"pkg/keep.py": "A = 1\nB = 2\nC = 3\nD = 4\n"})

    status, _, _ = pc.gate_file(
        "pkg/keep.py",
        "import os\n\ndef totally_different():\n    return os.getcwd()\n",
        str(tmp_path),
        force_mode=True,
    )

    assert status == "accepted"


def test_gate_rejects_non_python_targets(tmp_path: Path) -> None:
    """The gate only proposes ``.py`` modules: a ``.md`` target is invalid.

    Documented behaviour, not an accident — ``gate_file`` derives the module
    name with ``removesuffix('.py')`` and rejects when the suffix was absent,
    so a docs/markdown artifact can never enter a proposal bundle.
    """
    status, reason, eff = pc.gate_file(
        "docs/notes.md", "# Notes\n\nSome text.\n", str(tmp_path)
    )

    assert status == "rejected"
    assert "invalid target name" in reason
    assert eff == "docs/notes.md"


# --------------------------------------------------------------------------- #
# in_memory_apply_patch — error paths
# --------------------------------------------------------------------------- #
def test_in_memory_apply_patch_requires_existing_text() -> None:
    ok, msg = pc.in_memory_apply_patch("mod.py", "", "@@ -1,1 +1,1 @@\n-a\n+b\n")

    assert not ok
    assert "does not exist on disk" in msg


def test_in_memory_apply_patch_reports_no_change() -> None:
    """A hunk that removes and re-adds the same line is a no-op patch."""
    ok, msg = pc.in_memory_apply_patch(
        "mod.py", "x = 1\n", "@@ -1,1 +1,1 @@\n-x = 1\n+x = 1\n"
    )

    assert not ok
    assert msg == "patch produced no change"


def test_in_memory_apply_patch_rejects_a_hunk_with_no_body() -> None:
    """A context-only hunk carries no edit, so patch_utils refuses it."""
    ok, msg = pc.in_memory_apply_patch(
        "mod.py", "x = 1\n", "@@ -1,1 +1,1 @@\n x = 1\n"
    )

    assert not ok
    assert "No valid hunks" in msg


def test_in_memory_apply_patch_unapplicable_patch_fails(
    tmp_path: Path, capsys
) -> None:
    ok, msg = pc.in_memory_apply_patch(
        "mod.py", "x = 1\n", "@@ -1,1 +1,1 @@\n-not_here\n+something\n"
    )

    assert not ok
    assert isinstance(msg, str) and msg


# --------------------------------------------------------------------------- #
# run_proposal_tests — validation hooks
# --------------------------------------------------------------------------- #
def test_run_proposal_tests_without_tests_dir(tmp_path: Path) -> None:
    passed, detail = pc.run_proposal_tests(str(tmp_path), {"a.py": "x = 1\n"})

    assert passed is None
    assert "no tests/ directory" in detail


def test_run_proposal_tests_reports_a_passing_overlay(tmp_path: Path) -> None:
    _write_tree(
        tmp_path,
        {
            "conftest.py": "import sys\nfrom pathlib import Path\n"
            "sys.path.insert(0, str(Path(__file__).parent))\n",
            "mod.py": "def value():\n    return 1\n",
            "tests/test_mod.py": (
                "from mod import value\n\n\ndef test_value():\n"
                "    assert value() == 1\n"
            ),
        },
    )

    passed, detail = pc.run_proposal_tests(
        str(tmp_path), {"mod.py": "def value():\n    return 1\n"}
    )

    assert passed is True, detail
    assert "pytest rc=0" in detail


def test_run_proposal_tests_reports_a_failing_overlay(tmp_path: Path) -> None:
    _write_tree(
        tmp_path,
        {
            "conftest.py": "import sys\nfrom pathlib import Path\n"
            "sys.path.insert(0, str(Path(__file__).parent))\n",
            "mod.py": "def value():\n    return 1\n",
            "tests/test_mod.py": (
                "from mod import value\n\n\ndef test_value():\n"
                "    assert value() == 1\n"
            ),
        },
    )

    # The overlay breaks the function the copied test asserts on.
    passed, detail = pc.run_proposal_tests(
        str(tmp_path), {"mod.py": "def value():\n    return 2\n"}
    )

    assert passed is False, detail
    assert "pytest rc=" in detail


# --------------------------------------------------------------------------- #
# run_proposal_security
# --------------------------------------------------------------------------- #
def test_run_proposal_security_reuses_the_fast_gate() -> None:
    passed, detail = pc.run_proposal_security()

    assert passed is True, detail
    assert "security gate passed" in detail


# --------------------------------------------------------------------------- #
# build_bundle / emit_proposal — meta blocks and defaults
# --------------------------------------------------------------------------- #
def test_build_bundle_renders_tests_security_status_and_rationale(
    tmp_path: Path,
) -> None:
    _write_tree(tmp_path, {"a.py": "x = 1\n"})
    meta = {
        "command": "implement --propose",
        "timestamp": "2026-01-02 03:04:05",
        "model": "test-model",
        "ts": "20260102_030405",
        "git_head": "abc1234",
        "git_status": " M a.py",
        "test_result": (True, "pytest rc=0"),
        "security_result": (False, "allowlist rejected ls"),
        "rationale": {"a.py": "bump the constant"},
    }

    md = pc.build_bundle({"a.py": "x = 2\n"}, str(tmp_path), {"a.py": "accepted"}, meta)

    assert "**model**: test-model" in md
    assert "**base HEAD**: `abc1234`" in md
    assert "**Base working-tree status (must match before merge):**" in md
    assert " M a.py" in md
    assert "**tests**: PASS — pytest rc=0" in md
    assert "**security**: FAIL — allowlist rejected ls" in md
    assert "**Rationale**: bump the constant" in md
    assert "git apply reports/proposals/20260102_030405/proposal.patch" in md
    assert "**Summary**: 1 accepted, 0 rejected, 0 skipped." in md


def test_build_bundle_marks_an_unchanged_file(tmp_path: Path) -> None:
    _write_tree(tmp_path, {"a.py": "x = 1\n"})

    md = pc.build_bundle(
        {"a.py": "x = 1\n"}, str(tmp_path), {"a.py": "accepted"}, {}
    )

    assert "_(no diff — file unchanged)_" in md


def test_build_bundle_counts_skipped_files(tmp_path: Path) -> None:
    md = pc.build_bundle(
        {"b.py": "x = 2\n"},
        str(tmp_path),
        {"b.py": "skipped — already exists"},
        {},
    )

    assert "**Summary**: 0 accepted, 0 rejected, 1 skipped." in md
    assert "## SKIPPED — ALREADY EXISTS: `b.py`" in md


def test_emit_proposal_defaults_to_reports_dir_under_the_workspace(
    tmp_path: Path, capsys
) -> None:
    """With no ``out_dir`` the bundle lands in <ws>/reports/proposals/<ts>."""
    _write_tree(tmp_path, {"src.py": "x = 1\n"})

    base = Path(
        pc.emit_proposal(
            {"src.py": "x = 2\n"},
            str(tmp_path),
            {"src.py": "accepted"},
            meta={"ts": "20260102_030405"},
        )
    )

    assert base == tmp_path / "reports" / "proposals" / "20260102_030405"
    assert (base / "proposal.md").exists()
    assert (base / "proposal.patch").exists()
    # The proposed change itself was NOT applied to the tracked file.
    assert (tmp_path / "src.py").read_text(encoding="utf-8") == "x = 1\n"
    out = capsys.readouterr().out
    assert "PROPOSAL emitted (tree NOT modified)" in out
    assert "accepted=1 rejected=0 skipped=0" in out
    assert "+ src.py" in out


def test_emit_proposal_lists_rejected_files_in_the_summary(tmp_path: Path, capsys):
    pc.emit_proposal(
        {"bad.py": "def h(\n"},
        str(tmp_path),
        {"bad.py": "rejected — does not compile"},
        meta={"ts": "t_reject"},
        out_dir=str(tmp_path / "out"),
    )

    out = capsys.readouterr().out
    assert "rejected=1" in out
    assert "- bad.py: rejected — does not compile" in out


def test_emit_proposal_fills_git_metadata_when_absent(tmp_path: Path) -> None:
    """A non-git directory must degrade to 'unknown' / empty, never raise."""
    base = Path(
        pc.emit_proposal(
            {"a.py": "x = 2\n"},
            str(tmp_path),
            {"a.py": "accepted"},
            meta={"ts": "t_meta"},
            out_dir=str(tmp_path / "out"),
        )
    )
    md = (base / "proposal.md").read_text(encoding="utf-8")

    assert "**base HEAD**: `" in md
    assert "**generated**:" in md


# --------------------------------------------------------------------------- #
# ProposeCommand — the thin wrapper
# --------------------------------------------------------------------------- #
def test_propose_command_name_and_help_text() -> None:
    cmd = ProposeCommand()

    assert cmd.name == "propose"
    assert "--modify" in cmd.help_text and "--out" in cmd.help_text
    assert "never writes the tree" in cmd.help_text


def test_propose_command_prepends_the_propose_flag(monkeypatch) -> None:
    from agent_core.commands import implement_cmd as impl

    seen: list[list[str]] = []

    async def fake_execute(self, args, agent):
        seen.append(list(args))
        return True

    monkeypatch.setattr(impl.ImplementCommand, "execute", fake_execute)

    out = asyncio.run(ProposeCommand().execute(["taskplan.md"], object()))

    assert out is True
    assert seen == [["--propose", "taskplan.md"]]


def test_propose_command_does_not_duplicate_an_existing_flag(monkeypatch) -> None:
    from agent_core.commands import implement_cmd as impl

    seen: list[list[str]] = []

    async def fake_execute(self, args, agent):
        seen.append(list(args))
        return True

    monkeypatch.setattr(impl.ImplementCommand, "execute", fake_execute)

    asyncio.run(
        ProposeCommand().execute(["--propose", "taskplan.md", "--out", "d"], object())
    )

    assert seen == [["--propose", "taskplan.md", "--out", "d"]]
