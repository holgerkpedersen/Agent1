"""Edge-branch coverage for ``agent_core.tools.git_merge``.

Complements ``tests/test_git_merge_tool.py`` (which drives the happy paths and
the hang regressions against a real repo) by hitting the eight branches that
suite never reaches:

* ``build_merge_argv`` rejecting a flag-shaped ``strategy`` and an empty
  ``branch`` (both raise before git is ever invoked),
* ``_run_git``'s two failure returns: ``TimeoutExpired`` and ``OSError``
  (git missing / cwd gone — reported, never raised),
* ``_state_lines`` when a merge is in progress but every conflict is already
  resolved (the "commit them with merge(action='continue')" line),
* ``_do_start``'s ``no_commit`` guidance branch (distinct from ``squash``).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from agent_core.tools import git_merge

requires_git = pytest.mark.skipif(
    shutil.which("git") is None,
    reason="git not installed",
)


# ---------------------------------------------------------------------------
# Real-repo helpers (kept local so this module stands alone)
# ---------------------------------------------------------------------------


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=dict(os.environ),
        timeout=60,
        stdin=subprocess.DEVNULL,
    )


def _init_repo(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    _git(d, "init", "-q", "-b", "main")
    _git(d, "config", "user.email", "tester@example.com")
    _git(d, "config", "user.name", "Tester")
    _git(d, "config", "commit.gpgsign", "false")
    return d


def _commit(d: Path, name: str, content: str) -> None:
    (d / name).write_text(content, encoding="utf-8")
    _git(d, "add", "-A")
    _git(d, "commit", "-q", "-m", content.strip())


def _merge_head_present(d: Path) -> bool:
    return _git(d, "rev-parse", "-q", "--verify", "MERGE_HEAD").returncode == 0


@pytest.fixture()
def conflict_repo(tmp_path: Path) -> Path:
    """Repo whose ``feature`` branch conflicts with ``main`` on f.txt."""
    d = _init_repo(tmp_path / "repo")
    _commit(d, "f.txt", "base\n")
    _git(d, "checkout", "-q", "-b", "feature")
    _commit(d, "f.txt", "theirs\n")
    _git(d, "checkout", "-q", "main")
    _commit(d, "f.txt", "ours\n")
    return d


@pytest.fixture()
def clean_repo(tmp_path: Path) -> Path:
    """Repo with one commit and no merge in progress."""
    d = _init_repo(tmp_path / "clean")
    _commit(d, "f.txt", "base\n")
    return d


# ---------------------------------------------------------------------------
# build_merge_argv: the two validation raises
# ---------------------------------------------------------------------------


class TestArgvValidationRaises:
    def test_flag_shaped_strategy_is_refused(self) -> None:
        """A strategy starting with '-' would be read as a merge flag."""
        with pytest.raises(ValueError) as exc:
            git_merge.build_merge_argv("start", branch="b", strategy="--ours")
        assert "strategy" in str(exc.value).lower()

    def test_empty_branch_is_refused(self) -> None:
        """Whitespace-only or missing branch raises (never a bare merge)."""
        for bad in ("", "   ", None):
            with pytest.raises(ValueError) as exc:
                git_merge.build_merge_argv("start", branch=bad)
            assert "branch" in str(exc.value).lower()

    def test_empty_branch_is_guidance_at_the_action_level(
        self,
        clean_repo: Path,
    ) -> None:
        """run_merge catches the same case and answers with guidance."""
        out = git_merge.run_merge(clean_repo, {"action": "start", "branch": "   "})
        assert "branch" in out.lower()
        assert "fatal" not in out.lower()


# ---------------------------------------------------------------------------
# _run_git: the two failure returns
# ---------------------------------------------------------------------------


class TestRunGitFailures:
    def test_timeout_is_reported_not_raised(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        def _boom(*_a: object, **_k: object) -> object:
            raise subprocess.TimeoutExpired(cmd=["git", "merge"], timeout=5)

        monkeypatch.setattr(git_merge.subprocess, "run", _boom)
        rc, out, err = git_merge._run_git(tmp_path, ["git", "merge"], 5)
        assert rc == -1
        assert out == ""
        assert "timed out" in err.lower()
        assert "5" in err

    def test_oserror_is_reported_not_raised(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        def _boom(*_a: object, **_k: object) -> object:
            raise FileNotFoundError(2, "No such file or directory", "git")

        monkeypatch.setattr(git_merge.subprocess, "run", _boom)
        rc, out, err = git_merge._run_git(tmp_path, ["git", "status"], 5)
        assert rc == -1
        assert out == ""
        assert "could not be started" in err.lower()


# ---------------------------------------------------------------------------
# _state_lines: in-progress merge with every conflict resolved
# ---------------------------------------------------------------------------


@requires_git
class TestStateLinesResolvedConflicts:
    def test_resolved_conflicts_say_commit_via_continue(
        self,
        conflict_repo: Path,
    ) -> None:
        git_merge.run_merge(conflict_repo, {"action": "start", "branch": "feature"})
        assert _merge_head_present(conflict_repo) is True
        # Resolve and STAGE, but do not commit: MERGE_HEAD stays, conflicts go.
        (conflict_repo / "f.txt").write_text("resolved\n", encoding="utf-8")
        _git(conflict_repo, "add", "-A")

        lines = git_merge._state_lines(conflict_repo)
        blob = "\n".join(lines)
        assert "Merge in progress: yes" in blob
        assert "continue" in blob.lower()
        assert "Unresolved conflicts" not in blob

        # ... and the status action surfaces the same guidance.
        out = git_merge.run_merge(conflict_repo, {"action": "status"})
        assert "continue" in out.lower()

    def test_unresolved_conflicts_still_list_files(
        self,
        conflict_repo: Path,
    ) -> None:
        """The sibling branch (conflicts present) keeps listing them."""
        git_merge.run_merge(conflict_repo, {"action": "start", "branch": "feature"})
        blob = "\n".join(git_merge._state_lines(conflict_repo))
        assert "Unresolved conflicts" in blob
        assert "f.txt" in blob


# ---------------------------------------------------------------------------
# _do_start: the no_commit guidance branch
# ---------------------------------------------------------------------------


@requires_git
class TestNoCommitGuidance:
    def test_no_commit_stages_without_committing_and_says_so(
        self,
        tmp_path: Path,
    ) -> None:
        d = _init_repo(tmp_path / "r")
        _commit(d, "f.txt", "base\n")
        _git(d, "checkout", "-q", "-b", "b3")
        _commit(d, "g.txt", "g\n")
        _git(d, "checkout", "-q", "main")

        # ``--no-commit`` alone still fast-forwards, so the merge is forced to
        # a real merge commit -- which is where --no-commit actually stops.
        out = git_merge.run_merge(
            d,
            {"action": "start", "branch": "b3", "ff": "no", "no_commit": True},
        )
        # The merge result is staged but not committed.
        status = _git(d, "status", "--porcelain").stdout
        assert "g.txt" in status
        head = _git(d, "log", "-1", "--pretty=%s").stdout
        assert "Merge" not in head
        assert "no-commit" in out.lower()
        assert "commit it yourself" in out.lower()

    def test_squash_message_wins_over_no_commit(
        self,
        tmp_path: Path,
    ) -> None:
        """squash is checked first; its note is the one that is appended."""
        d = _init_repo(tmp_path / "r")
        _commit(d, "f.txt", "base\n")
        _git(d, "checkout", "-q", "-b", "b3")
        _commit(d, "g.txt", "g\n")
        _git(d, "checkout", "-q", "main")

        out = git_merge.run_merge(
            d,
            {
                "action": "start",
                "branch": "b3",
                "squash": True,
                "no_commit": True,
            },
        )
        assert "squash" in out.lower()
        assert "--no-commit: the merge result is staged" not in out
