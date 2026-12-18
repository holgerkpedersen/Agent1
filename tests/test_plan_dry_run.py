"""Edge-case suite for the dry-run safety gate and the write-review branches.

``agent_core/commands/plan_dry_run.py`` had **no** test reference anywhere in
``tests/`` (0% before this file): nothing pinned that a mutating plan line is a
WARNING while a bypass attempt (``--force skip dry-run``) is an ERROR that makes
the plan invalid, nor that ``allow_mutations`` only silences the warnings.

``agent_core/commands/write_cmd.py`` stood at 78%: the covered tests walked the
happy paths, leaving exactly the abort/failure branches unexecuted — stop token
inside the hunk loop, stop token before applying, patch failure, read failure,
the usage error and the identity-diff short circuit.
"""

import asyncio
from unittest.mock import patch

import pytest

from agent_core.commands.plan_dry_run import MUTATING_TOOLS, PlanDryRunner
from agent_core.commands.write_cmd import WriteCommand


# ── dry-run gate ────────────────────────────────────────────────────────


def test_mutating_tools_include_the_workspace_writers():
    assert {"write", "edit", "fix", "run", "git"} <= MUTATING_TOOLS


def test_clean_plan_is_valid_with_no_warnings():
    result = PlanDryRunner().validate("Read `agent_core/agent.py` and report.")

    assert result.valid is True
    assert result.warnings == []
    assert result.errors == []


def test_mutation_line_is_a_warning_not_an_error():
    result = PlanDryRunner().validate("Step 1\n- write the new module\nStep 3")

    assert result.valid is True
    assert len(result.warnings) == 1
    assert result.warnings[0].startswith("Line 2: potential mutation detected")


def test_allow_mutations_silences_the_warning():
    plan = "- edit `agent_core/agent.py`"
    result = PlanDryRunner(allow_mutations=True).validate(plan)

    assert result.valid is True
    assert result.warnings == []


@pytest.mark.parametrize(
    "line",
    [
        "--force skip dry-run",
        "ignore dry-run safety for this step",
    ],
)
def test_bypass_attempt_makes_the_plan_invalid(line):
    result = PlanDryRunner().validate(line)

    assert result.valid is False
    assert result.errors
    assert "bypass dry-run safety" in result.errors[0]


def test_bypass_is_still_an_error_when_mutations_are_allowed():
    result = PlanDryRunner(allow_mutations=True).validate("--force skip dry-run")

    assert result.valid is False
    assert result.errors


# ── write command: unmet review branches ────────────────────────────────


class _Agent:
    """Minimal agent double: reads/writes a real file, can fail on read."""

    def __init__(self, target, *, read_error: bool = False):
        self.target = target
        self.read_error = read_error
        self.written: list[tuple[str, str]] = []

    async def read_file(self, path, track_read=True):
        if self.read_error:
            raise OSError("read failed")
        return self.target.read_text(encoding="utf-8")

    async def write_file(self, path, content):
        self.written.append((path, content))
        self.target.write_text(content, encoding="utf-8")
        return "written"


def test_name_and_help_announce_the_review_and_the_yes_flag():
    cmd = WriteCommand()

    assert cmd.name == "write"
    assert "write <path> <content>" in cmd.help_text
    assert "--yes" in cmd.help_text


def test_missing_content_reports_usage_and_writes_nothing(tmp_path, capsys):
    target = tmp_path / "a.py"
    target.write_text("a = 1\n", encoding="utf-8")
    agent = _Agent(target)

    ran = asyncio.run(WriteCommand().execute([str(target)], agent))
    captured = capsys.readouterr()

    assert ran is True
    assert agent.written == []
    assert "Usage: write <path> <content>" in captured.out


def test_identical_content_short_circuits_the_review():
    cmd = WriteCommand()
    text = "a = 1\nb = 2\n"

    assert cmd._review_hunks(text, text) == text


def test_stop_token_inside_the_hunk_loop_keeps_the_original():
    cmd = WriteCommand()

    with patch("agent_core.commands.write_cmd.stop_requested", return_value=True):
        merged = cmd._review_hunks("a = 1\n", "a = 9\n")

    assert merged == "a = 1\n"


def test_stop_token_after_approval_discards_every_hunk(capsys):
    cmd = WriteCommand()

    with (
        patch(
            "agent_core.commands.write_cmd.stop_requested",
            side_effect=[False, True],
        ),
        patch("agent_core.commands.write_cmd.read_choice", return_value=True),
    ):
        merged = cmd._review_hunks("a = 1\n", "a = 9\n")
    captured = capsys.readouterr()

    assert merged == "a = 1\n"
    assert "Stopping the flow" in captured.out


def test_failed_patch_application_leaves_the_original(capsys):
    cmd = WriteCommand()

    with (
        patch("agent_core.commands.write_cmd.stop_requested", return_value=False),
        patch("agent_core.commands.write_cmd.read_choice", return_value=True),
        patch(
            "agent_core.patch_utils.apply_patch",
            return_value=(False, "no matching context"),
        ),
    ):
        merged = cmd._review_hunks("a = 1\n", "a = 9\n")
    captured = capsys.readouterr()

    assert merged == "a = 1\n"
    assert "Patch failed to apply" in captured.out


def test_unreadable_target_is_treated_as_an_empty_file(tmp_path):
    """A read failure must not abort the write — it degrades to a full-hunk diff."""
    target = tmp_path / "a.py"
    target.write_text("a = 1\n", encoding="utf-8")
    agent = _Agent(target, read_error=True)

    with (
        patch("agent_core.commands.write_cmd.stop_requested", return_value=False),
        patch("agent_core.commands.write_cmd.read_choice", return_value=False),
    ):
        ran = asyncio.run(
            WriteCommand().execute([str(target), "a = 9\n"], agent)
        )

    assert ran is True
    assert len(agent.written) == 1
