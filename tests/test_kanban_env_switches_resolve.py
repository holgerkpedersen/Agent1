"""Regression: every Kanban switch must honour ``.env``, and mean the same thing.

``.env.example`` documents three switches an operator sets in ``.env``:

    KANBAN_SYNC_ENABLED=1
    KANBAN_CARD_WORK_EXECUTE=1
    KANBAN_WORKING_DIR=C:\\Dev\\Kanban\\data

None of them is bridged into ``os.environ``: ``agent_core.config`` returns a
*dict* used only inside ``load_agent_settings()``, and nothing calls
``load_dotenv``/``putenv``/``os.environ.update``.  ``4054853`` fixed the master
switch by resolving it "process env, else the repo .env" (``sync_enabled``).

The second switch and the queue directory were left on a bare
``os.environ``/config read, so editing ``.env`` exactly as documented did
nothing for them:

  * ``install_default_executor_if_enabled`` -> ``os.environ`` alone, so the
    documented ``KANBAN_CARD_WORK_EXECUTE=1`` stayed a DEAD SWITCH: a user
    opting in and restarting still only got the old claim-and-report.
  * ``kanban_bridge.DATA_DIR`` -> pydantic settings alone, so the documented
    ``KANBAN_WORKING_DIR`` wrote to the *default* queue instead.

The switches also disagreed on spelling: ``sync_enabled`` accepted only
``"1"`` while the execute gate accepted ``1/true/yes/on``, so the SAME
operator value could turn one gate on and the other off.  One resolver,
:func:`harnessfix.kanban_bridge.env_flag_enabled`, now answers all of them.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

AGENT1_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT1_ROOT))

from harnessfix import kanban_bridge as kb  # noqa: E402
from harnessfix import kanban_work_exec as exec_mod  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_gates(tmp_path, monkeypatch):
    """No ambient switch state, no developer ``.env``, no leaked executor."""
    exec_mod.reset_card_work_executor()
    for name in (
        "KANBAN_SYNC_ENABLED",
        "KANBAN_CARD_WORK_EXECUTE",
        "KANBAN_WORKING_DIR",
    ):
        monkeypatch.delenv(name, raising=False)
    # Default: a `.env` that does not exist, so each test opts in explicitly.
    monkeypatch.setattr(kb, "ENV_FILE_PATH", tmp_path / "absent.env")
    yield
    exec_mod.reset_card_work_executor()


def _write_env(tmp_path, text: str):
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# The second switch: .env alone must be enough to EXECUTE card work
# ---------------------------------------------------------------------------


class TestExecuteSwitchHonoursDotenv:
    def test_dotenv_execute_flag_installs_the_executor(self, tmp_path, monkeypatch):
        """The core regression: opting in via .env must actually opt in.

        Before the fix this returned ``False`` — ``install_...`` read
        ``os.environ`` alone, so the documented line was silently inert and a
        Work request was still only claimed and logged.
        """
        monkeypatch.setattr(
            kb,
            "ENV_FILE_PATH",
            _write_env(
                tmp_path,
                "KANBAN_SYNC_ENABLED=1\nKANBAN_CARD_WORK_EXECUTE=1\n",
            ),
        )

        assert exec_mod.install_default_executor_if_enabled() is True
        assert exec_mod.get_card_work_executor() is exec_mod.agent_turn_worker

    def test_process_env_wins_over_dotenv_for_execute(self, tmp_path, monkeypatch):
        """An explicit export must override the file, not be shadowed by it."""
        monkeypatch.setattr(
            kb,
            "ENV_FILE_PATH",
            _write_env(
                tmp_path,
                "KANBAN_SYNC_ENABLED=1\nKANBAN_CARD_WORK_EXECUTE=1\n",
            ),
        )
        monkeypatch.setenv("KANBAN_CARD_WORK_EXECUTE", "0")

        assert exec_mod.install_default_executor_if_enabled() is False

    def test_dotenv_execute_absent_stays_off(self, tmp_path, monkeypatch):
        """A comment-only / missing line must not install an executor."""
        monkeypatch.setattr(
            kb,
            "ENV_FILE_PATH",
            _write_env(
                tmp_path,
                "KANBAN_SYNC_ENABLED=1\n# KANBAN_CARD_WORK_EXECUTE=1\n",
            ),
        )

        assert exec_mod.install_default_executor_if_enabled() is False

    def test_dotenv_sync_off_disables_execute(self, tmp_path, monkeypatch):
        """Both gates still hold: .env sync=0 vetoes .env execute=1."""
        monkeypatch.setattr(
            kb,
            "ENV_FILE_PATH",
            _write_env(
                tmp_path,
                "KANBAN_SYNC_ENABLED=0\nKANBAN_CARD_WORK_EXECUTE=1\n",
            ),
        )

        assert exec_mod.install_default_executor_if_enabled() is False


# ---------------------------------------------------------------------------
# One vocabulary: the same value must mean the same thing to every gate
# ---------------------------------------------------------------------------


class TestSwitchSpellingAgrees:
    @pytest.mark.parametrize("value", ["1", "true", "TRUE", "True", "yes", "on"])
    def test_truthy_spellings_enable_both_gates(self, tmp_path, monkeypatch, value):
        """``sync_enabled`` used to accept only "1" while execute accepted more.

        The same documented value must not enable the second switch while
        leaving the master switch off.
        """
        monkeypatch.setattr(
            kb,
            "ENV_FILE_PATH",
            _write_env(
                tmp_path,
                f"KANBAN_SYNC_ENABLED={value}\nKANBAN_CARD_WORK_EXECUTE={value}\n",
            ),
        )

        assert kb.sync_enabled() is True
        assert exec_mod.install_default_executor_if_enabled() is True

    @pytest.mark.parametrize("value", ["0", "false", "no", "off", "", "nonsense"])
    def test_falsy_spellings_disable_both_gates(self, tmp_path, monkeypatch, value):
        monkeypatch.setattr(
            kb,
            "ENV_FILE_PATH",
            _write_env(
                tmp_path,
                f"KANBAN_SYNC_ENABLED={value}\nKANBAN_CARD_WORK_EXECUTE={value}\n",
            ),
        )

        assert kb.sync_enabled() is False
        assert exec_mod.install_default_executor_if_enabled() is False


# ---------------------------------------------------------------------------
# The queue directory: .env alone must be enough to redirect the queue
# ---------------------------------------------------------------------------


class TestWorkingDirHonoursDotenv:
    """``KANBAN_WORKING_DIR`` already resolved .env-aware before this change.

    Kept as a guard (not a red test): the three switches are documented
    together, so they must agree — this pins that the queue root keeps honouring
    ``.env`` while the two boolean gates are being brought in line with it.
    """

    def test_dotenv_working_dir_moves_the_queues(self, tmp_path, monkeypatch):
        shared = tmp_path / "shared-data"
        monkeypatch.setattr(
            kb,
            "ENV_FILE_PATH",
            _write_env(tmp_path, f"KANBAN_WORKING_DIR={shared}\n"),
        )
        # reload_queue_paths() rewrites module globals that the whole bridge
        # reads at call time, so a leaked value would point later tests at a
        # temp dir.  Restore the real paths unconditionally.
        saved = (
            kb.DATA_DIR,
            kb.CARD_ID_MAP_PATH,
            kb.QUEUE_AGENT1_TO_KANBAN,
            kb.QUEUE_KANBAN_TO_AGENT1,
        )
        try:
            assert kb.resolve_working_dir() == str(shared)

            kb.reload_queue_paths()

            assert kb.QUEUE_AGENT1_TO_KANBAN == shared / "queue-agent1-to-kanban"
            assert kb.QUEUE_KANBAN_TO_AGENT1 == shared / "queue-kanban-to-agent1"
        finally:
            kb.DATA_DIR, kb.CARD_ID_MAP_PATH = saved[0], saved[1]
            kb.QUEUE_AGENT1_TO_KANBAN, kb.QUEUE_KANBAN_TO_AGENT1 = saved[2], saved[3]
