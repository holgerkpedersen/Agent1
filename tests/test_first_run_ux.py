"""Regression tests for the phase-2 first-run UX (docs/SETUP_READINESS_PLAN).

Two contracts are pinned here, both read-only:

* ``agent_core.cli.interactive._first_run_hint`` prints a three-line hint only
  when there is no ``.env`` anywhere up from the cwd AND no provider is
  reachable; any problem inside the check must stay silent (a broken hint can
  never stop the REPL).
* the ``doctor`` REPL command is registered, browser-safe (no stdin prompts)
  and reports the environment / .env / probe / hooks lines without writing
  anything — the probe is stubbed, so the test never touches the network.

Bugs these tests would have caught: a hint that fires on a configured
checkout, a hint that raises instead of degrading, a doctor command that
drops out of the registry again, or one that shells out to git in a temp dir.
"""

from __future__ import annotations

import pytest

from agent_core.cli.interactive import _env_file_exists, _first_run_hint


@pytest.fixture()
def isolated_cwd(tmp_path, monkeypatch):
    """Run in an empty directory with no .env in any ancestor."""
    monkeypatch.chdir(tmp_path)
    for key in ("AGENT_LLM_PROVIDER", "AGENT_WORKSPACE_ROOT"):
        monkeypatch.delenv(key, raising=False)
    return tmp_path


def _stub_probe(monkeypatch, reachable: bool) -> list[int]:
    """Replace the wizard probe with a stub; return its call counter."""
    from agent_core import setup_wizard

    calls: list[int] = []

    def fake_probe(provider=None):
        calls.append(1)
        return reachable, "stub"

    monkeypatch.setattr(setup_wizard, "probe_provider", fake_probe)
    return calls


# -- the first-run hint ---------------------------------------------------


def test_hint_walks_up_to_find_a_dotenv(isolated_cwd, monkeypatch) -> None:
    assert _env_file_exists() is False
    (isolated_cwd / ".env").write_text("AGENT_LLM_PROVIDER=lmstudio\n",
                                      encoding="utf-8")
    assert _env_file_exists() is True

    (isolated_cwd / ".env").unlink()
    nested = isolated_cwd / "pkg" / "sub"
    nested.mkdir(parents=True)
    (isolated_cwd / "pkg" / ".env").write_text("X=1\n", encoding="utf-8")
    monkeypatch.chdir(nested)
    assert _env_file_exists() is True, "an ancestor .env must count"


def test_hint_prints_three_lines_when_nothing_is_configured(
    isolated_cwd, monkeypatch, capsys
) -> None:
    calls = _stub_probe(monkeypatch, reachable=False)

    _first_run_hint()

    out = capsys.readouterr().out
    lines = [ln for ln in out.splitlines() if ln.strip()]
    assert len(lines) == 3, out
    assert "no .env file and no provider reachable" in lines[0]
    assert "--setup" in lines[1]
    assert "restart" in lines[2]
    assert calls, "an unconfigured checkout must be probed once"


def test_hint_is_silent_when_a_dotenv_exists(isolated_cwd, monkeypatch, capsys) -> None:
    (isolated_cwd / ".env").write_text("AGENT_LLM_PROVIDER=lmstudio\n",
                                      encoding="utf-8")
    calls = _stub_probe(monkeypatch, reachable=False)

    _first_run_hint()

    assert capsys.readouterr().out == ""
    assert calls == [], "a configured checkout must not probe the provider"


def test_hint_is_silent_when_the_provider_is_reachable(
    isolated_cwd, monkeypatch, capsys
) -> None:
    _stub_probe(monkeypatch, reachable=True)

    _first_run_hint()

    assert capsys.readouterr().out == ""


def test_hint_never_raises_when_the_probe_explodes(
    isolated_cwd, monkeypatch, capsys
) -> None:
    from agent_core import setup_wizard

    def boom(provider=None):
        raise RuntimeError("probe blew up")

    monkeypatch.setattr(setup_wizard, "probe_provider", boom)

    _first_run_hint()  # must not raise

    assert capsys.readouterr().out == ""


# -- the doctor command ---------------------------------------------------


class _StubAgent:
    """DoctorCommand only needs an object; it reads no agent state."""


def test_doctor_is_registered_and_browser_safe() -> None:
    from agent_core.cli.interactive import _build_registry
    from agent_core.commands.catalog import needs_terminal_input

    command = _build_registry().get("doctor")
    assert command is not None, "the doctor command must stay registered"
    assert command.name == "doctor"
    assert not needs_terminal_input(command), (
        "doctor must never prompt on stdin (the dashboard may run it)"
    )
    assert "python agent.py --setup" in command.help_text


@pytest.mark.asyncio
async def test_doctor_reports_every_line_and_writes_nothing(
    isolated_cwd, monkeypatch, capsys
) -> None:
    from agent_core.commands.doctor_cmd import DoctorCommand

    _stub_probe(monkeypatch, reachable=False)
    before = sorted(p.name for p in isolated_cwd.iterdir())

    done = await DoctorCommand().execute(["--no-probe"], _StubAgent())

    out = capsys.readouterr().out
    assert done is True
    assert "=== Agent1 doctor (read-only) ===" in out
    for name in ("environment", ".env", "probe", "hooks"):
        assert f"{name}:" in out, out
    assert "present" not in out.split(".env:", 1)[1].splitlines()[0], (
        "an absent .env must not be reported as present"
    )
    assert sorted(p.name for p in isolated_cwd.iterdir()) == before, (
        "doctor is read-only: it must not create files"
    )


@pytest.mark.asyncio
async def test_doctor_without_no_probe_calls_the_probe(
    isolated_cwd, monkeypatch, capsys
) -> None:
    from agent_core.commands.doctor_cmd import DoctorCommand

    calls = _stub_probe(monkeypatch, reachable=True)

    await DoctorCommand().execute([], _StubAgent())

    out = capsys.readouterr().out
    assert calls, "a plain /doctor run must probe the provider"
    assert "stub" in out


@pytest.mark.asyncio
async def test_doctor_reports_a_present_dotenv_provider(
    isolated_cwd, monkeypatch, capsys
) -> None:
    from agent_core.commands.doctor_cmd import DoctorCommand

    (isolated_cwd / ".env").write_text(
        "AGENT_LLM_PROVIDER=lmstudio\n", encoding="utf-8")
    _stub_probe(monkeypatch, reachable=True)

    await DoctorCommand().execute(["--no-probe"], _StubAgent())

    out = capsys.readouterr().out
    assert "present (provider: lmstudio)" in out, out
