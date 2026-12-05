"""Regression tests for agent_core.setup_wizard (plan phase 1).

No network: probes are injected; git steps run against a tmp_path repo.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from agent_core import setup_wizard as sw


@pytest.fixture()
def fake_repo(tmp_path: Path) -> Path:
    """Minimal clone-like checkout with the real tracked .env.example."""
    (tmp_path / ".git").mkdir()
    example = Path(__file__).resolve().parents[1] / ".env.example"
    assert example.exists(), "the template must stay tracked in the repo root"
    (tmp_path / ".env.example").write_text(example.read_text(encoding="utf-8"),
                                           encoding="utf-8")
    return tmp_path


# ---------------------------------------------------------------------------
# Step 1 — environment check
# ---------------------------------------------------------------------------


class TestEnvironment:
    def test_python_version_ok_accepts_supported(self):
        assert sw.python_version_ok((3, 12, 0)) is True
        assert sw.python_version_ok((3, 14, 1)) is True

    def test_python_version_ok_rejects_old(self):
        assert sw.python_version_ok((3, 11, 9)) is False

    def test_check_environment_passes_on_this_interpreter(self):
        # The test suite itself runs on a supported interpreter with deps.
        res = sw.check_environment()
        assert res.ok, res.message


# ---------------------------------------------------------------------------
# Step 2 — .env creation
# ---------------------------------------------------------------------------


class TestCreateEnvFile:
    def test_copies_example_and_fixes_workspace_placeholder(self, fake_repo):
        placeholder = (fake_repo / ".env.example").read_text(encoding="utf-8")
        assert sw.WORKSPACE_PLACEHOLDER in placeholder
        res = sw.create_env_file(fake_repo)
        assert res.ok
        text = (fake_repo / ".env").read_text(encoding="utf-8")
        # A verbatim copy must be valid: no invalid absolute path left.
        assert sw.WORKSPACE_PLACEHOLDER not in text
        assert str(fake_repo).replace("\\", "/") in text

    def test_never_overwrites_existing_env(self, fake_repo):
        (fake_repo / ".env").write_text("SENTINEL=1\n", encoding="utf-8")
        res = sw.create_env_file(fake_repo)
        assert res.ok and "kept untouched" in res.message
        assert (fake_repo / ".env").read_text(encoding="utf-8") == "SENTINEL=1\n"

    def test_force_env_resets(self, fake_repo):
        (fake_repo / ".env").write_text("SENTINEL=1\n", encoding="utf-8")
        res = sw.create_env_file(fake_repo, force=True)
        assert res.ok and "reset" in res.message
        assert "SENTINEL" not in (fake_repo / ".env").read_text(encoding="utf-8")

    def test_missing_example_reports_failure(self, tmp_path):
        res = sw.create_env_file(tmp_path)
        assert not res.ok


# ---------------------------------------------------------------------------
# Step 3 — provider pick + .env writing
# ---------------------------------------------------------------------------


class TestSetEnvVar:
    def test_appends_when_absent(self, tmp_path):
        env = tmp_path / ".env"
        sw.set_env_var(env, "AGENT_LLM_PROVIDER", "opencode")
        assert env.read_text(encoding="utf-8").strip() == "AGENT_LLM_PROVIDER=opencode"

    def test_replaces_active_and_commented_lines(self, tmp_path):
        env = tmp_path / ".env"
        env.write_text(
            "# AGENT_DISPLAY_MODE=verbose\n"
            "AGENT_LLM_PROVIDER=lmstudio\n"
            "KEEP=1\n",
            encoding="utf-8",
        )
        sw.set_env_var(env, "AGENT_LLM_PROVIDER", "openrouter")
        text = env.read_text(encoding="utf-8")
        assert "AGENT_LLM_PROVIDER=openrouter" in text
        assert "lmstudio" not in text
        assert "KEEP=1" in text


class TestProviderStep:
    def test_unknown_provider_fails(self, fake_repo):
        res = sw.run_provider_step(fake_repo, "gpt-9000", interactive=False)
        assert not res.ok and "unknown provider" in res.message

    def test_non_interactive_without_key_fails(self, fake_repo, monkeypatch):
        monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
        monkeypatch.setattr(sw, "detect_existing_key", lambda p, e=None: False)
        res = sw.run_provider_step(fake_repo, "opencode", interactive=False)
        assert not res.ok and "OPENCODE_API_KEY" in res.message

    def test_local_provider_needs_no_key(self, fake_repo):
        res = sw.run_provider_step(fake_repo, "lmstudio", interactive=False)
        assert res.ok
        text = (fake_repo / ".env").read_text(encoding="utf-8")
        assert "AGENT_LLM_PROVIDER=lmstudio" in text

    def test_key_written_when_interactive(self, fake_repo, monkeypatch):
        monkeypatch.setattr(sw, "detect_existing_key", lambda p, e=None: False)
        monkeypatch.setattr(sw.getpass, "getpass", lambda prompt="": "sk-secret")
        res = sw.run_provider_step(fake_repo, "opencode", interactive=True)
        assert res.ok and "key stored" in res.message
        text = (fake_repo / ".env").read_text(encoding="utf-8")
        assert "OPENCODE_API_KEY=sk-secret" in text

    def test_detect_existing_key_from_env_file(self, tmp_path, monkeypatch):
        # The opencode auth-store probe must be neutralized: this machine may
        # legitimately hold a stored key, which would mask the .env-only check.
        import agent_core.llm.opencode_provider as ocp

        monkeypatch.setattr(ocp, "_api_key_from_store", lambda: "")
        env = tmp_path / ".env"
        env.write_text("OPENROUTER_API_KEY=sk-or-x\n", encoding="utf-8")
        assert sw.detect_existing_key("openrouter", env) is True
        assert sw.detect_existing_key("opencode", env) is False


# ---------------------------------------------------------------------------
# Step 4 — probe (injected: no network in tests)
# ---------------------------------------------------------------------------


class TestProbeStep:
    def test_probe_success(self):
        res = sw.run_probe_step("lmstudio", probe_fn=lambda p: (True, "3 model(s)"))
        assert res.ok and not res.warning

    def test_probe_failure_is_warning_not_error(self):
        res = sw.run_probe_step(None, probe_fn=lambda p: (False, "offline"))
        assert not res.ok and res.warning  # warning => setup continues


# ---------------------------------------------------------------------------
# Step 5 — git hooks
# ---------------------------------------------------------------------------


class TestGitHooks:
    def test_sets_hooks_path_in_real_checkout(self, tmp_path):
        subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
        res = sw.install_git_hooks(tmp_path)
        assert res.ok and ".githooks" in res.message
        out = subprocess.run(
            ["git", "-C", str(tmp_path), "config", "--get", "core.hooksPath"],
            capture_output=True, text=True, check=True,
        )
        assert out.stdout.strip() == ".githooks"

    def test_skips_non_git_directory(self, tmp_path):
        res = sw.install_git_hooks(tmp_path)
        assert res.ok and "skipped" in res.message


# ---------------------------------------------------------------------------
# Orchestration + CLI parser
# ---------------------------------------------------------------------------


class TestRunSetup:
    def test_full_run_with_stubbed_probe(self, fake_repo, monkeypatch):
        monkeypatch.setattr(
            sw, "probe_provider", lambda p=None: (True, "stub ok")
        )
        report = sw.run_setup(fake_repo, provider="lmstudio", yes=True)
        assert not report.failed, [r.message for r in report.results]
        names = {r.name for r in report.results}
        assert {"environment", ".env", "provider", "probe", "hooks"} <= names

    def test_probe_failure_does_not_fail_setup(self, fake_repo, monkeypatch):
        monkeypatch.setattr(
            sw, "probe_provider", lambda p=None: (False, "offline")
        )
        report = sw.run_setup(fake_repo, provider="lmstudio", yes=True)
        assert not report.failed  # probe is a warning only

    def test_missing_env_example_stops_at_environment(self, tmp_path):
        # No .env.example at all -> the .env step fails but env check passes.
        report = sw.run_setup(tmp_path, provider="lmstudio", yes=True)
        failed = {r.name for r in report.failed}
        assert ".env" in failed

    def test_parser_accepts_documented_flags(self):
        args = sw.build_setup_parser().parse_args(
            ["--provider", "opencode", "--yes", "--force-env", "--skip-probe"]
        )
        assert args.provider == "opencode" and args.yes and args.force_env
        assert args.skip_probe
