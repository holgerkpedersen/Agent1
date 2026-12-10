"""Doctor command — read-only readiness check for this checkout.

Thin alias over :mod:`agent_core.setup_wizard` (plan phase 2): reports the
environment, .env presence, configured provider reachability and git-hook
status WITHOUT changing anything.  Use ``python agent.py --setup`` to fix
what doctor flags.
"""

from __future__ import annotations

import os
from pathlib import Path

from .base import Command

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent import Agent


class DoctorCommand(Command):
    """Show a read-only setup-readiness report for the current checkout."""

    @property
    def name(self) -> str:
        return "doctor"

    @property
    def help_text(self) -> str:
        return (
            "doctor - Read-only readiness check (environment, .env, provider,\n"
            "  git hooks). Fix anything flagged with: python agent.py --setup"
        )

    async def execute(self, args: list[str], agent: "Agent") -> bool:
        from agent_core.setup_wizard import (
            StepResult,
            check_environment,
            probe_provider,
            run_probe_step,
        )

        root = Path.cwd()
        print("=== Agent1 doctor (read-only) ===")

        env_res = check_environment()
        self._print(env_res)

        env_path = root / ".env"
        if env_path.exists():
            provider = ""
            for line in env_path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped.startswith("AGENT_LLM_PROVIDER="):
                    provider = stripped.split("=", 1)[1].strip()
            self._print(StepResult(".env", True,
                                   f"present (provider: {provider or 'unset'})"))
        else:
            self._print(StepResult(".env", False, "missing — run --setup"))

        # Probe is read-only but may hit the network; skip on explicit request.
        if "--no-probe" in [a.lower() for a in args]:
            self._print(StepResult("probe", True, "skipped (--no-probe)"))
        else:
            provider = os.environ.get("AGENT_LLM_PROVIDER") or None
            # Pass the probe explicitly: run_probe_step binds its default at
            # import time, so a runtime patch of probe_provider would never
            # reach it (and tests would silently probe the real network).
            self._print(run_probe_step(provider, probe_fn=probe_provider))

        # install_git_hooks WRITES config — only report the current state here.
        hooks_ok = (root / ".git").exists() and _hooks_configured(root)
        self._print(StepResult("hooks", hooks_ok,
                               "core.hooksPath set" if hooks_ok else
                               "not configured — run --setup"))

        print("\nFix anything flagged with: python agent.py --setup")
        return True

    @staticmethod
    def _print(res) -> None:
        mark = "OK  " if res.ok else ("WARN" if res.warning else "FAIL")
        print(f"[{mark}] {res.name}: {res.message}")


def _hooks_configured(root: Path) -> bool:
    import subprocess

    try:
        out = subprocess.run(  # noqa: S603 - fixed argv, no shell
            ["git", "-C", str(root), "config", "--get", "core.hooksPath"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=15, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0 and ".githooks" in out.stdout
