"""Interactive setup wizard for a freshly cloned Agent1 checkout.

Goal: one command (``python agent.py --setup``) takes a bare clone to a
configured, verified working state on ANY machine — no separate installer app,
no browser required.  The browser ``/setup`` page (plan phase 3) will reuse the
same functions as a thin frontend over this module.

Design rules:

* Every step is an idempotent pure-ish function returning a report line;
  :func:`run_setup` only orchestrates them, so each step is unit-testable with
  ``tmp_path`` fixtures and monkeypatched probes (no network in tests).
* Secrets are read via :func:`getpass` when interactive and never printed.
* Failures inside a probe are WARNINGS — the provider failover chain may still
  cover an unreachable provider, so setup must not hard-fail on them.

Plan: ``docs/SETUP_READINESS_PLAN.md`` (phases 1–2 live here).
"""

from __future__ import annotations

import argparse
import getpass
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

#: Minimum supported Python for this repo (pyproject ``requires-python``).
MIN_PYTHON: tuple[int, int] = (3, 12)

#: Core dependencies that must import before anything else works.
CORE_IMPORTS: tuple[str, ...] = ("pydantic", "httpx", "openai")

#: Placeholder shipped in .env.example for AGENT_WORKSPACE_ROOT — copied
#: verbatim it is an invalid absolute path, so the wizard rewrites it on
#: first copy (plan item #2).
WORKSPACE_PLACEHOLDER = "/path/to/agent/workspace"

#: Providers offered by the interactive menu.  ``key_env`` maps to the .env
#: variable holding that provider's API key (None = local/keyless).
PROVIDERS: tuple[tuple[str, str, str | None], ...] = (
    ("opencode", "opencode-go hosted gateway (API key)", "OPENCODE_API_KEY"),
    ("openrouter", "OpenRouter hosted multi-model gateway (API key)",
     "OPENROUTER_API_KEY"),
    ("lmstudio", "LM Studio — local server, no key needed", None),
    ("llama", "llama.cpp server — local, no key needed", None),
)


@dataclass
class StepResult:
    """Outcome of one wizard step (kept for tests and the summary table)."""

    name: str
    ok: bool
    message: str = ""
    warning: bool = False  # True => non-fatal problem worth surfacing


@dataclass
class SetupReport:
    """Aggregate report of a :func:`run_setup` invocation."""

    results: list[StepResult] = field(default_factory=list)

    @property
    def failed(self) -> list[StepResult]:
        return [r for r in self.results if not r.ok and not r.warning]

    @property
    def warnings(self) -> list[StepResult]:
        return [r for r in self.results if r.ok is False and r.warning is True]


# ---------------------------------------------------------------------------
# Step 1 — environment check
# ---------------------------------------------------------------------------


def python_version_ok(version_info: tuple[int, ...] | None = None) -> bool:
    """True when the running interpreter satisfies ``requires-python``."""
    ver = version_info if version_info is not None else sys.version_info[:3]
    return tuple(int(p) for p in ver[:2]) >= MIN_PYTHON


def check_environment() -> StepResult:
    """Python version + importable core dependencies (no network)."""
    problems: list[str] = []
    if not python_version_ok():
        major, minor = MIN_PYTHON
        problems.append(f"Python {major}.{minor}+ required, "
                        f"running {'.'.join(map(str, sys.version_info[:3]))}")
    missing = [name for name in CORE_IMPORTS if shutil.which(name) is None
               and not _importable(name)]
    if missing:
        problems.append("missing dependencies: " + ", ".join(missing)
                        + ' — run: pip install -e ".[dev]"')
    if problems:
        return StepResult("environment", False, "; ".join(problems))
    return StepResult("environment", True, "Python and core packages OK")


def _importable(name: str) -> bool:
    try:
        __import__(name)  # noqa: S402 - import check only, no attribute use
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# Step 2 — .env creation (never overwrites; fixes the placeholder)
# ---------------------------------------------------------------------------


def create_env_file(repo_root: Path, force: bool = False) -> StepResult:
    """Copy ``.env.example`` to ``.env`` when absent, fixing placeholders."""
    example = repo_root / ".env.example"
    target = repo_root / ".env"
    if not example.exists():
        return StepResult(".env", False, f"{example} not found — cannot create .env")
    if target.exists() and not force:
        return StepResult(".env", True,
                          "already present (kept untouched; --force-env to reset)")
    text = example.read_text(encoding="utf-8")
    # A verbatim copy must be valid: rewrite the shipped placeholder workspace
    # path to the repo root so the agent has a sane working directory.
    if WORKSPACE_PLACEHOLDER in text:
        text = text.replace(WORKSPACE_PLACEHOLDER, str(repo_root).replace("\\", "/"))
    target.write_text(text, encoding="utf-8")
    verb = "reset" if force else "created"
    return StepResult(".env", True, f"{verb} from .env.example")


# ---------------------------------------------------------------------------
# Step 3 — provider pick + key entry (writes AGENT_LLM_PROVIDER / keys)
# ---------------------------------------------------------------------------


def set_env_var(env_path: Path, key: str, value: str) -> None:
    """Set ``key=value`` in *env_path*, replacing an existing line or appending.

    Commented-out occurrences of the same key are also replaced (the template
    ships most optional keys commented).  Keys are written unquoted — .env
    parsing here is plain KEY=VALUE lines.
    """
    lines = (
        env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    )
    prefix = f"{key}="
    replaced = False
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(prefix) or stripped.lstrip("# ").startswith(prefix):
            if not replaced:
                out.append(f"{prefix}{value}")
                replaced = True
            continue  # drop duplicates / commented variants of the same key
        out.append(line)
    if not replaced:
        out.append(f"{prefix}{value}")
    env_path.write_text("\n".join(out) + "\n", encoding="utf-8")


def detect_existing_key(provider: str, env_path: Path | None = None) -> bool:
    """True when *provider* already has credentials (env var or auth store)."""
    key_env = dict((p, k) for p, _, k in PROVIDERS).get(provider)
    if not key_env:
        return True  # local providers need no key at all
    if os.environ.get(key_env):
        return True
    if env_path is not None and env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith(f"{key_env}=") and len(stripped) > len(key_env) + 1:
                return True
    if provider == "opencode":
        try:
            from agent_core.llm.opencode_provider import _api_key_from_store

            if _api_key_from_store():
                return True
        except Exception:  # noqa: BLE001 - store probe must never fail setup
            pass
    return False


def run_provider_step(repo_root: Path, provider: str | None = None, *,
                      interactive: bool = True) -> StepResult:
    """Pick the LLM provider and record it in ``.env`` (keys via getpass)."""
    env_path = repo_root / ".env"
    if provider is None:
        if not interactive:
            return StepResult(
                "provider", False, "no --provider given for non-interactive run"
            )
        provider = _menu_pick_provider()
    known = {p for p, _, _ in PROVIDERS}
    if provider not in known:
        return StepResult(
            "provider", False, f"unknown provider '{provider}' "
                               f"(choose from {', '.join(sorted(known))})")
    set_env_var(env_path, "AGENT_LLM_PROVIDER", provider)

    key_env = dict((p, k) for p, _, k in PROVIDERS).get(provider)
    note = ""
    if key_env and not detect_existing_key(provider, env_path):
        if interactive:
            try:
                secret = getpass.getpass(f"  {key_env} (input hidden, empty=skip): ")
            except (EOFError, KeyboardInterrupt):
                secret = ""
            if secret.strip():
                set_env_var(env_path, key_env, secret.strip())
                note = "; key stored in .env"
        else:
            return StepResult("provider", False,
                              f"{key_env} not set and no --api-key given")
    else:
        note = "; credentials already present" if key_env else ""
    return StepResult("provider", True, f"AGENT_LLM_PROVIDER={provider}{note}")


def _menu_pick_provider() -> str:
    print("\nSelect the primary LLM provider:")
    for i, (pid, label, _) in enumerate(PROVIDERS, start=1):
        print(f"  {i}) {label}")
    while True:
        raw = input("Choice [1-4]: ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(PROVIDERS):
            return PROVIDERS[int(raw) - 1][0]
        print("Please enter a number between 1 and", len(PROVIDERS))


# ---------------------------------------------------------------------------
# Step 4 — connectivity probe (failures are warnings, never hard errors)
# ---------------------------------------------------------------------------


def probe_provider(provider: str | None = None) -> tuple[bool, str]:
    """One cheap reachability check for the configured provider.

    Returns ``(reachable, detail)``.  Never raises — a wrong key or offline
    local server must degrade to a warning (the failover chain may cover it).
    """
    try:
        from agent_core.llm import client as _client_mod  # noqa: F401

        factory = getattr(_client_mod, "build_provider", None)
        if factory is not None and provider in (None, "", "default"):
            prov = factory()
        else:
            prov = _provider_for(provider)
        models = prov.list_models()
        if models:
            return True, f"{len(models)} model(s) listed"
        return False, "no models returned (server down or key invalid)"
    except Exception as exc:  # noqa: BLE001 - probe must never crash setup
        return False, f"probe failed: {exc}"


def _provider_for(provider: str | None):
    """Build the provider instance for *provider* (None = .env selection)."""
    from agent_core.config import load_agent_settings

    settings = load_agent_settings()
    name = provider or getattr(settings, "llm_provider", "") or "opencode"
    if name == "openrouter":
        from agent_core.llm.openrouter_provider import OpenRouterProvider

        return OpenRouterProvider(model_name=None)
    if name == "lmstudio":
        from agent_core.llm.lmstudio import LMStudioProvider

        return LMStudioProvider()
    if name == "llama":
        from agent_core.llm.llama_provider import LlamaCppProvider

        return LlamaCppProvider(base_url=None)
    from agent_core.constants import DEFAULT_OPENCODE_MODEL
    from agent_core.llm.opencode_provider import OpencodeProvider

    return OpencodeProvider(model_name=DEFAULT_OPENCODE_MODEL, read_store=False)


def run_probe_step(provider: str | None = None, *,
                   probe_fn: Callable[[str | None], tuple[bool, str]] = probe_provider,
                   ) -> StepResult:
    ok, detail = probe_fn(provider)
    return StepResult("probe", ok, f"{provider or 'default'}: {detail}", warning=not ok)


# ---------------------------------------------------------------------------
# Step 5 — git hooks (only inside a git checkout; never fatal)
# ---------------------------------------------------------------------------


def install_git_hooks(repo_root: Path) -> StepResult:
    """Point ``core.hooksPath`` at the tracked ``.githooks/`` directory."""
    if not (repo_root / ".git").exists():
        return StepResult("hooks", True, "not a git checkout — skipped", warning=False)
    try:
        subprocess.run(  # noqa: S603 - fixed argv, no shell
            ["git", "-C", str(repo_root), "config", "core.hooksPath", ".githooks"],
            check=True, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return StepResult("hooks", False, f"git config failed: {exc}", warning=True)
    return StepResult("hooks", True, "core.hooksPath=.githooks")


# ---------------------------------------------------------------------------
# Orchestration + CLI entry point
# ---------------------------------------------------------------------------


def _repo_root() -> Path:
    """Best guess at the Agent1 checkout root (module lives in agent_core/).

    Used when ``run_setup`` is called without an explicit repo_root — e.g. via
    ``python agent.py --setup`` from any directory inside a clone.  Falls back
    to the current working directory for non-standard layouts.
    """
    candidate = Path(__file__).resolve().parent.parent
    if (candidate / ".env.example").exists():
        return candidate
    return Path.cwd()


def run_setup(repo_root: Path | None = None, *, provider: str | None = None,
              yes: bool = False, force_env: bool = False, api_key: str | None = None,
              skip_probe: bool = False) -> SetupReport:
    """Run every wizard step in order and return the aggregate report."""
    root = Path(repo_root or _repo_root()).resolve()
    interactive = sys.stdin.isatty() and not yes
    report = SetupReport()

    env_res = check_environment()
    report.results.append(env_res)
    if not env_res.ok:
        # Without deps nothing else can run — stop early.
        return report

    report.results.append(create_env_file(root, force=force_env))

    if api_key and provider:
        # Non-interactive key injection (CI / scripted setup).
        set_env_var(root / ".env", dict((p, k) for p, _, k in PROVIDERS)[provider],
                    api_key)

    prov_res = run_provider_step(root, provider, interactive=interactive)
    report.results.append(prov_res)

    if not skip_probe:
        report.results.append(
            run_probe_step(provider or (os.environ.get("AGENT_LLM_PROVIDER") or None))
        )

    report.results.append(install_git_hooks(root))
    return report


def print_report(report: SetupReport, repo_root: Path) -> None:
    """Human-friendly summary plus the next-step hint."""
    print("\n=== Agent1 setup report ===")
    for res in report.results:
        mark = "OK  " if res.ok else ("WARN" if res.warning else "FAIL")
        print(f"[{mark}] {res.name}: {res.message}")
    hard_failures = bool(report.failed)
    if not hard_failures:
        print("\nSetup complete. Start the agent with:")
        print("  python agent.py            # interactive REPL")
        print("  python agent.py --serve    # metrics dashboard only")
        print("Re-run anytime — every step is idempotent.")
    else:
        print("\nSome steps failed (see above). Fix them, then re-run:")
        print("  python agent.py --setup")


def build_setup_parser() -> argparse.ArgumentParser:
    """Parser for the ``--setup`` flag (also usable standalone in tests)."""
    parser = argparse.ArgumentParser(
        prog="agent --setup", description="Configure a fresh Agent1 checkout."
    )
    parser.add_argument("--provider", default=None,
                        help="Primary LLM provider: " + ", ".join(
                            p for p, _, _ in PROVIDERS))
    parser.add_argument("--yes", action="store_true", dest="yes",
                        help="Non-interactive defaults (no prompts; safe for CI).")
    parser.add_argument("--api-key", default=None,
                        help="API key for --provider (use with --yes to script setup).")
    parser.add_argument("--force-env", action="store_true", dest="force_env",
                        help="Overwrite an existing .env from the template.")
    parser.add_argument("--skip-probe", action="store_true", dest="skip_probe",
                        help="Skip the connectivity probe (offline installs).")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python agent.py --setup``.  Returns process exit code."""
    args = build_setup_parser().parse_args(argv)
    report = run_setup(provider=args.provider, yes=args.yes,
                       force_env=args.force_env, api_key=args.api_key,
                       skip_probe=args.skip_probe)
    print_report(report, Path.cwd())
    return 1 if report.failed else 0


__all__ = [
    "CORE_IMPORTS",
    "MIN_PYTHON",
    "PROVIDERS",
    "SetupReport",
    "StepResult",
    "build_setup_parser",
    "check_environment",
    "create_env_file",
    "detect_existing_key",
    "install_git_hooks",
    "main",
    "print_report",
    "probe_provider",
    "python_version_ok",
    "run_probe_step",
    "run_provider_step",
    "run_setup",
    "set_env_var",
]
