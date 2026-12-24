"""Root pytest configuration.

Trace capture in agent.py chat_nlp is opt-out (AGENT_NO_TRACE=1 disables it)
so a real agent session produces a trace corpus by default.  Test runs must
not write reports/traces/ artifacts, so the whole suite runs with tracing
disabled unless a test explicitly enables it.
"""

import os
import threading
import time
from pathlib import Path

import pytest

os.environ.setdefault("AGENT_NO_TRACE", "1")
#: Repository root — the LIVE workspace whose runtime-state files the fixtures
#: below redirect into ``tmp_path``.  Resolved once, from this file's location.
REPO_ROOT = Path(__file__).resolve().parent
# The Jev delivery-check runs a real small-model decision at end-of-turn; in
# tests it would make "answer after tool work" non-deterministic and slow (or
# hit LM Studio).  Tests that exercise it monkeypatch _jev_answer_delivered /
# clear this var explicitly.
os.environ.setdefault("AGENT_NO_JEV_DELIVERY_CHECK", "1")


# ---------------------------------------------------------------------------
# Suppress the noisy ``PermissionError: [WinError 5]`` traceback that pytest
# emits at exit on Windows.  During teardown pytest's ``cleanup_numbered_dir``
# → ``cleanup_dead_symlinks`` tries to ``stat()`` the ``pytest-current``
# symlink inside ``%TEMP%/pytest-of-<user>/``; this fails when another process
# still holds a handle on that directory.  We monkey-patch the cleanup
# function so it silently ignores ``PermissionError`` / ``OSError``.
# ---------------------------------------------------------------------------
try:
    import _pytest.pathlib as _ptplib

    _orig_cleanup = _ptplib.cleanup_dead_symlinks

    def _safe_cleanup_dead_symlinks(directory: Path) -> None:  # type: ignore[override]
        try:
            _orig_cleanup(directory)
        except (PermissionError, OSError):
            pass

    _ptplib.cleanup_dead_symlinks = _safe_cleanup_dead_symlinks  # type: ignore[assignment]
except Exception:  # noqa: BLE001
    pass


@pytest.fixture(scope="session")
def issues_ledger_sandbox(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Session-shared copy of the real issue ledger, OUTSIDE every tmp_path.

    ``harnessfix.issues.load_issues``/``save_issues`` fall back to the
    module-level ``ISSUES_PATH`` (repo-root ``.issues.json``) at call time, so
    the isolation fixture monkeypatches it here.  The copy lives in the
    session temp base (like ``harnessfix_targets_``), never inside a test's
    ``tmp_path``: tests treat ``tmp_path`` as an empty/clean project, and an
    eagerly-written file in it broke ``test_nlp_analyze_empty_directory``
    (the "empty" dir collected the ledger) and ``TestWarnUncommitted`` (the
    "clean" git repo showed one untracked file).  One copy per session
    mirrors HEAD's shared-ledger semantics without touching the developer's
    real file.
    """
    import harnessfix.issues as issues_module

    sandbox = tmp_path_factory.mktemp("issues_ledger") / ".issues.json"
    live = issues_module.ISSUES_PATH
    try:
        if live.is_file():
            sandbox.write_bytes(live.read_bytes())
    except OSError:
        pass
    return sandbox


@pytest.fixture(autouse=True)
def _isolate_from_real_tree_and_beacons(
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
    issues_ledger_sandbox: Path,
) -> None:
    """Keep every test from mutating tracked source or the live beacons.

    Three classes of test previously touched the real repo / live dashboard:

    * The harnessfix repair modules (``stuck_repeat``, ``tool_interface``,
      ``abandonment_resume``) apply/revert via a module-level
      ``_TARGET = Path("agent_core/llm/tool_loop.py")`` resolved relative to
      CWD.  Tests that call ``apply()``/``revert()`` (directly, or through
      ``run_loop`` / ``_reset_repairs``) therefore edit the REAL file.  When
      such a test runs inside an autonomous driver's post-repair ``pytest``
      gate, it reverts the very repair the loop just applied, so the loop
      records ``accepted`` but has nothing to commit and silently spins every
      remaining iteration re-applying a repair that can never persist.
    * ``harnessfix.progress`` writes the live beacon (``run_status.json``) and
      history (``run_history.jsonl``) to ``reports/harnessfix``.  Driver tests
      that call ``main()`` (e.g. ``test_autonomous_driver.py``) and the
      issue-loop test therefore pollute those live files, corrupting the
      dashboard during a real run.
    * ``Agent._finish_turn`` persists cross-session memory
      (``agent_memory.json``) and ``Agent._record_llm_experience`` appends to
      the SQLite ``experiences`` table in ``agent_memory.db`` that the Memory
      MCP server reads.  ``chat_nlp`` tests that isolate only
      ``CHAT_HISTORY_JSON_PATH`` therefore rewrote the LIVE
      ``agent_memory.json`` and appended phantom ``llm_decision`` rows to the
      LIVE ``agent_memory.db`` (21 rows observed from a single run).

    All are redirected to a per-test temp dir here, once, for the whole
    suite.  Tests that already sandbox their own edits (e.g.
    ``test_repairs_stuck_repeat.py``) stay compatible: their own monkeypatch
    simply overrides this one for the duration of the test.
    """
    import harnessfix.progress as progress
    import harnessfix.repairs.abandonment_resume as abandonment_resume
    import harnessfix.repairs.stuck_repeat as stuck_repeat
    import harnessfix.repairs.tool_interface as tool_interface

    # Modules that edit a real source file via a module-level ``_TARGET``.
    # The redirected copies live in a SEPARATE temp dir (sibling of
    # ``tmp_path``) — never inside the per-test workspace — so the
    # workspace walkers in ``_suggest_consumers`` and ``_unwired_closure``
    # (``agent_core/commands/implement_cmd.py``) never see the redirected
    # files as "existing modules" or "reference sources".  Tests treat
    # ``tmp_path`` as the user's project; leaking harnessfix internals in
    # there caused false ``b``/``c``-substring pin matches against
    # ``tool_loop.py``'s 900 lines of Python source (every other file is
    # full of those letters) and false ``tool``-token matches in
    # ``_suggest_consumers``.  The regressions are pinned by
    # ``TestSuggestConsumers`` and ``TestUnwiredClosure`` in
    # ``tests/test_implement_safety.py``.
    targets_dir = tmp_path_factory.mktemp("harnessfix_targets_") / "targets"
    targets_dir.mkdir(parents=True, exist_ok=True)
    for mod in (stuck_repeat, tool_interface, abandonment_resume):
        real = mod._TARGET
        if not real.exists():
            continue
        local = targets_dir / f"{mod.__name__.split('.')[-1]}_{real.name}"
        local.write_text(real.read_text(encoding="utf-8"), encoding="utf-8")
        monkeypatch.setattr(mod, "_TARGET", local)
        # Revert any repair already applied in the real tree so the
        # sandboxed copy starts from the UN-applied (original) state.
        # All three repair modules need this: tool_interface's loop tests
        # read the target to assert whether the repair was applied;
        # stuck_repeat's apply/revert roundtrip tests copy the REAL file
        # and need it in the un-applied state; and the harnessfix_loop
        # tests expect stuck_repeat to be selectable (not already-applied).
        try:
            mod.revert()
        except Exception:
            pass

    # Redirect the live autonomous-run beacons to temp so driver/loop tests
    # never write into reports/harnessfix/*.
    beacon_dir = tmp_path / "reports" / "harnessfix"
    monkeypatch.setattr(progress, "OUTPUT_DIR", beacon_dir)
    monkeypatch.setattr(progress, "STATUS_PATH", beacon_dir / "run_status.json")
    monkeypatch.setattr(progress, "HISTORY_PATH", beacon_dir / "run_history.jsonl")

    # Redirect the live RUNTIME-STATE files to temp: the chat history, the
    # cross-session memory (agent_memory.json) and the SQLite ``experiences``
    # table (agent_memory.db) that the Memory MCP server reads.  Tests that
    # isolated only ``CHAT_HISTORY_JSON_PATH`` still rewrote the LIVE
    # agent_memory.json and appended phantom ``llm_decision`` rows to the LIVE
    # agent_memory.db (21 rows observed from a single run, all timestamped
    # within the same second) — those rows skew ``evolution_summary`` for a
    # real user and are indistinguishable from genuine telemetry afterwards.
    #
    # ``agent.py`` resolves both paths as module globals at CALL time (and
    # ``_record_llm_experience`` derives the DB from AGENT_MEMORY_JSON_PATH),
    # so patching the agent module redirects the JSON file and the DB
    # together.  Tests that sandbox these paths themselves simply override
    # this monkeypatch for their duration.
    import agent as agent_module

    runtime_dir = tmp_path / "runtime_state"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        agent_module,
        "CHAT_HISTORY_JSON_PATH",
        str(runtime_dir / "chat_history.json"),
    )
    monkeypatch.setattr(
        agent_module,
        "AGENT_MEMORY_JSON_PATH",
        str(runtime_dir / "agent_memory.json"),
    )
    # Plan A3/B2 added two MORE live state files that resolve at CALL time
    # and were not covered by the redirect above: ``_append_turn_log`` writes
    # ``turn_log.jsonl`` from the agent module global (the A3 turn log), and
    # ``learning.save_weights`` writes ``meta_policy.json`` next to the LIVE
    # ``agent_core.constants.CHAT_HISTORY_JSON_PATH`` — that constant must
    # stay live (``TestRuntimeStateIsolation`` pins it), so the resolver in
    # ``agent_core.llm.learning`` is redirected instead.  Without this, every
    # suite run seeded the live turn log with fixture turns ("finish the
    # task", ...) and evolved the developer's meta-policy weights from test
    # outcomes (observed: 6+ fixture entries, deep_analysis 1.099529).
    monkeypatch.setattr(
        agent_module,
        "TURN_LOG_PATH",
        str(runtime_dir / "turn_log.jsonl"),
    )
    import agent_core.llm.learning as learning_module

    monkeypatch.setattr(
        learning_module,
        "_state_path",
        lambda: str(runtime_dir / "meta_policy.json"),
    )
    # B3's quality hook appends to the shared dashboard event file, which
    # ``metrics_file`` resolves to the REPO ROOT by design (agent_dashboard
    # tails it).  Every test that drives a real ``_finish_turn`` therefore
    # appended fake quality events to the developer's LIVE beacon — the tail
    # of ``.metrics_events.jsonl`` after one suite run read 0.7/0.0/0.7,
    # exactly the three turns of ``test_experience_recording``.  No test
    # asserts a write to the real file (they all capture ``append_event``
    # itself), so redirecting the resolver is safe.
    import agent_core.monitoring.metrics_file as metrics_file_module

    monkeypatch.setattr(
        metrics_file_module,
        "default_events_path",
        lambda: runtime_dir / ".metrics_events.jsonl",
    )
    # B5's PerfTracker persists timings next to the LIVE chat history
    # (``perf_cmd`` computes PERF_HISTORY_JSON_PATH from the constants at
    # import).  Same class of leak: an unpatched ``PerfTracker.record()``
    # would create perf_history.json at the repo root.  Call-time lookup in
    # the module makes this monkeypatch effective.
    import agent_core.commands.perf_cmd as perf_cmd_module

    monkeypatch.setattr(
        perf_cmd_module,
        "PERF_HISTORY_JSON_PATH",
        str(runtime_dir / "perf_history.json"),
    )
    # The semantic-memory ledger (``.semantic_memory.json``) had the same leak
    # class once ``distill.record_turn`` started writing it from a real
    # ``_finish_turn``: the path resolves from the LIVE workspace at call time,
    # so every test that drives a turn would have appended its fixture files
    # and errors to the developer's real ledger.  Redirect the live root only —
    # a test that hand-builds a ledger under ``tmp_path`` keeps reading its own.
    import agent_core.memory.types as memory_types

    monkeypatch.setattr(
        memory_types,
        "_LEDGER_OVERRIDE",
        (os.path.abspath(str(REPO_ROOT)), runtime_dir / "semantic_memory"),
    )
    # Wiki I/O is the same class of leak but git-INVISIBLE: the wiki is
    # gitignored, and retrieval itself persists ``hit_count`` — so a test that
    # merely reads wiki notes for prompt context rewrites the developer's
    # knowledge base (observed: ``test_default_generate_false_when_no_tree_change``
    # and eight driver tests).  The env var is honored by
    # ``harnessfix.wiki._sandbox`` for every path inside this repo, and —
    # unlike a module monkeypatch — survives the subprocess gates the driver
    # spawns (they inherit the environment).
    monkeypatch.setenv("HARNESSFIX_WIKI_DIR", str(runtime_dir / "wiki"))
    # Same for the issue ledger: ``harnessfix.issues.load_issues/save_issues``
    # fall back to the module-level ``ISSUES_PATH`` (repo-root ``.issues.json``)
    # at call time, so patching the module attr redirects every caller that
    # does not pass an explicit path.  The seeded copy lives outside this
    # test's ``tmp_path`` (see ``issues_ledger_sandbox``).
    import harnessfix.issues as issues_module

    monkeypatch.setattr(issues_module, "ISSUES_PATH", issues_ledger_sandbox)
    # Session layer: reset any active session from a previous test, point the
    # session root at this test's temp dir, and release the lock on teardown.
    import agent_core.session.context as session_context

    session_context.reset()
    monkeypatch.setenv("AGENT_SESSION_ROOT", str(tmp_path / "sessions"))
    yield
    session_context.reset()


#: The DEVELOPER's persisted model state — never the test run's.  A test that
#: exercises a model-switch path and forgets to stub ``persist_model_choice``
#: rewrites these files.  History (2026-09-27):
#: ``test_model_cmd_failover_llama`` ran the production switch path with the
#: fixture model ``llama/Bonsai-27B-Q1_0``; the write landed in the live
#: ``model.json``/``.env``, so the next ``python agent.py`` tried to launch
#: llama-server for a model that does not exist.  Snapshot + restore per test
#: only ever undoes such an accidental leak — tests that sandbox themselves
#: (``chdir(tmp_path)`` or ``monkeypatch.setattr(MODEL_JSON_PATH, ...)``) never
#: touch the real files in the first place.
_REPO_MODEL_STATE_FILES = (
    Path(__file__).resolve().parent / "model.json",
    Path(__file__).resolve().parent / ".env",
)


def _read_bytes_or_none(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError:
        return None


@pytest.fixture(autouse=True)
def _clear_flow_stop_between_tests() -> None:
    """Clear the process-global flow-stop flag around every test.

    ``agent_core.commands.base`` keeps "the user asked to stop this run" in a
    module global (``_FLOW_STOP``) that lives for the whole session: it is only
    reset by ``clear_stop()``, which the REPL calls before each new command.
    Tests that raise ``KeyboardInterrupt`` out of ``input()``
    (``test_flow_control``, ``test_patch_application``) therefore left the flag
    True for every LATER test in the suite.  Tests that assert a flow actually
    *records* something then returned early at their ``stop_requested()``
    check — ``_extract_decisions_if_any`` never wrote ``.decisions.json`` and
    ``WriteCommand`` never applied the hunk.  Both passed in isolation and
    failed only in a full-suite run.
    """
    from agent_core.commands.base import clear_stop

    clear_stop()
    yield
    clear_stop()


@pytest.fixture(autouse=True)
def _restore_dashboard_handler_state() -> None:
    """Restore ``DashboardAPIHandler``'s process-global wiring around each test.

    The handler class carries shared wiring (``_chat``, ``_collector``,
    ``_alert_rules``, ``_evaluate_alerts``, ``_refresh``) that
    ``DashboardAPIServer.configure()`` assigns on the CLASS.  Any test that
    builds or starts a dashboard therefore leaks that wiring into every later
    test: ``test_build_dashboard_applies_default_rules`` wired a chat service,
    and ``test_dashboard_post_steering_without_chat_is_a_clean_error`` ("a
    metrics-only dashboard has no live agent") then answered from that stale
    service and reported ``ok: True`` instead of the clean "not configured"
    error.  Snapshot + restore per test so isolation never depends on order.
    """
    from agent_core.monitoring.dashboard_api import DashboardAPIHandler

    names = ("_chat", "_collector", "_alert_rules", "_evaluate_alerts", "_refresh")
    saved = {name: getattr(DashboardAPIHandler, name) for name in names}
    yield
    for name, value in saved.items():
        setattr(DashboardAPIHandler, name, value)


@pytest.fixture(autouse=True)
def _restore_repo_model_state() -> None:
    """Restore the live model.json/.env if a test changed them.

    Also clears ``resolve_model``'s process-lifetime LM Studio poll cache
    between tests.  The cache exists so a real session pays the ~2s live poll
    at most once (it runs on EVERY provider construction), but a test that
    monkeypatches ``get_models_status`` to assert poll-driven resolution
    (``test_multi_shell_model_isolation``) must see its own poll, not the
    answer a previous test happened to cache.
    """
    from agent_core.constants import reset_live_poll_cache

    before = {path: _read_bytes_or_none(path) for path in _REPO_MODEL_STATE_FILES}
    reset_live_poll_cache()
    yield
    reset_live_poll_cache()
    for path, original in before.items():
        if _read_bytes_or_none(path) == original:
            continue
        try:
            if original is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(original)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Full-suite time budget.
#
# The real elapsed time of a FULL pytest run is recorded in the repo `.env` as
# PYTEST_LAST_FULL_RUN_SECONDS.  The NEXT full run enforces a ceiling of
# max(PYTEST_FULL_SUITE_TIMEOUT, last recorded duration * (1 + margin)) — i.e.
# the saved time is reused with 50% headroom, so a run that fit once is very
# unlikely to be killed next time.  A run that DOES overrun records its abort
# time too (see ``_watchdog_loop``), so the budget grows instead of repeating.
#
# A full run is `pytest` with no positional path, or with the whole test tree
# spelled out (`tests` / `tests/` / `.` — the configured ``testpaths``).  Only
# real targets (`pytest tests/test_x.py`, `pytest tests/unit`) are "targeted":
# they are never measured or killed, so single-file debugging stays safe.
# ---------------------------------------------------------------------------

_ENV_FILE = Path(__file__).resolve().parent / ".env"
_FULL_SUITE_TIMEOUT_KEY = "PYTEST_FULL_SUITE_TIMEOUT"
_LAST_FULL_RUN_KEY = "PYTEST_LAST_FULL_RUN_SECONDS"
#: Floor when nothing has been measured yet.  Taken from measurement, not
#: taste: a real full run of this suite took 861.5s on the development box and
#: 608s in CI, so the old 600s floor was already below the real cost and let
#: the watchdog kill a healthy run.  Matches
#: ``agent_core.pytest_gate.DEFAULT_FULL_SUITE_TIMEOUT``.
_DEFAULT_FULL_SUITE_TIMEOUT = 1500.0
_FULL_SUITE_MARGIN = 0.50  # 50% headroom over the last recorded duration

#: pytest options whose FOLLOWING token is their value, not a test path
#: (``-p no:cacheprovider``, ``-m "not slow"``, ``-n 4``).  Without this the
#: value looks like a positional target, `_is_full_run` returns False, and a
#: full run loses BOTH its watchdog and its elapsed-time recording — so the
#: budget never grows past the floor.  Mirrors ``agent._PYTEST_VALUE_FLAGS``.
_VALUE_FLAGS = {
    "-p",
    "-k",
    "-m",
    "-o",
    "-c",
    "-n",
    "-W",
    "-r",
    "--deselect",
    "--ignore",
    "--ignore-glob",
    "--maxfail",
    "--tb",
    "--durations",
    "--rootdir",
    "--confcutdir",
    "--basetemp",
    "--junitxml",
    "--junit-prefix",
    "--log-level",
    "--log-file",
    "--log-format",
    "--dist",
    "--import-mode",
    "--cache-dir",
    "--override-ini",
    "--numprocesses",
    "--lfnf",
    "--last-failed-no-failures",
}

#: Flags that SELECT A SUBSET of the suite, so the invocation is NOT a full
#: run: `--lf`/`--nf` (only failed / only new), `--testmon` (pytest-testmon:
#: only what changed).  Treating them as full runs gave the cheap lanes the
#: whole-suite budget/watchdog - and made the agent's full-run gate refuse the
#: very commands that exist to avoid a full run.
_SUBSET_FLAGS = {
    "--lf",
    "--last-failed",
    "--lfnf",
    "--last-failed-no-failures",
    "--nf",
    "--new-first",
    "--failed-first",
    "--testmon",
}

#: Source of the last real full-run duration, shared by the budget the NEXT
#: run gets (``_resolve_budget``) and the CI job budget the ``run`` tool
#: enforces (``agent_core.pytest_gate``).  Read from ``.env`` ONLY, never from
#: the process env: in CI the ubuntu and windows jobs write this key on the
#: same checkout, and a process-env override would let the faster job shrink
#: the slower job's budget.
_LAST_FULL_RUN_FILE_ONLY = True


_watchdog_stop = threading.Event()


def _load_env() -> dict[str, str]:
    """Read the repo .env into a flat key->value dict (comments skipped)."""
    values: dict[str, str] = {}
    if not _ENV_FILE.exists():
        return values
    for line in _ENV_FILE.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key, _, val = stripped.partition("=")
            values[key.strip()] = val.strip()
    return values


def _save_env(updates: dict[str, str]) -> None:
    """Update the repo .env in place, preserving comments and other keys."""
    values = _load_env()
    values.update(updates)
    if not _ENV_FILE.exists():
        _ENV_FILE.write_text("", encoding="utf-8")
    lines = _ENV_FILE.read_text(encoding="utf-8").splitlines()
    seen: set[str] = set()
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        key = None
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.partition("=")[0].strip()
        if key in values:
            out.append(f"{key}={values[key]}")
            seen.add(key)
        else:
            out.append(line)
    for key, val in values.items():
        if key not in seen:
            out.append(f"{key}={val}")
    _ENV_FILE.write_text("\n".join(out) + "\n", encoding="utf-8")


def _normalize_path_arg(arg: str) -> str:
    """Normalize a positional path for full-run comparison (``tests/`` -> ``tests``)."""
    return arg.replace("\\", "/").rstrip("/")


def _is_full_run(config: pytest.Config) -> bool:
    """True when the invocation runs the WHOLE suite.

    No positional arg, or exactly one that is the whole test tree spelled out
    (a configured ``testpaths`` entry or ``.``).  A real target such as
    ``tests/test_x.py`` or ``tests/unit`` is NOT a full run, and neither is a
    subset selector such as ``--lf`` / ``--nf`` / ``--testmon``.
    """
    raw = getattr(config, "invocation_params", None)
    args = list(getattr(raw, "args", None) or [])
    positionals: list[str] = []
    skip_next = False
    for arg in args:
        if skip_next:
            skip_next = False
            continue
        if arg in _SUBSET_FLAGS:
            # BEFORE _VALUE_FLAGS: ``--lfnf`` is in both and is boolean in
            # pytest, so it must not swallow the next token.
            return False  # runs a subset, not the suite
        if arg in _VALUE_FLAGS:
            skip_next = True  # the next token is this option's value, not a path
            continue
        if arg.startswith("-"):
            continue
        positionals.append(arg)
    if not positionals:
        return True
    if len(positionals) > 1:
        return False
    try:
        testpaths = list(config.getini("testpaths") or [])
    except Exception:  # noqa: BLE001 - a stub config in a unit test
        testpaths = []
    whole_suite = {_normalize_path_arg(p) for p in testpaths if p}
    whole_suite.add(".")
    return _normalize_path_arg(positionals[0]) in whole_suite


def _get_env_value(key: str) -> str:
    """Budget value for a key: process env wins, else repo ``.env``.

    ``PYTEST_LAST_FULL_RUN_SECONDS`` is the exception (``_LAST_FULL_RUN_FILE_ONLY``):
    it is a measurement, not a setting, so only the file the watchdog writes
    is trusted.
    """
    if not (_LAST_FULL_RUN_FILE_ONLY and key == _LAST_FULL_RUN_KEY):
        if key in os.environ:
            return os.environ[key].strip()
    return _load_env().get(key, "").strip()


def _resolve_budget() -> float:
    """max(configured floor, last recorded full-run duration * (1 + margin))."""
    try:
        floor_raw = _get_env_value(_FULL_SUITE_TIMEOUT_KEY)
        floor = float(floor_raw or _DEFAULT_FULL_SUITE_TIMEOUT)
    except ValueError:
        floor = _DEFAULT_FULL_SUITE_TIMEOUT
    try:
        last = float(_get_env_value(_LAST_FULL_RUN_KEY) or 0.0)
    except ValueError:
        last = 0.0
    return max(floor, last * (1.0 + _FULL_SUITE_MARGIN))


def _watchdog_loop(started: float, budget: float, stop: threading.Event) -> None:
    """Abort the process (exit 124) once `budget` seconds have elapsed."""
    while not stop.wait(1.0):
        elapsed = time.monotonic() - started
        if elapsed > budget:
            print(
                f"\n[conftest] full pytest run exceeded {budget:.0f}s budget — "
                f"aborting (see PYTEST_FULL_SUITE_TIMEOUT / "
                f"PYTEST_LAST_FULL_RUN_SECONDS in .env).",
                flush=True,
            )
            # os._exit skips pytest_sessionfinish, so without this the next run
            # would reuse the SAME too-small budget and overrun again forever.
            # Recording the abort time makes the next budget elapsed * 1.5, so
            # repeated overruns converge upward instead of repeating.
            try:
                _save_env({_LAST_FULL_RUN_KEY: f"{elapsed:.1f}"})
            except Exception:  # noqa: BLE001 - a failed write must not block the abort
                pass
            os._exit(124)  # 124 = timeout, same convention as `timeout(1)`


def _harden_pytest_temp_cleanup() -> None:
    """Neutralize a wedge in pytest's atexit temp-dir cleanup on Windows.

    ``_pytest.pathlib.make_numbered_dir_with_cleanup`` registers
    ``cleanup_numbered_dir`` via ``atexit``; it ends with an unguarded
    ``cleanup_dead_symlinks(root)`` sweep whose
    ``left_dir.resolve().exists()`` RE-RAISES ``[WinError 5]`` for an entry
    that is enumerable but not stat-able (observed 2026-11-12: a wedged
    ``pytest-current`` symlink in the machine-global
    ``%TEMP%\\pytest-of-<user>`` root, delete-pending after a crashed or
    privileged run).  Python 3.12 then prints "Exception ignored in atexit
    callback" on EVERY tmp-using run, and run wrappers read that as a
    failure.  Wrapping the sweep so an unstatable entry is skipped (a
    delete-pending name clears when the OS releases it; nothing userspace
    can do sooner) removes the noise deterministically.  Idempotent and
    defensive: a no-op if pytest ever renames the function.
    """
    import _pytest.pathlib as _pl

    orig = getattr(_pl, "cleanup_dead_symlinks", None)
    if orig is None or getattr(orig, "_temp_cleanup_hardened", False):
        return

    def _safe_cleanup_dead_symlinks(root: object) -> None:
        try:
            orig(root)
        except OSError:
            pass  # wedged entry: leave it for the OS, never raise at exit

    _safe_cleanup_dead_symlinks._temp_cleanup_hardened = True  # type: ignore[attr-defined]
    _pl.cleanup_dead_symlinks = _safe_cleanup_dead_symlinks  # type: ignore[assignment]


_harden_pytest_temp_cleanup()


def pytest_sessionstart(session: pytest.Session) -> None:
    session._full_run_started = time.monotonic()
    session._is_full_run = _is_full_run(session.config)
    if not session._is_full_run:
        return
    budget = _resolve_budget()
    session._full_run_budget = budget
    floor_raw = _get_env_value(_FULL_SUITE_TIMEOUT_KEY)
    floor_shown = floor_raw or _DEFAULT_FULL_SUITE_TIMEOUT
    last_shown = _get_env_value(_LAST_FULL_RUN_KEY) or "n/a"
    print(
        f"\n[conftest] full pytest run budget: {budget:.0f}s "
        f"(floor {floor_shown}s, last run {last_shown}s + "
        f"{_FULL_SUITE_MARGIN:.0%} margin)",
        flush=True,
    )
    _watchdog_stop.clear()
    threading.Thread(
        target=_watchdog_loop,
        args=(session._full_run_started, budget, _watchdog_stop),
        daemon=True,
        name="pytest-full-run-watchdog",
    ).start()


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if not getattr(session, "_is_full_run", False):
        return
    elapsed = time.monotonic() - session._full_run_started
    _save_env({_LAST_FULL_RUN_KEY: f"{elapsed:.1f}"})
    _watchdog_stop.set()
