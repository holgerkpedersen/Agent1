"""Phase 5 - episodic memory: successful runs as retrievable episodes.

Compiles the trace corpus into compact ``Episode`` records that capture what
a successful run did, so a later fix/implement prompt can be shown analogous
past resolutions ("few successful examples").

Success definition is reused verbatim from ``corpus._is_failed_trace``: a run
is successful when it is NOT failed, i.e. no ``tool_error`` kind, a ``loop_end``
present (or <3 events), and either ``outcome == "completed"`` or it delivered
a substantive final answer (guard-terminated runs that still answered count
as success).  On top of that admission gate we add ONE explicit check: traces
whose action steps contain a self-reported test failure marker (e.g. pytest's
``FAILED ...`` line or ``N failed`` summary) are excluded entirely - a run
that reported its tests failing must never enter the successful-episode pool.
We do not re-run gates; the strongest signal recorded inside the trace is the
harness's own: a failing ``run`` tool call appends its exit code
(``[EXIT CODE: N]``, emitted by ``shell_utils`` only on non-zero returncode)
alongside the command, so an attested non-zero code on a *test-command*
invocation fails a run with ground truth - above any self-reported pytest
prose.  A trace whose attested test exits are all zero verifies; in this
corpus markers appear only on failure, so green runs fall through to the
self-reported prose signal.  Model prose stays self-report; each episode
carries MemGuard-style verification metadata (status / confidence /
uncertainty / conflicts / archival state) so retrieval and future
consolidation can weigh trust.

Episodes are intentionally concise: we store a short problem snippet, the file
stems and error classes touched, an action summary (tool + target, never full
file contents), the outcome and the final answer excerpt.  Embedding the full
episode would be token-bloated and dominated by boilerplate.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .corpus import MIN_ACTIVITY_EVENTS, _is_failed_trace
from .htir import TraceGraph, compile_trace
from .reader import TraceValidationError

_PROBLEM_CAP = 400
_ACTION_CAP = 600
_ANSWER_CAP = 400
_ACTION_KINDS = ("tool_call", "tool_result", "tool_error")
_MUTATING_TOOLS = frozenset({"write", "edit", "apply_patch", "fix", "create_file"})


@dataclass(frozen=True)
class Episode:
    """One successful past run, summarised for retrieval + display."""

    task_id: str
    problem: str
    file_stems: tuple[str, ...]
    error_classes: tuple[str, ...]
    actions_summary: str
    outcome: str
    final_answer: str
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def index_text(self) -> str:
        """Concise string used for embedding / similarity matching."""
        parts = [self.problem[:_PROBLEM_CAP]]
        if self.error_classes:
            parts.append("errors: " + " ".join(self.error_classes))
        if self.file_stems:
            parts.append("files: " + " ".join(self.file_stems))
        parts.append("outcome: " + self.outcome)
        return "\n".join(p for p in parts if p)

    def render(self, cap: int = 300) -> str:
        """Human-readable episode block for prompt injection."""
        lines = [f"[{self.task_id[:8]}] problem: {self.problem[:cap]}"]
        if self.error_classes:
            lines.append(f"  errors: {', '.join(self.error_classes)}")
        if self.file_stems:
            lines.append(f"  files: {', '.join(self.file_stems)}")
        lines.append(f"  actions: {self.actions_summary[:cap]}")
        lines.append(f"  outcome: {self.outcome}")
        verification = (
            self.meta.get("verification") if isinstance(self.meta, dict) else None
        )
        if verification and verification.get("status"):
            lines.append(f"  verification: {verification['status']}")
            conflicts = verification.get("conflicts") or []
            if conflicts:
                joined = "; ".join(str(c) for c in conflicts)
                lines.append(f"  conflicts: {joined[:cap]}")
            uncertainty = str(verification.get("uncertainty") or "").strip()
            if uncertainty:
                lines.append(f"  uncertainty: {uncertainty[:cap]}")
        if self.final_answer:
            lines.append(f"  answer: {self.final_answer[:cap]}")
        return "\n".join(lines)


def _norm_path(p: str) -> str:
    return str(p).replace("\\", "/").lower()


def _paths_from_args(args: Any) -> list[str]:
    if not isinstance(args, dict):
        return []
    out: list[str] = []
    for key in ("path", "file", "filename", "target", "fpath"):
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            out.append(value)
        elif isinstance(value, list):
            out.extend(v for v in value if isinstance(v, str) and v.strip())
    return out


def _stems_from(paths: list[str]) -> list[str]:
    stems: list[str] = []
    for p in paths:
        name = os.path.basename(_norm_path(p))
        if "." in name:
            name = name.rsplit(".", 1)[0]
        if name and name not in stems:
            stems.append(name)
    return stems


_ERROR_RE = __import__("re").compile(
    r"(ImportError|ModuleNotFoundError|NameError|AttributeError|TypeError|"
    r"ValueError|KeyError|IndexError|SyntaxError|FileNotFoundError|"
    r"PermissionError|RuntimeError|AssertionError|ZeroDivisionError|"
    r"RecursionError|UnicodeDecodeError|OverflowError|NotImplementedError)"
)


def _error_classes_from(text: str) -> list[str]:
    if not text:
        return []
    found = _ERROR_RE.findall(text)
    # de-duplicate, preserve order
    out: list[str] = []
    for e in found:
        if e not in out:
            out.append(e)
    return out


# Explicit self-reported test markers in action steps (pytest output).  A
# trace whose tool/result text carries one of these is a failed run - never
# admitted as a successful episode.  Only numeric summaries are used for the
# pass signal so prose mentioning "passed" does not count as verification.
_TEST_FAILURE_RE = re.compile(r"\bFAILED\b|[0-9]+ failed\b")
_TEST_PASS_RE = re.compile(r"[0-9]+ passed\b")

# Test-runner invocations and the exit code the harness records for each run
# tool call (``[EXIT CODE: N]`` appended by agent.run_tool).  The command lives
# in the step's args_hash payload, so a non-zero marker on a TEST command is
# ground truth about that invocation - not model prose.
_TEST_CMD_RE = re.compile(
    r"(?:\bpytest\b|\bpy\.test\b|-m\s+(?:pytest|unittest)\b|\bnosetests\b|\btox\b)",
    re.IGNORECASE,
)
_HARNESS_EXIT_RE = re.compile(r"\[EXIT CODE:\s*(-?\d+)\]", re.IGNORECASE)


def _attested_exit_codes(graph: TraceGraph) -> list[int]:
    """Exit codes the harness recorded for test-command invocations, in order.

    Only action steps whose own command looks like a test runner are read, so
    an unrelated non-zero exit (a ``grep`` miss, say) can never fail an
    episode.  Prose quoting ``[EXIT CODE: N]`` is not attestation: llm_response
    and task_begin steps are outside the action-step scan.

    Callers decide with the LAST code: fix traces run tests red first, green
    last - the gate a run ends on is what episodic memory should record.  An
    empty list means "no attestation", never "green": this harness emits
    markers only on non-zero exit, so attested runs are exactly the failed
    ones and every attested code below is a red gate.
    """
    codes: list[int] = []
    for s in graph.steps:
        if s.kind not in _ACTION_KINDS:
            continue
        try:
            args = json.loads(s.payload.get("args_hash") or "{}")
        except (TypeError, ValueError):
            args = {}
        command = str(args.get("command", "")) if isinstance(args, dict) else ""
        if not _TEST_CMD_RE.search(command):
            continue
        text = str(s.payload.get("result", ""))
        codes.extend(int(m) for m in _HARNESS_EXIT_RE.findall(text))
    return codes


def verification_metadata(graph: TraceGraph) -> dict[str, Any]:
    """MemGuard-style trust metadata for a trace (persistent, not one-shot).

    Derived from what the trace actually shows - never re-run gates.  The
    strongest signal is the exit code the harness recorded for test-command
    invocations; where present it outranks self-reported pytest prose:
      * ``status``: "failed" when a test command's attested exit code is
        non-zero (or an action step carries a self-reported failure marker);
        "verified" when every attested test exit is zero, else when a numeric
        pass summary exists; otherwise "unverified" (completion + delivered
        answer only).
      * ``confidence``: how much to trust the status (0..1).
      * ``uncertainty``: what is NOT proven by this trace (empty for failed).
      * ``conflicts``: inconsistencies worth surfacing at retrieval time.
      * ``archival_state``: reserved for future consolidation; always "active".
    """
    text = "\n".join(
        json.dumps(s.payload, default=str)
        for s in graph.steps
        if s.kind in _ACTION_KINDS
    )
    outcome = ""
    for s in graph.steps:
        if s.kind == "loop_end":
            outcome = str(s.payload.get("outcome", "completed"))
    has_answer = graph.has_final_answer()

    conflicts: list[str] = []
    if outcome == "completed" and not has_answer:
        conflicts.append("loop_end outcome=completed but no substantive final answer")
    elif outcome and outcome != "completed" and has_answer:
        conflicts.append(f"guard-terminated (outcome={outcome}) with delivered answer")

    codes = _attested_exit_codes(graph)
    if codes and codes[-1] != 0:
        # The harness attests the run's LAST test invocation exited non-zero -
        # ground truth that it stopped on red.  Earlier red runs do not count;
        # a trace that ends green is exactly what memory should keep.
        status, confidence, uncertainty = "failed", 0.95, ""
    elif codes:
        status, confidence = "verified", 0.9
        uncertainty = (
            "harness-recorded exit code 0 for the run's test commands; scope of "
            "the suite not independently re-checked"
        )
    elif _TEST_FAILURE_RE.search(text):
        status, confidence, uncertainty = "failed", 0.95, ""
    elif _TEST_PASS_RE.search(text):
        status, confidence = "verified", 0.75
        uncertainty = (
            "self-reported pass output in trace; no independent gate re-check recorded"
        )
    else:
        status, confidence = "unverified", 0.25
        uncertainty = (
            "no verification signal in trace; success inferred from loop completion"
            " + " + "delivered answer"
        )

    return {
        "status": status,
        "confidence": confidence,
        "uncertainty": uncertainty,
        "conflicts": conflicts,
        "archival_state": "active",
    }


def extract_episode(graph: TraceGraph) -> Episode | None:
    """Summarise a *successful* trace graph into an Episode, or None.

    Returns None for failed traces (delegated to the caller via
    ``_is_failed_trace``) or for traces with no usable problem text.
    """
    task_id = graph.task_id

    problem = ""
    for s in graph.steps:
        if s.kind == "task_begin":
            problem = str(s.payload.get("user_input", "")).strip()
            break
    if not problem:
        problem = f"(task {task_id[:8]})"

    outcome = ""
    for s in graph.steps:
        if s.kind == "loop_end":
            outcome = str(s.payload.get("outcome", "completed"))
    if not outcome:
        outcome = (
            "completed" if len(graph.steps) < MIN_ACTIVITY_EVENTS else "interrupted"
        )

    # file stems + error classes + action summary
    paths: list[str] = []
    action_lines: list[str] = []
    error_classes: list[str] = []
    seen_actions: set[str] = set()
    for s in graph.steps:
        if s.kind not in _ACTION_KINDS:
            continue
        try:
            args = json.loads(s.payload.get("args_hash", "{}"))
        except (ValueError, TypeError):
            args = {}
        if not isinstance(args, dict):
            args = {}
        step_paths = _paths_from_args(args)
        if s.payload.get("affected_files"):
            step_paths = step_paths + [str(f) for f in s.payload["affected_files"]]
        paths.extend(step_paths)

        tool = str(s.payload.get("tool", "?"))
        note = ""
        if s.kind == "tool_error":
            msg = f"{s.payload.get('exception', '')}: {s.payload.get('message', '')}"
            error_classes.extend(_error_classes_from(msg))
            note = " (error)"
        elif s.kind == "tool_result" and s.payload.get("result"):
            error_classes.extend(_error_classes_from(str(s.payload["result"])))
        target = os.path.basename(_norm_path(step_paths[0])) if step_paths else ""
        verb = "edit" if tool == "edit" else tool
        line = f"{verb} {target}{note}" if target else verb
        if line not in seen_actions:
            seen_actions.add(line)
            action_lines.append(line)

    # final answer = last llm_response with substantive text
    final_answer = ""
    for s in graph.steps:
        if s.kind == "llm_response":
            txt = str(s.payload.get("text", "")).strip()
            if len(txt) >= 80:
                final_answer = txt

    file_stems = tuple(_stems_from(paths))
    error_classes = tuple(dict.fromkeys(error_classes))

    verification = verification_metadata(graph)
    if verification["status"] == "failed":
        # Explicit self-reported test failure - never enter the success pool.
        return None

    return Episode(
        task_id=task_id,
        problem=problem[:_PROBLEM_CAP],
        file_stems=file_stems,
        error_classes=error_classes,
        actions_summary="; ".join(action_lines)[:_ACTION_CAP],
        outcome=outcome,
        final_answer=final_answer[:_ANSWER_CAP],
        meta={"n_steps": len(graph.steps), "verification": verification},
    )


_EPISODE_CACHE: tuple[tuple[tuple[str, int, int], ...], list[Episode]] | None = None


def successful_episodes(workspace: str) -> list[Episode]:
    """Compile every successful trace under ``workspace/reports/traces``.

    Cached per-process, keyed on a signature of the trace directory so new
    runs after process start are picked up on the next call (mirrors
    harnessfix/history._trace_events).  Fail-open: a corrupt trace is skipped.
    """
    global _EPISODE_CACHE
    trace_dir = Path(workspace) / "reports" / "traces"
    if trace_dir.is_dir():
        sig = tuple(
            sorted(
                (p.name, p.stat().st_mtime_ns, p.stat().st_size)
                for p in trace_dir.glob("*.jsonl")
            )
        )
    else:
        sig = ()

    if _EPISODE_CACHE is not None and _EPISODE_CACHE[0] == sig:
        return _EPISODE_CACHE[1]

    episodes: list[Episode] = []
    if trace_dir.is_dir():
        for path in sorted(trace_dir.glob("*.jsonl")):
            try:
                graph = compile_trace(path)
            except TraceValidationError:
                continue
            if _is_failed_trace(graph):
                continue
            ep = extract_episode(graph)
            if ep is not None:
                episodes.append(ep)
    _EPISODE_CACHE = (sig, episodes)
    return episodes


def clear_episode_cache() -> None:
    """Drop the process-level episode index (used by tests)."""
    global _EPISODE_CACHE
    _EPISODE_CACHE = None


__all__ = [
    "Episode",
    "extract_episode",
    "verification_metadata",
    "successful_episodes",
    "clear_episode_cache",
]
