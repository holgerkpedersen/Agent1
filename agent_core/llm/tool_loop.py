"""Tool calling loop orchestrator for LLM conversations."""

from __future__ import annotations
import asyncio
import enum
import hashlib
import json
import os
import re
import sys
import time
from typing import Any, Awaitable, Callable

from agent_core.llm.context_budget import char_budget_for_limit

# In-loop context compaction lives in its own module (research Finding 5:
# this file had reached 162 KB / 3,430 lines).  Re-exported here so the
# historical ``agent_core.llm.tool_loop`` import surface is unchanged.
from agent_core.llm.in_loop_compaction import (  # noqa: F401
    GUARD_COMPACT,
    _COMPACT_NOTE,
    _COMPACT_NOTE_TAG,
    _COMPACT_SHRINK_NOTE,
    _IN_LOOP_CHAR_BUDGET,
    _IN_LOOP_MAX_MESSAGES,
    _SHRINK_HEAD_KEEP,
    _SHRINK_MIN_CHARS,
    _SHRINK_NEWEST_KEEP,
    _SUMMARIZE_INSTRUCTION,
    _SUMMARIZE_MAX_CHARS,
    _compact_messages,
    _message_size,
    _schema_chars,
    _shrink_content,
    _shrink_to_budget,
    _split_for_compaction,
    _strip_oversized_tool_args,
    _summarize_payload,
    _total_chars,
    _trim_message_to_keep,
)
# NORMAL/INTENT display helpers live in their own module (same extraction as
# in_loop_compaction above).  Re-exported so ``tool_loop._print_intent`` and
# friends keep working for existing callers and tests.
from agent_core.llm.tool_loop_display import (  # noqa: F401
    _COMMAND_KEYS,
    _NORMAL_FAILURE_PREFIXES,
    _NORMAL_MAX_ACTIONS,
    _NORMAL_MAX_EVIDENCE,
    _NORMAL_TEXT_WIDTH,
    _NORMAL_THOUGHT_CHARS,
    _NORMAL_THOUGHT_LINES,
    _THINK_CLOSE_RE,
    _THINK_OPEN_RE,
    _THINK_BLOCK_RE,
    _TOOL_ARTIFACT_RE,
    _clean_summary,
    _condense_thought,
    _derive_reason,
    _evidence_from_proof,
    _fmt_args,
    _fmt_args_full,
    _narration_text,
    _normal_action_phrase,
    _normal_evidence,
    _normal_first_line,
    _normal_subject,
    _normal_width,
    _planned_command,
    _print_intent,
    _print_intent_quiet,
    _print_normal_evidence,
    _print_normal_round,
    _quoted_arg,
    _quiet_safe_args,
    _result_reports_failure,
    _run_purpose,
    _short_arg,
    _short_intent_why,
    _split_reasoning,
    _summarize_proof,
    _summarize_result,
    _why_base,
)
from agent_core.llm.provider import get_last_metrics, is_provider_error
from agent_core.llm.tool_result_kind import is_tool_error_result
from harnessfix.tracing import (
    GUARD_BUDGET,
    GUARD_DEADLINE,
    GUARD_NO_MUTATION,
    GUARD_STEERING,
    GUARD_STUCK,
    KIND_GUARD_TRIGGERED,
    KIND_LLM_RESPONSE,
    KIND_LOOP_END,
    KIND_STEP_START,
    KIND_TOKEN_USAGE,
    KIND_TOOL_CALL,
    KIND_TOOL_ERROR,
    KIND_TOOL_RESULT,
    LAYER_LIFECYCLE,
    LAYER_OBSERVABILITY,
    LAYER_TOOL_INTERFACE,
    RESULT_CAP,
    TEXT_CAP,
    TraceSink,
    truncate,
)

try:
    from agent_core.colors import (
        cyan,
        green,
        red,
        yellow,
        magenta,
        gray,
        colorize_result,
    )
except Exception:  # pragma: no cover - colors degrade gracefully if unavailable

    def _identity(text: str, *, bold: bool = False) -> str:  # noqa: ARG001
        return text

    cyan = green = red = yellow = magenta = gray = _identity

    def colorize_result(result: str) -> str:
        return result


#: How much tool-call activity is printed to the end user during NLP turns.
class DisplayMode(str, enum.Enum):
    VERBOSE = "verbose"  # every call + full (truncated) result shown
    NORMAL = "normal"  # opencode-style: thoughts + plain actions + evidence only
    CLEAN = "clean"  # reason line per call; results summarized for display only
    QUIET = "quiet"  # one intent line per round; NO tool calls, NO results
    INTENT = "intent"  # intent block per round (narration + full planned calls)


def _settings_intent_show_calls() -> bool:
    """The persisted ``AGENT_INTENT_CALLS`` toggle, fail-open to ``False``.

    Read through the settings loader (``.env`` + process env) so
    ``display intent --calls`` survives a REPL restart.  Any failure — a
    broken settings file, an import error — yields ``False``: INTENT's
    documented human-language-only transcript is the safe default, and a
    display preference must never break a run.
    """
    try:
        from agent_core.config import load_agent_settings

        return bool(getattr(load_agent_settings(), "intent_show_calls", False))
    except Exception:
        return False


#: Injected into the history when only a few iterations remain, so the model
#: starts wrapping up instead of discovering the cap when it is too late.
_DEADLINE_NOTE = (
    "BUDGET WARNING: you have only {remaining} tool call(s) left before the "
    "loop stops. Make each call count — prefer a single high-value action "
    "(read the key file, run the verification) over further exploration. "
    "After that you MUST give your final answer in text."
)

#: Appended after the cap is hit while tool calls were still pending, so the
#: final answer is always produced from the gathered tool results.
_FORCED_SYNTHESIS_NOTE = (
    "The tool budget is exhausted and no more tools are available. "
    "Based on everything you have already read and gathered, give your final "
    "answer to the user's request NOW. Do not call any tools. If the task is "
    "incomplete, report exactly what is missing and what you would need."
)

#: Used when the model repeats the same tool call three times in a row: the
#: loop stops immediately and forces a text answer instead of burning budget.
_STUCK_SYNTHESIS_NOTE = (
    "You have now repeated the same tool call without making progress, so the "
    "tool loop is stopping. Do NOT call any more tools. Using only what you "
    "have already read in this conversation, give your final answer to the "
    "user's request now — report what you found, and if you lack information, "
    "state exactly what is missing and what you would need."
)

#: Used when a forced synthesis call still comes back empty (large contexts
#: make models occasionally return nothing): one explicit second chance.
_FORCED_SYNTHESIS_RETRY = (
    "Your previous response was empty. You MUST answer in text now — no tools "
    "are available. State the conclusion of your analysis in a few sentences, "
    "even if it is partial or only a summary of what you could not do."
)

#: Tools that count as making progress (they change the workspace).
MUTATING_TOOLS = frozenset({"write", "edit", "fix"})

#: Tools whose execution is side-effect-free AND whose results do not depend on
#: other calls in the same batch — safe to fire concurrently within one model
#: batch.  Derived from the verified read-only toolset (``PLAN_MODE_TOOLS`` in
#: ``agent_core.modes``); ``delegate`` is deliberately excluded because it
#: spawns subagents subject to ``_MAX_ACTIVE_SUBAGENTS`` and would race that
#: cap under concurrency.  Mutating tools are excluded for obvious safety.
try:
    from agent_core.modes import PLAN_MODE_TOOLS as _PLAN_MODE_TOOLS
except Exception:  # pragma: no cover - import isolation fallback
    _PLAN_MODE_TOOLS = frozenset(
        {
            "search",
            "read",
            "list_files",
            "diff",
            "web_search",
            "arxiv",
            "definitions",
            "references",
            "delegate",
        }
    )
READONLY_FANOUT_TOOLS: frozenset[str] = _PLAN_MODE_TOOLS - {"delegate"}

#: Mid-run user steering (see :mod:`agent_core.steering`).  The user's words
#: arrive while a run is in flight; the marker keeps them distinguishable from
#: the turn's original request, and unlike guard notes they PERSIST in history.
_USER_STEERING_NOTE = "USER STEERING (sent mid-run, take it into account now): {text}"

_NO_PROGRESS_NUDGE = (
    "NOTE: You have now made {count} calls without discovering anything new "
    "or changing any file — you are repeating or circling. Either explore "
    "something NEW (a different file, search, directory, or command), take "
    "action with write/edit/fix, or give your final answer now."
)

_NO_PROGRESS_FORCE = (
    "You have made {count} calls without discovering anything new or changing "
    "any file, so the tool loop is stopping. Do NOT call any more tools. "
    "Give your final answer now — report what you found and what you would "
    "change."
)

#: Result prefixes that signal a path does not exist in the workspace (the agent's
#: read_file/write_file/apply_patch return these verbatim).  These are exactly what
#: laguna-s-2.1-style models see when they cite an invented path instead of checking
#: it exists — without this, the model loops retrying the same dead path forever.
#: Steering hints appended to the SECOND-consecutive-identical-call note
#: (repair stuck-repeat-tool-hints): the model still has budget at strike two,
#: so a concrete alternative beats waiting for the third strike to stop the
#: loop.  Keys are tool names; anything unmapped falls back to the default.
_REPEAT_HINTS: dict[str, str] = {
    "read": (
        "Alternatives: use definitions() on the file for a symbol map, search "
        "for what you actually need, or answer from what you already read."
    ),
    "search": (
        "Alternatives: try a different symbol or path, list_files() to see what "
        "exists, or answer from the matches you already have."
    ),
    "list_files": (
        "Alternatives: search() instead of listing again, or proceed with the "
        "entries you already have."
    ),
    "run": (
        "Alternatives: run the tests to verify state, change the command's "
        "arguments, or report the result you already have."
    ),
}
_REPEAT_HINT_DEFAULT = (
    "Alternatives: take a different action with what you already know, or "
    "give your final answer now."
)

_PATH_MISS_PREFIXES = ("File not found:", "Error reading file:")

#: Tools that are purely idempotent/read-only — repeating them with the same
#: arguments always yields the same result (by design).  The stuck-repeat NOTE
#: should not fire for these: the model legitimately wants to re-check the same
#: value and there is no "different action" to take.
_IDEMPOTENT_TOOLS: frozenset[str] = frozenset(
    {
        "get_current_datetime",
        "git",
    }
)

#: After this many consecutive idempotent-tool calls with the SAME arguments
#: and NO text answer produced, inject a self-questioning note that forces the
#: model to either produce its final answer or ask specific clarifying questions.
#: This breaks loops like `git status --short` → "nothing to commit" → repeat.
_IDEMPOTENT_REPEAT_LIMIT = 3

#: Repeat guard for the ``run`` tool (Kanban 2026-11-07 session: intents
#: 87/91/93 re-ran the full-suite pytest the gate had already REFUSED).
#: Shell commands vary by a character — a different ``| Select-Object`` tail,
#: a reworded ``echo`` separator — so the exact-call duplicate guard misses
#: them, yet the RESULT is byte-identical.  Track consecutive ``run`` calls
#: whose stripped result equals the previous ``run`` result (intervening
#: non-run calls do NOT reset the streak: the model researched between the
#: refused attempts) and inject a self-questioning note at the limit.
_SAME_RESULT_TOOLS: frozenset[str] = frozenset({"run"})
_SAME_RESULT_REPEAT_LIMIT = 3
#: Cap on the result quoted inside the note (the model has it in context).
_SAME_RESULT_QUOTE_CAP = 200

_SAME_RESULT_NOTE = (
    "You have now run {count} shell commands that all produced the SAME "
    "result:\n"
    '"""{result}"""\n'
    "Rephrasing the command will not change the outcome. STOP and REFLECT:\n"
    "- If the result is a refusal (e.g. a test-suite gate), it states what "
    "to do INSTEAD — follow that, or ask the user for the missing permission "
    "in your final answer.\n"
    "- If the result is an error, fix its cause; re-running cannot help.\n"
    "- If you already have enough information, give your final answer NOW.\n"
    "Do NOT re-run the same command with cosmetic changes."
)

#: Self-questioning note: when the model repeats idempotent calls without
#: producing a text answer, this forces it to reflect on whether it has enough
#: information or needs to ask clarifying questions.
_SELF_QUESTION_NOTE = (
    "You have now checked the same state {count} time(s) without producing a "
    "final answer. STOP calling tools and REFLECT:\n"
    "\n"
    "1. Do you have enough information to answer the user's request?\n"
    "   - If YES: give your final answer NOW in text.\n"
    "   - If NO: state EXACTLY what specific piece of information is missing\n"
    "     and call ONE tool to get it (not a repeat of what you already checked).\n"
    "\n"
    "Do NOT re-check the same thing. Either answer or ask for something new."
)

#: Steering note injected with a parent-directory listing when a tool result shows
#: a missing path — supplies the simple existence check the model lacks so it can
#: progress instead of getting stuck on the same non-existent path (decision #035).
_PATH_RECOVERY_NOTE = (
    "PATH RECOVERY: The requested path does not exist. Parent directory listing:\n"
    "{listing}\n\nRead or use a path from this listing instead — do NOT retry the\n"
    "same non-existent path."
)

#: Tool-level consecutive-failure guard: when the same tool returns empty or
#: error results N times in a row (even with different arguments), the model
#: is stuck in a variant-repeat loop (e.g. grep with slightly different
#: patterns that all fail).  This note breaks the cycle by forcing a
#: strategy change.  Decision #061 — laguna-s-2.1 repeated grep variants.
_TOOL_CONSECUTIVE_FAILURE_LIMIT = 4
#: Error-result classification now lives in ``tool_result_kind`` so that the
#: NORMAL display layer (``tool_loop_display``) can share it without importing
#: this module.  The historical name is re-exported for existing callers/tests.
_is_tool_error_result = is_tool_error_result


_TOOL_CONSECUTIVE_FAILURE_NOTE = (
    "You have now called {tool} {count} times in a row with no useful results "
    "(all returned empty or errors). The current approach is not working. "
    "STOP calling {tool} — try a fundamentally different strategy: use a "
    "different tool (read, bash, list_files), change the search scope, or "
    "give your final answer with what you already know."
)


#: Intent/action mismatch guard (Flint-v1.1 loop, 2026-12-10): the model's
#: narration committed to a mutating action ("I'll write the test file now")
#: but every emitted call was a read-only ``run`` command — six rounds of
#: announce-write / emit-read.  Every other guard missed it: each command was
#: DIFFERENT (exact-duplicate guard), each new command counted as discovery
#: (progress guard), and the results differed (same-result streak).  The loop
#: only stopped when an identical FAILED call was re-issued and the duplicate
#: guard hit its third strike.  This guard compares the narration against the
#: batch's actual tools and, after _INTENT_MISMATCH_LIMIT consecutive mismatch
#: rounds, reflects the model's OWN announced target back as a directive:
#: emit the write/edit call NOW instead of researching further.
_INTENT_MISMATCH_LIMIT = 2
_INTENT_MISMATCH_NOTE = (
    "STOP — your words and your actions disagree. Your last {count} messages "
    "said you would {action} {target}, but you called {tools} instead. "
    "More reading cannot produce the file. Emit the {action} tool call NOW "
    "with the full content, composed from what you already know. If you "
    "already created it another way, verify it and report. If ONE specific "
    "fact is truly missing, name it and call ONE tool for it — then {action}."
)

#: First-person commitment whose FIRST verb is mutating ("I'll write ...",
#: "Let me create ...").  "I'll read X to add Y" is legitimate prep — the
#: verb must directly follow the commitment, so it does not match.  Both
#: straight and typographic apostrophes are accepted.
_ANNOUNCE_RE = re.compile(
    r"\b(?:i(?:['’]ll| will|['’]m going to| am going to)|let me|now i(?:['’]ll| will))"
    r"\s+(?:now\s+|directly\s+|just\s+)*"
    r"(write|create|add|edit|implement|patch)\b",
    re.IGNORECASE,
)
_ANNOUNCE_VERB_TOOL = {
    "write": "write",
    "create": "write",
    "add": "write",
    "implement": "write",
    "edit": "edit",
    "patch": "edit",
}
#: First path-like token in the narration — the announced target, quoted back
#: so the directive is concrete ("write tests/test_x.py"), not generic.
_ANNOUNCE_TARGET_RE = re.compile(
    r"[\w./\\-]+\.(?:py|md|json|html|txt|toml|yaml|yml|cfg|ini|ts|js|sh)\b"
)


def _announced_mutation(text: str) -> tuple[str, str] | None:
    """(tool, target) when the narration commits to a mutating action.

    Returns None for read-only narration ("I'll check / read / look ...").
    The target is the first filename mentioned, or "the file" when absent.
    """
    m = _ANNOUNCE_RE.search(text or "")
    if m is None:
        return None
    action = _ANNOUNCE_VERB_TOOL[m.group(1).lower()]
    t = _ANNOUNCE_TARGET_RE.search(text)
    target = t.group(0).strip("`") if t else "the file"
    return action, target


#: Console display cap for [result] lines. The model ALWAYS receives the full
#: result; this only bounds what the human observer sees in the REPL (was 200,
#: which made read/search output look cut off).
_RESULT_DISPLAY_LIMIT = 1500


#: Tools whose result a missing-path recovery can meaningfully follow up on.
_PATH_SENSITIVE_TOOLS = frozenset({"read", "edit", "write"})

#: Trace guard label for the path-existence recovery (decision #035). Defined here
#: because harnessfix.tracing does not expose a dedicated enum value.
GUARD_PATH_MISS = "path_miss"

#: Trace guard label for the intent/action mismatch steer (Flint-v1.1 loop,
#: 2026-12-10): narration announces a write/edit while the batch only reads.
GUARD_INTENT_MISMATCH = "intent_mismatch"


def _is_path_miss(result_str: str) -> bool:
    """True when *result_str* reports that the requested path does not exist."""
    return any(result_str.startswith(p) for p in _PATH_MISS_PREFIXES)


def _norm_progress_path(path: str) -> str:
    """Normalize a file/dir path so different representations of the same
    location map to the same progress key (forward/back slash, relative/absolute).
    Without this the model can loop on ``read(path=".docs/x")`` then
    ``read(path=".docs\\x")`` then ``read(path="D:\\...\\.docs\\x")`` and each
    counts as "new progress", defeating the no-progress guard."""
    if not path:
        return path
    return os.path.normpath(os.path.abspath(path))


def _parent_dir_of(args: dict[str, Any]) -> str:
    """Derive a parent directory to list from tool args (``path``/``file``)."""
    import pathlib

    raw = ""
    if isinstance(args, dict):
        for key in ("path", "file"):
            val = args.get(key)
            if isinstance(val, str) and val:
                raw = val
                break
    parent = str(pathlib.PurePath(raw).parent) if raw else "."
    return parent


async def _recover_path_miss(
    execute_tool_fn: Callable[[str, dict[str, Any]], Awaitable[str]],
    args: dict[str, Any],
    result_str: str,
) -> tuple[str, bool]:
    """Attach a PATH RECOVERY note with the parent directory listing.

    Returns ``(augmented_result, discovered)`` — ``discovered`` is True when a
    fresh directory listing was obtained (counts as progress so the stuck guard
    does not fire on retrying an invented path).  Any failure still yields a
    textual recovery hint without the listing rather than leaving the model dead.
    """
    parent = _parent_dir_of(args)
    listing = ""
    discovered = False
    try:
        listing = await execute_tool_fn("list_files", {"path": str(parent)})
        if not _is_path_miss(listing):
            discovered = True
    except Exception as exc:  # pragma: no cover - defensive, never raises
        listing = f"(listing failed: {exc})"
    note = _PATH_RECOVERY_NOTE.format(
        listing=truncate(listing or "(empty)", RESULT_CAP) if listing else "(empty)"
    )
    return f"{result_str}\n\n{note}", discovered


class ToolLoopRunner:
    """Orchestrates tool calling loop with LLM.

    Extracted from LLMClient.chat_with_tool_loop to separate tool orchestration
    from LLM communication. This enables testing tool logic without a running LLM.
    """

    def __init__(
        self,
        max_iterations: int = 150,
        deadline_window: int = 2,
        no_mutation_limit: int = 30,
        force_after_no_mutation: int = 50,
        display_mode: DisplayMode | str | None = None,
        intent_show_calls: bool | None = None,
        trace: TraceSink | None = None,
        effects_fn: Callable[[str, dict[str, Any]], list[str]] | None = None,
        in_loop_compact: bool = True,
        compact_strategy: str = "note",
        compact_max_messages: int = _IN_LOOP_MAX_MESSAGES,
        compact_char_budget: int | None = None,
        context_limit_tokens: int | None = None,
        usage_provider: Any = None,
        emit_thinking: Callable[[str], None] | None = None,
        emit_tool: Callable[[dict[str, Any]], None] | None = None,
        steering_source: Callable[[], list[str]] | None = None,
        steering_queue: Any = None,
    ):
        if steering_source is None and steering_queue is not None:
            steering_source = getattr(steering_queue, "drain", None)
        self._emit_thinking = emit_thinking
        #: Per-CALL observer for a non-terminal consumer (the dashboard chat).
        #: ``emit_thinking`` only carries the round's narration, so a browser
        #: saw the plan but never the individual calls: an agent that ran eight
        #: tools looked like one silent minute.  This hook receives one event at
        #: the START of each executed call and one at its END, in plain language
        #: (no tool-name/argument dump: the same wording NORMAL display uses).
        #: Every call site is fail-open, so a broken consumer never breaks a run.
        self._emit_tool = emit_tool
        #: Mid-run user steering (see :mod:`agent_core.steering`).  A callable
        #: returning the pending messages and CLEARING them (``drain``).  The
        #: loop calls it at safe checkpoints — between iterations, and after a
        #: batch's tool results — never mid-batch, so an assistant tool_calls
        #: message stays adjacent to its results (strict gateways reject a note
        #: in between with HTTP 400).  None = no steering: byte-identical to
        #: the pre-steering loop.
        self._steering_source = steering_source
        self.max_iterations = max_iterations
        #: In-run context compaction (decision #B-5-compact): drop the oldest
        #: closed tool-exchange prefix once the live message list grows past a
        #: bound, so a long task does not ship the entire transcript to the
        #: model on every iteration (that unbounded growth is what tripped the
        #: llama-server client socket timeout).  ``compact_strategy`` is
        #: ``"off"`` (disabled), ``"note"`` (insert a generic summary note), or
        #: ``"summarize"`` (ask the model to condense the dropped prefix into a
        #: working-memory note; fail-open to ``"note"`` on any empty/error).
        self.in_loop_compact = in_loop_compact
        self.compact_strategy = (
            compact_strategy
            if compact_strategy in ("off", "note", "summarize")
            else "note"
        )
        self.compact_max_messages = max(8, compact_max_messages)
        #: Char budget resolution order: an explicit ``compact_char_budget``
        #: always wins; otherwise the model's REAL context window
        #: (``context_limit_tokens``, extracted from the provider — see
        #: ``context_budget.provider_context_limit``) gives the hard ceiling
        #: via ``char_budget_for_limit``; the proven anti-bloat default
        #: applies when it is TIGHTER (a huge window must not reintroduce the
        #: slow-prefill socket timeout) or when the window is unknown.
        if compact_char_budget is not None:
            resolved_budget = max(4_000, compact_char_budget)
        elif context_limit_tokens:
            resolved_budget = max(
                4_000,
                min(_IN_LOOP_CHAR_BUDGET, char_budget_for_limit(context_limit_tokens)),
            )
        else:
            resolved_budget = max(4_000, _IN_LOOP_CHAR_BUDGET)
        self.compact_char_budget = resolved_budget
        #: The extracted context window (tokens), for observability/tests.
        self.context_limit_tokens = context_limit_tokens
        #: Chars of tool schema re-sent on every call; set by ``run()`` and
        #: subtracted from the message budget (see ``_schema_chars``).
        self._schema_reserve = 0
        #: Number of final iterations where the model is warned (and
        #: steered) toward producing a text answer before the cap hits.
        self.deadline_window = max(1, min(deadline_window, max_iterations))
        #: Progress guard: after this many consecutive non-mutating tool calls
        #: a steering note is injected; the count resets on write/edit/fix.
        self.no_mutation_limit = max(1, no_mutation_limit)
        self.force_after_no_mutation = max(
            self.no_mutation_limit + 1, force_after_no_mutation
        )
        #: Console display mode for this run. Defaults to VERBOSE so existing
        #: behaviour (and tests that assert on history/final_text, not stdout)
        #: is unchanged when the caller does not specify a mode.
        if isinstance(display_mode, DisplayMode):
            self.display_mode = display_mode
        elif isinstance(display_mode, str):
            try:
                self.display_mode = DisplayMode(display_mode.lower())
            except ValueError:
                self.display_mode = DisplayMode.VERBOSE
        else:
            self.display_mode = DisplayMode.VERBOSE
        #: Per-call visibility inside the INTENT transcript.  INTENT is human
        #: language only — it says WHAT the agent intends and never which tool
        #: implements it — so this stays False unless the user asks for the
        #: calls with ``display intent --calls`` (AGENT_INTENT_CALLS=1).  When
        #: True, each planned call gains one ``[tool] name(args)`` line under
        #: its plain-language ``intent:``/``why:`` lines; the human block is
        #: kept, never replaced.  ``None`` falls back to the persisted setting.
        if intent_show_calls is None:
            intent_show_calls = _settings_intent_show_calls()
        self.intent_show_calls = bool(intent_show_calls)
        #: Optional trace sink (harnessfix.tracing.TraceWriter).  When None the
        #: loop emits nothing and behaves byte-identically to before tracing.
        self._trace = trace
        #: Optional callback returning the files a tool call affected
        #: (self-improvement: files-affected recording).  Only consulted when
        #: a trace sink is attached — invisible unless tracing (decision #048).
        self._effects_fn = effects_fn
        #: How this run ended: "answer" (model answered in text), "cap"
        #: (iteration cap hit), "stuck" (repeated identical calls), or
        #: "no_progress" (too many calls without modifying any file).
        self.termination_reason: str = "answer"
        #: Last GUARD_STUCK note emitted, so an identical note is not
        #: re-injected / re-emitted on every iteration of the same stuck
        #: streak (measured up to 10x in one trace).
        self._last_guard_note: str | None = None
        #: Observability stats for the final-answer fallback: what the run
        #: actually did when the model produced no usable answer.
        self.tool_calls_made: int = 0
        #: Calls whose result was an error, a refusal or empty ("No files
        #: found").  ``tool_calls_failed == tool_calls_made`` means NOTHING
        #: this run actually worked — the evidence a final answer must not
        #: contradict (turn_loop's claim-vs-evidence guard).
        self.tool_calls_failed: int = 0
        self.tools_used: dict[str, int] = {}
        self.last_tool_call: str = ""
        self.iterations_used: int = 0
        #: Keys of calls that already counted as discovery this run — a
        #: repeated key is a stuck signal, not progress.
        self._seen_progress_keys: set[Any] = set()
        #: Files mutated (write/edit/fix) this run, for the abandonment-resume
        #: protocol (repair abandonment-resume-protocol): when the run ends
        #: non-completed after changes, the next turn is told what was touched
        #: so it resumes instead of restarting (decision #052).  Populated from
        #: the trace effects callback; empty unless a sink is attached.
        self._mutated_files: set[str] = set()
        #: Answers produced by the streaming path this run (plan #9).  Kept as
        #: text so :attr:`final_answer_streamed` can tell whether the text the
        #: user is about to see ALREADY appeared live — the caller then skips
        #: re-printing it instead of showing the answer twice.
        self._streamed_answers: list[str] = []
        #: True when the final answer was streamed to the console while it was
        #: generated.  The caller must not print the answer again in that case.
        self.final_answer_streamed: bool = False
        #: Set by :meth:`run`; the optional streaming path for the final answer.
        self._stream_fn: Callable[[list[dict[str, Any]]], Awaitable[str]] | None = None
        #: Provider whose ``last_response_metrics`` the loop reads after every
        #: LLM call (plan ARCH item 14).  Token counts are provider FACTS, never
        #: estimates; when None or when the provider omits usage, the loop emits
        #: no token events and scoring stays token-neutral.
        self._usage_provider = usage_provider
        #: Set by :meth:`run`; optional ``(reasoning, visible) -> summary``
        #: callback used when a model leaks a ``<think>`` block into content.
        #: The summary replaces the raw reasoning on screen; without a callback
        #: the visible narration is shown and the reasoning block is dropped.
        self._reasoning_summary_fn: (
            Callable[[str, str], Awaitable[str]] | None
        ) = None
        #: Cache one summary per reasoning text so retries/repeats do not pay
        #: the extra LLM call again.
        self._reasoning_summaries: dict[str, str] = {}
        #: Set by :meth:`run`; optional ``command -> intent sentence`` callback
        #: backed by the dedicated small model (see
        #: :mod:`agent_core.llm.intent_summary`).  The heuristic renderer can
        #: only name a few command families and otherwise prints the generic
        #: ``to execute (command)``; this supplies the real intent.  Fail-open:
        #: no callback or an empty answer keeps the heuristic phrase.
        self._command_summary_fn: (
            Callable[[str], Awaitable[str]] | None
        ) = None

    async def run(
        self,
        messages: list[dict[str, Any]],
        llm_chat_fn: Callable[
            [list[dict[str, Any]], list[dict[str, Any]]],
            Awaitable[tuple[str, list[dict[str, Any]]]],
        ],
        execute_tool_fn: Callable[[str, dict[str, Any]], Awaitable[str]],
        tools: list[dict[str, Any]] | None = None,
        seen_calls: dict[tuple[str, str], int] | None = None,
        trace: TraceSink | None = None,
        effects_fn: Callable[[str, dict[str, Any]], list[str]] | None = None,
        stream_fn: Callable[[list[dict[str, Any]]], Awaitable[str]] | None = None,
        reasoning_summary_fn: (
            Callable[[str, str], Awaitable[str]] | None
        ) = None,
        command_summary_fn: (
            Callable[[str], Awaitable[str]] | None
        ) = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Run conversation with automatic tool calling loop.

        Args:
            messages: Initial conversation messages
            llm_chat_fn: Async function that sends messages to LLM and returns
                        (response_text, updated_messages_with_reasoning)
            execute_tool_fn: Async function that executes a tool and returns result
            tools: Optional tool schemas (uses default if None)
            seen_calls: Optional shared registry (call_key -> executions) across
                        chained runs, so a repeated probe cannot hide behind a
                        fresh run's duplicate counter.
            trace: Optional trace sink (harnessfix.tracing.TraceWriter) that
                        receives one JSON event per loop step.  None = untraced.
            effects_fn: Optional callback ``(tool_name, args) -> [paths]`` listing
                        the files a tool call affected, attached to the
                        tool_result/tool_error events.  Only invoked when a
                        trace sink is attached.
            stream_fn: Optional async ``(messages) -> text`` that prints the
                        answer to the console as it is generated (provider
                        ``chat_stream``).  Used ONLY for the tool-less forced-
                        synthesis call — the long "produce the final answer now"
                        moment after a cap/stuck verdict, where blocking silently
                        is what plan #9 set out to fix.  Tool iterations always
                        use ``llm_chat_fn`` (streaming cannot carry tool_calls).
                        Fails open: an exception, empty text or ``(no output)``
                        falls back to the blocking call, because a broken stream
                        must never swallow the answer (decision #034).
            reasoning_summary_fn: Optional async
                        ``(reasoning, visible_narration) -> summary`` used to
                        replace a leaked ``<think>`` block on screen.  Without
                        it the reasoning is dropped and only visible narration
                        is shown; a failed/empty summary falls back the same way.
            command_summary_fn: Optional async ``(command) -> intent
                        sentence`` used by INTENT/QUIET/NORMAL display to state
                        the INTENT of a shell command in plain language, because
                        the heuristic renderer can only name a few command
                        families and otherwise prints the generic ``to execute
                        (command)``.  Fail-open: an absent callback, a timeout or
                        an empty answer keeps the heuristic phrase.

        Returns:
            Tuple of (final_text, updated_messages)

        The loop never ends without a text answer: with ``deadline_window``
        iterations left a budget warning is injected, and if the iteration cap
        is hit while tool calls are still pending, one final tool-less call
        forces the model to synthesize the answer from the gathered results.
        """
        self._trace = self._trace if trace is None else trace
        self._effects_fn = self._effects_fn if effects_fn is None else effects_fn
        self._stream_fn = stream_fn
        self._reasoning_summary_fn = reasoning_summary_fn
        self._command_summary_fn = command_summary_fn
        self._schema_reserve = _schema_chars(tools)
        #: Per-run token totals from provider facts (plan item 14); emitted as
        #: one token_usage event by _emit_loop_end when non-zero.
        self._run_prompt_tokens = 0
        self._run_completion_tokens = 0
        try:
            return await self._run_traced(
                messages, llm_chat_fn, execute_tool_fn, tools, seen_calls
            )
        finally:
            # Trace completeness: a loop_end event is ALWAYS written, even when
            # an exception escapes the loop (outcome becomes "error").
            self._emit_loop_end()

    def _emit(self, kind: str, layer: str, **fields: Any) -> None:
        """Emit one trace event when a sink is attached; never raises."""
        if self._trace is not None:
            self._trace.emit({"kind": kind, "layer": layer, **fields})

    def _emit_tool_event(self, **fields: Any) -> None:
        """Publish one per-CALL event to a live consumer; never raises.

        ``emit_thinking`` carries only the round's narration, so a browser
        consumer saw the PLAN and then a long silence while the calls ran: the
        individual calls were visible in the ``--serve`` console log and
        nowhere in the session.  This hook is that second channel — one event
        when a call starts and one when it ends, with the same plain-language
        wording NORMAL display uses (``action`` / ``ok`` + a one-line
        ``summary``), so no tool-name or argument dump reaches the page.

        Fail-open on purpose: a consumer that raises (a dead SSE queue, a
        closed tab) must never break a running turn.
        """
        emit = getattr(self, "_emit_tool", None)
        if not callable(emit):
            return
        try:
            emit(dict(fields))
        except Exception:  # a broken consumer must not break the turn
            pass

    async def _display_narration(self, text: str) -> str:
        """Replace leaked ``<think>`` reasoning with a short LLM summary.

        Some local models (observed: ``recursivesi/flint``) put their full
        chain-of-thought inside the assistant *content* as a ``<think>``
        block.  Printing it in QUIET/INTENT would flood the console with
        thousands of words per round.  When a ``reasoning_summary_fn`` is
        wired, one extra LLM call condenses the reasoning; if that call fails
        or yields nothing, the reasoning is simply dropped and only the
        visible narration survives.  Text without a reasoning block is
        returned untouched, so existing display behavior is unchanged.
        """
        reasoning, visible = _split_reasoning(text)
        if not reasoning:
            # A block made only of empty tags (``<think></think>``) still has
            # to lose those tags; otherwise QUIET prints the malformed markup.
            if _THINK_OPEN_RE.search(text) or _TOOL_ARTIFACT_RE.search(text):
                return visible
            return text
        if self._reasoning_summary_fn is not None:
            key = hashlib.sha256(reasoning.encode("utf-8")).hexdigest()
            summary = self._reasoning_summaries.get(key)
            if summary is None:
                try:
                    raw = await self._reasoning_summary_fn(reasoning, visible)
                except Exception:
                    raw = ""
                summary = _clean_summary(raw)
                self._reasoning_summaries[key] = summary
            if summary:
                return summary
        return visible

    async def _command_intents(self, tool_calls: list[Any]) -> dict[str, str]:
        """Map each planned shell command to a small-model intent sentence.

        Returns ``{}`` when no ``command_summary_fn`` is wired, when the round
        plans no ``run`` call, or when the model answers nothing.  Every
        failure is an empty answer (fail-open), so the caller keeps its
        heuristic phrase and the display never stalls or breaks.

        Duplicate commands in one round are asked once: the summariser caches
        per command, and a set here avoids re-entering the async call.
        """
        summarise = self._command_summary_fn
        if summarise is None:
            return {}
        commands: list[str] = []
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            func = tc.get("function", {}) or {}
            if str(func.get("name", "") or "") != "run":
                continue
            try:
                args = json.loads(func.get("arguments", "{}") or "{}")
            except (json.JSONDecodeError, TypeError):
                continue
            if not isinstance(args, dict):
                continue
            command = str(args.get("command") or args.get("cmd") or "").strip()
            if command and command not in commands:
                commands.append(command)
        if not commands:
            return {}

        async def _one(command: str) -> tuple[str, str]:
            try:
                sentence = await summarise(command)
            except Exception:  # noqa: BLE001 - display must never break a turn
                return command, ""
            return command, str(sentence or "")

        results = await asyncio.gather(*[_one(c) for c in commands])
        return {command: sentence for command, sentence in results if sentence}

    def _collect_effects(self, tool_name: str, args: dict[str, Any]) -> list[str]:
        """Ask the caller which files this tool call affected.

        Only invoked when a trace sink is attached and an ``effects_fn`` was
        supplied (decision #048: instrumentation invisible unless tracing).
        Failures degrade to an empty list — never raise into the loop.
        """
        if self._trace is None or self._effects_fn is None:
            return []
        try:
            return [str(p) for p in (self._effects_fn(tool_name, args) or [])]
        except Exception:
            return []

    def _emit_loop_end(self) -> None:
        if self._trace is None:
            return
        outcome = {
            "answer": "completed",
            "cap": "budget_exhausted",
            "stuck": "stuck",
            "no_progress": "no_progress",
        }.get(self.termination_reason, "error")
        if sys.exc_info()[0] is not None:
            outcome = "error"
        self._emit(
            KIND_LOOP_END,
            LAYER_LIFECYCLE,
            outcome=outcome,
            termination_reason=self.termination_reason,
        )
        #: Run-level token facts (plan item 14): provider-reported totals for
        #: this run, written only when the provider actually reported usage.
        if self._run_prompt_tokens or self._run_completion_tokens:
            self._emit(
                KIND_TOKEN_USAGE,
                LAYER_OBSERVABILITY,
                prompt_tokens=self._run_prompt_tokens,
                completion_tokens=self._run_completion_tokens,
                total_tokens=(
                    self._run_prompt_tokens + self._run_completion_tokens
                ),
            )

    async def _run_traced(
        self,
        messages: list[dict[str, Any]],
        llm_chat_fn: Callable[
            [list[dict[str, Any]], list[dict[str, Any]]],
            Awaitable[tuple[str, list[dict[str, Any]]]],
        ],
        execute_tool_fn: Callable[[str, dict[str, Any]], Awaitable[str]],
        tools: list[dict[str, Any]] | None,
        seen_calls: dict[tuple[str, str], int] | None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Body of run(): the tool-calling loop with trace event emission."""
        if not tools:
            tools = []
        # Discovery tracking is per-run: a fresh run has a fresh "known" set.
        self._seen_progress_keys.clear()
        #: Per-run observability/mutation state must NOT leak across run() calls
        #: on a reused runner: stats, termination reason and the mutated-file
        #: record all describe THIS run (the previous run's loop_end event was
        #: already emitted with its own values before this one started).
        self.termination_reason = "answer"
        self.tool_calls_made = 0
        self.tool_calls_failed = 0
        self.tools_used = {}
        self.last_tool_call = ""
        self.iterations_used = 0
        self._mutated_files.clear()
        #: Per-run token totals (provider facts, plan item 14) — reset so a
        #: reused runner never carries the previous run's counts into loop_end.
        self._run_prompt_tokens = 0
        self._run_completion_tokens = 0

        all_text_parts = []
        current_messages = [dict(m) for m in messages]
        deadline_injected = False
        hit_cap = False
        stuck = False
        no_progress_forced = False
        #: Contents of the steering notes injected during this run.  They are
        #: stripped from the returned history so a follow-up turn is not
        #: confused by a stale "budget exhausted / no more tools" instruction.
        injected_notes: list[str] = []
        #: Consecutive-duplicate detection: the exact same call twice in a row
        #: means the model is stuck (e.g. re-searching a symbol it already
        #: searched).  Duplicates are not re-executed; they get a note instead.
        #: A third consecutive duplicate stops the loop and forces synthesis.
        prev_call_key: tuple[str, str] | None = None
        prev_result: str = ""
        #: Idempotent-tool repeat tracking: when an idempotent tool (git,
        #: get_current_datetime) is called with the SAME arguments N times in a
        #: row without producing a text answer, inject a self-questioning note.
        #: This breaks loops like `git status --short` → "nothing to commit" → repeat.
        _idempotent_repeat_key: tuple[str, str] | None = None
        _idempotent_repeat_count: int = 0
        #: Seen-call sets for parallel-repeat detection (decision #062):
        #: ``_seen_this_iter`` accumulates every call key of the CURRENT batch
        #: (catches identical calls inside one batch); ``_prev_batch_keys``
        #: holds the FULL key set of the PREVIOUS batch so a model repeating
        #: an entire parallel batch gets every call flagged — not just the one
        #: adjacent to ``prev_call_key``.
        _seen_this_iter: set[tuple[str, str]] = set()
        _prev_batch_keys: set[tuple[str, str]] = set()
        #: Total executions per call_key across ALL batches in this run —
        #: shared with the cross-run ``seen_calls`` registry for consistency.
        _run_seen_calls: dict[tuple[str, str], int] = {}
        #: Per-call-key consecutive-duplicate memory: a key whose PREVIOUS
        #: occurrence was already flagged as a duplicate triggers stuck-
        #: synthesis on its next repeat (third time).  Keyed — not a global
        #: bool — so unrelated calls in a mixed batch never inherit another
        #: call's duplicate history.
        _dup_streak: dict[tuple[str, str], bool] = {}
        #: Progress guard: calls since the last MUTATION or DISCOVERY of new
        #: information.  Read-only tasks (audits, reviews) never mutate, so
        #: mutation alone was a wrong progress proxy that stopped them
        #: mid-work; a call that reads a new file, searches a new query,
        #: lists a new directory, or runs a new command counts as progress.
        #: A long streak of repeats means genuine stuck behaviour — nudge,
        #: then force synthesis.
        calls_without_progress = 0
        nudge_injected = False
        #: Tool-level consecutive-failure counter: tracks how many times each
        #: tool has returned empty/error results in a row (even with different
        #: arguments).  Breaks variant-repeat loops like grep with slightly
        #: different patterns that all fail (decision #061).
        _tool_consec_failures: dict[str, int] = {}
        #: Same-result repeat tracker for ``run`` (see _SAME_RESULT_NOTE):
        #: the stripped result of the LAST run call plus how many consecutive
        #: run calls produced that exact result.  Non-run calls leave it
        #: alone — the Kanban model researched between refused attempts.
        _run_streak_result: str | None = None
        _run_streak_count: int = 0
        #: Consecutive rounds whose narration announced a mutation but whose
        #: batch contained no mutating call (see _INTENT_MISMATCH_NOTE).  One
        #: prep round is legitimate; the limit is the Flint drift loop.
        _intent_mismatch_count = 0
        #: Last concrete filename announced during the drift streak.  The model
        #: often names the target early then drops it ("I'll write the file
        #: now"), so the directive quotes the remembered name, not the generic
        #: fallback — exactly the Flint transcript shape.
        _intent_mismatch_target: str | None = None
        #: Steering notes that must be appended AFTER a batch's tool results —
        #: inserting them mid-batch would split an assistant tool_calls message
        #: from its tool results (strict gateways reject that with HTTP 400
        #: "insufficient tool messages following tool_calls message").
        deferred_notes: list[str] = []

        def _drain_steering(iteration: int) -> None:
            """Append pending mid-run user messages at a safe checkpoint.

            Called at the TOP of an iteration (the previous exchange is closed:
            every announced tool_call has its result) and again right after a
            batch's tool results.  The notes are NOT added to
            ``injected_notes`` — unlike guard notes they are real user words and
            must survive in the persisted history, so the model still sees them
            on the next turn.
            """
            if self._steering_source is None:
                return
            try:
                messages_in = list(self._steering_source() or [])
            except Exception:  # pragma: no cover - fail-open, never break a run
                return
            for raw in messages_in:
                text = str(raw).strip()
                if not text:
                    continue
                note = _USER_STEERING_NOTE.format(text=text)
                current_messages.append({"role": "user", "content": note})
                self._emit(
                    KIND_GUARD_TRIGGERED,
                    LAYER_LIFECYCLE,
                    guard=GUARD_STEERING,
                    iteration=iteration,
                    note=note,
                )

        for iteration in range(self.max_iterations):
            self._emit(
                KIND_STEP_START,
                LAYER_LIFECYCLE,
                iteration=iteration,
                budget_remaining=self.max_iterations - iteration,
            )
            # Mid-run steering: drain the user's inbox before asking the model
            # anything, so guidance arriving during a tool batch lands here.
            _drain_steering(iteration)
            # Progress guard: too many calls without any new progress.
            if calls_without_progress >= self.force_after_no_mutation:
                no_progress_forced = True
                break
            if not nudge_injected and calls_without_progress == self.no_mutation_limit:
                note = _NO_PROGRESS_NUDGE.format(count=calls_without_progress)
                # User role, not system: strict chat templates (qwen Jinja)
                # reject system messages anywhere but the leading block.
                current_messages.append({"role": "user", "content": note})
                injected_notes.append(note)
                nudge_injected = True
                self._emit(
                    KIND_GUARD_TRIGGERED,
                    LAYER_LIFECYCLE,
                    guard=GUARD_NO_MUTATION,
                    iteration=iteration,
                    note=note,
                )

            # Steer toward wrapping up before the cap is actually reached.
            if not deadline_injected and (
                self.max_iterations - iteration <= self.deadline_window
            ):
                remaining = self.max_iterations - iteration
                note = _DEADLINE_NOTE.format(remaining=remaining)
                current_messages.append({"role": "user", "content": note})
                injected_notes.append(note)
                deadline_injected = True
                self._emit(
                    KIND_GUARD_TRIGGERED,
                    LAYER_LIFECYCLE,
                    guard=GUARD_DEADLINE,
                    iteration=iteration,
                    note=note,
                )

            # In-run context compaction (decision #B-5-compact): once the live
            # message list grows past the bound, drop the oldest closed
            # tool-exchange prefix so we stop shipping the entire (ever-growing)
            # transcript to the model every iteration.  Without this, per-iteration
            # prompt processing grows linearly with history and eventually trips
            # the LM Studio ``LMSTUDIO_CHAT_TIMEOUT`` socket cap (the disconnect
            # symptom you saw).
            # The tool schemas are re-sent on every call and count against the
            # window too, so the message budget is what is left after them.
            effective_budget = max(
                4_000, self.compact_char_budget - self._schema_reserve
            )
            # Low-water target (hysteresis): the trigger above stays at the
            # full bound, but a compaction aims at HALF of it.  Compacting
            # down TO the trigger bound made the very next tool exchange
            # re-cross it, so one run compacted up to 150 times (52,998
            # ``in_loop_compact`` guard events over 5,253 traces; traces that
            # compact average 51 iterations against 8 for traces that never
            # do).  Aiming low leaves headroom for several exchanges before
            # the next compaction can fire.
            compact_target_messages = max(2, self.compact_max_messages // 2)
            compact_target_chars = max(4_000, effective_budget // 2)
            if self.in_loop_compact and (
                len(current_messages) > self.compact_max_messages
                or _total_chars(current_messages) > effective_budget
            ):
                #: ``None`` = no summary was produced.  Never default this to a
                #: literal: the note then advertised "working summary: dropped
                #: to save context", sending the model looking for memory that
                #: was never written.
                summary: str | None = None
                if self.compact_strategy == "summarize":
                    dropped, _ = _split_for_compaction(
                        current_messages,
                        compact_target_messages,
                        compact_target_chars,
                    )
                    if not dropped:
                        # A single oversized newest result cannot fit the
                        # low-water mark: fall back to the trigger bound so the
                        # summary is still produced for what CAN be dropped.
                        dropped, _ = _split_for_compaction(
                            current_messages,
                            self.compact_max_messages,
                            effective_budget,
                        )
                    if dropped:
                        try:
                            raw_summary, _ = await llm_chat_fn(
                                [
                                    {
                                        "role": "system",
                                        "content": "Summarize the tool-call history.",
                                    },
                                    {
                                        "role": "user",
                                        "content": _SUMMARIZE_INSTRUCTION
                                        + "\n"
                                        + _summarize_payload(dropped),
                                    },
                                ],
                                [],
                            )
                            if raw_summary and raw_summary.strip():
                                summary = raw_summary.strip()
                        except Exception:  # pragma: no cover - fail-open to note
                            summary = None
                compacted, note = _compact_messages(
                    current_messages,
                    compact_target_messages,
                    compact_target_chars,
                    summary,
                )
                if note is not None:
                    injected_notes.append(note)
                    self._emit(
                        KIND_GUARD_TRIGGERED,
                        LAYER_LIFECYCLE,
                        guard=GUARD_COMPACT,
                        iteration=iteration,
                        dropped=len(current_messages) - len(compacted),
                        kept=len(compacted),
                    )
                    current_messages = compacted

            # Call LLM
            response_text, updated_messages = await llm_chat_fn(current_messages, tools)
            current_messages = updated_messages
            #: Provider token facts for THIS call (plan item 14): read right
            #: after the chat so per-iteration counts are exact, and handed to
            #: the response event below.  None when no provider is attached.
            call_metrics = get_last_metrics(self._usage_provider)

            if response_text:
                all_text_parts.append(response_text)

            # Check for tool calls in the last assistant message
            last_msg = current_messages[-1] if current_messages else {}
            tool_calls = last_msg.get("tool_calls", [])
            self._emit(
                KIND_LLM_RESPONSE,
                LAYER_OBSERVABILITY,
                iteration=iteration,
                text=truncate(response_text, TEXT_CAP),
                tool_calls_requested=len(tool_calls)
                if isinstance(tool_calls, list)
                else 0,
                **(
                    {
                        "prompt_tokens": call_metrics.prompt_tokens,
                        "completion_tokens": call_metrics.completion_tokens,
                        "total_tokens": call_metrics.total_tokens,
                    }
                    if call_metrics is not None
                    else {}
                ),
            )
            if call_metrics is not None:
                self._run_prompt_tokens += int(call_metrics.prompt_tokens or 0)
                self._run_completion_tokens += int(
                    call_metrics.completion_tokens or 0
                )

            # No tool calls - we're done
            if not tool_calls:
                break

            #: The model's own narration preceding these tool calls — used as the
            #: human-readable reason in CLEAN mode so bare calls are explained.
            prev_text = str(last_msg.get("content") or "")

            #: Intent/action mismatch (Flint-v1.1 loop): the narration commits
            #: to writing/editing but the batch only reads.  One prep round is
            #: legitimate ("I'll write X after checking Y"); _INTENT_MISMATCH_LIMIT
            #: consecutive rounds is drift — steer with the model's OWN
            #: announced target instead of waiting for the duplicate guard's
            #: third strike (which never fires while each read command differs).
            _announced = _announced_mutation(prev_text)
            if _announced is not None and not any(
                str(tc.get("function", {}).get("name", "")) in MUTATING_TOOLS
                for tc in tool_calls
            ):
                _intent_mismatch_count += 1
                if _announced[1] != "the file":
                    _intent_mismatch_target = _announced[1]
            else:
                _intent_mismatch_count = 0
                _intent_mismatch_target = None
            if (
                _announced is not None
                and _intent_mismatch_count >= _INTENT_MISMATCH_LIMIT
            ):
                _called = ", ".join(
                    sorted(
                        {
                            str(tc.get("function", {}).get("name", "")) or "?"
                            for tc in tool_calls
                        }
                    )
                )
                #: Quote the concrete target announced earlier in the streak
                #: when the current round dropped it ("I'll write the file now").
                _target = (
                    _announced[1]
                    if _announced[1] != "the file"
                    else (_intent_mismatch_target or "the file")
                )
                _mismatch_note = _INTENT_MISMATCH_NOTE.format(
                    count=_intent_mismatch_count,
                    action=_announced[0],
                    target=_target,
                    tools=_called,
                )
                # Queue, don't append: a user message inserted HERE would land
                # between the assistant tool_calls message and its results
                # (strict gateways reject that with HTTP 400).
                deferred_notes.append(_mismatch_note)
                injected_notes.append(_mismatch_note)
                # Reset so the note re-fires only if the drift CONTINUES after
                # steering — a corrected round starts a fresh streak.
                _intent_mismatch_count = 0
                _intent_mismatch_target = None
                self._emit(
                    KIND_GUARD_TRIGGERED,
                    LAYER_LIFECYCLE,
                    guard=GUARD_INTENT_MISMATCH,
                    iteration=iteration,
                    note=_mismatch_note,
                )

            #: NORMAL mode: one evidence line per executed result, collected here
            #: and printed AFTER the batch so the round reads thought -> actions
            #: -> proof (the opencode transcript shape).  Keyed by tool_call id
            #: so concurrent read-only fan-out prints in ANNOUNCED order, not
            #: completion order.  The round announcement (thought + plain-
            #: language actions) is printed before execution.
            normal_evidence: dict[str, tuple[bool, str]] = {}

            #: INTENT mode: show what the model is about to do BEFORE any tool
            #: runs — its narration (if any) plus each planned call — so the
            #: user can follow the agent's plan round by round.  ``prev_result``
            #: is the proof from the previous step; each planned call's ``why:``
            #: line ties the next action back to that proof.
            if self.display_mode in (
                DisplayMode.INTENT,
                DisplayMode.QUIET,
                DisplayMode.NORMAL,
            ):
                display_text = await self._display_narration(prev_text)
                #: Plain-language INTENT of each planned shell command, from the
                #: dedicated small model.  Without it the renderers can only say
                #: "to execute (command)" for anything outside the few families
                #: ``_run_purpose`` recognizes.  Empty dict = keep heuristics.
                command_intents = await self._command_intents(tool_calls)
                if self.display_mode == DisplayMode.INTENT:
                    _print_intent(
                        iteration,
                        display_text,
                        tool_calls,
                        prev_result,
                        command_intents,
                        show_calls=self.intent_show_calls,
                    )
                elif self.display_mode == DisplayMode.QUIET:
                    # QUIET shows the OVERALL intent of the round - a single
                    # compact line per planned call (narration + tool names).
                    # No arguments, no [tool]/[result] echoes: the calls and
                    # their results stay invisible.
                    _print_intent_quiet(
                        iteration, display_text, tool_calls, command_intents
                    )
                    try:
                        _emit = getattr(self, "_emit_thinking", None)
                        if callable(_emit):
                            _emit(str(display_text or ""))
                    except Exception:
                        pass
                else:
                    # NORMAL: thinking note + human action rows, no tool names.
                    _print_normal_round(
                        display_text, tool_calls, command_intents
                    )
                    # Stream the condensed thinking note to any live consumer
                    # (e.g. the dashboard chat) so the buildup is visible.
                    try:
                        _emit = getattr(self, "_emit_thinking", None)
                        if callable(_emit):
                            _emit(str(display_text or ""))
                    except Exception:
                        pass

            # Seed this batch's duplicate detection with the FULL key set of
            # the previous batch: any key re-issued in consecutive batches is
            # a parallel repeat, even when batch N+1 reorders or adds calls.
            _seen_this_iter = set(_prev_batch_keys)
            _run_seen_calls.clear()
            #: Keys actually EXECUTED in this batch (duplicates excluded).
            _executed_this_batch: set[tuple[str, str]] = set()
            #: Tool messages for calls handled as DUPLICATES during pre-check.
            #: Collected here instead of appended inline so that, after the
            #: pending calls execute, ALL tool messages can be appended in
            #: original announcement order (an inline dup append used to land
            #: BEFORE earlier pending calls' results — out-of-order tool
            #: responses are rejected by strict chat templates).
            dup_tool_msgs: list[dict[str, Any]] = []

            # Inner executor: runs ONE prepared (non-duplicate) tool call —
            # execution, path-miss recovery, trace emit, display, and all
            # post-accounting.  Defined per-run so it closes over the loop's
            # mutable state without rebinding it (only the four scalars below
            # are reassigned, so they are declared nonlocal).
            async def _run_one(
                prepared: tuple[str, str, dict[str, Any], tuple[str, str], str, str],
                current_messages: list[dict[str, Any]],
                injected_notes: list[str],
                seen_calls: dict[tuple[str, str], int] | None,
                executed_this_batch: set[tuple[str, str]],
                dup_streak: dict[tuple[str, str], bool],
                tool_consec_failures: dict[str, int],
            ) -> dict[str, Any]:
                nonlocal \
                    calls_without_progress, prev_call_key, prev_result, stuck, \
                    _idempotent_repeat_key, _idempotent_repeat_count, \
                    _run_streak_result, _run_streak_count
                tc_id, tool_name, args, call_key, args_hash, prev_text = prepared
                #: The proof the agent is acting on: the result of the PREVIOUS
                #: round.  Captured BEFORE this call runs — once it completes,
                #: ``prev_result`` is overwritten with this call's own output,
                #: so a reason printed after execution cannot cite the earlier
                #: evidence (the CLEAN [reason] line used to lose it this way).
                prev_proof = prev_result
                if self.display_mode in (DisplayMode.INTENT, DisplayMode.NORMAL):
                    # INTENT and NORMAL are human-language only: no tool name,
                    # no argument dump.  The round block already announced this
                    # action in plain words (INTENT) or as a plain action row
                    # (NORMAL); the [tool] echo is suppressed here.
                    pass
                elif self.display_mode == DisplayMode.CLEAN:
                    # CLEAN is human-language only too: the action is stated as
                    # a plain-language [reason] sentence, never as a tool name
                    # + argument dump.  The old [tool] echo printed here is
                    # gone for the same reason INTENT suppresses it.  The
                    # reason cites ``prev_proof`` — the previous round's
                    # result — so the evidence survives into the sentence.
                    print(
                        f"  {yellow('[reason]')} "
                        f"{_derive_reason(tool_name, args, prev_text, prev_proof)}"
                    )
                elif self.display_mode != DisplayMode.QUIET:
                    tool_label = cyan(tool_name) + "(" + gray(_fmt_args(args)) + ")"
                    print(f"  {yellow('[tool]')} {tool_label}")
                self._emit(
                    KIND_TOOL_CALL,
                    LAYER_TOOL_INTERFACE,
                    iteration=iteration,
                    tool=tool_name,
                    args_hash=args_hash,
                    tc_id=tc_id,
                    duplicate=False,
                )
                #: Per-CALL visibility for a live consumer (dashboard chat):
                #: the call is announced BEFORE it runs, so the page shows the
                #: action while it happens instead of after the turn ends.
                self._emit_tool_event(
                    phase="start",
                    iteration=iteration,
                    tc_id=tc_id,
                    action=_normal_action_phrase(tool_name, args),
                )
                t_call = time.monotonic()
                affected: list[str] = []
                try:
                    result_str = await execute_tool_fn(tool_name, args)
                except Exception as exc:
                    affected = self._collect_effects(tool_name, args)
                    self._emit(
                        KIND_TOOL_ERROR,
                        LAYER_TOOL_INTERFACE,
                        iteration=iteration,
                        tool=tool_name,
                        args_hash=args_hash,
                        exception=type(exc).__name__,
                        message=str(exc)[:500],
                        affected_files=affected,
                    )
                    result_str = f"Tool error ({type(exc).__name__}): {exc}"
                else:
                    affected = self._collect_effects(tool_name, args)
                #: Record mutated files for the abandonment-resume protocol
                #: (repair abandonment-resume-protocol): the reconnect note
                #: names exactly what this run changed (decision #052).
                if affected:
                    self._mutated_files.update(str(f) for f in affected)
                #: Path-existence recovery (decision #035): when a read/edit/write
                #: reports the path does not exist, augment the result with a parent-
                #: directory listing so the model can discover the real path instead of
                #: looping on an invented one — this is the simple existence check
                #: laguna-s-2.1 lacked.
                if _is_path_miss(result_str) and tool_name in _PATH_SENSITIVE_TOOLS:
                    result_str, discovered = await _recover_path_miss(
                        execute_tool_fn, args, result_str
                    )
                    #: The recovery's hidden list_files records its own effect;
                    #: discard it so the parent dir is not attributed to this or
                    #: a later tool event (it was only listed, never touched).
                    self._collect_effects(tool_name, args)
                    if discovered:
                        calls_without_progress = 0
                    self._emit(
                        KIND_GUARD_TRIGGERED,
                        LAYER_LIFECYCLE,
                        guard=GUARD_PATH_MISS,
                        iteration=iteration,
                        tool=tool_name,
                        note=_PATH_RECOVERY_NOTE.format(listing="..."),
                    )
                self._emit(
                    KIND_TOOL_RESULT,
                    LAYER_TOOL_INTERFACE,
                    iteration=iteration,
                    tool=tool_name,
                    args_hash=args_hash,
                    tc_id=tc_id,
                    duplicate=False,
                    duration_s=time.monotonic() - t_call,
                    result=truncate(result_str, RESULT_CAP),
                    affected_files=affected,
                )
                #: Close the per-CALL event the consumer saw opened, in EVERY
                #: display mode: the browser renders its own "thinking" area, so
                #: a call that appeared as started must also appear as finished
                #: (the display mode governs the CONSOLE, not the page).
                _event_ok, _event_text = _normal_evidence(tool_name, args, result_str)
                self._emit_tool_event(
                    phase="end",
                    iteration=iteration,
                    tc_id=tc_id,
                    ok=bool(_event_ok),
                    summary=str(_event_text),
                )
                if self.display_mode == DisplayMode.NORMAL:
                    # Collect ONE evidence line for this result; it is printed
                    # after the batch so the round stays thought -> actions ->
                    # proof.  Raw output never reaches the screen in this mode.
                    normal_evidence[tc_id] = _normal_evidence(
                        tool_name, args, result_str
                    )
                elif self.display_mode != DisplayMode.QUIET:
                    if self.display_mode == DisplayMode.CLEAN:
                        # The [reason] line was printed BEFORE the call ran;
                        # here only the summarized result follows as evidence.
                        summary = _summarize_result(tool_name, result_str)[
                            :_RESULT_DISPLAY_LIMIT
                        ]
                        print(f"  {yellow('[result]')} {colorize_result(summary)}")
                    elif self.display_mode == DisplayMode.INTENT:
                        # INTENT: the intent block already announced the call;
                        # show a summarized result so intent stays more visible
                        # than raw tool output.  The one-line ``proof:`` of what
                        # this result established is printed ONCE, at the top of
                        # the NEXT round's intent block (where the ``why:``
                        # consumes it) — printing it here as well repeated the
                        # same line twice on screen.
                        summary = _summarize_result(tool_name, result_str)[
                            :_RESULT_DISPLAY_LIMIT
                        ]
                        print(f"  {yellow('[result]')} {colorize_result(summary)}")
                    else:
                        shown = colorize_result(result_str[:_RESULT_DISPLAY_LIMIT])
                        # Redden the WHOLE result only when the tool actually
                        # failed (error prefix / non-zero exit).  The old guard
                        # tested `"error" in shown`, so reading any source file
                        # that mentions "error" painted the entire result red.
                        if _result_reports_failure(result_str):
                            shown = red(shown)
                        print(f"  {yellow('[result]')} {shown}")
                prev_call_key = call_key
                dup_streak[call_key] = False
                prev_result = result_str
                # Idempotent-tool repeat tracking: when an idempotent tool is
                # called with the SAME arguments repeatedly without producing a
                # text answer, count it and inject self-questioning after N repeats.
                if tool_name in _IDEMPOTENT_TOOLS:
                    if call_key == _idempotent_repeat_key:
                        _idempotent_repeat_count += 1
                    else:
                        _idempotent_repeat_key = call_key
                        _idempotent_repeat_count = 1
                else:
                    # Non-idempotent tool resets the counter.
                    _idempotent_repeat_key = None
                    _idempotent_repeat_count = 0
                executed_this_batch.add(call_key)
                if seen_calls is not None:
                    seen_calls[call_key] = seen_calls.get(call_key, 0) + 1
                # Tool-level consecutive-failure guard (decision #061):
                # detect variant-repeat loops where the same tool is called
                # with slightly different args that all produce empty/error
                # results (e.g. grep with regex variations).
                _result_stripped = result_str.strip()
                _is_empty_or_error = (
                    not _result_stripped
                    or _result_stripped.startswith("No files found")
                    or _is_tool_error_result(_result_stripped)
                    or _result_stripped.startswith("Error")
                    or "returned no output" in _result_stripped.lower()
                )
                if _is_empty_or_error:
                    tool_consec_failures[tool_name] = (
                        tool_consec_failures.get(tool_name, 0) + 1
                    )
                    self.tool_calls_failed += 1
                else:
                    tool_consec_failures[tool_name] = 0
                if (
                    tool_consec_failures.get(tool_name, 0)
                    >= _TOOL_CONSECUTIVE_FAILURE_LIMIT
                ):
                    note = _TOOL_CONSECUTIVE_FAILURE_NOTE.format(
                        tool=tool_name, count=tool_consec_failures[tool_name]
                    )
                    # Queue, don't append: a user message inserted HERE would
                    # land between the assistant tool_calls message and its
                    # tool results, and strict gateways reject that with HTTP
                    # 400 "insufficient tool messages following tool_calls
                    # message".  The caller appends queued notes AFTER the
                    # batch's results.
                    deferred_notes.append(note)
                    injected_notes.append(note)
                    tool_consec_failures[tool_name] = 0
                    # Back-to-back identical stuck notes are suppressed: the
                    # note was measured re-injected up to 10 times in a single
                    # trace (428 extra repeats of the dup-call note over the
                    # corpus), spending context on advice the model already
                    # had.  A fresh streak (after the reset below) is still
                    # fresh, because only an identical consecutive note loses.
                    if note != getattr(self, "_last_guard_note", None):
                        self._last_guard_note = note
                        self._emit(
                            KIND_GUARD_TRIGGERED,
                            LAYER_LIFECYCLE,
                            guard=GUARD_STUCK,
                            iteration=iteration,
                            tool=tool_name,
                            note=note,
                        )
                # Same-result repeat guard for ``run``: commands the model
                # rewords (``; echo ...``, a different ``Select-Object`` tail)
                # dodge the exact-call duplicate guard, so key the streak on
                # the RESULT: N consecutive run calls with byte-identical
                # output is the Kanban "full-suite pytest REFUSED" loop.
                if tool_name in _SAME_RESULT_TOOLS:
                    _norm_result = result_str.strip()
                    if _norm_result and _norm_result == _run_streak_result:
                        _run_streak_count += 1
                    else:
                        _run_streak_result = _norm_result
                        _run_streak_count = 1
                    if _run_streak_count >= _SAME_RESULT_REPEAT_LIMIT:
                        note = _SAME_RESULT_NOTE.format(
                            count=_run_streak_count,
                            result=truncate(result_str, _SAME_RESULT_QUOTE_CAP),
                        )
                        # Queue, don't append (strict-gateway tool ordering —
                        # see the consecutive-failure guard above).
                        deferred_notes.append(note)
                        injected_notes.append(note)
                        # Reset so the note fires again on a fresh streak.
                        _run_streak_result = None
                        _run_streak_count = 0
                        if note != getattr(self, "_last_guard_note", None):
                            self._last_guard_note = note
                            self._emit(
                                KIND_GUARD_TRIGGERED,
                                LAYER_LIFECYCLE,
                                guard=GUARD_STUCK,
                                iteration=iteration,
                                tool=tool_name,
                                note=note,
                            )
                # Return the tool message instead of appending it here: under
                # concurrent fan-out the caller appends results in ORIGINAL
                # tool_call_id order (gather completes in arbitrary order),
                # satisfying the chat-template contract.  Steering notes above
                # are still appended inline (user-role, order-insensitive).
                return {"role": "tool", "tool_call_id": tc_id, "content": result_str}

            # Execute each tool call.  Pre-check every call (progress +
            # duplicate/stuck detection) sequentially to preserve the existing
            # guard semantics, then FAN OUT the read-only, non-duplicate calls
            # concurrently (one wall-clock wait instead of N) — they are
            # side-effect-free and order-independent.  Mutating calls and
            # ``delegate`` run strictly sequentially AFTER the fan-out so no
            # mutation races and the no-mutation/progress guards stay correct.
            pending: list[
                tuple[str, str, dict[str, Any], tuple[str, str], str, str]
            ] = []
            for tc in tool_calls:
                tc_id = tc.get("id", "")
                func = tc.get("function", {})
                tool_name = func.get("name", "")
                self.tool_calls_made += 1
                self.tools_used[tool_name] = self.tools_used.get(tool_name, 0) + 1
                self.last_tool_call = tool_name
                try:
                    args = json.loads(func.get("arguments", "{}"))
                    if not isinstance(args, dict):
                        args = {}
                except json.JSONDecodeError:
                    args = {}

                call_key = (
                    tool_name,
                    json.dumps(args, sort_keys=True, default=str),
                )
                args_hash = call_key[1]
                # Progress = mutation or discovering something NEW; repeats
                # of known calls (same read window / query / dir / command)
                # increment the stuck counter instead.
                if self._is_progress(tool_name, args):
                    calls_without_progress = 0
                else:
                    calls_without_progress += 1
                # Per-iteration duplicate check: catches parallel repeats where
                # two different calls in batch N are identical to two different
                # calls in batch N+1 (prev_call_key alone misses this).
                is_dup_this_iter = call_key in _seen_this_iter
                _seen_this_iter.add(call_key)
                total_runs = _run_seen_calls.get(call_key, 0) + 1
                _run_seen_calls[call_key] = total_runs
                # Idempotent/read-only tools (get_current_datetime, git): the
                # result CAN change between calls (time advances, git state
                # shifts).  Repeating is legitimate — skip the entire duplicate
                # detection so the tool re-executes normally with a fresh result,
                # no NOTE and no hard-stop.
                if (
                    call_key == prev_call_key or is_dup_this_iter
                ) and tool_name not in _IDEMPOTENT_TOOLS:
                    #: Total executions of this exact call across ALL chained
                    #: runs (shared registry), so a repeated probe is flagged as
                    #: a known dead-end even after an auto-continue restart.
                    total_runs = max(
                        total_runs,
                        seen_calls.get(call_key, 1) if seen_calls is not None else 1,
                    )
                    #: True when THIS call's own last result was a failure —
                    #: only the consecutive case (call_key == prev_call_key)
                    #: guarantees prev_result belongs to this call.  A replayed
                    #: FAILURE is not "already done": the note must direct a
                    #: corrected call, not imply the result still holds.
                    _dup_failed = False
                    # If the repeated call's prior result was a missing path and
                    # this tool can follow up with a listing, recover before
                    # declaring stuck — an invented-path retry gets un-stuck
                    # instead of dead-ending (decision #035).
                    if (
                        _is_path_miss(prev_result)
                        and tool_name in _PATH_SENSITIVE_TOOLS
                    ):
                        result_str, discovered = await _recover_path_miss(
                            execute_tool_fn, args, prev_result
                        )
                        #: Discard the hidden list_files' self-recorded effect —
                        #: same reason as in _run_one (see above).
                        self._collect_effects(tool_name, args)
                        calls_without_progress = (
                            0 if discovered else calls_without_progress + 1
                        )
                        self._emit(
                            KIND_GUARD_TRIGGERED,
                            LAYER_LIFECYCLE,
                            guard=GUARD_PATH_MISS,
                            iteration=iteration,
                            tool=tool_name,
                            note=_PATH_RECOVERY_NOTE.format(listing="..."),
                        )
                    elif _dup_streak.get(call_key):
                        # Third consecutive identical call: the model is stuck.
                        # Stop the loop right here and force a text answer.
                        result_str = (
                            "NOTE: This identical call has now been made three "
                            "times in a row with the same result. Stop repeating it "
                            "— take a different action or give your final answer now."
                        )
                        stuck = True
                        self._emit(
                            KIND_GUARD_TRIGGERED,
                            LAYER_LIFECYCLE,
                            guard=GUARD_STUCK,
                            iteration=iteration,
                            tool=tool_name,
                            note=_STUCK_SYNTHESIS_NOTE,
                        )
                    else:
                        result_str = (
                            f"NOTE: This exact call has now been executed {total_runs} "
                            f"time(s) in this conversation "
                            f"(result: {prev_result[:160]}). "
                            "It is not re-executed — unless the file changed, "
                            "the result is "
                            "identical. "
                            + _REPEAT_HINTS.get(tool_name, _REPEAT_HINT_DEFAULT)
                        )
                        # Flint-v1.1 loop: when THIS call's own last result was a
                        # FAILURE, "the result is identical" is wrong — replaying a
                        # cached traceback gave the model zero new information (same
                        # context, same prediction, same call, third-strike halt).
                        # Override with a note naming the failure and directing a
                        # CORRECTED call.  The generic block above stays byte-identical
                        # so the stuck-repeat repair's apply/revert regex and its
                        # roundtrip test (28-space wrapped spelling) still match.
                        if call_key == prev_call_key and _result_reports_failure(
                            prev_result
                        ):
                            _dup_failed = True
                            result_str = (
                                "NOTE: This exact call has now been executed "
                                f"{total_runs} time(s) and FAILED last time. "
                                "It is not re-executed — re-running it UNCHANGED "
                                "cannot succeed. "
                                f"The error was: {prev_result[:200]} "
                                "Fix the cause the error names and issue a CORRECTED "
                                "call (different arguments), or take a different "
                                "action / give your final answer now."
                            )
                    _dup_streak[call_key] = True
                    self._emit(
                        KIND_TOOL_CALL,
                        LAYER_TOOL_INTERFACE,
                        iteration=iteration,
                        tool=tool_name,
                        args_hash=args_hash,
                        tc_id=tc_id,
                        duplicate=True,
                    )
                    if self.display_mode == DisplayMode.NORMAL:
                        # The round already announced this action.  Reuse is
                        # evidence that the earlier proof still holds — one
                        # dim row, no tool echo and no repeated raw output.
                        normal_evidence[tc_id] = (
                            True,
                            f"{_normal_subject(tool_name, args)} — already "
                            "checked, result reused",
                        )
                    elif self.display_mode == DisplayMode.INTENT:
                        # INTENT: duplicate actions are announced in plain
                        # words only — no tool name, no argument dump.  The
                        # intent block already stated the action; here we say
                        # what happened to it (skipped) and show the evidence.
                        # A FAILED step is not "already done" — say so, or the
                        # user reads a cached failure as a completed check.
                        _dup_line = (
                            "this step already failed — not re-run; fix the "
                            "cause instead of repeating"
                            if _dup_failed
                            else "this step was already done — result reused, "
                            "not re-run"
                        )
                        print(f"  {yellow('[result]')} " + gray(_dup_line))
                    elif self.display_mode == DisplayMode.CLEAN:
                        # CLEAN: plain-language reason line, then the evidence.
                        # No tool-name echo (the dump is a VERBOSE affordance).
                        print(
                            f"  {yellow('[reason]')} "
                            f"{_derive_reason(tool_name, args, prev_text, prev_result)}"
                        )
                        summary = _summarize_result(tool_name, result_str)[
                            :_RESULT_DISPLAY_LIMIT
                        ]
                        print(f"  {yellow('[result]')} {colorize_result(summary)}")
                    elif self.display_mode != DisplayMode.QUIET:
                        print(
                            f"  {yellow('[tool]')} {cyan(tool_name)}"
                            f"({gray(_fmt_args(args))}) (duplicate, not re-executed)"
                        )
                        shown = colorize_result(result_str[:_RESULT_DISPLAY_LIMIT])
                        if "note:" in shown.lower():
                            shown = magenta(shown)
                        print(f"  {yellow('[result]')} {shown}")
                    #: Defer the append (see dup_tool_msgs): this call sits in
                    #: the same assistant batch as pending calls that execute
                    #: LATER — appending now would put its tool message first.
                    dup_tool_msgs.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "content": result_str,
                        }
                    )
                    self._emit(
                        KIND_TOOL_RESULT,
                        LAYER_TOOL_INTERFACE,
                        iteration=iteration,
                        tool=tool_name,
                        args_hash=args_hash,
                        tc_id=tc_id,
                        duplicate=True,
                        result=truncate(result_str, RESULT_CAP),
                    )
                    if stuck:
                        break
                    continue
                pending.append((tc_id, tool_name, args, call_key, args_hash, prev_text))

            # Fan out read-only calls; run mutating/delegate sequentially after.
            # Calls collected above are executed here EVEN IF ``stuck`` was set
            # by a 3rd identical call: that stops the LOOP, but calls already
            # requested this batch must still run and return their results —
            # matching the pre-refactor inline behaviour.  The outer
            # ``if stuck: break`` below ends the loop after this batch.
            readonly_pending = [p for p in pending if p[1] in READONLY_FANOUT_TOOLS]
            sequential_pending = [
                p for p in pending if p[1] not in READONLY_FANOUT_TOOLS
            ]
            if len(readonly_pending) >= 2:
                tool_msgs = await asyncio.gather(
                    *(
                        _run_one(
                            p,
                            current_messages,
                            injected_notes,
                            seen_calls,
                            _executed_this_batch,
                            _dup_streak,
                            _tool_consec_failures,
                        )
                        for p in readonly_pending
                    )
                )
            else:
                tool_msgs = []
                for p in readonly_pending:
                    tool_msgs.append(
                        await _run_one(
                            p,
                            current_messages,
                            injected_notes,
                            seen_calls,
                            _executed_this_batch,
                            _dup_streak,
                            _tool_consec_failures,
                        )
                    )
            for p in sequential_pending:
                tool_msgs.append(
                    await _run_one(
                        p,
                        current_messages,
                        injected_notes,
                        seen_calls,
                        _executed_this_batch,
                        _dup_streak,
                        _tool_consec_failures,
                    )
                )
                if stuck:
                    break
            # Append tool messages in ORIGINAL batch (tool_call_id) order — not
            # gather-completion order and not pre-check-handling order — merging
            # executed results with duplicate-handled ones collected above, so
            # every tool message follows its assistant message in announced
            # order (chat-template contract).  Ids still without a message
            # (a mid-batch ``stuck`` break) are backfilled below.
            _by_tc_id = {m["tool_call_id"]: m for m in [*dup_tool_msgs, *tool_msgs]}
            for _tc in tool_calls:
                if not isinstance(_tc, dict):
                    continue
                _msg = _by_tc_id.pop(str(_tc.get("id") or ""), None)
                if _msg is not None:
                    current_messages.append(_msg)
            # A mid-batch ``stuck`` break (a 3rd identical call, or the
            # sequential-loop break) can leave later tool_calls of THIS
            # assistant message without a result.  Strict gateways reject that
            # with HTTP 400 ("An assistant message with 'tool_calls' must be
            # followed by tool messages responding to each 'tool_call_id'").
            # Backfill a synthetic result for every announced id that has none.
            # Scope the "answered" set to the results that follow the most
            # recent assistant tool_calls message, up to the NEXT assistant
            # message.  Stopping at the first non-tool message would treat
            # results separated by a steering note as unanswered and emit
            # DUPLICATE tool responses (rejected with HTTP 400 "Messages with
            # role 'tool' must be a response to a preceding message with
            # 'tool_calls'").
            _announced: list[str] = []
            _answered: set[str] = set()
            for _idx in range(len(current_messages) - 1, -1, -1):
                _m = current_messages[_idx]
                if _m.get("role") == "assistant" and _m.get("tool_calls"):
                    _announced = [
                        str(tc.get("id") or "")
                        for tc in _m["tool_calls"]
                        if isinstance(tc, dict)
                    ]
                    for _nxt in current_messages[_idx + 1 :]:
                        if _nxt.get("role") == "assistant":
                            break
                        if _nxt.get("role") == "tool":
                            _answered.add(str(_nxt.get("tool_call_id") or ""))
                    break
            for _tid in _announced:
                if _tid and _tid not in _answered:
                    _skip = (
                        "NOTE: Not executed — the loop stopped after a "
                        "repeated call. Take a different action or give your "
                        "final answer."
                    )
                    current_messages.append(
                        {"role": "tool", "tool_call_id": _tid, "content": _skip}
                    )
                    if self.display_mode not in (
                        DisplayMode.QUIET,
                        DisplayMode.NORMAL,
                    ):
                        print(
                            f"  {yellow('[tool]')} {gray('(skipped — loop stopping)')}"
                        )
                    self._emit(
                        KIND_TOOL_RESULT,
                        LAYER_TOOL_INTERFACE,
                        iteration=iteration,
                        tool="",
                        tc_id=_tid,
                        result=_skip,
                    )
            # Flush queued steering notes AFTER the batch's tool results so the
            # assistant tool_calls message stays adjacent to its results.
            for _note in deferred_notes:
                current_messages.append({"role": "user", "content": _note})
            deferred_notes.clear()
            # Mid-run steering also lands here: the batch just closed, so this
            # is a safe checkpoint.  Guidance arriving DURING a long tool batch
            # reaches the model before its next decision instead of at the top
            # of the following iteration.
            _drain_steering(iteration)

            # NORMAL: print the round's evidence now that every call in the
            # batch has finished, in ANNOUNCED order (concurrent read-only
            # calls complete out of order), so rows line up with the actions.
            if normal_evidence and self.display_mode == DisplayMode.NORMAL:
                ordered = [
                    normal_evidence[str(tc.get("id") or "")]
                    for tc in tool_calls
                    if isinstance(tc, dict)
                    and str(tc.get("id") or "") in normal_evidence
                ]
                _print_normal_evidence(ordered)

            # Self-questioning for idempotent-tool repeats: when the model keeps
            # calling an idempotent tool (git, get_current_datetime) with the SAME
            # arguments N times without producing a text answer, inject a note that
            # forces it to either give its final answer or ask specific clarifying
            # questions.  This breaks loops like `git status --short` → "nothing to
            # commit" → repeat (the Kanban agent got stuck in exactly this pattern).
            if _idempotent_repeat_count >= _IDEMPOTENT_REPEAT_LIMIT:
                sq_note = _SELF_QUESTION_NOTE.format(count=_idempotent_repeat_count)
                current_messages.append({"role": "user", "content": sq_note})
                injected_notes.append(sq_note)
                # Reset so the note fires again if the model keeps repeating.
                _idempotent_repeat_key = None
                _idempotent_repeat_count = 0

            _prev_batch_keys = _executed_this_batch

            if stuck:
                break
        else:
            # The cap was hit while tool calls were still pending: the model
            # never produced a text answer, so force a final synthesis from
            # the tool results already gathered.
            hit_cap = True

        if hit_cap or stuck or no_progress_forced:
            if no_progress_forced:
                self.termination_reason = "no_progress"
                note = _NO_PROGRESS_FORCE.format(count=calls_without_progress)
                guard = GUARD_NO_MUTATION
            elif stuck:
                self.termination_reason = "stuck"
                note = _STUCK_SYNTHESIS_NOTE
                guard = GUARD_STUCK
            else:
                self.termination_reason = "cap"
                note = _FORCED_SYNTHESIS_NOTE
                guard = GUARD_BUDGET
            self._emit(
                KIND_GUARD_TRIGGERED,
                LAYER_LIFECYCLE,
                guard=guard,
                iteration=iteration,
                note=note,
            )
            current_messages.append({"role": "user", "content": note})
            injected_notes.append(note)
            current_messages = self._ensure_char_budget(
                current_messages, injected_notes
            )
            response_text, updated_messages = await self._forced_final_answer(
                current_messages, llm_chat_fn, iteration
            )
            current_messages = updated_messages
            # Large contexts occasionally make the model return nothing even
            # when forced; one explicit second chance keeps the guarantee that
            # the loop never ends without an answer (decision #034).  The
            # second chance stays on the BLOCKING path: it exists precisely
            # because the first attempt produced nothing, so re-streaming would
            # re-run the same failing transport instead of the fallback.
            if not response_text or response_text.strip() == "(no output)":
                current_messages.append(
                    {"role": "user", "content": _FORCED_SYNTHESIS_RETRY}
                )
                current_messages = self._ensure_char_budget(
                    current_messages, injected_notes
                )
                response_text, updated_messages = await llm_chat_fn(
                    current_messages, []
                )
                current_messages = updated_messages
                self._emit_synthesis_response(iteration, response_text)
            if response_text:
                all_text_parts.append(response_text)
        else:
            self.termination_reason = "answer"

        # Only the LAST non-empty text matters: earlier texts are the model's
        # intermediate narration ("I will read the file...") and would clutter
        # the final answer the user sees.
        final_text = ""
        for part in reversed(all_text_parts):
            if part and part.strip():
                final_text = part
                break
        # Did the answer the user is about to receive ALREADY appear on the
        # console, streamed while it was generated?  Then the caller must not
        # print it a second time (plan #9).  Matched by identity of the text,
        # so a fallback/retry answer that differs is still printed normally.
        self.final_answer_streamed = bool(
            final_text and final_text in self._streamed_answers
        )
        # Steering notes were only meant for the current loop; a fresh turn has
        # a fresh budget, so they must not leak into the persisted history.
        # Matched on content (any role): the notes travel as "user" messages
        # because strict chat templates reject mid-conversation system roles.
        if injected_notes:
            current_messages = [
                m for m in current_messages if m.get("content") not in injected_notes
            ]
        self.iterations_used = min(iteration + 1, self.max_iterations)
        return final_text, current_messages

    def _ensure_char_budget(
        self,
        messages: list[dict[str, Any]],
        injected_notes: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Guarantee *messages* fits the in-run char budget before a send.

        Covers the send sites the top-of-loop check cannot see — the forced
        final-answer paths, where a giant tool result appended just before
        the cap/stuck break would otherwise ship an overflowing prompt.  A
        shrink note is appended to *injected_notes* when given, so the
        run-end strip keeps it out of the persisted history.
        """
        budget = max(4_000, self.compact_char_budget - self._schema_reserve)
        if (
            len(messages) <= self.compact_max_messages
            and _total_chars(messages) <= budget
        ):
            return messages
        compacted, note = _compact_messages(
            messages, self.compact_max_messages, budget, None
        )
        if note and injected_notes is not None and note not in injected_notes:
            injected_notes.append(note)
        return compacted

    async def _forced_final_answer(
        self,
        current_messages: list[dict[str, Any]],
        llm_chat_fn: Callable[
            [list[dict[str, Any]], list[dict[str, Any]]],
            Awaitable[tuple[str, list[dict[str, Any]]]],
        ],
        iteration: int,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Produce the forced final answer, streaming it when one is supplied.

        The tool-less forced-synthesis call is the long "produce the final
        answer now" moment — exactly where blocking silently is what the user
        notices (plan #9).  With a ``stream_fn`` it serves that call so the
        answer appears as it is generated.

        Fails open: any exception, empty text or ``(no output)`` falls back to
        the blocking ``llm_chat_fn``.  Streaming is a display optimisation and
        must never cost the user their answer (decision #034).
        """
        if self._stream_fn is None:
            text, updated = await llm_chat_fn(current_messages, [])
            self._emit_synthesis_response(iteration, text)
            return text, updated
        try:
            streamed = await self._stream_fn(list(current_messages))
        except Exception:
            # A broken stream is not a broken turn: fall through to blocking.
            streamed = ""
        if is_provider_error(streamed):
            # Providers RETURN error strings instead of raising, and
            # FailoverProvider.chat_stream delegates to the FIRST provider only
            # (no failover).  Accepting that text would show the user an error
            # as if it were the answer AND skip the blocking call that would
            # have failed over — so an error string is never an answer.
            streamed = ""
        if streamed and streamed.strip() and streamed.strip() != "(no output)":
            self._streamed_answers.append(streamed)
            updated = list(current_messages)
            updated.append({"role": "assistant", "content": streamed})
            self._emit_synthesis_response(iteration, streamed)
            return streamed, updated
        text, updated = await llm_chat_fn(current_messages, [])
        self._emit_synthesis_response(iteration, text)
        return text, updated

    def _emit_synthesis_response(self, iteration: int, response_text: str) -> None:
        """Trace the forced-synthesis LLM call (decision #034: every loop
        event, including the final tool-less call, is recorded)."""
        self._emit(
            KIND_LLM_RESPONSE,
            LAYER_OBSERVABILITY,
            iteration=iteration,
            text=truncate(response_text or "", TEXT_CAP),
            tool_calls_requested=0,
        )

    def _is_progress(self, tool_name: str, args: dict[str, Any]) -> bool:
        """Progress = mutation or discovering something NEW.

        Read-only tasks (audits, reviews, analysis) never mutate, so the old
        mutation-only proxy stopped them mid-work while they were still
        learning.  A call counts as progress when it reads a new file window,
        searches a new query, lists a new directory, or runs a new command;
        repeating a known call does not — that is the genuine stuck signal.
        """
        if tool_name in MUTATING_TOOLS:
            return True
        if tool_name == "read":
            key: Any = (
                _norm_progress_path(str(args.get("path", ""))),
                int(args.get("offset") or 0),
            )
        elif tool_name == "search":
            key = (
                str(args.get("query", "")),
                _norm_progress_path(str(args.get("path", ""))),
            )
        elif tool_name == "list_files":
            key = _norm_progress_path(str(args.get("path", "")))
        else:
            key = json.dumps(args, sort_keys=True, default=str)
        if key in self._seen_progress_keys:
            return False
        self._seen_progress_keys.add(key)
        return True

