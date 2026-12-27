"""NORMAL/INTENT display helpers for the tool-calling loop.

Extracted from ``agent_core.llm.tool_loop`` (research doc Finding 5: that file
had reached 162 KB / 3,430 lines).  The loop re-exports every name here, so the
historical import surface ``agent_core.llm.tool_loop._print_intent`` and its
siblings is unchanged.

NORMAL shows what the agent is THINKING and what it PROVED, not which tool it
called.  A round renders as:

  <one short thinking note, wrapped>
      · reading agent_core/config.py
      · searching for "display_mode"
      ✓ agent_core/config.py — 611 lines
      ✓ "display_mode" — 60 matches in 12 files

No tool names, no argument payloads, no raw result dumps.  Every helper here
is PURE (no I/O) except the printers, which keeps them unit-testable and lets
the loop decide when a line is printed.
"""

from __future__ import annotations

import json
import re
import textwrap
from typing import Any

from agent_core.llm.tool_result_kind import is_tool_error_result

try:
    from agent_core.colors import (
        cyan,
        gray,
        green,
        magenta,
        red,
        yellow,
    )
except Exception:  # pragma: no cover - colors degrade gracefully if unavailable

    def _identity(text: str, *, bold: bool = False) -> str:  # noqa: ARG001
        return text

    cyan = green = red = yellow = magenta = gray = _identity

#: NORMAL display bounds (opencode-style transcript): one short thinking note
#: per round, a handful of plain-language action rows, and at most
#: ``_NORMAL_MAX_EVIDENCE`` evidence lines per round.  The point of the mode is
#: SCANNABILITY — it strips tool names, argument dumps and raw output, so a
#: long exploration stays a readable story of thoughts + proof.
_NORMAL_THOUGHT_CHARS = 420
_NORMAL_THOUGHT_LINES = 4
_NORMAL_MAX_ACTIONS = 4
_NORMAL_MAX_EVIDENCE = 6
_NORMAL_TEXT_WIDTH = 100

#: Result prefixes that mean a tool did NOT deliver evidence.  NORMAL renders
#: them with a red ✗ and the first line only — a failed lookup is still
#: evidence ("the file does not exist"), just negative evidence.
_NORMAL_FAILURE_PREFIXES = (
    "error",
    "read error",
    "write error",
    "edit error",
    "search error",
    "list error",
    "git error",
    "diff error",
    "analyze error",
    "definitions error",
    "skill error",
    "not a file",
    "not a directory",
    "file not found",
    "directory not found",
    "invalid symbol",
    "unknown git command",
    "git guidance",
    "command timed out",
)

#: Arg keys whose value is a shell command — rendered in FULL on the
#: [tool]/[reason] lines.  Truncating a command makes the display useless
#: (e.g. ``run(command=cd /d ... && git stash && ...)`` cut mid-string);
#: every other key keeps the compact 60-char cap so path/query/content
#: lines stay tidy.
_COMMAND_KEYS = frozenset({"command", "cmd"})


def _normal_width() -> int:
    """Terminal width for NORMAL text, capped so lines stay readable."""
    try:
        import shutil

        cols = shutil.get_terminal_size((_NORMAL_TEXT_WIDTH, 24)).columns
    except Exception:  # pragma: no cover - defensive
        cols = _NORMAL_TEXT_WIDTH
    return max(60, min(cols, _NORMAL_TEXT_WIDTH))


def _condense_thought(text: Any) -> str:
    """Flatten one round's narration into a short, single-paragraph thought.

    Leaked ``<think>`` blocks and tool-call markup are removed first (the loop
    normally summarizes reasoning before this point; this is the safety net).
    Long narration is cut at a sentence boundary so the transcript keeps one
    thought per paragraph instead of a wall of text.
    """
    raw = _narration_text(text)
    raw = _THINK_BLOCK_RE.sub(" ", raw)
    raw = _THINK_OPEN_RE.sub(" ", raw)
    raw = _THINK_CLOSE_RE.sub(" ", raw)
    raw = _TOOL_ARTIFACT_RE.sub(" ", raw)
    clean = " ".join(raw.split())
    if len(clean) <= _NORMAL_THOUGHT_CHARS:
        return clean
    cut = clean[: _NORMAL_THOUGHT_CHARS]
    for sep in (". ", "! ", "? "):
        pos = cut.rfind(sep)
        if pos > _NORMAL_THOUGHT_CHARS // 2:
            return cut[: pos + 1].strip() + " ..."
    return cut.rstrip() + " ..."


def _short_arg(value: Any, limit: int = 72) -> str:
    """Compact one argument value for an action row (long paths keep the tail)."""
    text = " ".join(str(value or "").strip().strip('"').strip("'").split())
    if not text:
        return "(unspecified)"
    if len(text) <= limit:
        return text
    return "..." + text[-(limit - 3) :]


def _quoted_arg(value: Any, limit: int = 48) -> str:
    text = " ".join(str(value or "").split())
    if len(text) > limit:
        text = text[: limit - 3].rstrip() + "..."
    return text


def _normal_action_phrase(tool_name: str, args: dict[str, Any]) -> str:
    """One plain-language action row: WHAT the round is doing, not HOW.

    Tool names and payload keys never reach the screen.  Paths/queries/symbols
    stay because they are the subject of the action — the user needs to know
    which file or question is being examined (opencode shows the same).
    """
    if tool_name == "read":
        raw_paths = args.get("paths")
        if isinstance(raw_paths, list) and raw_paths:
            shown = ", ".join(_short_arg(p) for p in raw_paths[:3])
            more = (
                f" (+{len(raw_paths) - 3} more)" if len(raw_paths) > 3 else ""
            )
            return f"reading {shown}{more}"
        page = ""
        try:
            offset = int(args.get("offset") or 1)
        except (TypeError, ValueError):
            offset = 1
        if offset > 1:
            page = f" from line {offset}"
        return f"reading {_short_arg(args.get('path'))}{page}"
    if tool_name == "read_skill":
        return f"reading the {_quoted_arg(args.get('name'), 40)} skill"
    if tool_name == "search":
        path = str(args.get("path") or "").strip()
        scope = "" if path in ("", ".") else f" in {_short_arg(path, 48)}"
        return f"searching for \"{_quoted_arg(args.get('query'))}\"{scope}"
    if tool_name == "list_files":
        return f"listing {_short_arg(args.get('path') or '.')}"
    if tool_name == "write":
        return f"writing {_short_arg(args.get('path'))}"
    if tool_name == "edit":
        return f"editing {_short_arg(args.get('path'))}"
    if tool_name == "run":
        command = " ".join(
            str(args.get("command") or args.get("cmd") or "").split()
        )
        if not command:
            return "running a command"
        if len(command) > 90:
            command = command[:87].rstrip() + "..."
        return f"running {command}"
    if tool_name == "git":
        return f"checking git {str(args.get('subcommand') or 'status')}"
    if tool_name == "tests":
        raw_path = str(args.get("path") or "").strip()
        scope = (
            "" if raw_path in ("", ".") else f" in {_short_arg(raw_path, 48)}"
        )
        return f"running the tests{scope}"
    if tool_name == "analyze":
        return f"analyzing {_short_arg(args.get('path') or 'the workspace')}"
    if tool_name == "definitions":
        return f"mapping the code in {_short_arg(args.get('path'))}"
    if tool_name == "references":
        return f"finding references to \"{_quoted_arg(args.get('symbol'), 40)}\""
    if tool_name == "diff":
        return f"comparing {_short_arg(args.get('file1'))}"
    if tool_name == "fix":
        targets = args.get("args")
        target = ""
        if isinstance(targets, list) and targets:
            target = str(targets[0])
        target = target or args.get("path") or ""
        return f"fixing {_short_arg(target)}" if target else "fixing a file"
    if tool_name == "web_search":
        return f"searching the web for \"{_quoted_arg(args.get('query'))}\""
    if tool_name == "arxiv":
        if str(args.get("mode") or "").strip().lower() == "read":
            return f"reading arXiv paper {_quoted_arg(args.get('id'), 40)}"
        return f"searching arXiv for \"{_quoted_arg(args.get('query'))}\""
    if tool_name == "delegate":
        return f"delegating: {_quoted_arg(args.get('task') or args.get('prompt'), 60)}"
    if tool_name == "get_current_datetime":
        return "checking the current time"
    if tool_name == "mcp_call":
        server = str(args.get("server") or "").strip()
        tool = str(args.get("tool") or "").strip()
        if server or tool:
            return f"calling {server}/{tool}".replace("//", "/")
    # Unknown tool: still human language, never the raw schema name.
    return tool_name.replace("_", " ") or "taking the next step"


def _normal_subject(tool_name: str, args: dict[str, Any]) -> str:
    """The noun an evidence line is about (file / query / symbol / step)."""
    if tool_name in ("read", "write", "edit", "definitions", "read_skill"):
        return _short_arg(args.get("path") or args.get("name") or "the file", 60)
    if tool_name == "list_files":
        return _short_arg(args.get("path") or ".", 60)
    if tool_name == "search":
        return f"\"{_quoted_arg(args.get('query'), 40)}\""
    if tool_name == "references":
        return f"\"{_quoted_arg(args.get('symbol'), 40)}\""
    if tool_name == "web_search":
        return f"\"{_quoted_arg(args.get('query'), 40)}\""
    if tool_name == "arxiv":
        subject = args.get("query") or args.get("id") or "a paper"
        return f"\"{_quoted_arg(subject, 40)}\""
    if tool_name in ("run", "tests"):
        return "the command"
    return "this step"


def _result_reports_failure(result_str: str) -> bool:
    """True when a tool result reports a failure (not merely mentions one).

    Prefixes and a non-zero exit code are evidence of failure; the word
    "error" appearing anywhere in source code, a quoted message or a path is
    NOT.  The old display guard reddened a whole read result because the file
    it printed contained the word "error".
    """
    text = result_str.strip()
    if not text:
        return False
    if is_tool_error_result(text):
        return True
    if re.match(r"^offset \d+ is beyond the end of", text, re.IGNORECASE):
        return True
    if re.search(r"\[EXIT CODE: [1-9]\d*\]", text):
        return True
    low = text.lower()
    return any(low.startswith(prefix) for prefix in _NORMAL_FAILURE_PREFIXES)


def _normal_first_line(text: str, limit: int = 110) -> str:
    """First meaningful line of a result, compacted for an evidence row."""
    for line in text.splitlines():
        clean = line.strip().lstrip("#").strip()
        if not clean:
            continue
        clean = re.sub(r"^\[stderr\]\s*", "", clean, flags=re.IGNORECASE)
        if len(clean) > limit:
            clean = clean[: limit - 3].rstrip() + "..."
        return clean
    return "(no output)"


def _normal_evidence(
    tool_name: str, args: dict[str, Any], result_str: str
) -> tuple[bool, str]:
    """One human-readable evidence line for a tool result.

    Returns ``(ok, text)``.  The evidence states WHAT the result established in
    the shortest useful form — line counts, match counts, exit status, the
    first meaningful line — so the user can judge the thought above it without
    ever reading raw tool output or a tool name.
    """
    text = str(result_str or "").strip()
    if not text or text == "(no output)":
        return True, f"{_normal_subject(tool_name, args)} — no output"
    if _result_reports_failure(text):
        return False, _normal_first_line(text)

    if tool_name in ("read", "read_skill"):
        if text.startswith("=== "):
            files = re.findall(r"^=== (.+?) ===$", text, re.MULTILINE)
            body_lines = [
                ln for ln in text.splitlines() if not ln.startswith("=== ")
            ]
            label = f"{len(files)} files read" if files else "files read"
            return True, f"{label} ({len(body_lines)} lines)"
        subject = _short_arg(args.get("path") or args.get("name") or "the file", 60)
        if "Definitions in " in text:
            count = sum(
                1
                for ln in text.splitlines()
                if re.match(r"^\s+(?:async )?(?:def |class )", ln)
            )
            return True, f"{subject} — {count} definitions"
        line_count = len(text.splitlines())
        suffix = ", more available" if "[truncated" in text else ""
        return True, f"{subject} — {line_count} lines{suffix}"
    if tool_name == "search":
        hits: list[str] = []
        hit_files: set[str] = set()
        for line in text.splitlines():
            match = re.match(r"^\s*(?P<path>.+?):(?P<line>\d+):", line)
            if match:
                hits.append(line)
                hit_files.add(match.group("path"))
        more_match = re.search(r"\.\.\. and (\d+) more matches", text)
        extra = f", +{more_match.group(1)} more" if more_match else ""
        query = _quoted_arg(args.get("query"), 40)
        if hits:
            first = hits[0].strip()
            if len(first) > 70:
                first = first[:67].rstrip() + "..."
            return True, (
                f"\"{query}\" — {len(hits)} match(es) in {len(hit_files)} "
                f"file(s){extra}; first {first}"
            )
        return True, f"\"{query}\" — no matches"
    if tool_name == "list_files":
        entries = len([ln for ln in text.splitlines() if ln.strip()])
        return True, f"{_short_arg(args.get('path') or '.', 60)} — {entries} entries"
    if tool_name in ("write", "edit"):
        verb = "written" if tool_name == "write" else "edited"
        subject = _short_arg(args.get("path"), 60)
        if text.startswith("Skipped "):
            return True, f"{subject} — unchanged (nothing to write)"
        verify = next(
            (
                ln.strip()
                for ln in text.splitlines()
                if ln.startswith("[verify] py_compile")
            ),
            "",
        )
        if "✓" in verify:
            status = f"{verb}, syntax ok"
        elif "✗" in verify or "could not run" in verify.lower():
            return False, f"{subject} — {verb}, syntax ERROR"
        else:
            status = verb
        return True, f"{subject} — {status}"
    if tool_name in ("run", "tests"):
        summary_match = re.search(
            r"\b\d+ (?:passed|failed|error(?:s)?)\b[^\n]*", text
        )
        exit_match = re.search(r"\[EXIT CODE: (\d+)\]", text)
        if summary_match:
            summary = summary_match.group(0).strip().strip("=").strip()
        else:
            tail_lines = [
                ln.strip()
                for ln in text.splitlines()
                if ln.strip() and not ln.strip().startswith("[EXIT CODE")
            ]
            summary = tail_lines[-1] if tail_lines else "command finished"
        if len(summary) > 90:
            summary = summary[:87].rstrip() + "..."
        code = f" (exit {exit_match.group(1)})" if exit_match else ""
        return True, f"{summary}{code}"
    if tool_name == "definitions":
        count = len(re.findall(r"\[lines \d+-\d+\]", text))
        return True, f"{_short_arg(args.get('path'), 60)} — {count} definitions"
    if tool_name == "references":
        header = text.splitlines()[0] if text.splitlines() else ""
        header = re.sub(r"^References to ", "", header)
        if len(header) > 100:
            header = header[:97].rstrip() + "..."
        return True, header or "references found"
    # Generic: the first meaningful line is the evidence (git status, analysis
    # summary, search result title, ...).  Never dump the whole result.
    return True, _normal_first_line(text)


def _print_normal_round(
    thought: Any,
    tool_calls: list[Any],
    command_intents: dict[str, str] | None = None,
) -> None:
    """Print one round's thinking note and plain-language action rows.

    Called BEFORE the tools run, so the user sees what the agent is about to
    check while it is checking it — the opencode-style "thinking, then doing"
    rhythm.  The evidence rows follow from :func:`_print_normal_evidence`.

    A summarized shell-command intent (``command_intents``) replaces the raw
    command text on the action row: the user reads what the command is for,
    not a shell one-liner.
    """
    printed = False
    text = _condense_thought(thought)
    if text:
        width = _normal_width() - 2
        wrapped = textwrap.wrap(
            text,
            width=width,
            initial_indent="  ",
            subsequent_indent="  ",
            break_long_words=False,
            break_on_hyphens=False,
        )
        print()
        for line in wrapped[:_NORMAL_THOUGHT_LINES]:
            print(line)
        if len(wrapped) > _NORMAL_THOUGHT_LINES:
            print(gray("  ..."))
        printed = True

    intents = command_intents or {}
    actions: list[str] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        func = tc.get("function", {}) or {}
        name = str(func.get("name", "") or "")
        try:
            args = json.loads(func.get("arguments", "{}") or "{}")
            if not isinstance(args, dict):
                args = {}
        except (json.JSONDecodeError, TypeError):
            args = {}
        sentence = intents.get(_planned_command(args)) if name == "run" else ""
        actions.append(
            f"to {sentence}" if sentence else _normal_action_phrase(name, args)
        )
    if actions:
        if not printed:
            print()
        for action in actions[:_NORMAL_MAX_ACTIONS]:
            print(gray(f"    · {action}"))
        if len(actions) > _NORMAL_MAX_ACTIONS:
            print(gray(f"    · +{len(actions) - _NORMAL_MAX_ACTIONS} more action(s)"))


def _print_normal_evidence(evidence: list[tuple[bool, str]]) -> None:
    """Print one ✓/✗ evidence row per result (bounded per round)."""
    if not evidence:
        return
    print()
    shown = 0
    for ok, text in evidence:
        if shown >= _NORMAL_MAX_EVIDENCE:
            break
        mark = green("✓") if ok else red("✗")
        print(f"    {mark} {text}")
        shown += 1
    if len(evidence) > _NORMAL_MAX_EVIDENCE:
        print(gray(f"    +{len(evidence) - _NORMAL_MAX_EVIDENCE} more result(s)"))


def _planned_command(args: dict[str, Any]) -> str:
    """The shell command of a ``run`` call, whitespace-normalized (or "")."""
    return " ".join(str(args.get("command") or args.get("cmd") or "").split())


def _print_intent(
    iteration: int,
    narration: str,
    tool_calls: list[Any],
    prev_result: str = "",
    command_intents: dict[str, str] | None = None,
    show_calls: bool = False,
) -> None:
    """INTENT display: print one block per LLM round before its tool calls run.

    The block is HUMAN LANGUAGE ONLY: the model's own narration (printed in
    FULL — never truncated, unless a ``<think>`` reasoning block was leaked;
    that is summarized before this function sees the text), a one-line
    ``proof:`` of what the previous result verified, and one plain-language
    ``intent:`` sentence per planned action.  Tool names, argument payloads
    and raw commands never reach the screen — the end user sees WHAT the agent
    intends to do and WHY, never which tool implements it.  Results are
    summarized (not dumped) so intent
    stays more visible than output.

    ``command_intents`` maps a planned command to a small-model intent
    sentence.  When it has an entry, that sentence IS the intent line: it says
    what the command is trying to achieve, which the heuristic renderer cannot
    do for anything outside the few families ``_run_purpose`` recognizes
    (those would otherwise print the generic ``to execute (command)``).

    ``show_calls`` (``display intent --calls``) adds ONE ``[tool] name(args)``
    line per planned call, right under that call's plain-language lines.  It is
    OFF by default and never replaces the human block: the sentence still says
    what the call is for, the extra line only names the tool and its
    arguments, so a user debugging WHY something ran can see which call it was.
    """
    print(f"  {magenta(f'[intent {iteration + 1}]')}")
    text = " ".join(_narration_text(narration).split())
    if text:
        print(f"    {gray(text)}")
    # One proof line, computed once: ``_summarize_proof`` returns "" when the
    # previous result proved nothing, so no empty ``proof:`` line is printed.
    proof = _summarize_proof(prev_result) if prev_result else ""
    if proof:
        print(f"    {gray('proof: ' + proof)}")
    intents = command_intents or {}
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        func = tc.get("function", {}) or {}
        name = str(func.get("name", "") or "")
        try:
            args = json.loads(func.get("arguments", "{}") or "{}")
            if not isinstance(args, dict):
                args = {}
        except (json.JSONDecodeError, TypeError):
            args = {}
        # A summarized intent replaces the heuristic phrase for this call: the
        # sentence is derived human language, so the command itself stays
        # invisible while the intent is finally stated in words.
        sentence = intents.get(_planned_command(args)) if name == "run" else ""
        if sentence:
            print(f"    {gray('intent: to ' + sentence)}")
        else:
            # The same privacy rule as QUIET: command payloads are the tool
            # call itself and must stay invisible; paths/queries are short
            # descriptors.
            phrase = _why_base(name, _quiet_safe_args(name, args))
            if phrase and phrase != "model action":
                print(f"    {gray('intent: ' + phrase)}")
        why = _short_intent_why(name, _quiet_safe_args(name, args), prev_result)
        print(f"      {gray('why: ' + why)}")
        if show_calls:
            # Opt-in (``display intent --calls``): ONE line naming the tool and
            # its arguments, appended BELOW the human-language lines so the
            # block keeps its intent-first shape.  Arguments are rendered in
            # full (``_fmt_args_full``) — a half-shown command tells the user
            # nothing about what actually ran.
            label = cyan(name) + "(" + gray(_fmt_args_full(args)) + ")"
            print(f"      {yellow('[tool]')} {label}")


def _print_intent_quiet(
    iteration: int,
    narration: Any,
    tool_calls: list[Any],
    command_intents: dict[str, str] | None = None,
) -> None:
    """QUIET display: one plain-language intent line per LLM round, nothing else.

    QUIET shows ONLY the overall intent of each round — never a tool call,
    its arguments, or its result.  The line is human language: the model's
    narration when it wrote one, otherwise a plain-language purpose phrase
    (``_why_base``) describing what the round will accomplish.  Tool names
    and argument payloads stay invisible; even the previous-result proof is
    phrased as evidence in words, never as a tool dump.  A round with
    neither narration nor calls (the final answer round) prints nothing.

    A summarized shell-command intent (``command_intents``) is preferred over
    the heuristic phrase, because it states what the command tries to achieve
    instead of the generic "to execute (command)".
    """
    text = " ".join(_narration_text(narration).split())
    if not text:
        # No narration: derive the round's purpose in plain language from
        # the planned calls, using only their verb phrases — never names.
        # The phrase is built from a SAFE subset of arguments (paths, query
        # text), never whole payloads: `_why_base` renders command-valued
        # keys in full, which would put the tool call itself on screen and
        # break QUIET's promise that calls stay invisible.
        intents = command_intents or {}
        phrases: list[str] = []
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            func = tc.get("function", {}) or {}
            name = str(func.get("name", "") or "")
            try:
                args = json.loads(func.get("arguments", "{}") or "{}")
                if not isinstance(args, dict):
                    args = {}
            except (json.JSONDecodeError, TypeError):
                args = {}
            sentence = intents.get(_planned_command(args)) if name == "run" else ""
            if sentence:
                phrases.append(f"to {sentence}")
                continue
            phrase = _why_base(name, _quiet_safe_args(name, args))
            if phrase and phrase != "model action":
                phrases.append(phrase)
        if not phrases:
            return
        text = "; ".join(phrases)
    print(f"  {magenta(f'[intent {iteration + 1}]')} {gray(text)}")


def _quiet_safe_args(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Strip argument payloads down to what a QUIET intent line may show.

    Command-valued keys (``command``/``cmd``, see ``_COMMAND_KEYS``) are the
    tool call itself — in QUIET they must never reach the screen.  Dropping
    them makes ``_why_base`` fall back to its generic category phrase
    ("to execute (command)" / "to verify (command)"), which states the
    intent without the payload.  Everything else (paths, queries) is a
    short descriptor and stays.
    """
    return {k: v for k, v in args.items() if k not in _COMMAND_KEYS}


_THINK_BLOCK_RE = re.compile(
    r"<think(?:ing)?\b[^>]*>.*?</think(?:ing)?\s*>",
    re.IGNORECASE | re.DOTALL,
)
_THINK_OPEN_RE = re.compile(r"<think(?:ing)?\b[^>]*>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think(?:ing)?\s*>", re.IGNORECASE)
_TOOL_ARTIFACT_RE = re.compile(
    r"</?(?:arg_value|parameter|function|tool_call|tool_calls|invoke)\b[^>]*>",
    re.IGNORECASE,
)


def _split_reasoning(text: str) -> tuple[str, str]:
    """Split ``<think>`` reasoning from visible narration.

    Returns ``(reasoning, visible)``.  Handles multiple closed blocks and an
    unterminated block (a truncated stream), which is treated as reasoning to
    the end of the text.  Text without a think tag returns ``("", text)``.
    """
    if not text:
        return "", ""
    blocks = _THINK_BLOCK_RE.findall(text)
    visible = _THINK_BLOCK_RE.sub(" ", text)
    open_match = _THINK_OPEN_RE.search(visible)
    if open_match is not None:
        tail = visible[open_match.start() :]
        tail = _THINK_CLOSE_RE.sub(" ", tail)
        blocks.append(tail)
        visible = visible[: open_match.start()]
    reasoning = "\n".join(
        _THINK_CLOSE_RE.sub("", _THINK_OPEN_RE.sub("", block)).strip()
        for block in blocks
        if block.strip()
    )
    visible = _TOOL_ARTIFACT_RE.sub(" ", visible)
    return reasoning.strip(), " ".join(visible.split()).strip()


def _clean_summary(raw: Any) -> str:
    """Normalize a summarizer reply; never echo reasoning tags."""
    if not isinstance(raw, str):
        return ""
    text = _THINK_BLOCK_RE.sub(" ", raw)
    text = _THINK_OPEN_RE.sub(" ", text)
    text = _THINK_CLOSE_RE.sub(" ", text)
    text = _TOOL_ARTIFACT_RE.sub(" ", text)
    return " ".join(text.split()).strip()


def _narration_text(content: Any) -> str:
    """Flatten an assistant message *content* (str or multimodal list) to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(p for p in parts if p)
    return str(content or "") if content is not None else ""


def _fmt_args(args: dict[str, Any]) -> str:
    """Short one-line rendering of tool arguments for the console.

    Command-valued keys (``command``/``cmd``) are rendered in full — a
    truncated shell command is useless on the [tool]/[reason] lines.  All
    other values keep the compact 60-char cap.
    """
    pieces = []
    for key, value in list(args.items())[:4]:
        text = str(value)
        if key not in _COMMAND_KEYS and len(text) > 60:
            text = text[:57] + "..."
        pieces.append(f"{key}={text}")
    return ", ".join(pieces)


def _fmt_args_full(args: dict[str, Any]) -> str:
    """Render tool arguments in FULL for the INTENT display.

    Unlike :func:`_fmt_args`, no value is truncated and every key is shown,
    so the user sees the complete planned call before it executes.
    """
    return ", ".join(f"{key}={value}" for key, value in args.items())


def _derive_reason(
    tool_name: str, args: dict[str, Any], prior_text: str | None, prev_result: str = ""
) -> str:
    """Build a short human-readable reason for why a tool call was made.

    PURE HUMAN LANGUAGE: never a tool name, an argument dump, or a raw
    command.  Uses the model's own reasoning when it supplied one (via
    ``assistant`` message content), otherwise falls back to the plain-language
    purpose phrase (``_short_intent_why``) keyed on what the call is FOR.
    When a previous result proved something, the reason states that evidence
    in words — "the last step showed ..." — never as a tool dump."""
    if prior_text:
        first = " ".join(prior_text.split())[:260]
        # The model's own words explain the action; when the previous
        # result proved something, append that evidence in words so the
        # reason cites what the agent is acting on.
        evidence = _evidence_from_proof(prev_result)
        if evidence:
            return f"{first} — the last step showed: {evidence}"
        return first
    base = _short_intent_why(tool_name, args, prev_result)
    # _short_intent_why already appends the evidence when there is any.
    return base


def _short_intent_why(
    tool_name: str, args: dict[str, Any], prev_result: str = ""
) -> str:
    """Short explanation for ONE planned call when the model wrote no narration.

    Heuristic keyed on the tool name + arguments.  Shared by INTENT mode (the
    per-call ``why:`` line) and CLEAN mode's :func:`_derive_reason` fallback,
    so a bare tool call always carries an explanation in both modes.  When a
    previous result proof exists, the ``why:`` cites that evidence (the
    reasoning behind the call) and only falls back to the bare heuristic when
    there is no proof to reason from.
    """
    base = _why_base(tool_name, args)
    evidence = _evidence_from_proof(prev_result)
    if evidence:
        # Show the model's REASONING, not just a canned verb: tie the planned
        # call back to the evidence that motivated it.  This is the point of
        # INTENT mode — the user sees WHY, not merely WHAT.
        return f"{base} — because the last step showed: {evidence}"
    return base


def _evidence_from_proof(prev_result: str) -> str:
    """The usable evidence from a previous result, or ``""`` when there is none.

    ``_summarize_proof`` returns ``""`` when the result proved nothing, so this
    simply forwards that contract — the ``why:`` line never claims to reason
    from evidence that does not exist, without re-detecting emptiness here.
    """
    summary = _summarize_proof(prev_result)
    if not summary:
        return ""
    # Keep the evidence SHORT: the full ``proof:`` line is already printed one
    # line above, so a verbatim repeat would be noise rather than reasoning.
    if len(summary) > 80:
        summary = summary[:77].rstrip() + "..."
    return summary


def _run_purpose(command: str) -> str:
    """Natural-language purpose of a shell command, or ``''`` when unrecognized.

    INTENT mode's ``why:`` line should say *what* the agent is trying to
    accomplish, not merely re-print the raw command.  Detect common command
    families and describe them in plain language; fall back to ``''`` so the
    generic ``to execute <command>`` / ``to verify <command>`` form is used
    for the rest.
    """
    c = command.strip()
    low = c.lower()
    if "pytest" in low:
        if "--lf" in low or "last-failure" in low:
            return "to re-run the failing tests and verify the fix"
        return "to run the test suite and verify behavior"
    if "ruff check" in low:
        return "to lint the changed files"
    if low.startswith("git status"):
        return "to inspect the working tree status"
    if low.startswith("git diff"):
        return "to review pending changes"
    if low.startswith("git log"):
        return "to review recent commit history"
    if low.startswith("python -m pytest"):
        return "to run pytest and verify behavior"
    return ""


def _why_base(tool_name: str, args: dict[str, Any]) -> str:
    """The bare tool-name/argument verb phrase, with no evidence appended."""
    arg_summary = _fmt_args(args) or ""
    if tool_name == "read":
        path = str(args.get("path", ""))[:60]
        return f"to inspect {path}"
    if tool_name == "search":
        query = str(args.get("query", ""))[:60]
        return f"to locate '{query}' in the workspace"
    if tool_name == "list_files":
        path = str(args.get("path", "."))[:60]
        return f"to enumerate {path}"
    if tool_name == "write":
        path = str(args.get("path", ""))[:60]
        return f"to create/update {path}"
    if tool_name == "edit":
        path = str(args.get("path", ""))[:60]
        return f"to patch {path}"
    if tool_name in ("run", "git", "tests"):
        verb = "execute" if tool_name == "run" else "verify"
        cmd = str(args.get("command", "") or args.get("cmd", "") or "")
        # The FULL command is rendered first: the reason line shows exactly
        # what will run (never truncated).  Showing the command here is
        # deliberate — CLEAN explains the action, and the user must be able
        # to see which command the agent is about to execute.  A recognized
        # command family appends its plain-language purpose in parentheses.
        if cmd:
            purpose = _run_purpose(cmd)
            if purpose:
                return f"{cmd} ({purpose})"
            return f"to {verb} {cmd}"
        # git/tests carry subcommand/args and tests carries path/framework —
        # they have no command key, so the argument summary is the display.
        return f"to {verb} {arg_summary or '(command)'}"
    if tool_name == "diff":
        file1 = str(args.get("file1", ""))[:80]
        return f"to compare changes in {file1}"
    if tool_name == "analyze":
        target = arg_summary or "(code)"
        return f"to review {target}"
    return "model action"


def _summarize_proof(result_str: str) -> str:
    """One-line proof of what a tool result verified, or ``""`` if there is none.

    Extracts the strongest end-user-visible evidence from a result so the
    NEXT round's ``why:`` can diagnose from proof instead of guesswork.

    Returns ``""`` (not a placeholder sentence) when there is nothing to prove.
    This is the single source of truth for "is there a proof": callers gate on
    truthiness, so an absent proof stays distinguishable from real evidence and
    no caller has to re-detect emptiness by matching placeholder text.
    """
    if not result_str or not result_str.strip():
        return ""
    lines = [ln for ln in result_str.splitlines() if ln.strip()]
    if not lines:
        return ""
    # Verification line from write/edit/fix is end-user evidence — keep it.
    for ln in lines:
        if ln.startswith("[verify] py_compile"):
            return ln.strip()
    # First non-empty line is the strongest signal.
    return lines[0][:140] + ("..." if len(lines[0]) > 140 else "")


def _summarize_result(tool_name: str, result_str: str) -> str:
    """Display-only summary of a tool result (the model always receives the
    full payload; this only shapes what the human sees in CLEAN mode)."""
    if not result_str:
        return "(no output)"
    lines = result_str.splitlines()
    n = len(lines)

    # Verification line from write/edit/fix is end-user evidence — keep it.
    verify_match = None
    for ln in lines:
        if ln.startswith("[verify] py_compile"):
            verify_match = ln.strip()
            break

    # The verify line is hoisted above the summary, so drop it from the body
    # lines — leaving it in ``head`` printed the same line twice.
    if verify_match is not None:
        lines = [ln for ln in lines if ln.strip() != verify_match]

    head = "\n".join(lines[:6])
    tail = "\n".join(lines[-3:]) if len(lines) > 9 else ""

    summary = f"{n} line(s) returned"
    if head:
        summary += f":\n{head}"
    if tail:
        summary += f"\n... [truncated — see full result in model context] ...\n{tail}"
    if verify_match:
        summary = f"{verify_match}\n{summary}"
    return summary
