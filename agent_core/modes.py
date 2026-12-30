"""Session modes for the conversational agent (opencode-style).

Three built-in modes mirror opencode's design:

* ``build`` (default) — the full toolset; the agent may write, edit, run
  and fix code.
* ``plan`` — READ-ONLY research mode: the NLP tool loop only offers the
  read-only tool schemas, and the executor rejects every other tool call
  outright, so no file in the workspace can change during a plan-mode
  turn.  The model is steered to end the turn with a concrete plan as its
  text answer instead (mirroring opencode's plan-mode system prompt).
* ``propose`` — READ-ONLY *proposal* mode: the same read-only toolset as
  ``plan`` (the plan-mode set is the base), but the model is steered to
  deliver the change itself as a reviewed **diff bundle** — the exact
  edits, as text — while writing nothing.  The user reviews the proposal
  and applies it after switching back with ``mode build``.

Enforcement is two-layered on purpose:

1. :func:`filter_tool_schemas` removes mutating tools from the schema list
   sent to the LLM, so a well-behaved model never attempts a write.
2. :func:`check_tool_allowed` is enforced in ``Agent._execute_tool_call``
   — the single choke point every tool-call consumer goes through
   (``chat_nlp``, ``multillm``, ...) — so even a hallucinated or
   schema-crafted write attempt is rejected at runtime.

The mode is session state on the ``Agent`` instance (``agent.mode``); it
does not persist across restarts, mirroring opencode's per-session modes.
This module stays import-free of ``agent`` (agent_core namespace rule).
"""

from __future__ import annotations

from typing import Any

MODE_BUILD = "build"
MODE_PLAN = "plan"
MODE_PROPOSE = "propose"

#: Tools permitted in plan mode — verified read-only at handler level:
#: ``search``/``read``/``list_files`` only inspect the filesystem, ``diff``
#: shells out to read-only ``git diff``, ``web_search`` queries DuckDuckGo,
#: and ``definitions``/``references`` are pure-AST readers (they never
#: write; ``definitions`` opens one file read-only, ``references`` walks the
#: workspace read-only).  Everything else can create or modify files —
#: ``write``, ``edit``, ``fix`` obviously, but also ``run`` (arbitrary
#: shell), ``git`` (add/commit/checkout …), ``tests`` (pytest writes
#: ``__pycache__``/``.pytest_cache``) and ``analyze`` (writes its report
#: into ``.docs/<ts>/``) — so plan mode excludes them wholesale.
PLAN_MODE_TOOLS: frozenset[str] = frozenset(
    {
        "search",
        "read",
        "list_files",
        "diff",
        "web_search",
        "arxiv",
        "definitions",
        "references",
        # ``jev_decide`` is a pure reader — it asks the dedicated small Jev model a
        # typed question and returns probabilities; it touches no files.
        "jev_decide",
        # ``speculate`` is read-only too: every speculative branch may only call
        # the _BRANCH_TOOLS allowlist (search/read/list_files/definitions/
        # references/web_search/get_current_datetime), so parallel branches can
        # never mutate the workspace while plan mode holds.
        "speculate",
        # ``read_skill`` is a pure reader — it only opens skills/<name>/SKILL.md
        # read-only and returns one page of text; the SKILLS index in the system
        # prompt tells the model to call it, so plan mode must allow it.
        "read_skill",
        # ``delegate`` is safe in plan mode: the parent's mode caps every child
        # to read-only (SubAgent.__init__), so delegation cannot mutate files.
        "delegate",
    }
)

#: Tools permitted in propose mode — the plan-mode read-only set is the base.
#: Propose mode changes nothing in the workspace; it only *reads* enough to
#: describe the change as a diff bundle, so the allowlist is exactly the
#: verified read-only toolset (kept as a distinct frozenset so the two modes
#: can diverge later without one silently inheriting the other's tools).
PROPOSE_MODE_TOOLS: frozenset[str] = frozenset(PLAN_MODE_TOOLS)

#: Runtime rejection returned by the executor for a blocked tool call.
_PLAN_REJECTION = (
    "[plan mode] '{name}' is blocked: Plan mode is read-only — no file in "
    "the workspace may be changed. Present your plan as a text answer "
    "instead; the user can switch back with 'mode build' to apply it."
)

#: Runtime rejection returned by the executor for a blocked tool call in
#: propose mode.  Kept distinct from the plan-mode text so a transcript (and
#: the tests that assert on it) says which mode produced it.
_PROPOSE_REJECTION = (
    "[propose mode] '{name}' is blocked: Propose mode is read-only — no file "
    "in the workspace may be changed. Present the change as a reviewed diff "
    "bundle in your text answer instead; the user can apply it after "
    "switching back with 'mode build'."
)


def is_plan_mode(mode: str) -> bool:
    """True exactly for the plan mode tag (anything else behaves as build)."""
    return mode == MODE_PLAN


def current_mode(mode: Any) -> str:
    """Normalise *mode* to a mode tag, falling back to ``build``.

    Callers pass whatever their agent exposes (it may be ``None``, empty, or
    missing entirely on a partially-built agent), so every reader goes
    through this one function instead of re-deriving the default.
    """
    text = str(mode or MODE_BUILD).strip().lower()
    return text or MODE_BUILD


def resolve_agent_mode(agent: Any) -> str:
    """The active mode tag of *agent* (``build`` when nothing says otherwise).

    Two interfaces reach this code, and both must work: a real agent carries
    an explicit ``mode`` attribute, while older callers and test doubles only
    expose the ``is_plan_mode()`` / ``is_propose_mode()`` predicate.  The
    explicit attribute wins when it is set; otherwise the predicates are
    asked.  A prompt must always render, so a predicate that raises is
    treated as "not that mode".
    """
    raw = getattr(agent, "mode", None)
    if raw is not None and str(raw).strip():
        return current_mode(raw)
    for probe, tag in (
        ("is_propose_mode", MODE_PROPOSE),
        ("is_plan_mode", MODE_PLAN),
    ):
        probe_fn = getattr(agent, probe, None)
        if callable(probe_fn):
            try:
                if probe_fn():
                    return tag
            except Exception:  # pragma: no cover - defensive render path
                continue
    return MODE_BUILD


def is_propose_mode(mode: str) -> bool:
    """True exactly for the propose mode tag (anything else behaves as build)."""
    return mode == MODE_PROPOSE


def filter_tool_schemas(
    schemas: list[dict[str, Any]],
    mode: str,
) -> list[dict[str, Any]]:
    """Return the tool schemas the LLM may see in *mode*.

    ``build`` (and any unknown tag, which fails safe to build behaviour at
    the command layer) gets the full list; ``plan`` gets only the
    read-only subset, so the model is never even offered a mutating tool;
    ``propose`` filters through its own allowlist (:data:`PROPOSE_MODE_TOOLS`)
    the same way.
    """
    if is_propose_mode(mode):
        return [
            s
            for s in schemas
            if s.get("function", {}).get("name") in PROPOSE_MODE_TOOLS
        ]
    if not is_plan_mode(mode):
        return list(schemas)
    return [s for s in schemas if s.get("function", {}).get("name") in PLAN_MODE_TOOLS]


def check_tool_allowed(name: str, mode: str) -> str | None:
    """Rejection message when tool *name* must not run in *mode*, else None.

    Enforced in ``Agent._execute_tool_call`` — the choke point shared by
    every agentic loop — so plan/propose mode hold even when a schema was
    not filtered (e.g. ``multillm`` advertising the full set).  Each
    read-only mode reports its own rejection message.
    """
    lowered = name.lower()
    if is_propose_mode(mode):
        if lowered not in PROPOSE_MODE_TOOLS:
            return _PROPOSE_REJECTION.format(name=lowered)
        return None
    if is_plan_mode(mode) and lowered not in PLAN_MODE_TOOLS:
        return _PLAN_REJECTION.format(name=lowered)
    return None


def plan_mode_system_suffix() -> str:
    """Appended to the system prompt when a session STARTS in plan mode."""
    return (
        "\n\nSESSION MODE: PLAN (read-only).\n"
        "- Your toolset is limited to read-only tools (search, read, "
        "list_files, diff, web_search, definitions, references, jev_decide, "
        "speculate, delegate); any write/edit/run/git/tests/fix call is "
        "REJECTED.\n"
        "- Do not attempt or promise changes: research the workspace, then "
        "end the turn with a concrete, file-by-file implementation plan as "
        "your final text answer.\n"
        "- End that answer with a '## Tasks' section in exactly this form, so "
        "'plan exec' can run it:\n"
        "    ## Tasks\n"
        "    - [T1] do the thing (role: implementer)\n"
        "    - [T2] next step, needs T1 (role: tester) deps: T1\n"
        "  One line per task, one `- [T<n>]` bullet per task, no nested "
        "bullets. Name the role only from: implementer, tester, reviewer, "
        "debugger, integrator, researcher, planner, security, documenter. "
        "Add 'deps: <ids>' when a task needs an earlier one. Keep those "
        "lines free of extra formatting — the executor parses them "
        "literally.\n"
        "- The user applies the plan later by switching back with "
        "'mode build'."
    )


def plan_mode_turn_note() -> str:
    """Prepended to each user turn while plan mode is active.

    A per-turn note (not a mid-conversation system message) because strict
    chat templates (qwen Jinja) reject system messages after the first
    entry — the same constraint that makes the continuation note a user
    message in ``chat_nlp``.
    """
    return (
        "[PLAN MODE] Read-only research turn: propose a plan, change "
        "nothing. Mutating tools are blocked; finish with the plan as "
        "text, ending in a '## Tasks' section of '- [T1] ... (role: "
        "implementer)' lines so 'plan exec' can run it."
    )


def propose_mode_system_suffix() -> str:
    """Appended to the system prompt when a session STARTS in propose mode.

    Mirrors :func:`plan_mode_system_suffix`: same read-only toolset, same
    two-layer enforcement — but the deliverable is a reviewed **diff
    bundle** describing the exact change, not a task plan.
    """
    return (
        "\n\nSESSION MODE: PROPOSE (read-only, diff bundle).\n"
        "- Your toolset is limited to read-only tools (search, read, "
        "list_files, diff, web_search, definitions, references, jev_decide, "
        "speculate, read_skill, delegate); any write/edit/run/git/tests/fix "
        "call is REJECTED.\n"
        "- Do not attempt or promise changes: read what you need, then end "
        "the turn with a reviewable diff bundle as your final text answer — "
        "the exact edits, not a description of them.\n"
        "- Format the bundle as one '## Proposed changes' section, then per "
        "file a '### <path>' heading followed by a unified diff fenced with "
        "```diff (context lines, '-' removals, '+' additions). Keep hunks "
        "minimal and complete enough to apply.\n"
        "- The user reviews the bundle and applies it later by switching "
        "back with 'mode build'."
    )


def propose_mode_turn_note() -> str:
    """Prepended to each user turn while propose mode is active.

    Same per-turn mechanism as :func:`plan_mode_turn_note` (strict chat
    templates reject system messages after the first entry).
    """
    return (
        "[PROPOSE MODE] Read-only proposal turn: change nothing, propose "
        "everything. Mutating tools are blocked; finish with a '## Proposed "
        "changes' section of '### <path>' headings each followed by a "
        "```diff fenced unified diff, so the user can review and apply it "
        "after 'mode build'."
    )
