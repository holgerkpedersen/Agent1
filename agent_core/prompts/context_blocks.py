"""Prompt context-block builders extracted from Agent (refactor step r05).

Each former ``Agent._*_block`` method is a plain module-level function that
takes the owning :class:`Agent` instance as its first parameter.  Names that
tests monkeypatch on the ``agent`` module (``decisions_as_system_prompt``,
``CHAT_HISTORY_JSON_PATH``, ``_resolve_display_mode``, ``_effective_ws_dir``)
are resolved lazily from it so patching keeps working; agent-instance
methods are forwarded via ``getattr(agent, name)`` at call time.
"""

from __future__ import annotations

import json
import logging
import os
from typing import TYPE_CHECKING, Any

from agent_core.colors import yellow
from agent_core.config import AgentDisplayMode
from agent_core.file_history import file_notes_block
from agent_core.habits import habits_block, load_habits
from agent_core.history_compaction import (
    _content_tokens,
    _is_compaction_note,
    _recover_original_goal,
    _strip_turn_wrappers,
)
from agent_core.language import language_block
from agent_core.memory import (
    load_semantic_memory,
    rank_memories,
    semantic_memory_block,
    semantic_search_memories,
)
from agent_core.memory.types import MAX_GOAL_CHARS, original_goal_block
from agent_core.commands.kg_cmd import SECTIONS as _KG_SECTIONS
from agent_core.run_utils import (
    KNOWLEDGE_GRAPH_MARKER,
    MAX_KG_BLOCK_CHARS,
    MAX_KG_BLOCK_LINES,
    MAX_KG_ENTRY_CHARS,
    MAX_WORKSPACE_BLOCK_CHARS,
    WORKSPACE_GRANTS_MARKER,
    WORKSPACE_IDENTITY_MARKER,
    WORKSPACE_MARKER,
)
from agent_core.skills import (
    discover_skills,
    load_skill_index,
    match_skills_for_input,
    record_skill_advertised,
    skill_hint_block,
)
from agent_core.session.context import current_paths
from agent_core.types import _GOAL_RELATED_THRESHOLD
from agent_core.workspace_identity import (
    alias_table,
    mention_advice,
    load_user_aliases,
    workspace_name,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from agent import Agent

logger = logging.getLogger(__name__)


def _agent_mod() -> Any:
    """The ``agent`` module, resolved lazily (agent.py imports this module)."""
    import agent as _agent_mod

    return _agent_mod


def _decision_constraints_block(agent: "Agent") -> str:
    """Design-decision constraints for the chat system prompt.

    Uses RAG-style retrieval from a compact decision index (see
    :mod:`agent_core.decisions_index`) so only relevant decisions are injected
    (~5-10 summaries instead of all ~106 active records).  Full text stays in
    ``.decisions.json`` for human review via ``review show``.

    Matched on the files read this session; empty string when no decision
    touches them — the prompt stays byte-identical to before in that case.
    Never raises: a broken/absent ledger must not kill a chat turn.
    """
    try:
        if not agent._files_read:
            return ""

        from agent_core.decisions_index import (
            load_or_build_index,
            retrieve_decisions,
        )

        index = load_or_build_index(agent.workspace)
        files = sorted(agent._files_read)

        relevant = retrieve_decisions(index, files=files, top_k=10)

        if not relevant:
            return ""

        lines = [
            "\n\nCRITICAL DESIGN CONSTRAINTS — past decisions that MUST be respected:",
            "These are design choices already documented for this codebase.",
            "",
        ]
        for d in relevant:
            lines.append(f"  Decision #{d['id']}: {d['summary']}")
        return "\n".join(lines)
    except Exception:
        logger.exception("Decision constraints unavailable:\n")
        return ""


def _skill_index_block(agent: "Agent") -> str:
    """Compact index of workspace skills for the chat system prompt.

    Only ``- name — description`` lines are injected (see
    :func:`agent_core.skills.skill_index_block`); the runbook BODY is read
    on demand via the ``read_skill`` tool.  Rebuilt every turn so a skill
    added to ``skills/`` mid-session is advertised on the next turn.
    Empty string when the workspace has no skills — the prompt then stays
    byte-identical to before.  Never raises: a broken ``SKILL.md`` must not
    kill a chat turn (same rule as :meth:`_decision_constraints_block`).
    """
    try:
        return load_skill_index(getattr(agent, "_effective_ws_dir")())
    except Exception:
        logger.exception("Skill index unavailable:\n")
        return ""


def _skill_hint_block(agent: "Agent", user_input: str) -> str:
    """Per-turn skill hint prepended to the user message when a skill matches.

    Only name + one-line description are injected (see
    :func:`agent_core.skills.skill_hint_block`); the runbook BODY still
    only enters context via an explicit ``read_skill`` call.  Never raises:
    a broken match must not kill a chat turn (same rule as
    :meth:`_skill_index_block`).

    Side-effects on a successful match: increments the shared
    ``skill.hint.matched`` metrics counter (mirrored to the event file so
    a standalone --serve dashboard sees it) and prints a short
    ``[skill-hints]`` status line suppressed in QUIET mode.
    """
    try:
        skills = discover_skills(getattr(agent, "_effective_ws_dir")())
        matched = match_skills_for_input(skills, user_input or "")
        if not matched:
            return ""
        try:
            collector = agent.get_metrics_collector()
            collector.increment_counter("skill.hint.matched")
            from agent_core.monitoring.metrics_file import append_event as _ae

            _ae("counter", "skill.hint.matched", 1.0)
        except Exception:
            pass
        if _agent_mod()._resolve_display_mode() != AgentDisplayMode.QUIET:
            names = ", ".join((s.name for s in matched))
            print(yellow(f"  [skill-hints] matched: {names}"))
        try:
            # "Advertised": the hint cost index tokens this turn.  The load
            # counter (read_skill) is the other half of the hit rate.
            for skill in matched:
                record_skill_advertised(skill.name)
        except Exception:
            logger.debug("skill advertisement recording failed", exc_info=True)
        return skill_hint_block(matched)
    except Exception:
        logger.exception("Skill hint unavailable:\n")
        return ""


def _habits_block(agent: "Agent") -> str:
    """Mined user-habits block for the chat system prompt.

    Only the compact block (marker + at most 8 lines, see
    :func:`agent_core.habits.habits_block`) is injected; it is rebuilt
    every turn from the workspace ledger so a habit pinned or mined
    mid-session is advertised on the next turn.  Empty string when the
    workspace has no habits — the prompt then stays byte-identical to
    before.  Never raises: a broken ``.habits.json`` must not kill a chat
    turn (same rule as :meth:`_decision_constraints_block`).
    """
    try:
        return habits_block(load_habits(getattr(agent, "_effective_ws_dir")()))
    except Exception:
        logger.exception("Habits block unavailable:\n")
        return ""


def _file_history_block(agent: "Agent", query: str | None = None) -> str:
    """Per-file execution-history block for the chat system prompt.

    The workspace already keeps a trace corpus and an execution ledger
    (``reports/traces``, ``reports/history/executions.jsonl``); only
    implement/fix ever read them.  This method makes the same history
    visible to the conversational loop: the files *query* mentions are
    looked up with :func:`harnessfix.history.file_history` (the real
    matcher — a directory arg counts for its direct children) and the
    most important past events render as one compact block.

    Rebuilt every turn from the current workspace, same contract as
    :meth:`_habits_block`: empty string when nothing is relevant, so the
    prompt stays byte-identical to before; never raises — a broken
    ledger must not kill a chat turn.
    """
    try:
        return file_notes_block(query, getattr(agent, "_effective_ws_dir")())
    except Exception:
        logger.exception("File-history block unavailable:\n")
        return ""


def _language_block(agent: "Agent", user_input: str | None = None) -> str:
    """Per-turn reply-language reminder for the chat system prompt.

    The harness is English end to end; a non-English user message gets one
    short, prominent reminder naming the language (see
    :mod:`agent_core.language`).  Rebuilt every turn from *user_input* and
    cut at :data:`agent_core.language.LANGUAGE_MARKER` by the dynamic-block
    stripper, so exactly one copy exists per rebuild.  Empty string for
    English or undecidable turns: the prompt stays byte-identical to the
    baseline.  Never raises — a language heuristic must not kill a turn.
    """
    try:
        return language_block(user_input)
    except Exception:
        logger.exception("Language block unavailable:\n")
        return ""


def _semantic_memory_block(agent: "Agent", query: str | None = None) -> str:
    """Embedding/KG memory block for the chat system prompt.

    Builds a compact block from indexed memories (see
    :func:`agent_core.memory.semantic_memory_block`).  It is
    rebuilt every turn from the workspace ledger so a memory indexed or
    updated mid-session is advertised on the next turn.  Empty string when
    the workspace has no indexed memories — the prompt then stays
    byte-identical to before.  Never raises: a broken ``.semantic_memory``
    must not kill a chat turn (same rule as
    :meth:`_decision_constraints_block`).

    When *query* (the current user message) is known, the ledger entries
    are ranked with :func:`semantic_search_memories`
    (:meth:`MemoryStore.semantic_search`) and the top-5 most relevant ones
    are injected, prefixed with a ``QUERY:`` line.  When embeddings are
    unavailable the ranking returns ``[]`` and the block falls back to the
    unranked ledger order WITHOUT the query line (byte-identical to the
    old behaviour).
    """
    try:
        indexed_memories = load_semantic_memory(getattr(agent, "_effective_ws_dir")())
        if not indexed_memories:
            return ""
        goal = getattr(agent, "_original_goal", None) or None
        if query:
            # Semantic score per entry text, then a WEIGHTED ranking over it:
            # relevance alone ignores what the session was asked to do and how
            # important the line is.  ``rank_memories`` also falls back to
            # lexical overlap per entry, so the block keeps a sensible order
            # when embeddings are down (a raw cosine list would collapse to
            # ledger order — the pre-ranking behaviour).
            semantic_scores: dict[str, float] = {}
            try:
                ranked = semantic_search_memories(
                    indexed_memories,
                    query,
                    k=len(indexed_memories),
                    embedding_service=getattr(
                        agent, "_semantic_embedding_service", None
                    ),
                )
            except Exception:
                ranked = []
            for item in ranked or []:
                metadata = item.get("metadata") or {}
                text = str(metadata.get("text") or "").strip()
                score = item.get("similarity_score")
                if text and score is not None:
                    semantic_scores[text] = float(score)
            fused = rank_memories(
                indexed_memories,
                query,
                goal,
                semantic_scores=semantic_scores,
                k=5,
            )
            if fused:
                return semantic_memory_block(fused, query=query, k=5)
        # No query (or nothing ranked): still order by importance/recency so
        # the capped block shows the entries that matter, not the oldest five.
        return semantic_memory_block(
            rank_memories(indexed_memories, None, goal, k=5), k=5
        )
    except Exception:
        logger.exception("Semantic memory block unavailable:\n")
        return ""


def _knowledge_graph_block(agent: "Agent") -> str:
    """Knowledge-graph block for the chat system prompt.

    Two jobs, in one block:

    * **Content** — every stored entry is listed (``section/key: value``) so
      what the user recorded with ``kg add fact`` is visible to the model on
      every turn, not only on the REPL screen of the session that typed it.
    * **Use** — the block names the command that writes the graph and tells
      the model when to call it: record a file after reading it, record a
      durable fact learned from a prompt.

    The *use* half is emitted only while the graph has content. An empty
    graph gets no block at all, so a fresh workspace's system prompt stays
    byte-identical to before (the same contract as :func:`_habits_block` and
    :func:`_semantic_memory_block`).

    Capped at ``MAX_KG_BLOCK_CHARS``: the graph is a curated store, so a
    graph that outgrows the cap is truncated with a marker pointing at
    ``kg show``.  Never raises — a malformed entry must not kill a turn.
    """
    try:
        graph = getattr(agent, "_knowledge_graph", None)
        if not isinstance(graph, dict):
            return ""
        lines: list[str] = []
        for section in _KG_SECTIONS:
            entry = graph.get(section)
            items = entry if isinstance(entry, dict) else {}
            for key, value in items.items():
                rendered = value.get("value") if isinstance(value, dict) else value
                try:
                    text = rendered if isinstance(rendered, str) else json.dumps(
                        rendered, ensure_ascii=False
                    )
                except (TypeError, ValueError):
                    # One hand-edited / exotic entry must not drop the rest
                    # of the graph from the prompt — render it as text.
                    text = repr(rendered)
                lines.append(f"{section}/{key}: {_one_line(text)}")
        if not lines:
            return ""
        header = (
            KNOWLEDGE_GRAPH_MARKER
            + "\nRecorded with the REPL command "
            "`kg add <fact|file|tag|symbol> <key> [value]`; persisted across "
            "sessions and listed by `clear stats`.\n"
        )
        footer = (
            "\nUse `kg add` as you work, not at the end: after reading a file "
            "record it with `kg add file <path> <why it matters>`; when a prompt "
            "teaches something that stays true next session record it with "
            "`kg add fact <key> <value>`.\n"
        )
        # Two independent caps: at most MAX_KG_BLOCK_LINES entries, and at most
        # MAX_KG_BLOCK_CHARS rendered characters.  The char cap is enforced by
        # DROPPING WHOLE ENTRIES, never by slicing the assembled string: a
        # ``[:MAX_KG_BLOCK_CHARS]`` slice used to cut the last value mid-word
        # (``symbols/_save_memory: persistence.py (~336): per``) and, because
        # the footer sat before the slice, it also silently removed the
        # ``kg add`` steering and the ``kg show`` pointer exactly when the graph
        # was big enough to need them.
        kept = list(lines[:MAX_KG_BLOCK_LINES])
        total = len(lines)
        while True:
            body = "\n".join(kept)
            if total > len(kept):
                body += f"\n… {total - len(kept)} more — run 'kg show'"
            block = header + body + footer
            if len(block) <= MAX_KG_BLOCK_CHARS:
                return block
            if not kept:
                break
            kept.pop()
        # Pathological only: not even one entry fits beside the header (an entry
        # cap wider than the block cap).  Keep the header and the pointer, and
        # still never emit half a value.
        block = header + f"\n… {total} more — run 'kg show'"
        return block[:MAX_KG_BLOCK_CHARS] if len(block) > MAX_KG_BLOCK_CHARS else block
    except Exception:
        logger.exception("Knowledge graph block unavailable:\n")
        return ""


def _git_branch_label(root: str) -> str:
    """Branch name read straight from ``.git/HEAD`` (no subprocess).

    Reading the file keeps the per-turn prompt rebuild cheap; a subprocess per
    turn would cost far more than the block is worth.  Returns ``""`` when
    *root* is not a git working tree and ``"detached"`` for a detached HEAD.
    """
    head = os.path.join(root, ".git", "HEAD")
    try:
        if not os.path.isfile(head):
            return ""
        with open(head, encoding="utf-8", errors="replace") as fh:
            ref = fh.read().strip()
    except OSError:
        return ""
    if ref.startswith("ref:"):
        return ref.split("/", 2)[-1].strip() or "detached"
    return "detached"


def _workspace_identity_block(agent: "Agent", query: str | None = None) -> str:
    """Name the workspace in force and flag a request that names another one.

    ``_workspace_block`` below tells the model the root as a *path*, and says
    nothing at all when the root is Agent1's own checkout.  Neither the human
    nor the model can then connect an *alias* ("the Kanban board") to a
    directory, which is how a request about one repository gets executed in
    another one.

    This block closes that gap with at most three lines:

    * the alias naming the current root (``kanban (C:\\Dev\\Kanban)``),
    * the aliases that exist on this machine, so a name can be resolved,
    * a warning when *query* names a workspace other than the current root,
      including the ``workspace <path>`` escape hatch.

    Emitted ONLY when the root has an alias, the request names a different
    workspace, or the user has registered aliases of their own, so a plain
    single-repo turn keeps a byte-identical prompt.  The user-file case matters:
    an agent checkout such as ``C:\\Dev\\Agent1x`` is *not* named by a built-in
    alias, so without it ``workspace alias`` would save a name the model never
    sees.  Cut at :data:`agent_core.run_utils.WORKSPACE_IDENTITY_MARKER` by the
    dynamic block stripper, so a rebuild replaces the block.  Never raises:
    identity is a hint, and a broken alias file must not cost the user a turn.
    """
    try:
        ws = str(getattr(agent, "_effective_ws_dir")()).strip()
        if not ws:
            return ""
        text = query or str(getattr(agent, "_last_user_input", "") or "")

        name = workspace_name(ws)
        advice = mention_advice(text, ws) if text else ""

        others = []
        try:
            for alias, path in sorted(alias_table().items()):
                if os.path.isdir(path):
                    others.append(f"{alias}={path}")
        except Exception:
            logger.debug("Alias listing unavailable", exc_info=True)

        # A name the user registered must be announced even when the root in
        # force has no alias; otherwise a saved alias is invisible to the model.
        try:
            user_aliases = load_user_aliases()
        except Exception:
            logger.debug("User alias file unavailable", exc_info=True)
            user_aliases = {}

        if not name and not advice and not user_aliases:
            return ""

        lines = [WORKSPACE_IDENTITY_MARKER]
        if name:
            lines.append(f"Workspace alias: {name} ({os.path.abspath(ws)})")
        if others:
            lines.append("Known workspaces: " + ", ".join(others))
        if advice:
            lines.append(advice)
        return ("\n".join(lines) + "\n")[:MAX_WORKSPACE_BLOCK_CHARS]
    except Exception:
        logger.exception("Workspace identity block unavailable:\n")
        return ""


def _workspace_grants_block(agent: "Agent") -> str:
    """The workspaces the user has GRANTED for this session, in the prompt.

    Strict mode refuses any ``run`` command that reaches outside the working
    root, and the refusal carries the ``workspace grant <path>`` command the
    user has to type (Kanban card 879f7d80).  The grant itself then lives on
    disk — so without this block the model asks again for access the user has
    already given, and the human has no way to tell whether the earlier grant
    actually took effect.

    Emitted ONLY when a grant exists, so the ordinary prompt stays
    byte-identical.  Rebuilt every turn and cut at
    :data:`agent_core.run_utils.WORKSPACE_GRANTS_MARKER` by the dynamic block
    stripper, so granting twice replaces the line instead of appending a
    second one.  Never raises: a broken grant file must not cost a turn.
    """
    try:
        from agent_core import workspace_grant as wg

        grant_file = wg.grant_file_for(agent)
        if not grant_file:
            return ""
        lines = wg.summary_lines(grant_file)
        if not lines:
            return ""
        body = [
            WORKSPACE_GRANTS_MARKER,
            *lines,
            "Commands may act inside these roots without asking again. Do NOT "
            "re-request these; ask only when a NEW root is needed, and name the "
            "exact `workspace grant <path>` the user should run.",
        ]
        return ("\n".join(body) + "\n")[:MAX_WORKSPACE_BLOCK_CHARS]
    except Exception:
        logger.exception("Workspace grants block unavailable:\n")
        return ""


def _workspace_block(agent: "Agent") -> str:
    """The working root told to the model, in the system prompt.

    Before this block the LLM had no idea which directory it was working in:
    the human saw ``Workspace: ...`` in the banner, the model saw only tool
    results and had to infer the root from them — which is how edits and test
    runs end up aimed at the wrong repository.

    Emitted only when the effective root differs from
    :attr:`AgentCore.DEFAULT_WORKSPACE`, so the ordinary single-repo use keeps
    a byte-identical prompt (same contract as :func:`_habits_block`).  Rebuilt
    every turn and cut at :data:`agent_core.run_utils.WORKSPACE_MARKER` by the
    dynamic-block stripper, so switching the root replaces the block instead
    of appending a second one.  Never raises.
    """
    try:
        ws = str(getattr(agent, "_effective_ws_dir")()).strip()
        if not ws:
            return ""
        core_cls = getattr(_agent_mod(), "AgentCore", None)
        default = str(getattr(core_cls, "DEFAULT_WORKSPACE", ""))
        if default and os.path.normcase(os.path.abspath(ws)) == os.path.normcase(
            os.path.abspath(default)
        ):
            return ""
        root = os.path.abspath(ws)
        branch = _git_branch_label(root)
        lines = [
            WORKSPACE_MARKER,
            f"Absolute working root: {root}",
        ]
        if branch:
            lines.append(f"Repository: git, current branch: {branch}")
        else:
            lines.append("Repository: not a git working tree")
        lines.append(
            "All relative paths resolve against this root. Use an absolute "
            "path to touch anything outside it."
        )
        lines.append(
            "`workspace <path>` switches the root, `workspace reset` returns "
            "to the default. Wrote to the wrong repo? Check this path first."
        )
        return ("\n".join(lines) + "\n")[:MAX_WORKSPACE_BLOCK_CHARS]
    except Exception:
        logger.exception("Workspace block unavailable:\n")
        return ""


def _one_line(text: str) -> str:
    """Collapse a value to one prompt line (newlines, cap)."""
    collapsed = " ".join((text or "").split())
    return collapsed if len(collapsed) <= MAX_KG_ENTRY_CHARS else (
        collapsed[:MAX_KG_ENTRY_CHARS] + "…"
    )


def _ensure_original_goal(
    agent: "Agent", pending_user_input: str | None = None
) -> None:
    """Record the session's original request once, and only once.

    The goal is whatever the user asked FIRST: the first user message
    already in a restored history, or the input of the first turn of a
    fresh session (``pending_user_input`` — captured before the plan-mode
    note and skill hints are prepended to it).  Later prompts never replace
    it: the point is to pin what the session was *originally* about, which
    is exactly what chat-history compaction drops first.

    Cross-session exception: when the goal was RESTORED (agent_memory.json
    or the previous session's history, tracked by ``_goal_from_restore``)
    and the first live prompt of this session is topically unrelated to it
    (:meth:`_prompts_related` over the goal plus the recent user texts),
    the restored goal is REPLACED by the live prompt and the old
    conversation is suspended (:meth:`_suspend_history_for_new_task`).  A
    stale goal block otherwise steers every answer of the new session away
    from what the user is actually asking now.

    Capped at ``MAX_GOAL_CHARS`` so a first prompt that is itself a file
    dump cannot bloat the system prompt or ``agent_memory.json``.
    """
    if agent._original_goal:
        if agent._goal_from_restore and pending_user_input:
            agent._goal_from_restore = False
            if not getattr(agent, "_prompts_related")(
                pending_user_input,
                [agent._original_goal, *getattr(agent, "_recent_user_texts")()],
            ):
                agent._original_goal = pending_user_input[:MAX_GOAL_CHARS]
                getattr(agent, "_suspend_history_for_new_task")()
        return
    recovered = _recover_original_goal(agent._chat_history)
    if recovered is not None:
        source = recovered
        if recovered:
            agent._goal_from_restore = True
    elif pending_user_input:
        source = pending_user_input
    else:
        source = ""
    if source:
        agent._original_goal = source[:MAX_GOAL_CHARS]


def _recent_user_texts(agent: "Agent", limit: int = 10) -> list[str]:
    """The newest *limit* raw user texts from the current chat history.

    Steering wrappers (plan-mode note, skill hints) are stripped and
    compaction notes skipped, so the texts are comparable with a live
    prompt for the relevance check in :meth:`_ensure_original_goal`.
    """
    texts: list[str] = []
    for m in reversed(agent._chat_history):
        if m.get("role") != "user":
            continue
        content = m.get("content")
        if isinstance(content, str):
            text = content.strip()
        elif isinstance(content, list):
            text = " ".join(
                (
                    str(b.get("text") or "")
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                )
            ).strip()
        else:
            text = ""
        if text and (not _is_compaction_note(text)):
            texts.append(_strip_turn_wrappers(text))
        if len(texts) >= limit:
            break
    texts.reverse()
    return texts


def _prompts_related(
    agent: "Agent",
    new_prompt: str,
    prior_texts: list[str],
    threshold: float = _GOAL_RELATED_THRESHOLD,
) -> bool:
    """Whether *new_prompt* looks topically related to any prior text.

    Token-overlap heuristic over content words (:func:`_content_tokens`):
    a short prompt (<2 content tokens, e.g. "continue") is conservatively
    treated as related so a bare nudge can never evict the goal.
    """
    new_tokens = _content_tokens(new_prompt)
    if len(new_tokens) < 2:
        return True
    prior: set[str] = set()
    for text in prior_texts:
        prior |= _content_tokens(text or "")
    if not prior:
        return False
    overlap = new_tokens & prior
    return len(overlap) / len(new_tokens) >= threshold


def _suspend_history_for_new_task(agent: "Agent") -> None:
    """Archive a restored conversation whose goal just got replaced.

    The previous session's history belonged to a different task; keeping
    it inline would let old context steer (and contaminate) the new task.
    The body is archived in ``_prior_chat_history`` and — best-effort — on
    disk as ``chat_history_prior.json`` (path derived from the CURRENT
    ``CHAT_HISTORY_JSON_PATH`` so test monkeypatches are honoured), so
    nothing is lost.  Only the system message stays inline (rebuilt fresh
    by ``_refresh_system_message`` on the next turn).  Task-agnostic
    memory stores (files_read, semantic index, knowledge graph) are kept.
    """
    body = [dict(m) for m in agent._chat_history if m.get("role") != "system"]
    if not body:
        return
    system = [dict(m) for m in agent._chat_history if m.get("role") == "system"][:1]
    agent._prior_chat_history = body
    agent._chat_history = system
    agent._turn_start_index = len(agent._chat_history)
    prior_path = str(current_paths().prior_history_path)
    try:
        with open(prior_path, "w", encoding="utf-8") as f:
            json.dump(body, f, ensure_ascii=False, indent=2)
    except OSError:
        logger.debug(
            "Could not archive prior chat history to %s", prior_path, exc_info=True
        )


def _original_goal_block(agent: "Agent") -> str:
    """The pinned ORIGINAL TASK block for the chat system prompt.

    Rebuilt every turn from ``_original_goal`` (same contract as
    :meth:`_decision_constraints_block`); empty string when no goal is
    recorded, so the prompt stays byte-identical to before in that case.
    Never raises: a missing goal must not kill a chat turn.
    """
    try:
        return original_goal_block(agent._original_goal)
    except Exception:
        logger.exception("Original goal block unavailable:\n")
        return ""
