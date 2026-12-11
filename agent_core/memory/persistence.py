"""Memory persistence extracted from Agent (refactor step r06).

Chat-history and cross-session-memory load/save, plan-answer persistence,
memory stats, history clearing, and the LLM-experience ledger.  Each former
``Agent`` method is a plain module-level function taking the owning
:class:`Agent` instance as its first parameter.  The persisted-state paths
(``CHAT_HISTORY_JSON_PATH`` / ``AGENT_MEMORY_JSON_PATH``) are resolved
lazily from the ``agent`` module so test monkeypatches are honoured.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from agent_core.bootstrap import LOOP_NOTE_TAG_KEY
from agent_core.colors import yellow
from agent_core.history_compaction import _project_chat_history, _strip_image_blocks
from agent_core.json_utils import _read_json_quarantining
from agent_core.session.context import current_paths
from agent_core.suppress_log import _suppress_and_log

if TYPE_CHECKING:  # pragma: no cover - typing only
    from agent import Agent

logger = logging.getLogger(__name__)


def _agent_mod() -> Any:
    """The ``agent`` module, resolved lazily (agent.py imports this module)."""
    import agent as _agent_mod

    return _agent_mod


def _persist_plan_answer(agent: "Agent", plan_text: str) -> None:
    """Save a plan-mode final answer to ``.docs/<ts>/plan_proposed.md``.

    Plan-mode answers used to evaporate as terminal text; persisting them
    gives the user a durable artifact to hand to ``implement``/``fix``
    later (plan item D-#14).  Best-effort: a write failure must never
    lose the already-printed answer or crash the turn.
    """
    with _suppress_and_log("Could not persist plan-mode answer:\n"):
        from agent_core.commands.doc_paths import new_run_dir

        out = new_run_dir(agent.workspace) / "plan_proposed.md"
        out.write_text(
            f"# Proposed Plan\n\n_Generated in plan mode on "
            f"{datetime.now():%Y-%m-%d %H:%M}. Review before applying "
            f"— switch to build mode to implement._\n\n{plan_text}\n",
            encoding="utf-8",
        )
        print(yellow(f"\n  [plan] Saved to {out}"))


def memory_stats(agent: "Agent") -> dict[str, Any]:
    """Return summary of current memory state."""
    stale = getattr(agent, "check_stale_files")()
    kg = getattr(agent, "_knowledge_graph", {})
    return {
        "chat_history": len(agent._chat_history),
        "files_read": len(agent._files_read),
        "stale_files": len(stale),
        "history": len(agent._history),
        "working_memory": len(agent._working_memory),
        "semantic_index": len(agent._semantic_index),
        "knowledge_graph": len(kg),
        # Entries across sections: the unit users read in ``clear`` stats.
        "knowledge_graph_entries": sum(
            len(v) for v in kg.values() if isinstance(v, dict)
        ),
    }


def clear_history(agent: "Agent") -> None:
    """Clear all agent state."""
    agent._history = []
    agent._chat_history.clear()
    if hasattr(agent, "_conversation"):
        agent._conversation.clear()
    agent._turn_start_index = 0
    agent._turn_run_id = None
    agent._read_streak = 0
    agent._delegating = False
    agent._active_subagents.clear()
    agent._delegate_counter = 0
    agent._pending_effects = None
    agent._original_goal = ""
    agent._goal_from_restore = False
    agent._prior_chat_history = []
    agent._files_read.clear()
    agent._file_mtimes.clear()
    agent._knowledge_graph.clear()
    agent._kg_load_baseline = {}
    agent._working_memory.clear()
    agent._semantic_index.clear()
    paths = current_paths()
    try:
        os.remove(paths.chat_history_path)
        os.remove(paths.agent_memory_path)
    except OSError as e:
        logger.warning("Could not remove persisted state files: %s", e)
    try:
        os.remove(paths.prior_history_path)
    except OSError:
        pass
    try:
        agent._full_run_gate.reset()
    except Exception:
        logger.debug("full-run gate reset failed", exc_info=True)
    # Same ghost-state rule for the repeat guard: a cleared conversation may
    # re-verify anything it likes, so a record from the previous conversation
    # must not silence the first run of a command.
    try:
        agent._pytest_repeat_guard.reset()
    except Exception:
        logger.debug("pytest repeat guard reset failed", exc_info=True)


def _load_chat_history(agent: "Agent") -> list[dict[str, Any]]:
    """Load the persisted NLP conversation from the previous session.

    The persisted history holds a bounded multi-exchange window (see
    ``_project_chat_history``), so a fresh session continues the dialogue
    instead of forgetting it.  A corrupt file is quarantined (see
    :func:`_read_json_quarantining`) instead of being silently dropped.
    """
    data = _read_json_quarantining(current_paths().chat_history_path, "chat history")
    if not isinstance(data, list):
        return []
    messages = [
        m
        for m in data
        if isinstance(m, dict)
        and m.get("role") in ("system", "user", "assistant", "tool")
        and (LOOP_NOTE_TAG_KEY not in m)
    ]
    for m in messages:
        for tc in m.get("tool_calls", []):
            func = tc.get("function") or {}
            args_str = func.get("arguments", "{}")
            try:
                parsed = json.loads(args_str)
                if not isinstance(parsed, dict):
                    func["arguments"] = "{}"
            except (json.JSONDecodeError, TypeError):
                func["arguments"] = "{}"
    return _project_chat_history(
        _strip_image_blocks(messages), getattr(agent, "_original_goal", "")
    )


def _save_chat_history(agent: "Agent") -> None:
    """Persist the NLP conversation so the next session can continue it.

    Image blocks are stripped first (see :func:`_strip_image_blocks`) so a
    vision turn does not bloat the on-disk history with base64 blobs.

    The write is atomic: content goes to ``chat_history.json.tmp`` first
    and is then ``os.replace()``d into place, so a crash mid-write can
    never leave a half-written JSON that would be silently dropped on the
    next load.
    """
    payload = json.dumps(
        _project_chat_history(
            _strip_image_blocks(agent._chat_history), agent._original_goal
        ),
        ensure_ascii=False,
        indent=2,
    )
    chat_path = current_paths().chat_history_path
    tmp_path = chat_path + ".tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(payload)
        os.replace(tmp_path, chat_path)
    except OSError as e:
        logger.warning("Failed to save chat history: %s", e)


def _load_memory(agent: "Agent") -> None:
    """Load cross-session memory from the previous session.

    Restores files read, the semantic index, the knowledge graph, and
    working memory so a fresh session resumes with accumulated context
    instead of starting from zero.  A corrupt file is quarantined as
    ``agent_memory.json.bad-<timestamp>`` before falling back to the
    empty defaults, so the bytes stay inspectable instead of being
    clobbered by the next save.
    """
    data = _read_json_quarantining(current_paths().agent_memory_path, "agent memory")
    if not isinstance(data, dict):
        return
    files = data.get("files_read")
    if isinstance(files, list):
        agent._files_read = {str(p) for p in files}
    index = data.get("semantic_index")
    if isinstance(index, dict):
        agent._semantic_index = defaultdict(
            set, {k: set(v) for k, v in index.items() if isinstance(v, list)}
        )
    kg = data.get("knowledge_graph")
    if isinstance(kg, dict):
        agent._knowledge_graph = kg
        # The load-time baseline lets a later save tell "this session deleted
        # the entry" (it was here and the session saw it) from "someone wrote
        # it out of band" (it never appeared in this session at all), which is
        # what keeps a merge from resurrecting a deletion.
        agent._kg_load_baseline = copy.deepcopy(kg)
    wm = data.get("working_memory")
    if isinstance(wm, list):
        agent._working_memory = wm
    hist = data.get("history")
    if isinstance(hist, list):
        agent._history = hist
    goal = data.get("original_goal")
    if isinstance(goal, str):
        agent._original_goal = goal
        if goal:
            agent._goal_from_restore = True


def reload_kg(agent: "Agent") -> int:
    """Re-read only the ``knowledge_graph`` key from disk into this session.

    Used by ``kg reload`` so an out-of-band write (``scripts/seed_kg.py``)
    becomes visible to a live REPL without a session switch.  Other memory
    state (history, files read, working memory) is left untouched.  The load
    baseline is reset, so later merges treat the reloaded entries as seen.

    Returns the number of entries now held in the session's graph.
    """
    data = _read_json_quarantining(current_paths().agent_memory_path, "agent memory")
    kg = data.get("knowledge_graph") if isinstance(data, dict) else None
    if not isinstance(kg, dict):
        kg = {}
    agent._knowledge_graph = kg
    agent._kg_load_baseline = copy.deepcopy(kg)
    return sum(len(v) for v in kg.values() if isinstance(v, dict))


def _as_entries(section: Any) -> dict[str, Any]:
    """A graph section as a plain ``{key: entry}`` mapping (never ``None``)."""
    return section if isinstance(section, dict) else {}


def _kg_ts(entry: Any) -> datetime | None:
    """The ``ts`` stamp of one entry, or ``None`` when it has no usable one.

    ``kg add`` and ``scripts/seed_kg.py`` both write naive local ISO stamps
    (``datetime.now().isoformat(timespec="seconds")``), existing data may hold
    a trailing ``Z``, and hand-written entries carry no stamp at all.  All are
    normalised to an aware datetime so they can be compared instead of
    guessed at.
    """
    if not isinstance(entry, dict):
        return None
    raw = entry.get("ts")
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text[-1] in "Zz":
        text = text[:-1] + "+00:00"
    try:
        stamp = datetime.fromisoformat(text)
    except ValueError:
        return None
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)


def _merge_kg_section(
    live: dict[str, Any],
    baseline: dict[str, Any],
    persisted: dict[str, Any],
) -> dict[str, Any]:
    """Merge one section's entries from this session and from disk.

    * On both sides — the newer ``ts`` wins, so a stale session value cannot
      overwrite an entry another session updated after this one started.  An
      entry with no comparable stamp is left as the session holds it.
    * Only on disk and in ``baseline`` — the session loaded it and deleted it,
      so it stays deleted; a merge must never undo a deletion.  The load-time
      baseline is what distinguishes this from the next case.
    * Only on disk and not in ``baseline`` — written out of band after this
      session started, so it is kept.
    * Only in the session, in ``baseline``, and unchanged since the load — the
      session saw it and did not touch it, so the removal is someone else's
      decision (``scripts/seed_kg.py --prune``) and the entry is dropped.  The
      session therefore never resurrects an entry that was pruned underneath
      it.  A session edit bumps ``ts``, which keeps it, and an entry added
      after the load is not in ``baseline`` at all.
    """
    merged = dict(live)
    for key, disk_entry in persisted.items():
        if key in merged:
            live_ts, disk_ts = _kg_ts(merged[key]), _kg_ts(disk_entry)
            if live_ts is not None and disk_ts is not None and disk_ts > live_ts:
                merged[key] = disk_entry
            continue
        if key not in baseline:
            merged[key] = disk_entry
    for key in [k for k in merged if k not in persisted]:
        live_ts, base_ts = _kg_ts(merged[key]), _kg_ts(baseline.get(key))
        if key in baseline and live_ts is not None and live_ts == base_ts:
            del merged[key]  # unchanged since the load, absent on disk: pruned
    return merged


def _kg_snapshot(agent: "Agent", memory_path: str) -> Any:
    """The knowledge graph as it should be written to ``memory_path``.

    A live session rewrites the WHOLE ``knowledge_graph`` key from its own
    in-memory dict on every save, so a session that started before an
    out-of-band write (``scripts/seed_kg.py``, ``kg add`` in another session)
    would write back its stale view and silently discard those entries.  The
    snapshot is therefore merged with what is on disk, entry by entry — see
    :func:`_merge_kg_section` for the cases, which include a prune performed
    out of band (``scripts/seed_kg.py --force --prune``) staying pruned
    instead of being written back from this session's stale copy.  An empty
    in-memory graph
    keeps the on-disk graph wholesale and says so, because such a session
    holds no evidence about any entry.

    An intentional wipe does not rely on this path: ``clear_history`` deletes
    the memory file outright, so an empty graph on disk is always harmless to
    preserve.  Any read/parse failure falls back to the in-memory graph, which
    is the pre-existing behaviour.
    """
    graph = agent._knowledge_graph
    on_disk = _read_json_quarantining(memory_path, "agent memory")
    persisted = on_disk.get("knowledge_graph") if isinstance(on_disk, dict) else None
    if not isinstance(persisted, dict) or not persisted:
        return graph
    if not graph:
        print(
            yellow(
                "\n  [memory] in-memory knowledge graph is empty but "
                f"{memory_path} holds {len(persisted)} section(s) — "
                "keeping the on-disk graph instead of overwriting it "
                "with this session's stale view (run `session <name>` "
                "to reload the seeded graph)."
            )
        )
        return persisted
    baseline = agent._kg_load_baseline if isinstance(
        agent._kg_load_baseline, dict
    ) else {}
    merged: dict[str, Any] = {}
    for section in dict.fromkeys([*graph, *persisted]):
        live_sec = _as_entries(graph.get(section))
        base_sec = _as_entries(baseline.get(section))
        disk_sec = _as_entries(persisted.get(section))
        if not disk_sec:
            # A whole section went missing on disk: nothing left to merge
            # against.  An untouched copy is resumed only with the session's
            # own changes; writing back the loaded copy would resurrect a
            # section another process dropped on purpose.
            if live_sec and not (base_sec and live_sec == base_sec):
                merged[section] = live_sec
            continue
        if not live_sec and not base_sec:
            # The session never had this section, so the disk copy is the
            # only copy: nothing to merge against.
            merged[section] = disk_sec
            continue
        section_merged = _merge_kg_section(live_sec, base_sec, disk_sec)
        if section_merged:  # every entry was deleted here — stay deleted
            merged[section] = section_merged
    return merged


def _save_memory(agent: "Agent") -> None:
    """Persist cross-session memory so the next session resumes with it.

    Atomic like :meth:`_save_chat_history` (tmp file + ``os.replace``).
    """
    memory_path = current_paths().agent_memory_path
    data = {
        "files_read": sorted(agent._files_read),
        "semantic_index": {k: sorted(v) for k, v in agent._semantic_index.items()},
        "knowledge_graph": _kg_snapshot(agent, memory_path),
        "working_memory": agent._working_memory,
        "history": agent._history,
        "original_goal": agent._original_goal,
    }
    tmp_path = memory_path + ".tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, memory_path)
    except OSError:
        logger.warning("Failed to save agent memory:\n%s", traceback.format_exc())


def _record_llm_experience(
    agent: "Agent",
    action: str,
    outcome: float,
    context: dict[str, Any] | None = None,
    success: bool | None = None,
    decision_llm: str | None = None,
    decision_prompt: Any = None,
    run_id: str | None = None,
    latency_ms: float | None = None,
    token_usage: int | None = None,
) -> int | None:
    """Record an LLM decision/outcome into agent_memory.db (experiences).

    Mirrors the MCP ``record_experience`` schema so a direct write is
    reconcilable with the memory server's own inserts.  outcome must be in
    [0.0, 1.0]; success defaults to ``outcome >= 0.5``.

    This is harness-layer only (decision #014): it never alters model or
    prompt behavior — it only persists observability of decisions for the
    self-improvement loop.  It must NEVER raise: if agent_memory.db is
    absent, unwritable, or the table missing, we silently no-op so untraced
    / non-memory runs stay byte-identical (decisions #048/#049).

    Decision attribution (plan: memory-collection LLM attribution)
    -------------------------------------------------------------
    Every row is stamped with the LLM that *decided* it, so a later model
    swap can be measured against ground-truth memory outcomes:

    ``decision_llm``
        The deciding model.  Defaults to this agent's active model
        (:func:`agent_core.memory.attribution.resolve_decision_llm`), so
        the stamp cannot be forgotten by a call site.
    ``decision_prompt_hash``
        SHA-256 of the prompt/conversation behind the decision (canonical,
        tag-insensitive — see ``prompt_sha256``), or ``NULL`` when the
        caller passes no prompt.  Never a hash of the empty string, which
        would falsely claim "the empty prompt was the decision input".
    ``decision_timestamp``
        When the decision was taken (same instant as ``timestamp`` for a
        direct write).

    An attributed write also appends one ``llm_decisions`` provenance row
    (run_id, model, prompt hash, the new experience rowid, latency, token
    usage).  The invariant is exact: one ``llm_decisions`` row per
    experience whose ``decision_llm`` is non-NULL.

    Schema compatibility: the first five columns keep the MCP server's
    exact names/order/types; the three attribution columns are APPENDED
    and nullable.  The server reads with ``SELECT *`` and formats rows by
    column name, and both writers name their columns explicitly — so old
    rows read back ``NULL`` and the server is unaffected.  Additive DDL
    only: no row is ever rewritten, so MCP-authored tables are extended in
    place, never clobbered.
    """
    try:
        outcome = float(outcome)
        if not 0.0 <= outcome <= 1.0:
            return None
        if success is None:
            success = 1 if outcome >= 0.5 else 0
        ctx_str = json.dumps(context or {}, ensure_ascii=False, sort_keys=True)
        ts = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        import sqlite3
        from agent_core.memory.attribution import (
            ensure_attribution_schema,
            prompt_sha256,
            record_llm_decision,
            resolve_decision_llm,
        )

        if decision_llm is None:
            decision_llm = resolve_decision_llm(agent)
        prompt_hash = (
            prompt_sha256(decision_prompt) if decision_prompt is not None else None
        )
        db_path = current_paths().memory_db_path
        conn = sqlite3.connect(db_path, timeout=5.0)
        try:
            ensure_attribution_schema(conn)
            if decision_llm is None:
                cur = conn.execute(
                    "INSERT INTO experiences (timestamp, action, "
                    "outcome, context, success) VALUES (?, ?, ?, ?, ?)",
                    (ts, action, outcome, ctx_str, 1 if success else 0),
                )
                conn.commit()
                return int(cur.lastrowid)
            cur = conn.execute(
                "INSERT INTO experiences (timestamp, action, outcome, "
                "context, success, decision_llm, decision_prompt_hash, "
                "decision_timestamp) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    ts,
                    action,
                    outcome,
                    ctx_str,
                    1 if success else 0,
                    decision_llm,
                    prompt_hash,
                    ts,
                ),
            )
            rowid = int(cur.lastrowid)
            record_llm_decision(
                conn,
                run_id=run_id,
                model_name=decision_llm,
                prompt_sha256=prompt_hash,
                outcome_experience_id=rowid,
                latency_ms=latency_ms,
                token_usage=token_usage,
            )
            conn.commit()
            return rowid
        finally:
            conn.close()
    except Exception as exc:
        logger.debug("Could not record LLM experience (no-op): %s", exc)
        return None
