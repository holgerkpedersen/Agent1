"""Read-only Kanban ↔ Agent1 inspector — the key-resolution and queue view.

``kanban_bridge`` moves messages; this module *explains* them. It answers the
three questions the bridge itself never reports:

* **Which card is this issue, and which issue is this card?**  The link lives
  in two places (``.card_id_map.json`` as a cache, ``locations["kanban:<id>"]``
  on the ledger record as the durable copy) and the two drift.  ``resolve()``
  reports every hop it used, so a human can see *why* a card resolved the way
  it did — or why it resolved to nothing.
* **What is on the board right now?**  Frames (columns), their titles, and the
  cards in them, read straight from ``board-<id>.json``.
* **What is sitting in the queues, unprocessed?**  Both directions, with
  dead-letter counts.

It also fills the one real gap in the inbound mapping: a Kanban card's
``text`` (description) never reached an Agent1 issue, because the bridge reads
the description out of ``[component:]``/``[note:]``/``[status:]`` tags and a
plain description has none.  ``issue_view()`` composes the **full** view —
ledger fields plus the card's raw description and column — and
``sync_descriptions()`` writes that text into issues whose ledger fields are
empty, so ``kanban → agent1`` carries the description instead of dropping it.

Nothing here writes to a queue.  The mutations are explicit and opt-in:
:func:`sync_descriptions` and :func:`backfill_card_links`.

CLI::

    python -m harnessfix.kanban_inspect status
    python -m harnessfix.kanban_inspect card <card-id-or-issue-id> [--json]
    python -m harnessfix.kanban_inspect queue [--limit N]
    python -m harnessfix.kanban_inspect board [board-id]
    python -m harnessfix.kanban_inspect sync-descriptions [--dry-run]
    python -m harnessfix.kanban_inspect backfill-links [--dry-run] [--apply-closed]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

import logging

from . import kanban_bridge as kb
from . import kanban_junk
from . import issues as issue_store

logger = logging.getLogger(__name__)

# --- Kanban-side status table -------------------------------------------------
#
# The Kanban app validates card status against its own frozenset
# (``src/agent1/models.py:VALID_STATUSES``):
#     open, planned, in-progress, reviewing, done
# Agent1's ledger uses the same words except ``resolved`` for the terminal
# state.  The table below is the bridge's contract; it is asserted against the
# Kanban source by tests/test_kanban_status_contract.py so a rename on either
# side fails a test instead of silently dropping statuses.

#: Kanban card status → Agent1 issue status.
CARD_STATUS_TO_ISSUE: dict[str, str] = {
    "open": "open",
    "planned": "planned",
    "in-progress": "in-progress",
    "reviewing": "reviewing",
    "done": "resolved",
}

#: Agent1 issue status → Kanban card status (the inverse, for outbound reads).
ISSUE_STATUS_TO_CARD: dict[str, str] = {
    "open": "open",
    "planned": "planned",
    "in-progress": "in-progress",
    "reviewing": "reviewing",
    "resolved": "done",
    "wontfix": "done",
}

#: Kanban column title → Agent1 issue status.  Mirrors
#: ``kanban_bridge.FRAME_TO_STATUS``; asserted equal by the contract test.
COLUMN_TO_ISSUE: dict[str, str] = dict(kb.FRAME_TO_STATUS)


# --- key anatomy --------------------------------------------------------------


def key_anatomy() -> list[dict[str, str]]:
    """The keys that flow between the two repos, and what each one means.

    Hard-coded on purpose: this is documentation of a stable contract, and a
    test asserts every described path exists as a constant in the bridge.
    """
    return [
        {
            "key": "card id (source_id)",
            "where": "Kanban",
            "shape": "uuid4 hex, 32 chars",
            "meaning": "A card on a Kanban board. Travels as ``source_id`` in "
            "every inbound message and inside ``locations`` as "
            "``kanban:<card-id>``.",
        },
        {
            "key": "issue id",
            "where": "Agent1 (.issues.json)",
            "shape": "iss-<category>-<digest>, e.g. iss-9, iss-kanban-a1b2c3d4",
            "meaning": "An Agent1 work item. Travels as ``source_id`` in every "
            "outbound message (issue_create / issue_update / issue_resolve).",
        },
        {
            "key": ".card_id_map.json",
            "where": f"{kb.DATA_DIR}",
            "shape": "flat dict, BOTH directions: card→issue and issue→card",
            "meaning": "A CACHE of the link. Written by ``link_ids`` (both "
            "keys at once), read by ``resolve_id``. It drifts — stale keys "
            "outlive deleted cards — so it is never the only lookup.",
        },
        {
            "key": "locations: ['kanban:<card-id>']",
            "where": "Agent1 (.issues.json)",
            "shape": "list of strings on the issue record",
            "meaning": "The DURABLE copy of the link. Survives map loss; a hit "
            "here heals the map (see ``_lookup_issue_for``).",
        },
        {
            "key": "frame id / frame_title",
            "where": "Kanban board file",
            "shape": "uuid4 hex / human column title",
            "meaning": "A column. Status is keyed by TITLE, never by id — a "
            "uuid can't be looked up in FRAME_TO_STATUS, so ``card_move`` "
            "carries the title next to the id.",
        },
        {
            "key": "seq / offset",
            "where": "<queue>/seq.txt, <queue>/offset.txt",
            "shape": "integer counters",
            "meaning": "``seq.txt`` is the WRITER's counter; ``offset.txt`` is "
            "the READER's cursor. They are separate files on purpose: sharing "
            "them made each side overwrite the other's progress.",
        },
        {
            "key": "active.json → board-<id>.json",
            "where": f"{kb.DATA_DIR}",
            "shape": '{"active": "<catalog-id>"} / {"frames":[…], "sync":{…}}',
            "meaning": "Which board is live, and whether it opted in to "
            "agent1 sync (``sync.agent1``). Both sides read these; sync is "
            "fail-closed when they are missing.",
        },
    ]


# --- board reading ------------------------------------------------------------


def _map_issue_id(key: str) -> Optional[str]:
    """The id map's answer only — no board fallback, so it cannot recurse."""
    if not key:
        return None
    try:
        return kb.resolve_id(key, kb._load_id_map())
    except Exception as exc:  # noqa: BLE001 — inspection must never raise
        logger.warning("kanban_inspect: id map lookup failed for %s: %s", key, exc)
        return None


def _board_root() -> Path:
    return kb.DATA_DIR


def active_board_id() -> Optional[str]:
    """Catalog id of the board the Kanban app has open (``active.json``)."""
    try:
        data = json.loads((_board_root() / "active.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    active = data.get("active") if isinstance(data, dict) else None
    return active if isinstance(active, str) and active else None


def board_ids() -> list[str]:
    """Catalog board ids: the seed files in ``data/boards`` plus working copies."""
    root = _board_root()
    found: set[str] = set()
    for path in sorted((root / "boards").glob("*.json")):
        found.add(path.stem)
    for path in sorted(root.glob("board-*.json")):
        found.add(path.name[len("board-") : -len(".json")])
    return sorted(found)


def load_board(board_id: str) -> dict[str, Any]:
    """A board's working copy (``data/board-<id>.json``), or ``{}`` if absent."""
    try:
        data = json.loads(
            (_board_root() / f"board-{board_id}.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _all_board_card_ids() -> set[str]:
    """Every card id on **every** board in the catalog, not just the active one.

    ``.card_id_map.json`` is shared by all boards, so liveness must be judged
    against the whole catalog: a card sitting on a side board is alive even
    when the active board has never heard of it.
    """
    found: set[str] = set()
    for bid in board_ids():
        board = load_board(bid)
        cards = board.get("cards")
        if isinstance(cards, dict):
            for cid, card in cards.items():
                if isinstance(card, dict):
                    found.add(str(card.get("id") or cid))
        elif isinstance(cards, list):
            for card in cards:
                if isinstance(card, dict) and card.get("id"):
                    found.add(str(card["id"]))
    return found


def board_view(board_id: Optional[str] = None) -> dict[str, Any]:
    """Frames with their titles and cards — the shape a human reads a board in."""
    bid = board_id or active_board_id()
    board = load_board(bid) if bid else {}
    frames = [f for f in board.get("frames", []) if isinstance(f, dict)]
    cards = board.get("cards")
    card_map: dict[str, dict[str, Any]] = {}
    if isinstance(cards, dict):
        card_map = {k: v for k, v in cards.items() if isinstance(v, dict)}
    elif isinstance(cards, list):
        card_map = {
            c["id"]: c
            for c in cards
            if isinstance(c, dict) and isinstance(c.get("id"), str)
        }

    out_frames = []
    for frame in frames:
        ids = frame.get("card_ids")
        owned = (
            [card_map[cid] for cid in ids if cid in card_map]
            if isinstance(ids, list)
            else [c for c in card_map.values() if c.get("frame_id") == frame.get("id")]
        )
        out_frames.append(
            {
                "frame_id": frame.get("id", ""),
                "title": frame.get("title", ""),
                "issue_status": COLUMN_TO_ISSUE.get(frame.get("title", "")),
                "cards": [
                    {
                        "id": c.get("id", ""),
                        "title": c.get("title", ""),
                        "status": c.get("status", ""),
                        "text": c.get("text", ""),
                        # ``_map_issue_id`` only, NOT resolve(): resolve()
                        # falls back to a board title match, which calls
                        # board_view() again — an infinite loop.
                        "linked_issue": _map_issue_id(c.get("id", "")),
                    }
                    for c in owned
                ],
            }
        )

    return {
        "board_id": bid,
        "active_board_id": active_board_id(),
        "path": str(_board_root() / f"board-{bid}.json") if bid else "",
        "sync_enabled": bool((board.get("sync") or {}).get("agent1")),
        "frames": out_frames,
        "card_count": len(card_map),
    }


def _board_cards(board: dict[str, Any]) -> list[dict[str, Any]]:
    """Every card on a board view, whatever frame it sits in."""
    return [c for frame in board["frames"] for c in frame["cards"]]


def _card_id_prefix_matches(key: str) -> list[str]:
    """Full card ids on the active board that *key* is a prefix of.

    The board UI, the generated card listings and ``kanban board`` all show
    the first 8 characters of a uuid4 hex id, so a pasted id is a prefix far
    more often than not. Only hex-looking keys are considered, so a title like
    ``"ccli"`` can never be mistaken for an id.
    """
    needle = str(key).strip().lower()
    if not needle or any(ch not in "0123456789abcdef" for ch in needle):
        return []
    return sorted(
        {
            str(card.get("id", ""))
            for card in _board_cards(board_view())
            if str(card.get("id", "")).lower().startswith(needle)
        }
    )


def find_card(board: dict[str, Any], key: str) -> Optional[dict[str, Any]]:
    """A card from a board view by id, title (exact), or unique title prefix.

    Matching is case-insensitive on the title. The key that arrives here is
    what a human typed at a prompt — ``"refactor the queue reader"``, not a
    guid — and a capitalised card title must not be the reason a lookup fails.
    """
    cards = [c for frame in board["frames"] for c in frame["cards"]]
    for card in cards:
        if card.get("id") == key:
            return card
    needle = str(key).strip().lower()
    if not needle:
        return None
    exact = [c for c in cards if str(c.get("title", "")).strip().lower() == needle]
    if len(exact) == 1:
        return exact[0]
    prefix = [
        c
        for c in cards
        if str(c.get("title", "")).strip().lower().startswith(needle)
    ]
    if len(prefix) == 1:
        return prefix[0]
    return None


# --- key resolution -----------------------------------------------------------


def resolve(key: str) -> dict[str, Any]:
    """Resolve any bridge key to both sides, reporting every hop that was used.

    Accepts a Kanban card id, an Agent1 issue id, a card title, or a unique
    title prefix (the last three only for the active board — ids are what the
    queues carry).
    """
    report: dict[str, Any] = {
        "input": key,
        "kind": None,
        "card_id": None,
        "issue_id": None,
        "hops": [],
        "warnings": [],
    }
    if not key:
        report["warnings"].append("empty key")
        return report

    issues = issue_store.load_issues()
    id_map = kb._load_id_map()

    direct_issue = issue_store.find_by_id(issues, key)
    if direct_issue is not None:
        report["kind"] = "issue"
        report["issue_id"] = key
        mapped_card = kb.resolve_id(key, id_map)
        report["hops"].append(f"ledger record {key} exists")
        if mapped_card:
            report["card_id"] = mapped_card
            report["hops"].append(
                f".card_id_map.json: issue {key} → card {mapped_card}"
            )
        else:
            locs = [
                loc[len("kanban:") :]
                for loc in (direct_issue.get("locations") or [])
                if isinstance(loc, str) and loc.startswith("kanban:")
            ]
            if locs:
                report["card_id"] = locs[0]
                report["hops"].append(
                    f"issue locations → card {locs[0]} (no map entry — map is stale)"
                )
        return report

    mapped_issue = kb.resolve_id(key, id_map)
    if mapped_issue:
        report["kind"] = "card"
        report["card_id"] = key
        report["issue_id"] = mapped_issue
        report["hops"].append(f".card_id_map.json: card {key} → issue {mapped_issue}")
        if issue_store.find_by_id(issues, mapped_issue) is None:
            report["warnings"].append(
                f"map points at issue {mapped_issue}, which is NOT in .issues.json "
                "(broken link — inbound messages for this card will fail)"
            )
        return report

    recovered = kb._find_issue_by_card_location(issues, key)
    if recovered is not None:
        report["kind"] = "card"
        report["card_id"] = key
        report["issue_id"] = recovered["id"]
        report["hops"].append(
            f"ledger locations 'kanban:{key}' → issue {recovered['id']}"
        )
        report["warnings"].append(
            "the link was recovered from the ledger; .card_id_map.json has no "
            "entry for this card (run `issue`/bridge traffic to heal it)"
        )
        return report

    # A card id shown as its 8-character prefix (the board UI, `kanban board`
    # output and the generated card listings all truncate to 8) must resolve
    # like the full id. This runs *after* the ledger lookups above so a real
    # entry always wins over the heuristic, and ambiguity is reported, never
    # guessed.
    id_prefix_matches = _card_id_prefix_matches(key)
    if len(id_prefix_matches) > 1:
        report["kind"] = "card-prefix"
        report["warnings"].append(
            f"{key!r} matches {len(id_prefix_matches)} cards on the active board — "
            f"use more characters: {', '.join(id_prefix_matches)}"
        )
        return report
    if id_prefix_matches:
        full_id = id_prefix_matches[0]
        report["kind"] = "card"
        report["card_id"] = full_id
        report["hops"].append(
            f"card id prefix {key!r} → card {full_id} on the active board"
        )
        prefixed_issue = kb.resolve_id(full_id, id_map) or (
            kb._find_issue_by_card_location(issues, full_id) or {}
        ).get("id")
        if prefixed_issue:
            report["issue_id"] = prefixed_issue
            report["hops"].append(f"card {full_id} → issue {prefixed_issue}")
        else:
            report["warnings"].append(
                "the card is on the board but the bridge has never linked it to "
                "an issue — inbound update/move/delete messages for it are no-ops"
            )
        return report

    board = board_view()
    card = find_card(board, key)
    if card is not None:
        report["kind"] = "card"
        report["card_id"] = card["id"]
        report["card_title"] = card.get("title", "")
        report["hops"].append(f"active board title match for {key!r}")
        report["warnings"].append(
            "the card is on the board but the bridge has never linked it to an "
            "issue — inbound update/move/delete messages for it are no-ops"
        )
        return report

    report["warnings"].append(
        f"{key!r} is not a card id, an issue id, a linked card, or a card title "
        "on the active board"
    )
    return report


# --- combined views -----------------------------------------------------------


def _card_from_board(card_id: str) -> Optional[dict[str, Any]]:
    board = board_view()
    for frame in board["frames"]:
        for card in frame["cards"]:
            if card.get("id") == card_id:
                return {**card, "frame_title": frame.get("title", "")}
    return None


def issue_view(key: str) -> dict[str, Any]:
    """Everything known about one work item: ledger record + card + link + queues.

    The Kanban card's ``text`` is the description a human typed on the board.
    The bridge maps it to ``evidence``/``suggested_approach`` only when tagged;
    this view shows the raw text too, so nothing is hidden from the reader.
    """
    link = resolve(key)
    out: dict[str, Any] = {
        "link": link,
        "issue": None,
        "card": None,
        "queue": [],
        "work_log": [],
    }

    if link.get("issue_id"):
        issue = issue_store.find_by_id(issue_store.load_issues(), link["issue_id"])
        if issue is not None:
            out["issue"] = issue
            out["issue"]["column_status"] = COLUMN_TO_ISSUE.inverse.get(
                issue.get("status", ""), None
            ) if hasattr(COLUMN_TO_ISSUE, "inverse") else _card_status_for(issue)

    card_id = link.get("card_id")
    if card_id:
        card = _card_from_board(card_id)
        if card is not None:
            out["card"] = card
        else:
            link["warnings"].append(
                f"card {card_id} is linked but is not on the active board "
                "(deleted, or another board is active)"
            )
        out["work_log"] = work_log(card_id)

    for direction, queue_dir in (
        ("kanban→agent1", kb.QUEUE_KANBAN_TO_AGENT1),
        ("agent1→kanban", kb.QUEUE_AGENT1_TO_KANBAN),
    ):
        for msg in pending_messages(queue_dir):
            if msg.get("source_id") in (card_id, link.get("issue_id")):
                out["queue"].append({"direction": direction, "message": msg})
    return out


def work_log(card_id: str) -> list[dict[str, Any]]:
    """The chronological trail of work done on *card_id*, from the ledger.

    Each entry is a compact record — id, title, status, evidence, approach,
    timestamps — ordered oldest first, so ``kanban card <id>`` can answer
    "what did the Agent1 session do to this card?" without reading
    ``.issues.json`` by hand.  Empty when the card has no linked work.
    """
    if not card_id:
        return []
    records = issue_store.work_log_for_card(issue_store.load_issues(), card_id)
    out: list[dict[str, Any]] = []
    for it in records:
        out.append(
            {
                "issue_id": it.get("id"),
                "title": it.get("title"),
                "status": it.get("status"),
                "evidence": it.get("evidence") or "",
                "suggested_approach": it.get("suggested_approach") or "",
                "created_at": it.get("created_at"),
                "resolved_at": it.get("resolved_at"),
            }
        )
    return out


def _card_status_for(issue: dict[str, Any]) -> Optional[str]:
    return ISSUE_STATUS_TO_CARD.get(str(issue.get("status", "")))


def composed_description(issue: dict[str, Any], card: dict[str, Any] | None) -> str:
    """The full description of a work item: card text + every ledger field.

    This is the answer to "what does the card say?" — the bridge stores card
    ``text`` as ``evidence`` only when tagged, so reading one field is not
    enough.  Deduplicates lines that appear in both places.
    """
    parts: list[str] = []
    if card and card.get("text"):
        parts.append(str(card["text"]).strip())
    for label, field in (
        ("suggested approach", "suggested_approach"),
        ("evidence", "evidence"),
        ("decision ref", "decision_ref"),
    ):
        value = str(issue.get(field) or "").strip()
        if not value:
            continue
        for existing in list(parts):
            if value == existing:
                value = ""
                break
        if value:
            parts.append(f"{label}: {value}")
    return "\n".join(p for p in parts if p)


# --- queue inspection ---------------------------------------------------------


def pending_messages(queue_dir: Path, *, limit: int = 50) -> list[dict[str, Any]]:
    """Messages the reader of *queue_dir* has not consumed yet."""
    try:
        messages, _offset = kb.read_queue(Path(queue_dir))
    except Exception as exc:  # noqa: BLE001 — inspection must never raise
        logger.warning("kanban_inspect: cannot read %s: %s", queue_dir, exc)
        return []
    return messages[:limit]


def dead_letters(queue_dir: Path) -> list[dict[str, Any]]:
    """Quarantined messages for *queue_dir* (dead-letter directory)."""
    out: list[dict[str, Any]] = []
    try:
        dead_dir = kb._dead_letter_dir(Path(queue_dir))
    except Exception:  # noqa: BLE001
        return out
    if not dead_dir.exists():
        return out
    for path in sorted(dead_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                out.append({"unparsed_line": line, "file": str(path)})
    return out


def queue_status(limit: int = 10) -> dict[str, Any]:
    """Both queues: pending counts, unread messages, dead letters."""
    directions = (
        ("kanban→agent1", kb.QUEUE_KANBAN_TO_AGENT1),
        ("agent1→kanban", kb.QUEUE_AGENT1_TO_KANBAN),
    )
    out: dict[str, Any] = {"data_dir": str(kb.DATA_DIR), "queues": []}
    for name, queue_dir in directions:
        pending = pending_messages(queue_dir, limit=limit)
        dead = dead_letters(queue_dir)
        all_pending = pending_messages(queue_dir, limit=10_000)
        out["queues"].append(
            {
                "direction": name,
                "path": str(queue_dir),
                "pending": len(all_pending),
                "retries_pending": sum(
                    1 for m in all_pending if int(m.get("retry_count") or 0) > 0
                ),
                "messages": [
                    {
                        "seq": m.get("seq"),
                        "op": m.get("op"),
                        "source_id": m.get("source_id"),
                        "resolved_issue": resolve(str(m.get("source_id", "")))[
                            "issue_id"
                        ],
                        "retry_count": m.get("retry_count", 0),
                        "ts": m.get("ts"),
                    }
                    for m in pending
                ],
                "dead_letters": len(dead),
            }
        )
    return out


def map_status() -> dict[str, Any]:
    """Health of ``.card_id_map.json`` against the ledger and the board catalog."""
    id_map = kb._load_id_map()
    issues = issue_store.load_issues()
    issue_ids = {i.get("id") for i in issues}
    # The map is shared by all boards, so "stale" must mean gone from every
    # board — active-board-only liveness mislabels live side-board cards.
    live_cards = _all_board_card_ids()

    card_keys = [k for k in id_map if not str(k).startswith("iss-")]
    issue_keys = [k for k in id_map if str(k).startswith("iss-")]
    return {
        "path": str(kb.CARD_ID_MAP_PATH),
        "entries": len(id_map),
        "card_keys": len(card_keys),
        "issue_keys": len(issue_keys),
        "stale_card_keys": sum(1 for k in card_keys if k not in live_cards),
        "issue_keys_missing_from_ledger": sum(
            1 for k in issue_keys if k not in issue_ids
        ),
        "issues_linked_by_location_only": sum(
            1
            for i in issues
            if any(
                isinstance(loc, str) and loc.startswith("kanban:")
                for loc in (i.get("locations") or [])
            )
            and kb.resolve_id(str(i.get("id")), id_map) is None
        ),
    }


def junk_audit() -> dict[str, Any]:
    """Every place fixture junk can hide, reported read-only.

    A card whose title can never be human-written is only the *visible* symptom.
    The same fixture run also leaves behind:

    * **dead links** — ``.card_id_map.json`` entries whose card is on no board
      and whose issue is in no ledger (the indices are the junk that survives
      after the card itself is gone).  "No board" means **no** board, not just
      the active one: the map spans the whole catalog, so a card that lives on
      a side board is not dead junk.  A card key whose card is gone while its
      issue still lives is *not* counted here — it is reported separately as a
      broken link, because deleting the index would orphan a real issue; and
    * **dead-letter payloads** — queued messages that retried to exhaustion
      while still carrying the junk title/body.

    Purging the board cannot reach the last two, so they are reported here.
    """
    from harnessfix import kanban_purge

    board = board_view()
    junk_cards = [
        {
            "card_id": card["id"],
            "title": card.get("title", ""),
            "frame": frame.get("title", ""),
            "reason": reason,
        }
        for frame in board["frames"]
        for card in frame["cards"]
        for reason in [kanban_purge.classify_card(card)]
        if reason
    ]

    # Dead links: neither end of the mapping exists any more.
    id_map = kb._load_id_map()
    issue_ids = {i.get("id") for i in issue_store.load_issues()}
    # Cards across the WHOLE board catalog — the id map spans every board, so
    # judging liveness against the active board alone reports live links as
    # dead and invites a repair that would orphan the issue behind them.
    live_cards = _all_board_card_ids()
    dead_links = []
    broken_links = []
    for key, value in id_map.items():
        key, value = str(key), str(value)
        is_issue_key = key.startswith("iss-")
        # Which end is this key, and which is the value it points at?
        if is_issue_key:
            key_alive, other_alive = key in issue_ids, value in live_cards
        else:
            key_alive, other_alive = key in live_cards, value in issue_ids
        if key_alive and other_alive:
            continue  # healthy link — nothing to report
        entry = {
            "kind": "issue→card" if is_issue_key else "card→issue",
            "key": key,
            "value": value,
        }
        # Both ends gone = junk. One end alive = a link to repair, and deleting
        # it would orphan whichever end still exists.
        (dead_links if not key_alive and not other_alive else broken_links).append(
            entry
        )

    # Dead-letter payloads still carrying a junk title or out-of-repo location.
    dead_junk = []
    for direction, queue_dir in (
        ("kanban→agent1", kb.QUEUE_KANBAN_TO_AGENT1),
        ("agent1→kanban", kb.QUEUE_AGENT1_TO_KANBAN),
    ):
        for msg in dead_letters(queue_dir):
            payload = msg.get("payload") or {}
            reason = kanban_purge.classify_card(payload)
            if reason is None:
                reason = kanban_junk.classify_issue(payload)
            if reason:
                dead_junk.append(
                    {
                        "direction": direction,
                        "seq": msg.get("seq"),
                        "op": msg.get("op"),
                        "title": payload.get("title", ""),
                        "source_id": msg.get("source_id", ""),
                        "reason": reason,
                    }
                )

    return {
        "board_cards_checked": board["card_count"],
        "dead_links": dead_links,
        "broken_links": broken_links,
        "junk_cards": junk_cards,
        "dead_letter_junk": dead_junk,
        "totals": {
            "junk_cards": len(junk_cards),
            "dead_links": len(dead_links),
            "broken_links": len(broken_links),
            "dead_letter_junk": len(dead_junk),
        },
    }


# --- link repair --------------------------------------------------------------

#: Prefix the bridge writes onto a ledger ``locations`` entry for a card.
_KANBAN_LOCATION_PREFIX = "kanban:"


def _group_link_pairs(
    dead: list[dict[str, Any]], broken: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Fold the audit's one-sided entries back into card/issue *pairs*.

    ``junk_audit`` reports each direction separately (``card→issue`` and
    ``issue→card``), which is right for reading but wrong for repairing: a
    repair must drop BOTH directions or the map is left asymmetric, and an
    asymmetry is what recreates the bug one pass later.
    """
    pairs: dict[str, dict[str, Any]] = {}
    for kind, entries in (("dead", dead), ("broken", broken)):
        for entry in entries:
            key, value = str(entry["key"]), str(entry["value"])
            pair_id = "|".join(sorted((key, value)))
            pair = pairs.setdefault(
                pair_id,
                {
                    "kind": kind,
                    "keys": set(),
                    "card_ids": set(),
                    "issue_ids": set(),
                },
            )
            pair["keys"].update((key, value))
            for side in (key, value):
                bucket = (
                    "issue_ids" if side.startswith("iss-") else "card_ids"
                )
                pair[bucket].add(side)
    return list(pairs.values())


def repair_links(
    *, dry_run: bool = True, only: str = "all", prune_locations: bool = False
) -> dict[str, Any]:
    """Drop the id-map entries that can never resolve again.

    The companion to :func:`junk_audit`, which only *reports*.  Three kinds of
    broken state are repaired, and they need different treatment:

    * **broken link, issue alive** (44 in the live data) — the card is gone
      from every board but the issue is still open.  The map entry is a stale
      *cache*; the durable link is the issue's ``locations`` entry, so the map
      pair is dropped and the issue is untouched.  Deleting the issue instead
      would destroy real work, which is exactly what the old single "dead
      link" label invited.
    * **broken link, card alive, issue gone** — the mirror case.  The pair is
      dropped so the card reads as never-bridged, and ``backfill-links`` can
      give it a fresh issue.
    * **dead link** (12 in the live data) — both ends gone, so the pair is
      plain junk.

    **Only the map is touched by default.**  It is a cache; the ledger's
    ``kanban:<card>`` location is the durable copy the bridge heals the map
    *from* (``_find_issue_by_card_location``).  A card that is gone today can
    come back — an undo of ``kanban purge``, a restored board backup — and the
    location is what re-links it then.  Deleting it would leave
    ``backfill-links`` no record of the original pair and it would create a
    **duplicate** issue for a card that already has one.  So pruning ledger
    locations is opt-in via ``prune_locations``, for a caller who has decided
    the card is gone for good and wants to stop the full-ledger scan.

    **Safety**: this writes only when ``dry_run`` is false, and refuses even
    then if no live cards or no live issues are visible — an unreadable board
    or ledger makes *every* link look dead, and a repair on that reading would
    wipe the whole map.  Both ends alive is never touched.

    Returns counters plus one entry per pair.
    """
    if only not in ("all", "dead", "broken"):
        raise ValueError(f"only must be all/dead/broken, not {only!r}")

    audit = junk_audit()
    live_cards = _all_board_card_ids()
    issues = issue_store.load_issues()
    live_issues = {str(i.get("id")) for i in issues}

    refusal: Optional[str] = None
    if not live_cards:
        refusal = (
            "no live card is visible on any board — boards unreadable or "
            "absent; every link would look dead, so nothing is written"
        )
    elif not live_issues:
        refusal = (
            "no live issue is visible in the ledger — every link would look "
            "dead, so nothing is written"
        )

    mapping = kb._load_id_map()
    results: list[dict[str, Any]] = []
    dropped: list[str] = []
    doomed_keys: set[str] = set()
    pruned: list[dict[str, str]] = []
    issues_changed = False
    may_write = not dry_run and refusal is None

    for pair in _group_link_pairs(audit["dead_links"], audit["broken_links"]):
        kind = pair["kind"]
        entry: dict[str, Any] = {
            "kind": kind,
            "card_ids": sorted(pair["card_ids"]),
            "issue_ids": sorted(pair["issue_ids"]),
        }
        if only != "all" and kind != only:
            results.append({**entry, "action": "skipped", "reason": f"--only {only}"})
            continue

        surviving_issues = [i for i in pair["issue_ids"] if i in live_issues]
        surviving_cards = [c for c in pair["card_ids"] if c in live_cards]
        if surviving_issues and surviving_cards:
            results.append(
                {**entry, "action": "skipped", "reason": "both ends alive"}
            )
            continue

        if surviving_issues:
            action = "dropped-map-kept-issue"
            note = (
                "issue still open — the map entry was a stale cache; the "
                "ledger location stays"
            )
        elif surviving_cards:
            action = "dropped-map-unlinked-card"
            note = (
                "card still on a board — run `kanban backfill-links` to give "
                "it a fresh issue"
            )
        else:
            action = "dropped-map"
            note = "both ends gone — junk"

        if may_write:
            for key in sorted(pair["keys"]):
                if key in mapping:
                    del mapping[key]
                    dropped.append(key)

            # Prune ledger locations that name a card nobody can reach — opt-in
            # only: this is the durable link the map is healed FROM, so a card
            # that comes back (purge undo, restored backup) would otherwise be
            # backfilled as a duplicate issue.
            for issue in issues if prune_locations else []:
                if str(issue.get("id")) not in surviving_issues:
                    continue
                locations = issue.get("locations") or []
                kept = [
                    loc
                    for loc in locations
                    if not (
                        isinstance(loc, str)
                        and loc.startswith(_KANBAN_LOCATION_PREFIX)
                        and loc[len(_KANBAN_LOCATION_PREFIX):]
                        in pair["card_ids"]
                    )
                ]
                if len(kept) == len(locations):
                    continue
                pruned.extend(
                    {"issue_id": str(issue.get("id", "")), "location": loc}
                    for loc in locations
                    if loc not in kept
                )
                issue["locations"] = kept
                issues_changed = True

        results.append({**entry, "action": action, "note": note})
        doomed_keys.update(pair["keys"])

    if may_write:
        if dropped:
            kb._save_id_map(mapping)
        if issues_changed:
            issue_store.save_issues(issues)

    return {
        "dry_run": dry_run,
        "only": only,
        "prune_locations": prune_locations,
        "applied": may_write,
        "refused": refusal,
        "pairs": len(results),
        "dropped_map_keys": sorted(dropped),
        "would_drop_map_keys": sorted(k for k in doomed_keys if k in mapping),
        "pruned_locations": pruned,
        "totals": {
            "dropped": sum(
                1 for r in results if r["action"].startswith("dropped")
            ),
            "skipped": sum(1 for r in results if r["action"] == "skipped"),
        },
        "results": results,
    }


# --- description sync ---------------------------------------------------------


def sync_descriptions(*, dry_run: bool = False) -> list[dict[str, Any]]:
    """Copy the Kanban card description into issues that have none.

    The inbound bridge maps a card's ``text`` to ledger fields only through
    tags (``[component:]`` / ``[note:]`` / ``[status:]``), so a plain
    description written on the board never reaches the issue — the gap this
    closes.  Rules, in order:

    * an issue is only touched when it is linked to a card that is on the
      active board;
    * the card's raw ``text`` goes into ``suggested_approach`` when that field
      is empty (it is the "what to do" field), otherwise into ``evidence`` when
      that is empty;
    * an issue with BOTH fields filled is left alone — human text wins, and a
      re-run stays idempotent;
    * nothing is written when ``dry_run`` is set.

    Returns one entry per issue considered, with the action taken.
    """
    board = board_view()
    cards_by_id = {
        c["id"]: {**c, "frame_title": f.get("title", "")}
        for f in board["frames"]
        for c in f["cards"]
    }
    issues = issue_store.load_issues()
    results: list[dict[str, Any]] = []
    changed = 0

    for issue in issues:
        locations = [
            loc[len("kanban:") :]
            for loc in (issue.get("locations") or [])
            if isinstance(loc, str) and loc.startswith("kanban:")
        ]
        card_id = locations[0] if locations else kb.resolve_id(str(issue.get("id")))
        card = cards_by_id.get(card_id) if card_id else None
        if card is None:
            continue
        text = str(card.get("text") or "").strip()
        if not text:
            continue

        target: Optional[str] = None
        if not str(issue.get("suggested_approach") or "").strip():
            target = "suggested_approach"
        elif not str(issue.get("evidence") or "").strip():
            target = "evidence"
        if target is None:
            results.append(
                {"id": issue.get("id"), "action": "skipped", "reason": "fields full"}
            )
            continue
        if text in (
            str(issue.get("suggested_approach") or ""),
            str(issue.get("evidence") or ""),
        ):
            # Already carried — a second run must be a no-op, not a copy into
            # the next empty field.
            results.append(
                {
                    "id": issue.get("id"),
                    "action": "skipped",
                    "reason": "description already present",
                }
            )
            continue

        if not dry_run:
            issue[target] = text
        changed += 1
        results.append(
            {
                "id": issue.get("id"),
                "card_id": card_id,
                "action": "dry-run" if dry_run else "updated",
                "field": target,
                "chars": len(text),
            }
        )

    if changed and not dry_run:
        issue_store.save_issues(issues)
    return results


# --- link backfill ------------------------------------------------------------


def backfill_card_links(
    *,
    dry_run: bool = False,
    board_id: Optional[str] = None,
    apply_closed: bool = False,
) -> dict[str, Any]:
    """Create the missing issue for every card the bridge never linked.

    A card only reaches Agent1 through a ``card_create`` message, which the
    board emits when the card is created *through the API*.  A card typed into
    the board JSON, restored from a backup, or predating the sync sits on the
    board with no issue behind it: ``_apply_card_create`` never ran, so no
    ``kanban:<card_id>`` location and no id-map entry exist.  Every later
    message for such a card — update, move, delete and *work* — resolves to
    nothing and is consumed as a quiet no-op.  That is why the board's "Work"
    button reports success while nothing happens.

    This replays the bridge's own CREATE path for each unbridged card, so the
    issue is written by the same code that a real ``card_create`` would use and
    the link is recorded in both places the bridge reads.

    Rules, in order:

    * a card is skipped when the id map **or** the ledger's locations already
      link it — so a re-run is a no-op;
    * fixture junk is skipped (``kanban_purge.classify_card``) so a repair never
      turns a placeholder card into a real issue;
    * a card whose column means "closed" (``resolved``/``wontfix``) is skipped
      unless ``apply_closed``.  Importing a Finished card as a fresh *open*
      issue is worse than leaving it unlinked: the move that would have
      resolved it already happened, so it would sit open forever;
    * the issue status follows the card's column, so the backfill does not
      reopen work the board has already finished;
    * nothing is written when ``dry_run`` is set.

    Returns a summary plus one entry per unlinked card.
    """
    from harnessfix import kanban_purge  # lazy: avoids an import cycle

    bid = board_id or active_board_id()
    board = load_board(bid) if bid else {}
    raw_cards = board.get("cards")
    card_map: dict[str, dict[str, Any]] = {}
    if isinstance(raw_cards, dict):
        card_map = {k: v for k, v in raw_cards.items() if isinstance(v, dict)}
    elif isinstance(raw_cards, list):
        card_map = {
            c["id"]: c
            for c in raw_cards
            if isinstance(c, dict) and isinstance(c.get("id"), str)
        }
    frame_titles = {
        str(f.get("id", "")): str(f.get("title", ""))
        for f in board.get("frames", [])
        if isinstance(f, dict)
    }

    issues = issue_store.load_issues()
    results: list[dict[str, Any]] = []
    created = 0

    for card_id, card in card_map.items():
        frame_title = frame_titles.get(str(card.get("frame_id", "")), "")
        recovered = kb._find_issue_by_card_location(issues, card_id)
        if _map_issue_id(card_id) or (recovered or {}).get("id"):
            continue

        entry: dict[str, Any] = {
            "card_id": card_id,
            "title": str(card.get("title") or ""),
            "frame": frame_title,
        }

        junk = kanban_purge.classify_card(card)
        if junk:
            results.append({**entry, "action": "skipped", "reason": f"junk:{junk}"})
            continue
        if not entry["title"].strip():
            results.append({**entry, "action": "skipped", "reason": "no title"})
            continue

        column_status = COLUMN_TO_ISSUE.get(frame_title)
        if column_status in ("resolved", "wontfix") and not apply_closed:
            results.append(
                {
                    **entry,
                    "action": "skipped",
                    "reason": (
                        f"closed column ({frame_title}) — "
                        "pass --apply-closed to bridge it anyway"
                    ),
                }
            )
            continue

        if dry_run:
            results.append(
                {
                    **entry,
                    "action": "dry-run",
                    "status": column_status or "open",
                }
            )
            continue

        payload = {**card, "frame_title": frame_title}
        # A ``[status:...]`` tag would win over the column inside
        # ``card_to_issue_data`` and could reopen finished work.  For a NEW
        # record the column is the truth, so drop the tag.
        payload["tags"] = [
            t
            for t in (card.get("tags") or [])
            if not (isinstance(t, str) and t.startswith("[status:"))
        ]
        if not kb._apply_card_create(payload):
            results.append(
                {**entry, "action": "failed", "reason": "create returned False"}
            )
            continue

        created += 1
        issue_id = kb.resolve_id(card_id)
        if issue_id and column_status:
            issues = issue_store.load_issues()
            record = issue_store.find_by_id(issues, issue_id)
            if record is not None and record.get("status") != column_status:
                record["status"] = column_status
                if column_status in ("resolved", "wontfix"):
                    record["resolved_at"] = record.get("resolved_at") or (
                        issue_store._now()
                    )
                issue_store.save_issues(issues)
        results.append(
            {
                **entry,
                "action": "created",
                "issue_id": issue_id,
                "status": column_status or "open",
            }
        )

    return {
        "dry_run": dry_run,
        "board_id": bid,
        "apply_closed": apply_closed,
        "cards_on_board": len(card_map),
        "unlinked": len(results),
        "created": created,
        "would_create": sum(1 for r in results if r["action"] == "dry-run"),
        "skipped": sum(1 for r in results if r["action"] == "skipped"),
        "failed": sum(1 for r in results if r["action"] == "failed"),
        "results": results,
    }


# --- human summary ------------------------------------------------------------


def start_card_work(key: str, *, note: str = "") -> dict[str, Any]:
    """Report that work on *key* has begun, so the card's column follows.

    The agent-initiated half of the card's *double registration*.  An agent
    that has just picked up a card calls this instead of hand-editing a board
    file: it resolves the key exactly like ``kanban card`` does, applies the
    ``in-progress`` transition (``issue_store.start_work``), persists the
    ledger, and lets the normal outbound ``issue_update`` move the card when
    the Kanban reader applies it (the frame is derived there from the status
    through ``ISSUE_TO_FRAME`` — never written from this side).

    Returns a JSON-able report.  ``started`` is False, with a ``reason``, when
    the key resolves to no issue (never invent one) or when the transition was
    refused because the work is already finished.
    """
    report = resolve(key)
    issue_id = report.get("issue_id")
    out: dict[str, Any] = {
        "input": key,
        "card_id": report.get("card_id"),
        "issue_id": issue_id,
        "started": False,
        "reason": "",
        "warnings": list(report.get("warnings") or []),
    }
    if not issue_id:
        out["reason"] = (
            "no linked issue for this key — nothing to report "
            "(repair the link with `kanban backfill-links`)"
        )
        return out

    issues = issue_store.load_issues()
    ok, message = issue_store.start_work(issues, str(issue_id), note=note)
    if ok:
        issue_store.save_issues(issues)
    out["started"] = ok
    out["message"] = message
    if not ok:
        out["reason"] = message
    return out


def status_summary() -> dict[str, Any]:
    """One screen: config, board, map health, both queues."""
    return {
        "sync_enabled": kb.sync_enabled(),
        "active_board_allows_agent1": kb.active_board_allows_agent1(),
        "data_dir": str(kb.DATA_DIR),
        "active_board": active_board_id(),
        "boards": board_ids(),
        "inbound_processor_running": kb.inbound_processor_running(),
        "issues_total": len(issue_store.load_issues()),
        "map": map_status(),
        "queues": queue_status()["queues"],
    }


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m harnessfix.kanban_inspect",
        description="Read-only Kanban ↔ Agent1 inspector (keys, board, queues).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="sync config, board, map health, queue depths")

    p_start = sub.add_parser(
        "start",
        help="report that work has begun (status in-progress → moves the card)",
    )
    p_start.add_argument(
        "key", help="card id, issue id, or card title (prefix ok)"
    )
    p_start.add_argument(
        "--note", default="", help="appended to the issue's evidence trail"
    )

    p_card = sub.add_parser(
        "card", help="resolve a card/issue key and show both sides"
    )
    p_card.add_argument(
        "key", help="card id, issue id, or card title (prefix ok)"
    )
    p_card.add_argument(
        "--full", action="store_true", help="include the full ledger record"
    )

    p_queue = sub.add_parser("queue", help="pending messages in both directions")
    p_queue.add_argument("--limit", type=int, default=10)

    p_board = sub.add_parser("board", help="frames, titles and cards of a board")
    p_board.add_argument("board_id", nargs="?")

    sub.add_parser(
        "keys", help="explain every key that flows between the repos"
    )

    sub.add_parser(
        "junk",
        help=(
            "read-only audit: junk cards, dead links (both ends gone), "
            "broken links (one end alive), junk dead letters"
        ),
    )

    p_sync = sub.add_parser(
        "sync-descriptions", help="copy card descriptions into issues that have none"
    )
    p_sync.add_argument("--dry-run", action="store_true")

    p_backfill = sub.add_parser(
        "backfill-links",
        help="create the missing issue for cards the bridge never linked",
    )
    p_backfill.add_argument("--dry-run", action="store_true")
    p_backfill.add_argument("--board", dest="board_id", default=None)
    p_backfill.add_argument(
        "--apply-closed",
        action="store_true",
        help="also bridge cards sitting in a closed column (Finished)",
    )

    p_repair = sub.add_parser(
        "repair-links",
        help=(
            "drop dead/broken id-map links (dry-run by default; "
            "live issues are never touched)"
        ),
    )
    p_repair.add_argument(
        "--apply",
        action="store_true",
        help="actually write; without it this is a preview",
    )
    p_repair.add_argument(
        "--only",
        choices=("all", "dead", "broken"),
        default="all",
        help="restrict to one pile (default: all)",
    )
    p_repair.add_argument(
        "--prune-locations",
        action="store_true",
        help=(
            "also delete the ledger's kanban:<card> location — only when the "
            "card is gone for good, since it is what re-links a restored card"
        ),
    )

    args, rest = parser.parse_known_args(argv)

    if args.cmd == "status":
        _print(status_summary())
    elif args.cmd == "start":
        _print(start_card_work(args.key, note=args.note))
    elif args.cmd == "keys":
        _print(key_anatomy())
    elif args.cmd == "junk":
        _print(junk_audit())
    elif args.cmd == "card":
        view = issue_view(args.key)
        if not args.full and view.get("issue"):
            view["issue"] = {
                k: v
                for k, v in view["issue"].items()
                if k in ("id", "title", "status", "severity", "autonomy_level")
            }
        view["description"] = composed_description(
            view.get("issue") or {}, view.get("card")
        )
        _print(view)
    elif args.cmd == "queue":
        _print(queue_status(limit=args.limit))
    elif args.cmd == "board":
        _print(board_view(args.board_id))
    elif args.cmd == "sync-descriptions":
        results = sync_descriptions(dry_run=args.dry_run)
        _print(
            {
                "dry_run": args.dry_run,
                "updated": sum(1 for r in results if r["action"] not in ("skipped",)),
                "results": results,
            }
        )
    elif args.cmd == "repair-links":
        _print(
            repair_links(
                dry_run=not args.apply,
                only=args.only,
                prune_locations=args.prune_locations,
            )
        )
    elif args.cmd == "backfill-links":
        _print(
            backfill_card_links(
                dry_run=args.dry_run,
                board_id=args.board_id,
                apply_closed=args.apply_closed,
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
