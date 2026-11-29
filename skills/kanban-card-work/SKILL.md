---
name: kanban-card-work
description: Work a Kanban card by ID in Agent1 — resolve the card↔issue keys, read the full description (card body), check queue state, and close the loop back to the board
when_to_use: the user names a Kanban card id, card title, board column, or issue id that came from a Kanban card ("work on card 3f9a…", "what's the status of the card about X?", "why didn't my description show up?")
tags: [kanban, integration, bridge, queue]
---

# Kanban Card Work (Agent1 ↔ Kanban)

Use this whenever a request references a **Kanban card**. The two repos share
only files on disk; nothing is queried live. A card id is NOT an issue id, and
the description lives in a place the bridge does not copy verbatim. Read the
keys before touching code.

## The key map (memorize this)

| Key | Lives in | Travels as |
|---|---|---|
| Kanban **card id** (uuid4 hex, 32 chars) | `Kanban/data/board-<board>.json` | inbound `source_id`, and `locations: ["kanban:<card-id>"]` on the issue |
| Agent1 **issue id** (`iss-…`) | `Agent1/.issues.json` | outbound `source_id` |
| `.card_id_map.json` | `Kanban/data/` | cache of BOTH directions (card→issue and issue→card); it drifts and goes stale |
| `locations["kanban:<id>"]` | the issue record | the **durable** copy of the link; a hit here heals the map |
| frame id / frame_title | board file | column. Status is keyed by **title**, never by uuid |
| `seq.txt` / `offset.txt` | each queue dir | writer counter / reader cursor — separate files on purpose |

Resolution order used by the bridge (and by `kanban card <key>`):
`.card_id_map.json` → issue `locations` (heals the map) → active-board title match.
A card created directly on the board, never bridged, resolves to **nothing**:
its update/move/delete messages are quiet no-ops, permanently.

Status mapping:

```
Issues            → open          open        → open
Planned           → planned       planned     → planned
On-going          → in-progress   in-progress → in-progress
Quality & Assurance → reviewing   reviewing   → reviewing
Finished          → resolved      done        → resolved / wontfix
```

## Step 1 — resolve the key before doing anything

```
kanban card <card-id>            # REPL
python -m harnessfix.kanban_inspect card <card-id>
```

Accepts a card id, an issue id, a card title, or a unique title prefix. It
prints: which hop found the link, the ledger record, the board card (column +
status), the **composed description**, and any queued messages about that key.
If it resolves to nothing, say so — do not invent an issue.

## Step 2 — read the FULL description, not one field

The card body (`text`) is split into `evidence` / `suggested_approach` **only**
when the author used the `---` separator or `[component:]`/`[note:]`/`[status:]`
tags. A plain paragraph on the board has no tags, so a single field read shows
an empty issue and looks like "the description didn't move".

- `kanban card <id>` prints `description:` — card text plus every ledger field,
  de-duplicated. Use that as the card's content.
- For issues created before the bridge carried the body:
  `kanban sync-descriptions --dry-run`, review, then run it without the flag.
  It fills only EMPTY fields and never overwrites human text.

## Step 3 — check the queues when state looks stale

```
kanban status          # switches, board, map health, queue depths, dead letters
kanban queue           # unprocessed messages both ways, each resolved to an issue id
```

- Sync needs `KANBAN_SYNC_ENABLED=1` **and** the board's `sync.agent1` flag.
  Both are fail-closed: no flag, no sync.
- A message sitting in `queue-kanban-to-agent1` means Agent1 has not drained it
  (process not running, or retries climbing — `retry_count > 0`).
- Dead letters mean repeated failures; read the quarantined payload before
  re-applying anything by hand.

## Step 3b — when the board itself is full of noise

Cards whose title can never be human-written (exact placeholders like `x`,
`bench`, `high`, or pytest temp-path titles) are junk, usually injected by a
test run. Do not delete them by hand or by editing the board JSON:

```
kanban purge              # read-only preview: what would go, and why
kanban purge apply        # delete them (backs the board up first)
kanban purge undo         # put the last purge's backup back
kanban purge backups      # list available backups
```

`purge` writes only on `apply`, refuses while the Kanban app is listening,
refuses a file whose format would not round-trip, and refuses if a kept card
would lose its parent. It is blocked in plan mode.

## Step 3c — when "Work" does nothing at all

Two different causes. Tell them apart with the issue's evidence.

**Cause 1 — execution is switched off.** The card moves to `On-going` and stops
there. That means the claim succeeded (so sync works) but nothing ran the work:
`KANBAN_CARD_WORK_EXECUTE=1` was not set, so the op stayed a claim-and-report.
The issue evidence has no `[work]` line. Turn it on and restart Agent1:

```
KANBAN_SYNC_ENABLED=1
KANBAN_CARD_WORK_EXECUTE=1
```

When on, one agent turn runs per Work request on the live session's agent and
its answer is appended as `[work]` evidence on the issue. If the run failed, the
line says why (`[work] Agent1 could not finish the card: …`) — for example
"no live agent session is available", which means the queue was drained by a
process with no session (a scheduled drain), so start Agent1 with sync enabled.

**Cause 2 — the card was never bridged.** A card only reaches Agent1 through a
`card_create` message, which the board emits when the card is created **through
the API**. A card typed into the board JSON, restored from a backup, or made
before the sync was switched on has no issue behind it: no `kanban:<card_id>`
location and no `.card_id_map.json` entry. Every later message for it — update,
move, delete, **work** — resolves to nothing and is consumed as a quiet no-op.
The button reports success; nothing happens and there is no evidence line
because there is no issue to write it to.

`kanban card <id>` says so: the link resolves to no issue. Do not create the
issue by hand and do not force a retry — repair the link instead:

```
kanban backfill-links --dry-run    # which cards have no issue, and why skipped
kanban backfill-links              # create them, linked both ways
```

It replays the bridge's own CREATE path per card, so the link lands in both
places the bridge reads, and it is re-runnable (a linked card is skipped). It
also skips junk cards and cards sitting in a closed column — pass
`--apply-closed` to bridge those with the closed status instead of reopening
finished work. Blocked in plan mode.

## Verified facts (issue `iss-general-kanban_8e3dcc6f84384dce9e0dae34db13a324`)

- A ledger status of `resolved` does **not** imply the board card is `resolved`.
  The board only moves when the outbound `issue_resolve` message is applied by
  the Kanban side on its own poll. A card can stay `open` on the board while the
  issue is `resolved` in `.issues.json` — check `kanban card <id>` (column +
  status) before claiming closure.
- If the card is **deleted or unreachable** on the board, no further board-side
  action is possible from Agent1; report that and stop instead of retrying.
- `card_move: no matching issue for <id>` with `_process_card_move returned False`
  and a dead-letter after 3 retries is **not** the "never bridged" case. It
  means the card IS in `.card_id_map`/`locations` but the underlying issue is
  missing — a stale mapping. The never-bridged case is a quiet no-op.
- In `harnessfix/kanban_bridge.py`, `_lookup_issue_for` returns `None` for a
  never-bridged card; `_apply_card_update` (~572), `_apply_card_move` (~686)
  and `_apply_card_delete` (~740) then log "is not tracked by the bridge —
  nothing to apply" and return `True`. Only the mapped-but-missing case returns
  `False` + warning + retry. Do not "fix" a quiet no-op by forcing a retry.
- Regression guards for the above: `tests/test_kanban_card_move_errors.py`
  (8), `tests/test_kanban_bridge.py` (40), `tests/test_kanban_roundtrip.py`
  (10). Run all three before claiming the move path is healthy.
- The kanban fix note is committed in HEAD (`.issues.json`); `git status` may
  still show unrelated pending changes — verify what is actually staged before
  attributing work to a card.

## Step 4 — announce that work has begun, do the work, then close the loop

Status and column are **two registrations of one workflow state**. The status is
the only half Agent1 may write: the Kanban side derives the column from it
(`_sync_card_to_issue_status` → `ISSUE_TO_FRAME`). So a card does not move
because you work on it — it moves because a status transition reaches the board.

Report the transition first, or the card sits in its old column looking
untouched for the whole task:

```
kanban start <card-id> --note "picking this up"
```

It resolves the key like `kanban card`, sets the issue to `in-progress` (which
maps to the `On-going` column), persists the ledger, and lets the normal
outbound `issue_update` move the card on the board's next poll. Three rules it
enforces, matching the board's own guards:

- finished work is never reopened — `resolved`/`wontfix` is refused, not reset;
- a repeat call is harmless and sends nothing twice (a status echo is not a
  transition);
- a card with no linked issue reports that and writes nothing — repair the link
  with `kanban backfill-links` first, never invent an issue.

Blocked in plan mode. A failed status report never undoes a successful claim.

Then work the issue with the normal tools (`issue show`, `fix`, `implement`).
When it is done:

```
issue resolve <id> resolved --note "…"
kanban card <id>          # confirm what will travel back to the board
```

Resolving an issue enqueues `issue_resolve` outbound; the Kanban side applies it
on its own poll. Do not hand-edit queue files, `.card_id_map.json`, or the
board JSON — the queues are append-only ledgers with reader cursors, and a
manual edit desynchronises both sides.

## Never do this

- Treat a card id as an issue id (or vice versa) without resolving it.
- Conclude "the bridge is broken" from one empty field — read the composed
  description first.
- Edit queue JSONL, offsets, or the id map to "fix" a stuck message.
- Move status by writing the board file; statuses move through messages.
