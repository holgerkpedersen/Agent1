# Agent1 speed and time — brainstorm from transcript `GinnQYCPx5k`

Card: `762de3e31ede42a09c63552885c982bd` ("The End of AI's Memory Problem?
25GB Just Became 52MB").
Source: transcript cache `youtube_transcript_out/GinnQYCPx5k.txt`
(2775 words, captions).
Scope: ideas to make Agent1 faster. Every claim below is measured in this
workspace, not copied from the transcript.

## The transcript theme

Notes cost time when they must be **sent again** or **recomputed**, not when
they are stored. The transcript moves notes out of a fast tier into a slow tier
and pays a search to bring the right few back. Agent1 has the same shape: the
expensive part is the prompt that is re-sent on every tool-loop iteration, and
the state that is re-written on every turn.

## Measured baseline (this workspace)

| Cost | Value | Evidence |
|---|---|---|
| Tool schemas re-sent per LLM call | 31 tools, 23,943 chars, ~6k tokens | `agent_core/tool_schemas.py` (`NLP_TOOL_SCHEMAS`) |
| Schema tax over a 20-iteration turn | ~120k prompt tokens | 23,943 chars / 4 * 20 |
| System prompt per call | 9,377 chars, ~2.3k tokens | `agent_core/agent.py` (`_SYSTEM_PROMPT`) |
| System prompt rebuilt per turn | yes, with the user query | `agent.py:1271` (`_refresh_system_message`), called at `agent.py:1445` |
| Knowledge-graph block in the prompt | 5,005 chars (40 real entries) | prompt block built from `agent_memory.json` |
| Chat history written per turn | 34,833 bytes, full rewrite, `indent=2` | `turn_loop.py:770-771` -> `memory/persistence.py:160-186` |
| Perf history file | 44,739 bytes | `perf_history.json` |
| Turn timing recorded | **none** | `PerfTracker.record` is called only for REPL commands (`cli/interactive.py:631`, `commands/perf_cmd.py:58`) |
| Token usage available | already parsed per response | `llm/lmstudio.py:1100`, `llm/llama_provider.py:490` |
| Embedding calls | synchronous `urlopen` POST, 60 s timeout | `utils/module_similarity.py:378,407` |

## Where the time is NOT (measured, so the ranking is honest)

Local Python cost is not the bottleneck. Timed on this workspace:

| Operation | Measured |
|---|---|
| `agent_memory.json` load (6,680 chars) | 0.2 ms |
| `chat_history.json` load (21 entries) | 0.3 ms |
| chat history full serialize, `indent=2` | 0.15 ms per turn (39,581 chars) |
| chat history full serialize, compact | 0.08 ms per turn |
| `semantic_memory_block` over 243 ledger entries | 0.01 ms |

So proposal 1 (incremental history persistence) buys ~0.1 ms per turn: it is
correctness and scaling hygiene, NOT the speed fix. The real cost is prompt
prefill, which is why proposals 3 and 4 rank above it. Proposal 1 should be
done for the growing-transcript case (a 5 MB history would be ~10 ms per turn),
not to win time back today.

## Do not re-propose (already implemented)

- In-run context compaction: `_IN_LOOP_MAX_MESSAGES = 80`,
  `_IN_LOOP_CHAR_BUDGET = 250_000` (`agent_core/llm/in_loop_compaction.py`).
  It is bounded on purpose; leave it alone.
- Tool-schema size guard: `tests/test_tool_schema_budget.py` (11 passed).
- Command timing persistence: `PerfTracker` (`commands/perf_cmd.py:58`).
- Deadline window, forced final answer, stuck-loop breakers, claim-vs-evidence
  verification: see `docs/IMPROVEMENT_OPPORTUNITIES_HARNESS.md`.

## Proposals (priority order is in "Suggested order" below)

1. **Make chat-history persistence incremental.**
   Append new turns to JSONL and compact on a schedule. Drop `indent=2` on the
   hot path. Cost today is one full serialize + `os.replace` per turn, and it
   grows with the transcript.

2. **Record the turn, not only the command.**
   Add a `turn` record to `PerfTracker` with `elapsed_s`, `iterations`,
   `prompt_tokens`, `completion_tokens`. The provider already parses usage; the
   turn path just never reads it. Without this, proposals 3-5 cannot be proven.

3. **Split the prompt into a stable prefix and a volatile tail.**
   Keep instructions and tool schemas byte-stable for the whole session. Move
   the query-dependent block and the growing KG/semantic blocks to the end (or
   into the last user message). Today `_refresh_system_message(query)` puts
   query text at the head of the prefix, so the prefill cache is at risk on
   every turn that changes it. Any `kg add` also rewrites a 5,005-char block in
   the stable region.

   **Measured block order (`_refresh_system_message`, `agent.py:1313-1333`).**
   The prefix cache is ALREADY requested (`cache_prompt=True`,
   `llm/lmstudio.py:721`, `llm/llama_provider.py:335`), so the loss is not a
   missing flag — it is block ORDER. Cumulative offsets from the start of the
   system message:

   | # | Block | Chars | Cumulative | Stability |
   |---|---|---|---|---|
   | 1 | `_SYSTEM_PROMPT` base | 9,377 | 9,377 | stable |
   | 2 | `_decision_constraints_block` | 0 (no files read yet) | 9,377 | grows when the agent reads files |
   | 3 | `_skill_index_block` | 3,529 | 12,906 | stable per session |
   | 4 | `_habits_block` | 643 | **13,549** | stable per session |
   | 5 | `_knowledge_graph_block` | 5,005 | 18,554 | **mutates on every `kg add`** |
   | 6 | `_workspace_identity_block` | 165 | 18,719 | **query-dependent** (only non-empty when the query names another workspace, so it is intermittent) |
   | 7 | `_workspace_grants_block` | 0 | 18,719 | stable |
   | 8 | `_workspace_block` | 0 (Agent1 root) | 18,719 | stable |
   | 9 | `_semantic_memory_block` | 708 | ~19.4k | **query-dependent, per turn** |
   | 10 | `_file_history_block` | query-dependent | ~19.4k | **query-dependent, per turn** |
   | 11 | mode suffixes + `_language_block` | small | ~19.4k | stable per turn |

   The first block that changes mid-session is #5 at **char 13,549**. Every
   line after it must be re-prefilled, and the ~23,943 chars of tool schemas
   are appended after the whole message, so they are invalidated too. Fix:
   emit blocks 1-4 (and 7-8) first, keep the KG block after them, and put the
   per-query blocks (5, 6, 9, 10) at the tail. Cheapest version that needs no
   reordering: stop injecting the KG block into the system message at all and
   append it as a trailing system note once per turn.

4. **Cut the per-iteration schema tax.**
   Reference cost is iterations * fixed prompt. Options: send build-mode-only
   schemas only in build mode, shorten descriptions, add a lazy/deferred schema
   path for rarely used tools, and keep the count budget test green.

5. **Cache tool results inside one turn.**
   Repeated `list_files` / `read` / `search` on the same path in one turn is a
   re-read loop. A small per-turn cache removes both the tool time and the
   re-sent output.

6. **Bound the memory blocks by content, not only by count.**
   `types.py` caps the semantic block at 8 lines x 300 chars. Add a char budget
   for the KG block as well, newest-first, so the stable prefix stays stable.

7. **Never block the loop on embeddings.**
   `_EmbeddingBackend.embed` is synchronous with a 60 s timeout. Use a short
   timeout with the TF-IDF fallback, batch the corpus once per workspace (the
   `_CORPUS_CACHE` stamp already helps), and keep the fallback authoritative.

8. **Let the agent read its own timing data.**
   `perf_history.json` and the metrics bridge exist but are only shown in a
   dashboard. A `perf slowest` / `perf trend` view lets the agent ask "what got
   slower" and answer with data.

## Second pass — two costs the list above misses

Both measured after the first draft, on the same code.

9. **The Jev delivery check is a hidden per-turn LLM cost, and it sits INSIDE
the latency the user waits through.** `turn_loop.py:489-501` runs
`_jev_answer_delivered` whenever a turn finishes with `reason == "answer"` and
`tool_calls_made > 0`. It emits a `vote` engine
(`jev_engine.py:482`: `asyncio.gather` of `self.samples` calls) with
`_JEV_DELIVERY_SAMPLES = 3` (`turn_loop.py:65`), `_JEV_DELIVERY_TIMEOUT_S = 25.0`
(`turn_loop.py:64`), and the answer is only returned at `turn_loop.py:602`, after
the check. So every successful tool turn pays 3 extra small-model calls before
the user sees the answer. Fix: gate the check on a cheap heuristic first (empty
answer, dangling-narration markers, an unfulfilled "I will ..." promise) and
drop the vote to a single sample when the heuristic already passes. Keep 3
samples only for the forced-retry decision.

10. **The runner is blind to its own tool-loop token usage.**
`TurnLoopRunner` is constructed at `turn_loop.py:363-370` WITHOUT
`usage_provider`, while `llm/parallel.py:443` does pass it. With
`usage_provider=None`, `tool_loop.py:1190` (`get_last_metrics(self._usage_provider)`)
returns `None`, so `_run_prompt_tokens` / `_run_completion_tokens` stay 0 and the
`KIND_TOKEN_USAGE` event (`tool_loop.py:906-914`) is never emitted. The only
number that survives a turn is the LAST call's metrics
(`turn_loop.py:390` `get_last_metrics`, then `total_tokens` at the record site),
which is why the per-turn token figure under proposal 2 is not the sum over
iterations. Passing the provider to the runner is one keyword argument and is a
prerequisite for proving proposals 3, 4 and 5.

## Suggested order

(3) protect the prefix -> (4) cut the fixed tax -> (2) measure the turn ->
(1) fix the per-turn I/O.

Add proposal 10 to step (2): without `usage_provider` there is no per-iteration
token number to measure. Add proposal 9 to step (4): it is fixed cost charged on
every successful tool turn and it blocks the answer. Step 3 is the one that pays immediately: the cache is
already switched on and block ORDER is what defeats it. Steps 2-4 need no new
dependency and no Kanban bridge change. Each step needs one regression test.

Step 3 note: because `cache_prompt=True` is already sent, a test can assert the
block order directly (stable blocks 1-4 before the KG block) instead of needing
a live timing run.
