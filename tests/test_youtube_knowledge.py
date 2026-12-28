"""Regression tests for turning a YouTube transcript into retrievable memory.

The transcript pipeline could already produce text; nothing turned that text
into something the agent could use, so a 4,124-word transcript was unusable
(the whole point of the ``transcript`` command).

Pinned here:

1. video-id parsing covers the URL shapes YouTube serves and rejects junk;
2. extraction is bounded (never one line per sentence), keeps transcript order
   and respects the entry length cap so the writer never has to truncate;
3. entries carry the fields the ranking and the prompt block need
   (``kind``, ``importance``, ``video_id``, offset) and score ABOVE a plain
   ``note`` so a transcript line is preferred over chatter;
4. ingest deduplicates: the same video twice leaves the ledger the same size
   (re-ingest bumps ``use_count``, it does not append);
5. the cache round-trips and is keyed by video id, so a repeat call is free.
"""

from __future__ import annotations

import pytest

from agent_core import youtube_knowledge as yk
from agent_core.memory.scoring import importance_of
from agent_core.memory.types import MAX_ENTRY_CHARS, load_semantic_memory


@pytest.fixture()
def ledger(tmp_path, monkeypatch):
    """Redirect the live workspace ledger into ``tmp_path`` (conftest rule)."""
    from agent_core.memory import types as memory_types

    monkeypatch.setattr(
        memory_types, "_LEDGER_OVERRIDE", None, raising=False
    )
    return tmp_path


# ---------------------------------------------------------------------------
# 1. video id parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        "https://www.youtube.com/watch?v=SJmD7LmDd1E",
        "https://www.youtube.com/watch?v=SJmD7LmDd1E&t=42s",
        "https://youtu.be/SJmD7LmDd1E",
        "https://www.youtube.com/embed/SJmD7LmDd1E",
        "https://www.youtube.com/shorts/SJmD7LmDd1E",
        "https://www.youtube.com/live/SJmD7LmDd1E",
        "SJmD7LmDd1E",
    ],
)
def test_parse_video_id_accepts_every_url_shape(value: str) -> None:
    assert yk.parse_video_id(value) == "SJmD7LmDd1E"


@pytest.mark.parametrize("value", ["", "   ", "https://example.com/nope", "too-short"])
def test_parse_video_id_rejects_junk(value: str) -> None:
    """A silently empty id would poison the cache for every later lookup."""
    with pytest.raises(ValueError):
        yk.parse_video_id(value)


# ---------------------------------------------------------------------------
# 2. extraction: bounded, ordered, length-safe
# ---------------------------------------------------------------------------


_TRANSCRIPT = " ".join(
    f"Sentence number {i} explains a concrete mechanism in the pipeline."
    for i in range(60)
)


def test_extraction_is_bounded_not_one_line_per_sentence() -> None:
    """A long transcript must not evict the rest of the ledger."""
    entries = yk.transcript_entries(_TRANSCRIPT, "https://youtu.be/SJmD7LmDd1E")
    assert len(entries) == yk.MAX_ENTRIES_PER_VIDEO
    assert len(entries) < 60


def test_extraction_keeps_transcript_order() -> None:
    """The injected block should read as a summary, not a bag of sentences."""
    entries = yk.transcript_entries(_TRANSCRIPT, "https://youtu.be/SJmD7LmDd1E")
    offsets = [e["metadata"]["offset_words"] for e in entries]
    assert offsets == sorted(offsets)


def test_extraction_respects_the_entry_length_cap() -> None:
    """A line longer than the cap would be cut mid-word by the writer."""
    entries = yk.transcript_entries(_TRANSCRIPT, "https://youtu.be/SJmD7LmDd1E")
    for entry in entries:
        assert len(entry["metadata"]["text"]) <= MAX_ENTRY_CHARS


def test_entry_text_is_self_describing() -> None:
    """Once the line is in the prompt, the video and offset must be visible."""
    entries = yk.transcript_entries(_TRANSCRIPT, "https://youtu.be/SJmD7LmDd1E")
    text = entries[0]["metadata"]["text"]
    assert text.startswith("[yt:SJmD7LmDd1E @word ")
    assert "Sentence number" in text


def test_empty_transcript_produces_no_entries() -> None:
    assert yk.transcript_entries("   \n  ", "SJmD7LmDd1E") == []


def test_a_mega_sentence_is_split_on_word_boundaries() -> None:
    """Auto-captions often carry no punctuation: one "sentence" can be the video.

    Unsplitted, it was scored as a single blob and then hard-sliced at
    MAX_ENTRY_CHARS, so the stored memory ended mid-word.
    """
    no_punctuation = " ".join(
        f"word{i} explains the ranking mechanism" for i in range(400)
    )
    assert yk.split_sentences(no_punctuation) == [no_punctuation]
    chunks = yk.chunk_sentences([no_punctuation])
    assert len(chunks) > 1
    assert all(len(c.split()) <= yk.WORDS_PER_ENTRY for c in chunks)

    entries = yk.transcript_entries(no_punctuation, "SJmD7LmDd1E")
    for entry in entries:
        text = entry["metadata"]["text"]
        assert len(text) <= MAX_ENTRY_CHARS
        assert "word" in text
        # Nothing is cut mid-token: the line ends on a whole word or the
        # explicit ellipsis that marks a deliberate clip.
        body = text.split("] ", 1)[1]
        assert body.endswith("…") or body.rsplit(" ", 1)[-1].startswith("word")


def test_clip_uses_a_word_boundary_and_marks_the_cut() -> None:
    text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    clipped = yk._clip_to_cap(text, 30)
    assert len(clipped) <= 30
    assert clipped.endswith("…")
    assert clipped[:-1].endswith(("alpha", "beta", "gamma", "delta"))


# ---------------------------------------------------------------------------
# 3. metadata the ranking and the prompt block depend on
# ---------------------------------------------------------------------------


def test_entries_carry_ranking_metadata() -> None:
    entries = yk.transcript_entries(
        _TRANSCRIPT, "https://youtu.be/SJmD7LmDd1E", source="captions"
    )
    metadata = entries[0]["metadata"]
    assert metadata["kind"] == yk.TRANSCRIPT_KIND
    assert metadata["video_id"] == "SJmD7LmDd1E"
    assert metadata["source"] == "captions"
    assert metadata["url"].endswith("SJmD7LmDd1E")
    assert metadata["created_at"]


def test_transcript_importance_beats_a_plain_note() -> None:
    """Curated external knowledge must outrank incidental chatter."""
    from agent_core.memory.scoring import ENTRY_KIND_IMPORTANCE

    assert yk.TRANSCRIPT_IMPORTANCE > ENTRY_KIND_IMPORTANCE["note"]
    entry = yk.transcript_entries(_TRANSCRIPT, "SJmD7LmDd1E")[0]
    assert importance_of(entry) == yk.TRANSCRIPT_IMPORTANCE


def test_dense_sentences_survive_filler() -> None:
    """Filler-heavy speech must not displace a substantive sentence."""
    noisy = " ".join(["so um yeah okay well like"] * 30) + (
        " Retrieval ranking fuses relevance with recency and importance."
    )
    entries = yk.transcript_entries(noisy, "SJmD7LmDd1E", max_entries=1)
    assert "relevance" in entries[0]["metadata"]["text"]


# ---------------------------------------------------------------------------
# 4. ingest: dedupe and bounded ledger
# ---------------------------------------------------------------------------


def test_ingest_writes_entries_the_loader_reads_back(tmp_path, ledger) -> None:
    knowledge = yk.ingest_transcript(
        tmp_path, _TRANSCRIPT, "https://youtu.be/SJmD7LmDd1E"
    )
    assert knowledge.entries == yk.MAX_ENTRIES_PER_VIDEO
    assert knowledge.new_entries == yk.MAX_ENTRIES_PER_VIDEO
    assert knowledge.word_count == len(_TRANSCRIPT.split())
    stored = load_semantic_memory(tmp_path)
    assert len(stored) == yk.MAX_ENTRIES_PER_VIDEO


def test_re_ingesting_the_same_video_does_not_grow_the_ledger(tmp_path, ledger) -> None:
    """Consolidate must merge on the stable id, not append a duplicate."""
    yk.ingest_transcript(tmp_path, _TRANSCRIPT, "SJmD7LmDd1E")
    first = load_semantic_memory(tmp_path)
    second_knowledge = yk.ingest_transcript(tmp_path, _TRANSCRIPT, "SJmD7LmDd1E")
    second = load_semantic_memory(tmp_path)
    assert len(second) == len(first)
    assert second_knowledge.new_entries == 0
    # The re-ingest is recorded as a reuse of the same entries.
    assert any(
        int((e.get("metadata") or {}).get("use_count") or 0) > 1 for e in second
    )


def test_ingest_never_raises_on_a_broken_ledger(tmp_path, ledger) -> None:
    """Losing a memory must not lose the transcript the user paid to fetch."""
    (tmp_path / ".semantic_memory.json").write_text("{not json", encoding="utf-8")
    knowledge = yk.ingest_transcript(tmp_path, _TRANSCRIPT, "SJmD7LmDd1E")
    assert knowledge.word_count > 0


def test_entries_for_video_filters_the_ledger(tmp_path, ledger) -> None:
    yk.ingest_transcript(tmp_path, _TRANSCRIPT, "SJmD7LmDd1E")
    stored = load_semantic_memory(tmp_path)
    mine = yk.entries_for_video(stored, "SJmD7LmDd1E")
    other = yk.entries_for_video(stored, "AAAAAAAAAAA")
    assert len(mine) == yk.MAX_ENTRIES_PER_VIDEO
    assert other == []


def test_an_ingested_transcript_reaches_the_system_prompt_block(
    tmp_path, ledger, monkeypatch
) -> None:
    """The whole point: a transcript must be VISIBLE to the model, not just stored.

    Runs the real block builder (``_semantic_memory_block``) against the real
    ledger written by the real ingest — no simulation of either step.
    """
    from agent_core.prompts import context_blocks

    text = (
        "Retrieval augmented generation grounds answers in retrieved documents. "
        "Hybrid search fuses dense embeddings with lexical BM25 scores. "
        "Reranking with a cross encoder improves precision at the top. "
    ) * 5

    class _Agent:
        _original_goal = None

        def _effective_ws_dir(self):
            return str(tmp_path)

    yk.ingest_transcript(tmp_path, text, "https://youtu.be/SJmD7LmDd1E")
    block = context_blocks._semantic_memory_block(
        _Agent(), query="how does hybrid retrieval ranking work?"
    )
    assert "SJmD7LmDd1E" in block
    assert "BM25" in block or "cross encoder" in block
    # The marker is what the prompt stripper keys on, so it must be present.
    assert "SEMANTIC MEMORY" in block
    # The block is query-ranked, and the transcript lines outrank nothing but
    # they must survive the k=5 cap.
    assert "QUERY: how does hybrid retrieval ranking work?" in block


# ---------------------------------------------------------------------------
# 5. cache
# ---------------------------------------------------------------------------


def test_cache_path_is_keyed_by_video_id(tmp_path) -> None:
    a = yk.cached_transcript_path(tmp_path, "https://youtu.be/SJmD7LmDd1E")
    b = yk.cached_transcript_path(tmp_path, "https://www.youtube.com/watch?v=SJmD7LmDd1E")
    assert a == b
    assert a.name == "SJmD7LmDd1E.txt"
    assert a.parent.name == "youtube_transcript_out"


def test_cache_round_trips_and_is_free_on_repeat(tmp_path) -> None:
    assert yk.load_transcript_cache(tmp_path, "SJmD7LmDd1E") is None
    yk.save_transcript_cache(tmp_path, "SJmD7LmDd1E", _TRANSCRIPT)
    assert yk.load_transcript_cache(tmp_path, "SJmD7LmDd1E") == _TRANSCRIPT


def test_cache_read_never_raises_on_a_bad_id(tmp_path) -> None:
    assert yk.load_transcript_cache(tmp_path, "not a url") is None


# ---------------------------------------------------------------------------
# 6. the command is registered and grouped
# ---------------------------------------------------------------------------


def test_command_is_registered_and_grouped() -> None:
    from agent_core.cli import interactive
    from agent_core.commands.catalog import group_of

    registry = interactive._build_registry()
    assert "transcript" in registry.names()
    assert group_of("transcript") == "session"


def test_command_parses_flags_without_argparse() -> None:
    """A bad flag must print an error, not SystemExit the REPL."""
    from agent_core.commands.transcript_cmd import _parse_args

    positional, options, error = _parse_args(
        ["https://youtu.be/SJmD7LmDd1E", "--lang", "de", "--text"]
    )
    assert error is None
    assert positional == "https://youtu.be/SJmD7LmDd1E"
    assert options == {"lang": "de", "text": True}

    _p, _o, error = _parse_args(["x", "--bogus"])
    assert error and "--bogus" in error

    _p, _o, error = _parse_args(["x", "--lang"])
    assert error and "--lang" in error


class _FakeAgent:
    """Minimal stand-in: the command only needs a workspace and a KG writer."""

    def __init__(self, workspace) -> None:
        self.workspace = workspace
        self._knowledge_graph: dict = {}
        self.saved = 0

    def _effective_ws_dir(self):
        return str(self.workspace)

    def _save_memory(self) -> None:
        self.saved += 1


def test_command_fetches_once_then_uses_the_cache(
    tmp_path, ledger, monkeypatch, capsys
) -> None:
    """The second call must not pay for a download or a Whisper run again."""
    import asyncio

    from agent_core.commands import transcript_cmd
    from agent_core.commands.transcript_cmd import TranscriptCommand

    calls: list[str] = []

    def fake_fetch(url, options):
        calls.append(url)
        return _TRANSCRIPT, "captions", "en"

    monkeypatch.setattr(transcript_cmd, "_fetch", fake_fetch)
    monkeypatch.setattr(transcript_cmd, "_workspace", lambda agent: tmp_path)

    agent = _FakeAgent(tmp_path)
    command = TranscriptCommand()
    for _ in range(2):
        asyncio.run(
            command.execute(["https://youtu.be/SJmD7LmDd1E"], agent)
        )

    assert calls == ["https://youtu.be/SJmD7LmDd1E"], "the cache was not reused"
    out = capsys.readouterr().out
    assert "Using cached transcript" in out
    stored = load_semantic_memory(tmp_path)
    assert len(stored) == yk.MAX_ENTRIES_PER_VIDEO
    assert (tmp_path / "youtube_transcript_out" / "SJmD7LmDd1E.txt").is_file()
    # The knowledge graph got the ONE pointer fact and was persisted.
    facts = agent._knowledge_graph["facts"]
    assert yk.TRANSCRIPT_INDEX_KEY in facts
    assert "SJmD7LmDd1E" in facts[yk.TRANSCRIPT_INDEX_KEY]["value"]
    assert agent.saved >= 1


def test_command_no_index_caches_without_writing_memory(
    tmp_path, ledger, monkeypatch
) -> None:
    import asyncio

    from agent_core.commands import transcript_cmd
    from agent_core.commands.transcript_cmd import TranscriptCommand

    monkeypatch.setattr(
        transcript_cmd, "_fetch", lambda url, options: (_TRANSCRIPT, "captions", "en")
    )
    monkeypatch.setattr(transcript_cmd, "_workspace", lambda agent: tmp_path)

    asyncio.run(
        TranscriptCommand().execute(
            ["https://youtu.be/SJmD7LmDd1E", "--no-index"], _FakeAgent(tmp_path)
        )
    )
    assert load_semantic_memory(tmp_path) == []
    assert yk.load_transcript_cache(tmp_path, "SJmD7LmDd1E") == _TRANSCRIPT


def test_command_reports_a_fetch_failure_without_crashing(
    tmp_path, ledger, monkeypatch, capsys
) -> None:
    """A bad URL must print an error, not raise out of the REPL loop."""
    import asyncio

    from agent_core.commands import transcript_cmd
    from agent_core.commands.transcript_cmd import TranscriptCommand

    def boom(url, options):
        raise RuntimeError("yt-dlp failed: HTTP Error 403: Forbidden")

    monkeypatch.setattr(transcript_cmd, "_fetch", boom)
    monkeypatch.setattr(transcript_cmd, "_workspace", lambda agent: tmp_path)

    asyncio.run(
        TranscriptCommand().execute(
            ["https://youtu.be/SJmD7LmDd1E"], _FakeAgent(tmp_path)
        )
    )
    assert "403" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 7. the knowledge-graph cost of an ingest is bounded (one prompt line)
# ---------------------------------------------------------------------------


def _video(i: int) -> yk.VideoRef:
    return yk.VideoRef(
        video_id=f"VID{i:08d}", title=f"A fairly long video title number {i}"
    )


def test_index_line_is_the_id_plus_the_title() -> None:
    assert yk.index_line(yk.VideoRef("SJmD7LmDd1E", title="How  to\nMake Money")) == (
        "SJmD7LmDd1E How to Make Money"
    )
    # Untitled: the id alone (no trailing blank).
    assert yk.index_line(yk.VideoRef("SJmD7LmDd1E")) == "SJmD7LmDd1E"


def test_index_line_round_trips_through_parse_video_id() -> None:
    """The URL is reconstructible from the stored id, so it is not stored."""
    line = yk.index_line(_video(3))
    assert yk.parse_video_id(line.split(" ", 1)[0]) == "VID00000003"


def test_merge_index_stays_within_the_prompt_entry_cap() -> None:
    """Many ingests must never push the index past MAX_KG_ENTRY_CHARS."""
    from agent_core.run_utils import MAX_KG_ENTRY_CHARS

    merged = ""
    for i in range(40):
        merged = yk.merge_index(merged, yk.index_line(_video(i)), MAX_KG_ENTRY_CHARS)
        assert len(merged) <= MAX_KG_ENTRY_CHARS
    # The newest video survives, the oldest were evicted.
    assert "VID00000039" in merged
    assert "VID00000000" not in merged
    # Every surviving token is still a whole "id title" pair (no half entries).
    for token in merged.split("; "):
        assert yk.parse_video_id(token.split(" ", 1)[0])


def test_merge_index_replaces_instead_of_duplicating_a_video() -> None:
    merged = yk.merge_index("", yk.index_line(_video(1)), 200)
    again = yk.merge_index(merged, "VID00000001 A New Title", 200)
    assert again == "VID00000001 A New Title"
    assert again.count("VID00000001") == 1


def test_ingesting_many_videos_costs_one_graph_entry(tmp_path, ledger) -> None:
    """The regression: per-video facts used to evict curated KG steering."""
    agent = _FakeAgent(tmp_path)
    for i in range(12):
        yk.ingest_transcript(
            tmp_path,
            _TRANSCRIPT,
            f"https://www.youtube.com/watch?v=VID{i:08d}",
            agent=agent,
        )
    facts = agent._knowledge_graph["facts"]
    assert list(facts) == [yk.TRANSCRIPT_INDEX_KEY]
    value = facts[yk.TRANSCRIPT_INDEX_KEY]["value"]
    assert len(value) <= yk._kg_entry_cap()
    assert "VID00000011" in value


def test_the_index_never_grows_the_graph_past_the_prompt_line_cap(
    tmp_path, ledger
) -> None:
    """The KG block keeps the first MAX_KG_BLOCK_LINES entries, so the
    transcript index must be a constant one-line cost, not one line per video.
    """
    from agent_core.run_utils import MAX_KG_BLOCK_LINES

    agent = _FakeAgent(tmp_path)
    before = len(agent._knowledge_graph.get("facts", {}))
    for i in range(MAX_KG_BLOCK_LINES + 5):
        yk.ingest_transcript(
            tmp_path,
            _TRANSCRIPT,
            f"https://www.youtube.com/watch?v=VID{i:08d}",
            agent=agent,
        )
    assert len(agent._knowledge_graph["facts"]) - before == 1


def test_a_broken_graph_never_loses_the_ledger_write(tmp_path, ledger) -> None:
    """A graph that refuses the write is reported, not raised."""

    class Broken:
        """No ``_knowledge_graph`` attribute init: the read itself raises."""

        def __init__(self, workspace) -> None:
            self.workspace = workspace
            self.saved = 0

        @property
        def _knowledge_graph(self):
            raise RuntimeError("corrupt memory file")

        def _effective_ws_dir(self):
            return str(self.workspace)

        def _save_memory(self) -> None:
            self.saved += 1

    knowledge = yk.ingest_transcript(
        tmp_path,
        _TRANSCRIPT,
        "https://youtu.be/SJmD7LmDd1E",
        agent=Broken(tmp_path),
    )
    assert knowledge.entries > 0
    assert "knowledge-graph entry skipped" in knowledge.notes
    assert len(load_semantic_memory(tmp_path)) == yk.MAX_ENTRIES_PER_VIDEO
