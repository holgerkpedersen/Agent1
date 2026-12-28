"""Turn a YouTube transcript into knowledge Agent1 can retrieve and cite.

The transcript pipeline (:mod:`youtube_transcript`) already produces a single
``Transcript`` for a URL.  A transcript is far too long to put in a system
prompt — the reference video for this module transcribed to 4,124 words, ~26
kB — so the only way to "build smarter functionality" on top of it is to make
the agent aware of it the way it is aware of everything else: through the
ranked semantic ledger (``.semantic_memory.json``) and the knowledge graph.

Three facts drive the design:

* **No LLM calls.**  Everything here is regex, hashing and arithmetic, so
  ingesting an hour of video costs no VRAM and no round trip.  A summariser
  would put an LLM between the transcript and the memory, which is exactly the
  cost the memory store exists to avoid (same rule as
  :mod:`agent_core.memory.distill`).
* **Retrievable, not pasted.**  Entries are written with ``kind="transcript"``
  and an importance above the generic ``note`` weight, so
  :func:`agent_core.memory.scoring.rank_memories` promotes them for a prompt
  that overlaps their words.  The prompt block (``SEMANTIC MEMORY``) then cites
  the entry, and the entry carries the timestamp so the agent can point at the
  moment in the video.
* **Bounded cost per ingest.**  A 4,124-word transcript yields at most
  :data:`MAX_ENTRIES_PER_VIDEO` ledger lines: writing one line per sentence
  would evict the rest of the ledger within a single ingest
  (:data:`agent_core.memory.types.MAX_ENTRIES` is 500).

The ledger and the KG are written through their existing public writers
(:func:`agent_core.memory.save_semantic_memory`,
:func:`agent_core.memory.distill.consolidate`), so re-ingesting the same video
bumps ``use_count`` instead of appending a duplicate.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from .memory.distill import consolidate
from .memory.types import MAX_ENTRY_CHARS, load_semantic_memory, save_semantic_memory

logger = logging.getLogger(__name__)

__all__ = [
    "TranscriptKnowledge",
    "VideoRef",
    "TRANSCRIPT_INDEX_KEY",
    "index_line",
    "merge_index",
    "parse_video_id",
    "split_sentences",
    "chunk_sentences",
    "extract_entries",
    "ingest_transcript",
    "transcript_entries",
    "cached_transcript_path",
    "save_transcript_cache",
    "load_transcript_cache",
    "MAX_ENTRIES_PER_VIDEO",
]

#: Ledger lines written per video.  Eight lines is enough to cover the opening
#: claim, the argument and the closing takeaway of a typical 10-20 minute talk
#: while keeping one ingest at ~1.6% of the 500-entry ledger.
MAX_ENTRIES_PER_VIDEO = 8

#: Words per ledger line.  :data:`agent_core.memory.types.MAX_ENTRY_CHARS` is
#: 300 chars; ~45 words of English sits just under it, so the line is a real
#: sentence cluster rather than an ellipsis of one.
WORDS_PER_ENTRY = 45

#: Importance stamped on a transcript entry.  Below ``decision`` (0.9) and
#: ``error`` (0.85), above ``note``/``file`` (0.5): a transcript line is
#: curated external knowledge, so it should outrank incidental chatter but
#: never a decision this session made.
TRANSCRIPT_IMPORTANCE = 0.7

#: Entry ``kind``.  Kept distinct from ``note`` so ``rank_memories`` and a
#: future ``memory``-style listing can treat transcript lines as one class.
TRANSCRIPT_KIND = "transcript"

#: The one knowledge-graph fact that points at every indexed video.  One
#: entry for the whole collection, never one entry per video: the prompt
#: block renders at most :data:`agent_core.run_utils.MAX_KG_BLOCK_LINES`
#: entries and drops the tail, so per-video facts would silently evict the
#: curated ``symbols/*`` steering once ~40 videos were ingested.
TRANSCRIPT_INDEX_KEY = "transcript_index"

#: The 11 characters every YouTube video id is built from.
_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")

#: Where a video id sits inside the URL shapes YouTube actually serves:
#: ``watch?v=``, ``youtu.be/<id>``, ``/embed/<id>``, ``/shorts/<id>``,
#: ``/live/<id>`` and the ``/v/<id>`` player form.
_URL_ID_RE = re.compile(
    r"(?:v=|/embed/|/shorts/|/live/|youtu\.be/|/v/)([A-Za-z0-9_-]{11})"
)

#: Sentence end: terminal punctuation, optionally followed by a closing quote
#: or bracket, then whitespace.  Deliberately simple — captions rarely contain
#: real abbreviations, and over-splitting only costs a slightly shorter line.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])[\"')\]]*\s+")

#: Filler words dropped before scoring a sentence's information content.  A
#: line that is mostly these ("so, um, yeah, exactly") is speech noise and must
#: not displace a line that states something.
_FILLER = frozenset(
    "a an the and or but so if then than that this these those it its is are "
    "was were be been being am do does did doing have has had having i you he "
    "she they we me him her them us my your his their our of to in on at for "
    "with from by as about into over after before up down out off again more "
    "most very just too also not no yes yeah ok okay uh um hmm like well".split()
)


@dataclass(frozen=True)
class VideoRef:
    """A YouTube video identified by its 11-character id.

    ``title`` is best-effort: the pipeline does not return one (it would cost
    an extra yt-dlp call), so it is ``None`` unless the caller passes it.  The
    id is what makes the cache key stable, so it is required.
    """

    video_id: str
    url: str = ""
    title: str | None = None


@dataclass(frozen=True)
class TranscriptKnowledge:
    """What one ingest produced, for the command to report back.

    ``entries`` is the number of ledger lines written, ``new_entries`` the
    number that were not already stored, ``sections`` the knowledge-graph keys
    added (empty when the graph was not touched).
    """

    video: VideoRef
    source: str
    language: str | None
    word_count: int
    entries: int = 0
    new_entries: int = 0
    sections: tuple[str, ...] = ()
    notes: tuple[str, ...] = field(default=())


def parse_video_id(url_or_id: str) -> str:
    """Extract the 11-character video id from a URL or a bare id.

    Accepts every YouTube URL shape that carries the id in the path or query,
    plus a bare id.  Raises :class:`ValueError` when no id can be found — a
    silent empty string would poison the cache for every later lookup.
    """
    text = str(url_or_id or "").strip()
    if not text:
        raise ValueError("a YouTube URL or 11-character video id is required")
    if _VIDEO_ID_RE.match(text):
        return text
    match = _URL_ID_RE.search(text)
    if match:
        return match.group(1)
    raise ValueError(f"cannot find a YouTube video id in {text!r}")


def split_sentences(text: str) -> list[str]:
    """Split transcript *text* into sentences, keeping the punctuation."""
    clean = " ".join(str(text or "").split())
    if not clean:
        return []
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(clean) if part.strip()]


def chunk_sentences(
    sentences: Sequence[str], *, max_words: int = WORDS_PER_ENTRY
) -> list[str]:
    """Group *sentences* into chunks of at most *max_words* words.

    A sentence longer than *max_words* (auto-captions do not always punctuate,
    so one "sentence" can be minutes of speech) is split on word boundaries
    into *max_words*-sized pieces.  Scoring and the entry length cap both work
    per chunk, so an unsplit mega-sentence would be scored as one blob and then
    cut mid-word on write — the worst of both.
    """
    chunks: list[str] = []
    current: list[str] = []
    count = 0
    for sentence in sentences:
        words = sentence.split()
        if len(words) > max_words:
            # Flush what is buffered, then emit this sentence in whole-word
            # windows so no chunk ever exceeds the budget.
            if current:
                chunks.append(" ".join(current))
                current, count = [], 0
            for start in range(0, len(words), max_words):
                chunks.append(" ".join(words[start : start + max_words]))
            continue
        if current and count + len(words) > max_words:
            chunks.append(" ".join(current))
            current, count = [sentence], len(words)
            continue
        current.append(sentence)
        count += len(words)
    if current:
        chunks.append(" ".join(current))
    return chunks


def _clip_to_cap(text: str, cap: int) -> str:
    """Shorten *text* to *cap* chars on a WORD boundary, with an ellipsis.

    The writer (:func:`agent_core.memory.types.save_semantic_memory`) would
    otherwise hard-slice at ``MAX_ENTRY_CHARS`` and leave a memory that ends
    mid-word.
    """
    if len(text) <= cap:
        return text
    cut = text[: cap - 1]
    space = cut.rfind(" ")
    if space > cap // 2:  # only use the boundary if it does not gut the line
        cut = cut[:space]
    return cut.rstrip() + "…"


def _content_words(text: str) -> list[str]:
    """The words of *text* that carry meaning (filler removed)."""
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'’\-]*", str(text or ""))
    return [w for w in words if w.lower() not in _FILLER]


def _score_chunk(chunk: str) -> float:
    """Information density of a chunk in ``[0, 1]``.

    Content-word share is the whole signal: a chunk dense in nouns and verbs
    survives, a chunk of connective speech does not.  Deliberately cheap —
    the alternative (an LLM or an embedder per chunk) is the cost this module
    exists to avoid.
    """
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'’\-]*", str(chunk or ""))
    if not words:
        return 0.0
    return len(_content_words(chunk)) / len(words)


def _chunk_starts(chunks: Sequence[str]) -> list[int]:
    """Rough word offset of each chunk (for the ``@word N`` citation marker)."""
    offsets: list[int] = []
    running = 0
    for chunk in chunks:
        offsets.append(running)
        running += len(chunk.split())
    return offsets


def extract_entries(
    text: str,
    video: VideoRef,
    *,
    source: str = "captions",
    max_entries: int = MAX_ENTRIES_PER_VIDEO,
) -> list[dict[str, Any]]:
    """Build the ledger entries for one transcript, best lines first.

    The transcript is chunked, scored by information density, and the top
    *max_entries* chunks are emitted **in transcript order** so the injected
    block reads as a summary of the talk rather than a bag of sentences.  Each
    entry's text is prefixed with the video reference so a line is
    self-describing once it leaves the ledger context.

    Returns ``[{"metadata": {...}}, ...]`` — the shape
    :func:`agent_core.memory.save_semantic_memory` reads.
    """
    sentences = split_sentences(text)
    if not sentences:
        return []
    chunks = chunk_sentences(sentences)
    offsets = _chunk_starts(chunks)
    ranked = sorted(
        range(len(chunks)),
        key=lambda i: (_score_chunk(chunks[i]), len(chunks[i])),
        reverse=True,
    )
    keep = sorted(ranked[: max(0, max_entries)])
    label = video.title or video.video_id
    now = datetime.now().isoformat(timespec="seconds")
    entries: list[dict[str, Any]] = []
    for index in keep:
        body = chunks[index]
        # The reference prefix costs ~30 chars; reserving it here keeps the
        # final text inside MAX_ENTRY_CHARS instead of relying on the writer's
        # silent truncation, which would cut the sentence mid-word.
        prefix = f"[yt:{video.video_id} @word {offsets[index]}] "
        if len(prefix) >= MAX_ENTRY_CHARS:  # pragma: no cover - cap < prefix
            continue
        text_line = prefix + _clip_to_cap(body, MAX_ENTRY_CHARS - len(prefix))
        entries.append(
            {
                "metadata": {
                    "text": text_line,
                    "kind": TRANSCRIPT_KIND,
                    "importance": TRANSCRIPT_IMPORTANCE,
                    "created_at": now,
                    "source": source,
                    "video_id": video.video_id,
                    "video_title": label,
                    "url": video.url or f"https://www.youtube.com/watch?v={video.video_id}",
                    "offset_words": offsets[index],
                }
            }
        )
    return entries


def transcript_entries(
    text: str,
    url: str,
    *,
    source: str = "captions",
    title: str | None = None,
    max_entries: int = MAX_ENTRIES_PER_VIDEO,
) -> list[dict[str, Any]]:
    """Convenience wrapper: :func:`extract_entries` from a URL string."""
    video = VideoRef(video_id=parse_video_id(url), url=url, title=title)
    return extract_entries(text, video, source=source, max_entries=max_entries)


def ingest_transcript(
    workspace: str | Path,
    text: str,
    url: str,
    *,
    source: str = "captions",
    language: str | None = None,
    title: str | None = None,
    max_entries: int = MAX_ENTRIES_PER_VIDEO,
    agent: Any | None = None,
) -> TranscriptKnowledge:
    """Write one transcript into the workspace ledger (and KG when given).

    The ledger write goes through :func:`agent_core.memory.distill.consolidate`,
    so re-ingesting the same video merges on the stable entry id instead of
    appending duplicates, and the ledger stays inside
    :data:`agent_core.memory.types.MAX_ENTRIES`.

    *agent*, when provided, also receives one knowledge-graph fact —
    ``facts/``:data:`TRANSCRIPT_INDEX_KEY` — listing every indexed video id on
    a single capped line, so the session's own memory file carries the pointer
    even if the ledger is later cleared.  It is deliberately ONE entry for the
    whole collection, not one per video: the prompt renders at most
    ``MAX_KG_BLOCK_LINES`` graph entries and drops the tail, so per-video
    facts would evict the curated steering entries.

    Never raises: a failed write is reported through the returned
    :class:`TranscriptKnowledge` notes, because losing a memory must not lose
    the transcript the user already paid to download.
    """
    video = VideoRef(video_id=parse_video_id(url), url=url, title=title)
    words = len(text.split())
    notes: list[str] = []
    try:
        incoming = extract_entries(
            text, video, source=source, max_entries=max_entries
        )
        if not incoming:
            return TranscriptKnowledge(
                video=video,
                source=source,
                language=language,
                word_count=words,
                notes=("transcript held no sentences to store",),
            )
        existing = load_semantic_memory(workspace)
        merged = consolidate(existing, incoming)
        written = save_semantic_memory(workspace, merged)
        if written is None:
            notes.append("could not write the semantic-memory ledger")
        added = len(merged) - len(existing)
    except Exception:  # noqa: BLE001 - remembering must never fail the ingest
        logger.exception("transcript ingest unavailable:\n")
        incoming, added = [], 0
        notes.append("transcript knowledge could not be stored")

    sections = _record_in_graph(agent, video, source, language, words, notes)
    return TranscriptKnowledge(
        video=video,
        source=source,
        language=language,
        word_count=words,
        entries=len(incoming),
        new_entries=max(0, added),
        sections=sections,
        notes=tuple(notes),
    )


def _kg_entry_cap() -> int:
    """The per-entry prompt cap, read lazily from the prompt builder.

    Imported inside the function because ``run_utils`` pulls in the LLM
    provider layer, which must stay off the transcript import path.
    """
    try:
        from agent_core.run_utils import MAX_KG_ENTRY_CHARS

        return int(MAX_KG_ENTRY_CHARS)
    except Exception:  # pragma: no cover - fall back to the documented value
        return 200


def index_line(video: VideoRef) -> str:
    """One compact index token for *video*: ``<id> <title>``.

    The URL is deliberately not stored: every YouTube URL shape is
    reconstructible from the 11-character id by :func:`parse_video_id`, so
    spending ~45 chars on it would only shorten the list of videos the index
    can remember.
    """
    title = " ".join(str(video.title or "").split())
    return f"{video.video_id} {title}".strip() if title else video.video_id


def merge_index(existing: str, line: str, limit: int) -> str:
    """Merge *line* into the "; "-separated *existing* index within *limit*.

    The video id is the identity: re-ingesting a video replaces its own token
    instead of appending a duplicate, and the oldest tokens are dropped first,
    so the index can never push its own prompt line over the entry cap.
    """
    tokens = [t for t in (existing or "").split("; ") if t.strip()]
    head = line.split(" ", 1)[0]
    tokens = [t for t in tokens if t.split(" ", 1)[0] != head]
    tokens.append(line)
    while len(tokens) > 1 and len("; ".join(tokens)) > limit:
        tokens.pop(0)
    merged = "; ".join(tokens)
    return merged if len(merged) <= limit else merged[: max(0, limit - 1)] + "…"


def _record_in_graph(
    agent: Any,
    video: VideoRef,
    source: str,
    language: str | None,
    word_count: int,
    notes: list[str],
) -> tuple[str, ...]:
    """Record the video in the agent's knowledge graph (``()`` when unused).

    Uses :func:`agent_core.commands.kg_cmd.add_entry` — the same writer the
    ``kg`` command uses — so the graph shown by ``kg show`` and the graph the
    prompt renders can never disagree about shape.

    One entry, not one per video: the knowledge-graph block renders at most
    :data:`agent_core.run_utils.MAX_KG_BLOCK_LINES` entries and drops the tail,
    so a per-video fact would evict curated ``symbols/*`` steering after ~40
    videos.  ``facts/transcript_index`` holds every video id in a single
    capped line instead; the transcript lines themselves live in the semantic
    ledger and are reachable with ``transcript show <id>``.
    """
    if agent is None:
        return ()
    try:
        from agent_core.commands.kg_cmd import add_entry

        cap = _kg_entry_cap()
        graph = getattr(agent, "_knowledge_graph", None)
        facts = graph.get("facts") if isinstance(graph, dict) else None
        current = facts.get(TRANSCRIPT_INDEX_KEY) if isinstance(facts, dict) else None
        existing = current.get("value") if isinstance(current, dict) else current
        add_entry(
            agent,
            "fact",
            TRANSCRIPT_INDEX_KEY,
            merge_index(
                existing if isinstance(existing, str) else "",
                index_line(video),
                cap,
            ),
        )
        sections = ["facts"]
        save = getattr(agent, "_save_memory", None)
        if callable(save):
            save()
        return tuple(sections)
    except Exception:  # noqa: BLE001 - the ledger write already succeeded
        logger.debug("transcript KG entry skipped", exc_info=True)
        notes.append("knowledge-graph entry skipped")
        return ()


def cached_transcript_path(workspace: str | Path, url_or_id: str) -> Path:
    """The cache file for one video: ``<workspace>/youtube_transcript_out/<id>.txt``.

    The directory matches the CLI default so a transcript already downloaded
    with ``python -m youtube_transcript`` is found, not re-fetched.
    """
    video_id = parse_video_id(url_or_id)
    return Path(workspace) / "youtube_transcript_out" / f"{video_id}.txt"


def load_transcript_cache(workspace: str | Path, url_or_id: str) -> str | None:
    """Cached transcript text for the video, or ``None`` (never raises)."""
    try:
        path = cached_transcript_path(workspace, url_or_id)
        return path.read_text(encoding="utf-8") if path.is_file() else None
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def save_transcript_cache(
    workspace: str | Path, url_or_id: str, text: str
) -> Path | None:
    """Write *text* to the per-video cache file; ``None`` when it cannot write.

    The cache is what makes a second ``transcript`` call free: the transcript
    is the expensive part (a download, or minutes of Whisper), and the ledger
    entries are derived from it, so the raw text must survive the session.
    """
    try:
        path = cached_transcript_path(workspace, url_or_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path
    except (OSError, ValueError):
        logger.debug("transcript cache write skipped", exc_info=True)
        return None


def entries_for_video(
    entries: Sequence[Mapping[str, Any]], video_id: str
) -> list[Mapping[str, Any]]:
    """Filter ledger entries down to one video's lines (for ``transcript list``)."""
    target = str(video_id)
    return [
        entry
        for entry in entries or []
        if str((entry.get("metadata") or {}).get("video_id") or "") == target
    ]
