"""Transcript command — put a YouTube video's transcript into Agent1's memory.

Usage:
    transcript <url|id>              Fetch the transcript, cache it and index it
    transcript <url> --text          Also print the full transcript text
    transcript <url> --refresh       Ignore the cache and fetch again
    transcript <url> --lang de       Caption/recognition language (default en)
    transcript <url> --engine local  captions | local | google | auto (default)
    transcript <url> --model base    faster-whisper size when ASR runs
    transcript <url> --no-index      Cache the text but write no memory
    transcript list                  Videos already indexed in this workspace
    transcript show <url|id>         The stored memory lines for one video

This is the missing half of :mod:`youtube_transcript`: the package could
download and transcribe, but the text died in a folder.  A 4,124-word
transcript cannot go into a system prompt, so the command distils it into the
ranked semantic ledger (:mod:`agent_core.youtube_knowledge`) and one
knowledge-graph fact.  From then on ``SEMANTIC MEMORY`` cites the line that
matches the user's question, with the video id and word offset to point back
at.

Cost control is the point of the cache: captions cost one HTTP request, but a
local Whisper run cost 403 s on the reference video, so a repeat call reads
``youtube_transcript_out/<id>.txt`` instead of paying that again.  ``--refresh``
is the explicit opt-out.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agent_core.youtube_knowledge import (
    MAX_ENTRIES_PER_VIDEO,
    cached_transcript_path,
    ingest_transcript,
    load_transcript_cache,
    parse_video_id,
    save_transcript_cache,
)

from .base import Command

if TYPE_CHECKING:
    from agent import Agent

logger = logging.getLogger(__name__)

#: Flags the command understands; anything else is treated as the URL.
_BOOL_FLAGS = {
    "--text": "text",
    "--refresh": "refresh",
    "--no-index": "no_index",
}
_VALUE_FLAGS = {
    "--lang": "lang",
    "--engine": "engine",
    "--model": "model",
    "--max": "max_entries",
}


def _workspace(agent: "Agent") -> Path:
    """The workspace this command writes to (same resolver as every tool)."""
    try:
        from agent_core.handlers.nlp_tools import _effective_ws_dir

        return Path(_effective_ws_dir(agent))
    except Exception:  # pragma: no cover - a missing agent is not fatal
        logger.debug("Effective workspace unavailable", exc_info=True)
        return Path.cwd()


def _parse_args(args: list[str]) -> tuple[str | None, dict[str, Any], str | None]:
    """Split *args* into ``(positional, options, error)``.

    Hand-rolled rather than argparse: the REPL already split the line, and an
    argparse error would print a usage block and ``SystemExit`` the session.
    """
    positional: list[str] = []
    options: dict[str, Any] = {}
    index = 0
    while index < len(args):
        token = str(args[index])
        if token in _BOOL_FLAGS:
            options[_BOOL_FLAGS[token]] = True
            index += 1
            continue
        if token in _VALUE_FLAGS:
            if index + 1 >= len(args):
                return None, {}, f"{token} needs a value"
            options[_VALUE_FLAGS[token]] = str(args[index + 1])
            index += 2
            continue
        if token.startswith("-"):
            return None, {}, f"unknown option {token}"
        positional.append(token)
        index += 1
    return (positional[0] if positional else None), options, None


def _fetch(url: str, options: dict[str, Any]) -> tuple[str, str, str | None]:
    """Run the pipeline: ``(text, source, language)``.

    The import is inside the function on purpose.  ``youtube_transcript`` pulls
    in ``requests`` (through ``google_auth``/``transcribe``) and its module
    docstring promises that the pipeline imports nothing heavy until a
    transcript is actually requested — importing it at REPL start-up would put
    that cost on every session.
    """
    from youtube_transcript.pipeline import get_transcript

    result = get_transcript(
        url,
        lang=str(options.get("lang", "en")),
        engine=str(options.get("engine", "auto")),
        model_size=str(options.get("model", "small")),
    )
    return result.text, result.source, result.language


class TranscriptCommand(Command):
    """Fetch a YouTube transcript and index it as retrievable agent memory."""

    @property
    def name(self) -> str:
        return "transcript"

    @property
    def help_text(self) -> str:
        return (
            "transcript <url> [--text] [--refresh] [--lang xx] "
            "[--engine captions|local|google] [--no-index]\n"
            "  Fetch a YouTube transcript, cache it and index it into "
            "semantic memory so the agent can cite it.\n"
            "  transcript list            Videos already indexed here\n"
            "  transcript show <url|id>   Stored memory lines for one video"
        )

    async def execute(self, args: list[str], agent: "Agent") -> bool:
        positional, options, error = _parse_args(args)
        if error:
            self.error(error)
            return True
        if not positional:
            print(self.help_text)
            return True
        if positional.lower() == "list":
            self._list(_workspace(agent))
            return True
        if positional.lower() == "show":
            self._show(args, agent)
            return True
        self._ingest(positional, options, agent)
        return True

    # -- actions -----------------------------------------------------------

    def _ingest(
        self, target: str, options: dict[str, Any], agent: "Agent"
    ) -> None:
        """Fetch (or reuse) the transcript, cache it, then index it."""
        try:
            video_id = parse_video_id(target)
        except ValueError as exc:
            self.error(str(exc))
            return
        workspace = _workspace(agent)
        text: str | None = None
        source = "cache"
        language: str | None = None
        if not options.get("refresh"):
            text = load_transcript_cache(workspace, video_id)
            if text:
                cached = cached_transcript_path(workspace, video_id)
                print(f"Using cached transcript: {cached}")
        if text is None:
            try:
                text, source, language = _fetch(target, options)
            except Exception as exc:  # noqa: BLE001 - report, never crash the REPL
                self.error(f"{type(exc).__name__}: {exc}")
                return
            if not text.strip():
                self.error("the transcript came back empty")
                return
            save_transcript_cache(workspace, video_id, text)
            print(
                f"Transcript: {len(text.split())} words, source: {source}"
                + (f", language: {language}" if language else "")
            )
        if options.get("text"):
            print(text)
        if options.get("no_index"):
            print("Indexing skipped (--no-index); text cached only.")
            return
        knowledge = ingest_transcript(
            workspace,
            text,
            target,
            source=source,
            language=language,
            max_entries=self._max_entries(options),
            agent=agent,
        )
        graph = (
            f", graph: {', '.join(knowledge.sections)}" if knowledge.sections else ""
        )
        self.success(
            f"Indexed video {knowledge.video.video_id}: "
            f"{knowledge.entries} memory lines "
            f"({knowledge.new_entries} new)"
            + graph
        )
        for note in knowledge.notes:
            print(f"  note: {note}")

    def _show(self, args: list[str], agent: "Agent") -> None:
        """Print the memory lines already stored for one video."""
        rest = [a for a in args[1:] if not str(a).startswith("-")]
        if not rest:
            self.error("transcript show <url|id> — which video?")
            return
        try:
            video_id = parse_video_id(rest[0])
        except ValueError as exc:
            self.error(str(exc))
            return
        from agent_core.memory.types import load_semantic_memory
        from agent_core.youtube_knowledge import entries_for_video

        stored = entries_for_video(load_semantic_memory(_workspace(agent)), video_id)
        if not stored:
            print(f"No stored memory for video {video_id}. Run: transcript <url>")
            return
        print(f"{len(stored)} memory lines for video {video_id}:")
        for entry in stored:
            metadata = entry.get("metadata") or {}
            print(f"  - {str(metadata.get('text') or '')}")

    def _list(self, workspace: Path) -> None:
        """List the videos with memory lines in this workspace."""
        from agent_core.memory.types import load_semantic_memory
        from agent_core.youtube_knowledge import TRANSCRIPT_KIND

        entries = load_semantic_memory(workspace)
        counts: dict[str, int] = {}
        titles: dict[str, str] = {}
        for entry in entries:
            metadata = entry.get("metadata") or {}
            if str(metadata.get("kind") or "") != TRANSCRIPT_KIND:
                continue
            video_id = str(metadata.get("video_id") or "")
            if not video_id:
                continue
            counts[video_id] = counts.get(video_id, 0) + 1
            titles.setdefault(video_id, str(metadata.get("video_title") or ""))
        if not counts:
            print("No transcripts indexed in this workspace yet.")
            return
        print(f"{len(counts)} video(s) indexed:")
        for video_id, count in sorted(counts.items()):
            label = titles.get(video_id) or video_id
            print(f"  {video_id}  {count} lines  {label}")

    @staticmethod
    def _max_entries(options: dict[str, Any]) -> int:
        """The per-video line cap, clamped to a sane range."""
        raw = options.get("max_entries")
        if raw is None:
            return MAX_ENTRIES_PER_VIDEO
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return MAX_ENTRIES_PER_VIDEO
        return max(1, min(value, MAX_ENTRIES_PER_VIDEO * 4))


__all__ = ["TranscriptCommand"]
