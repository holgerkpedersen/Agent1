"""Get a transcript for a video URL or a local audio file.

One entry point, cheapest source first:

1. **Captions** (:mod:`youtube_transcript.captions`) — one HTTP request, the
   author's exact words, no compute.  Only works when the video carries a
   caption track.
2. **Local Whisper** (:mod:`youtube_transcript.local_asr`) — runs on this
   machine via faster-whisper in a child process.  No API key, no upload.
3. **Google Cloud Speech-to-Text** (:mod:`youtube_transcript.transcribe`) —
   opt-in only, needs ``--engine google`` plus credentials, and uploads audio
   to a third party.

The ordering matters: on the video used to design this, captions produced
4,124 words in under a second while local Whisper took 403 s for the same
audio.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from .captions import CaptionError, download_subtitles, subtitle_to_text
from .local_asr import (
    TranscriptionError,
    normalize_lang,
    transcribe_file,
)


@dataclass(frozen=True)
class Transcript:
    """The result of :func:`get_transcript`.

    ``source`` records which path produced the text (``"captions"``,
    ``"local-whisper"``, ``"google"``) so callers can weigh accuracy — auto
    captions are rougher than a human upload, and Whisper output differs from
    both.
    """

    text: str
    source: str
    language: str | None = None
    notes: tuple[str, ...] = ()

    @property
    def word_count(self) -> int:
        return len(self.text.split())


def get_transcript(
    url: str,
    *,
    lang: str = "en",
    engine: str = "auto",
    model_size: str = "small",
    workdir: Path | str | None = None,
    timeout: int = 3600,
) -> Transcript:
    """Return the transcript of *url*, trying captions before speech recognition.

    ``engine`` selects the fallback when captions are unavailable:
    ``"auto"`` (local Whisper), ``"local"``, or ``"google"``.  Pass
    ``captions_only=True`` to refuse transcription entirely.

    Raises :class:`CaptionError` when captions were requested and missing, or
    :class:`TranscriptionError` when the chosen engine fails.
    """
    notes: list[str] = []
    lang = normalize_lang(lang) or "en"
    outdir = (
        Path(workdir)
        if workdir is not None
        else Path(tempfile.mkdtemp(prefix="yt_tr_"))
    )

    try:
        caption_files = download_subtitles(
            url, outdir, lang=lang, timeout=min(timeout, 180)
        )
    except CaptionError as exc:
        # A rate-limited caption request still means "no captions right now",
        # which is exactly the case the fallback engine exists for.  Only an
        # explicit caption-only request is allowed to fail here.
        if engine == "captions":
            raise
        notes.append(f"captions unavailable ({exc}); falling back to transcription")
        caption_files = []

    if caption_files:
        text = subtitle_to_text(caption_files[0]).strip()
        if text:
            return Transcript(
                text=text,
                source="captions",
                language=lang,
                notes=tuple(notes),
            )
        notes.append("caption file was empty; falling back to transcription")

    if engine == "captions":
        raise CaptionError(f"no '{lang}' captions available for {url}")

    if engine == "google":
        return _transcribe_google(url, outdir, lang=lang, timeout=timeout)

    notes.append("no captions; transcribed locally with faster-whisper")
    from .audio import download_audio

    audio_path = download_audio(url, outdir)
    text = transcribe_file(
        audio_path, model_size=model_size, language=lang, timeout=timeout
    )
    return Transcript(
        text=text, source="local-whisper", language=lang, notes=tuple(notes)
    )


def transcribe_local_file(
    audio_path: Path | str,
    *,
    model_size: str = "small",
    language: str | None = None,
    timeout: int = 3600,
) -> Transcript:
    """Transcribe a local audio file (no download step)."""
    path = Path(audio_path)
    text = transcribe_file(
        path, model_size=model_size, language=language, timeout=timeout
    )
    return Transcript(text=text, source="local-whisper", language=language)


def _transcribe_google(
    url: str, outdir: Path, *, lang: str, timeout: int
) -> Transcript:
    """Opt-in cloud path.  Requires credentials and uploads audio off-machine."""
    from .audio import convert_to_wav, download_audio
    from .google_auth import GoogleAuth
    from .transcribe import transcribe_audio

    client_id = _credential("YOUTUBE_TRANSCRIPT_CLIENT_ID")
    client_secret = _credential("YOUTUBE_TRANSCRIPT_CLIENT_SECRET")

    audio_path = download_audio(url, outdir)
    wav_path = convert_to_wav(audio_path, outdir)
    token = GoogleAuth(client_id, client_secret).get_access_token()
    text = transcribe_audio(
        wav_path, token, language_code=f"{lang}-{lang.upper()}", timeout=timeout
    )
    return Transcript(text=text, source="google", language=lang)


def _credential(name: str) -> str:
    import os

    value = os.environ.get(name, "")
    if not value:
        raise TranscriptionError(
            f"engine='google' needs the {name} environment variable; "
            "or use engine='auto' for local transcription (no credentials)"
        )
    return value


__all__ = [
    "CaptionError",
    "Transcript",
    "TranscriptionError",
    "get_transcript",
    "transcribe_local_file",
]
