"""Transcribe audio via Google Cloud Speech-to-Text (REST v1).

Synchronous recognition requests accept at most 10 MB or 1 minute of audio,
so a long file is split into chunks before being sent.
"""

from __future__ import annotations

import base64
from pathlib import Path

import requests

SPEECH_RECOGNIZE_URL = "https://speech.googleapis.com/v1/speech:recognize"


class TranscribeError(RuntimeError):
    """Raised when transcription fails."""


def transcribe_chunk(
    wav_path: Path | str,
    access_token: str,
    *,
    language_code: str = "en-US",
    encoding: str = "LINEAR16",
    sample_rate_hertz: int = 16000,
    timeout: int = 180,
) -> str:
    """Transcribe a single WAV chunk and return the joined transcript text."""
    wav_path = Path(wav_path)
    content = base64.b64encode(wav_path.read_bytes()).decode("ascii")
    body = {
        "config": {
            "encoding": encoding,
            "sampleRateHertz": sample_rate_hertz,
            "languageCode": language_code,
        },
        "audio": {"content": content},
    }
    try:
        resp = requests.post(
            SPEECH_RECOGNIZE_URL,
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Type": "application/json",
            },
            json=body,
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        raise TranscribeError(f"Speech-to-Text request failed: {exc}") from exc
    except ValueError as exc:
        raise TranscribeError(
            f"Speech-to-Text returned non-JSON response: {exc}"
        ) from exc

    transcripts = []
    for result in data.get("results", []):
        alternatives = result.get("alternatives", [])
        if alternatives:
            text = alternatives[0].get("transcript", "").strip()
            if text:
                transcripts.append(text)
    return " ".join(transcripts)


def transcribe_audio(
    wav_path: Path | str,
    access_token: str,
    *,
    chunk_seconds: int = 60,
    outdir: Path | str | None = None,
    language_code: str = "en-US",
    timeout: int = 180,
    progress=None,
) -> str:
    """Transcribe a WAV file by splitting it into 1-minute chunks.

    Returns the full transcript as a single string.
    """
    from .audio import split_wav

    wav_path = Path(wav_path)
    outdir = Path(outdir) if outdir is not None else wav_path.parent / "chunks"
    chunks = split_wav(wav_path, outdir, chunk_seconds)

    parts: list[str] = []
    for i, chunk in enumerate(chunks):
        if progress:
            progress(i + 1, len(chunks), chunk)
        parts.append(
            transcribe_chunk(
                chunk,
                access_token,
                language_code=language_code,
                timeout=timeout,
            )
        )
    return "\n".join(part for part in parts if part)
