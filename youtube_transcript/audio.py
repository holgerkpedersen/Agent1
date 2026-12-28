"""Download YouTube audio and convert it to a 16 kHz mono WAV.

Uses yt-dlp (via ``python -m yt_dlp`` or the ``yt-dlp`` binary) and ffmpeg.
Every subprocess call is made with an explicit UTF-8 encoding, a hard timeout,
and a clear error message on failure.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

from .ytdlp_flags import BACKOFF_SECONDS, is_rate_limit, network_flags

_AUDIO_SUFFIXES = (".mp3", ".m4a", ".opus", ".ogg", ".wav", ".webm")


class AudioError(RuntimeError):
    """Raised when audio download or conversion fails."""


def _run(cmd: list[str], *, timeout: int) -> None:
    """Run *cmd*, raising :class:`AudioError` on any failure."""
    try:
        subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise AudioError(
            "yt-dlp is not installed. Install it with: pip install yt-dlp"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise AudioError(f"yt-dlp timed out after {timeout}s") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        raise AudioError(f"yt-dlp failed: {detail or exc}") from exc


def _run_with_retry(cmd: list[str], *, timeout: int) -> None:
    """Run *cmd*, waiting and retrying while YouTube answers ``HTTP 429``.

    A throttle clears by itself after a pause, so the first 429 is not a
    final answer.  Every other failure (403, dead URL, missing yt-dlp) is
    reported at once — retrying it only delays the message.
    """
    for delay in BACKOFF_SECONDS:
        try:
            _run(cmd, timeout=timeout)
            return
        except AudioError as exc:
            if not is_rate_limit(str(exc)):
                raise
            time.sleep(delay)
    _run(cmd, timeout=timeout)


def _which_or_module(name: str) -> list[str]:
    """Return a command prefix for ``name`` (binary, or ``python -m <name>``)."""
    binary = shutil.which(name)
    if binary is not None:
        return [binary]
    return [sys.executable, "-m", name]


def download_audio(
    url: str,
    outdir: Path | str,
    audio_format: str = "mp3",
    *,
    timeout: int = 900,
) -> Path:
    """Download the audio track of the YouTube video at ``url``.

    Returns the path of the produced audio file.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    prefix = _which_or_module("yt_dlp")
    cmd = [
        *prefix,
        "-x",  # extract audio
        "--audio-format",
        audio_format,
        "--no-playlist",
        # JavaScript runtime (solves the 403 signature challenge) and TLS
        # impersonation (avoids the 429 throttle) — see ytdlp_flags.
        *network_flags(),
        "--output",
        str(outdir / "%(title)s.%(ext)s"),
        url,
    ]
    _run_with_retry(cmd, timeout=timeout)

    # Only look for the file yt-dlp just produced (the audio-format file),
    # never pre-existing files such as audio.wav from a previous run.
    produced = [
        p for p in outdir.iterdir()
        if p.is_file() and p.suffix.lower() == f".{audio_format.lower()}"
    ]
    if not produced:
        raise AudioError(
            f"yt-dlp produced no audio file in {outdir} "
            "(check the URL and yt-dlp output)"
        )
    return max(produced, key=lambda p: p.stat().st_mtime)


def convert_to_wav(
    audio_path: Path | str,
    outdir: Path | str,
    *,
    timeout: int = 600,
) -> Path:
    """Convert any audio file to a 16 kHz mono 16-bit PCM WAV.

    This is the format Speech-to-Text expects.
    """
    audio_path = Path(audio_path)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    wav_path = outdir / "audio.wav"
    tmp_wav = outdir / ".audio_tmp.wav"

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioError("ffmpeg is not installed or not on PATH")

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(audio_path),
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(tmp_wav),
    ]
    try:
        subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioError(f"ffmpeg timed out after {timeout}s") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        raise AudioError(f"ffmpeg conversion failed: {detail or exc}") from exc

    tmp_wav.replace(wav_path)
    return wav_path


def split_wav(
    wav_path: Path | str,
    outdir: Path | str,
    chunk_seconds: int = 60,
    *,
    timeout: int = 600,
) -> list[Path]:
    """Split a WAV file into ``chunk_seconds``-long chunks.

    The Speech-to-Text limit is 1 minute / 10 MB per request. Returns the
    chunks in order.
    """
    wav_path = Path(wav_path)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioError("ffmpeg is not installed or not on PATH")

    # 16 kHz mono 16-bit PCM WAV: 32000 bytes per second, minus the header.
    duration = max(0.0, (wav_path.stat().st_size - 44) / 32000.0)
    whole = int(duration // chunk_seconds)
    total_chunks = max(1, whole + (1 if duration % chunk_seconds else 0))

    chunks: list[Path] = []
    for i in range(total_chunks):
        start = i * chunk_seconds
        chunk_path = outdir / f"chunk_{i:03d}.wav"
        cmd = [
            ffmpeg,
            "-y",
            "-ss",
            str(start),
            "-t",
            str(chunk_seconds),
            "-i",
            str(wav_path),
            "-c:a",
            "pcm_s16le",
            str(chunk_path),
        ]
        try:
            subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise AudioError(f"ffmpeg timed out after {timeout}s") from exc
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or "").strip()
            raise AudioError(f"ffmpeg split failed: {detail or exc}") from exc
        if chunk_path.exists() and chunk_path.stat().st_size > 44:
            chunks.append(chunk_path)

    if not chunks:
        raise AudioError(f"ffmpeg produced no chunks in {outdir}")
    return chunks
