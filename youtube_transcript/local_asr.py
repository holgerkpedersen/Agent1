"""Local speech recognition with faster-whisper (no network, no API key).

Why this module exists
----------------------
The package originally transcribed only through Google Cloud Speech-to-Text,
which needs a browser OAuth login and sends audio to a third party.  This
module runs the same job on the local machine instead: ``faster-whisper`` with
a cached CTranslate2 model.

Two constraints shape the design:

1. **OpenMP clash.**  ``torch`` and ``ctranslate2`` each ship an OpenMP
   runtime, so importing ``faster_whisper`` in a process that already loaded
   one aborts with ``OMP: Error #15`` before any Python code runs.  The fix is
   to set ``KMP_DUPLICATE_LIB_OK`` *before* the import — but doing that inside
   the agent process would also paper over the clash for every other library.
   So transcription runs in a **child process** (:func:`transcribe_file`), and
   only the finished text comes back.  The child is launched with
   ``-m youtube_transcript._whisper_worker``.

2. **Cost.**  Recognition is roughly real-time on CPU (measured: 27.7 min of
   audio took 403 s with the ``small`` model).  Callers should try captions
   first — see :mod:`youtube_transcript.captions`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

#: Model sizes, smallest and fastest first.  ``tiny`` is ~39M params,
#: ``base`` ~74M, ``small`` ~244M, ``medium`` ~769M, ``large-v3`` ~1.55B.
DEFAULT_MODEL = "small"

#: CTranslate2 quantisation for CPU inference.  ``int8`` is the default and is
#: both faster and lighter on RAM than ``float32`` with little accuracy loss.
DEFAULT_COMPUTE_TYPE = "int8"

_WORKER_MODULE = "youtube_transcript._whisper_worker"


class TranscriptionError(RuntimeError):
    """Raised when local transcription fails."""


def normalize_lang(lang: str | None) -> str | None:
    """Return a Whisper-safe ISO language code for *lang*.

    Callers pass the language through verbatim, and ``--lang EN`` is typed as
    readily as ``--lang en``.  faster-whisper accepts only lower-case codes and
    aborts the child process with ``'EN' is not a valid language code``, so the
    conversion happens here — at the boundary that owns the constraint.
    Region suffixes (``en-US``) are reduced to the base code, the only form
    Whisper knows.  Empty input means "auto-detect" and becomes ``None``.
    """
    if lang is None:
        return None
    code = str(lang).strip().lower().replace("_", "-")
    if not code:
        return None
    return code.split("-")[0]


def is_available() -> bool:
    """Return True when faster-whisper can be imported in a child process.

    The probe runs out-of-process on purpose: importing ``faster_whisper`` in
    the caller would risk the OpenMP clash this module exists to avoid.
    """
    try:
        proc = subprocess.run(
            [sys.executable, "-c", "import faster_whisper"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            env=_child_env(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0


def transcribe_file(
    audio_path: Path | str,
    *,
    model_size: str = DEFAULT_MODEL,
    language: str | None = None,
    compute_type: str = DEFAULT_COMPUTE_TYPE,
    outdir: Path | str | None = None,
    timeout: int = 3600,
) -> str:
    """Transcribe *audio_path* locally and return the text.

    ``language`` may be an ISO code (``"en"``) to skip detection, or ``None``
    to let Whisper detect it.  Runs in a child process; see the module docstring
    for why.

    Raises :class:`TranscriptionError` when the worker fails, times out, or
    returns no text.
    """
    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise TranscriptionError(f"audio file not found: {audio_path}")

    language = normalize_lang(language)

    outdir = Path(outdir) if outdir is not None else audio_path.parent
    outdir.mkdir(parents=True, exist_ok=True)
    result_path = outdir / ".whisper_result.json"
    if result_path.exists():
        result_path.unlink()

    cmd = [
        sys.executable,
        "-m",
        _WORKER_MODULE,
        "--audio",
        str(audio_path),
        "--model",
        model_size,
        "--compute-type",
        compute_type,
        "--out",
        str(result_path),
    ]
    if language:
        cmd += ["--language", language]

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=_child_env(),
        )
    except subprocess.TimeoutExpired as exc:
        raise TranscriptionError(
            f"local transcription timed out after {timeout}s "
            f"(model={model_size}); try a smaller model_size"
        ) from exc
    except OSError as exc:
        raise TranscriptionError(f"cannot start transcription worker: {exc}") from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise TranscriptionError(
            f"local transcription failed (exit {proc.returncode}): "
            f"{detail[-2000:] or 'no output'}"
        )

    if not result_path.is_file():
        raise TranscriptionError(
            "transcription worker produced no result file; "
            f"stderr: {(proc.stderr or '').strip()[-500:] or 'empty'}"
        )

    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TranscriptionError(f"cannot read worker result: {exc}") from exc
    finally:
        result_path.unlink(missing_ok=True)

    text = str(payload.get("text", "")).strip()
    if not text:
        raise TranscriptionError(
            "transcription returned no text (is the audio track silent?)"
        )
    return text


def _child_env() -> dict[str, str]:
    """Return an environment for the worker that tolerates duplicate OpenMP.

    ``KMP_DUPLICATE_LIB_OK=TRUE`` is Intel's documented workaround for
    ``OMP: Error #15``.  Setting it only in the child keeps the parent process
    clean, which is the whole point of running out-of-process.
    """
    env = dict(os.environ)
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    return env


def ffmpeg_available() -> bool:
    """Return True when ffmpeg is on PATH (needed to decode non-WAV audio)."""
    return shutil.which("ffmpeg") is not None
