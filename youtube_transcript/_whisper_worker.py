"""Child-process worker for :mod:`youtube_transcript.local_asr`.

Kept separate from the parent module so that ``faster_whisper`` (and therefore
its OpenMP runtime) is only ever loaded in a throwaway process.  The parent
never imports it directly; ``local_asr.transcribe_file`` runs it as
``python -m youtube_transcript._whisper_worker`` and reads back the JSON it
writes to ``--out``.

Exit codes: 0 on success, non-zero on any failure (the message goes to stderr
and is surfaced by the parent).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local Whisper transcription worker")
    parser.add_argument("--audio", required=True, help="path to the audio file")
    parser.add_argument("--model", default="small", help="Whisper model size")
    parser.add_argument(
        "--compute-type", default="int8", help="CTranslate2 compute type"
    )
    parser.add_argument(
        "--language",
        default=None,
        help="ISO language code; omit to auto-detect",
    )
    parser.add_argument("--out", required=True, help="path to write the JSON result")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    # Must be set before faster_whisper pulls in ctranslate2/torch, otherwise
    # the process aborts with "OMP: Error #15" before Python code can run.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:  # pragma: no cover - depends on the environment
        print(f"faster-whisper is not installed: {exc}", file=sys.stderr)
        return 2

    audio = Path(args.audio)
    if not audio.is_file():
        print(f"audio file not found: {args.audio}", file=sys.stderr)
        return 2

    try:
        model = WhisperModel(
            args.model, device="cpu", compute_type=args.compute_type
        )
        segments, info = model.transcribe(
            str(audio), language=args.language, vad_filter=True
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip())
    except Exception as exc:  # noqa: BLE001 - the parent only needs a message
        print(f"transcription failed: {exc}", file=sys.stderr)
        return 3

    payload = {
        "text": text,
        "language": getattr(info, "language", None),
        "duration": getattr(info, "duration", None),
        "model": args.model,
    }
    Path(args.out).write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
