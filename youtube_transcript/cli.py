"""Command-line entry point: get a transcript for a YouTube video.

Cheapest source first, so the common case needs no credentials and no compute:

    python -m youtube_transcript <url>                 # captions, else local Whisper
    python -m youtube_transcript <url> --engine captions
    python -m youtube_transcript <url> --engine local --model small
    python -m youtube_transcript <url> --engine google  # opt-in cloud path

The previous default was Google Cloud Speech-to-Text, which meant a browser
OAuth login and uploading the audio to a third party for every video.  That is
now behind ``--engine google``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .audio import AudioError, convert_to_wav, download_audio
from .captions import CaptionError
from .google_auth import GoogleAuth, GoogleAuthError, load_credentials
from .local_asr import TranscriptionError
from .pipeline import get_transcript, transcribe_local_file
from .transcribe import TranscribeError, transcribe_audio


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Get a YouTube transcript: video captions when available, otherwise "
            "local speech recognition (faster-whisper)."
        ),
    )
    parser.add_argument("url", help="YouTube video URL")
    parser.add_argument(
        "--outdir",
        default="youtube_transcript_out",
        help="Directory for downloads and the transcript "
        "(default: youtube_transcript_out)",
    )
    parser.add_argument(
        "--lang",
        default="en",
        help="Language code for captions and recognition (default: en)",
    )
    parser.add_argument(
        "--engine",
        choices=("auto", "captions", "local", "google"),
        default="auto",
        help="Transcript source. 'auto' tries captions, then local Whisper "
        "(default). 'google' uses Cloud Speech-to-Text and needs credentials.",
    )
    parser.add_argument(
        "--model",
        default="small",
        help="faster-whisper model size: tiny/base/small/medium (default: small)",
    )
    parser.add_argument(
        "--audio-format",
        default="mp3",
        help="yt-dlp audio format for the cloud path (default: mp3)",
    )
    parser.add_argument(
        "--chunk-seconds",
        type=int,
        default=60,
        help="Seconds per chunk on the cloud path (default: 60)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=3600,
        help="Recognition timeout in seconds (default: 3600)",
    )

    # Cloud-path-only options, kept for backwards compatibility.
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Cloud path only: use the WAV already in --outdir",
    )
    parser.add_argument(
        "--wav",
        default=None,
        help="Cloud path only: explicit WAV to transcribe (implies --skip-download)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Local file mode: no download, straight to recognition.
    if args.wav:
        wav_path = Path(args.wav)
        if not wav_path.exists():
            print(f"Error: {wav_path} does not exist", file=sys.stderr)
            return 2
        try:
            result = transcribe_local_file(
                wav_path,
                model_size=args.model,
                language=args.lang,
                timeout=args.timeout,
            )
        except TranscriptionError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        return _write(result.text, outdir)

    # Everything else goes through the pipeline (captions -> ASR).
    try:
        result = get_transcript(
            args.url,
            lang=args.lang,
            engine=args.engine,
            model_size=args.model,
            workdir=outdir,
            timeout=args.timeout,
        )
    except (CaptionError, TranscriptionError, AudioError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(f"[source: {result.source}] {result.word_count} words")
    for note in result.notes:
        print(f"  note: {note}")
    return _write(result.text, outdir)


def _cloud_transcript(args, outdir: Path) -> int:
    """Legacy Google Cloud path, used when --engine google is requested."""
    if args.wav:
        wav_path = Path(args.wav)
    elif args.skip_download:
        wav_path = outdir / "audio.wav"
        if not wav_path.exists():
            print(
                f"Error: {wav_path} does not exist (no WAV to transcribe)",
                file=sys.stderr,
            )
            return 2
    else:
        try:
            print(f"Downloading audio: {args.url}")
            audio_path = download_audio(args.url, outdir, args.audio_format)
            print(f"Downloaded: {audio_path}")
            print("Converting to 16 kHz mono WAV...")
            wav_path = convert_to_wav(audio_path, outdir)
        except AudioError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

    try:
        client_id, client_secret = load_credentials()
        token = GoogleAuth(client_id, client_secret).get_access_token()
    except GoogleAuthError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    try:
        print(f"Transcribing {wav_path} (language: {args.lang})...")

        def progress(i, total, chunk):
            print(f"  chunk {i}/{total}: {chunk.name}")

        transcript = transcribe_audio(
            wav_path,
            token,
            chunk_seconds=args.chunk_seconds,
            outdir=outdir / "chunks",
            language_code=args.lang,
            progress=progress,
        )
    except TranscribeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    return _write(transcript, outdir)


def _write(text: str, outdir: Path) -> int:
    transcript_path = outdir / "transcript.txt"
    transcript_path.write_text(text, encoding="utf-8")
    print(f"Transcript written to: {transcript_path}")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
