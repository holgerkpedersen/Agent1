"""Download YouTube audio and transcribe it.

Public API:
    download_audio(url, outdir, audio_format="mp3") -> Path
    convert_to_wav(audio_path, outdir) -> Path
    split_wav(wav_path, outdir, chunk_seconds=60) -> list[Path]
    transcribe_audio(wav_path, access_token, ...) -> str
    GoogleAuth(client_id, client_secret) -> get_access_token()

Preferred entry point for callers that just want text:
    get_transcript(url) -> Transcript          (captions first, then local ASR)
    transcribe_local_file(path) -> Transcript  (a local audio file)

See :mod:`youtube_transcript.pipeline` for the source ordering and
:mod:`youtube_transcript.local_asr` for the offline speech recognition path.
"""

from .audio import convert_to_wav, download_audio, split_wav
from .captions import CaptionError, download_subtitles, subtitle_to_text, vtt_to_text
from .google_auth import GoogleAuth
from .local_asr import TranscriptionError, is_available, transcribe_file
from .pipeline import Transcript, get_transcript, transcribe_local_file
from .transcribe import transcribe_audio

__all__ = [
    "CaptionError",
    "GoogleAuth",
    "Transcript",
    "TranscriptionError",
    "convert_to_wav",
    "download_audio",
    "download_subtitles",
    "get_transcript",
    "is_available",
    "split_wav",
    "subtitle_to_text",
    "transcribe_audio",
    "transcribe_file",
    "transcribe_local_file",
    "vtt_to_text",
]
