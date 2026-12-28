"""Regression tests for the youtube_transcript package.

Covers the three things that were broken or missing when this package was
written:

1. **yt-dlp 403 Forbidden.**  YouTube now requires a JavaScript runtime to
   solve its signature/cipher parameters.  Without ``--js-runtimes`` and
   ``--remote-components ejs:github`` the download fails with
   ``HTTP Error 403: Forbidden``.  The flags must stay on the command line.

2. **Caption parsing.**  yt-dlp writes auto-captions as WebVTT with inline
   word-level timing tags and a rolling "live caption" preview that repeats
   each line, so naive joining duplicates most sentences.

3. **The OpenMP clash.**  ``faster_whisper`` aborts the process with
   ``OMP: Error #15`` when torch/ctranslate2 are both loaded.  The fix is to
   run it in a child process with ``KMP_DUPLICATE_LIB_OK`` set, so the parent
   must never import it.
"""

from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path

import pytest

from youtube_transcript import captions, local_asr, pipeline
from youtube_transcript.captions import (
    CaptionError,
    srt_to_text,
    subtitle_to_text,
    vtt_to_text,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------
# 1. yt-dlp invocation must carry the JS-runtime flags
# --------------------------------------------------------------------------


def _capture_download_audio(monkeypatch, tmp_path):
    """Run audio.download_audio with subprocess.run stubbed; return the cmd."""
    from youtube_transcript import audio

    seen: dict[str, object] = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["kwargs"] = kwargs
        # Emulate yt-dlp producing its output file.
        (tmp_path / "video.mp3").write_bytes(b"fake")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(audio.subprocess, "run", fake_run)
    audio.download_audio("https://youtu.be/x", tmp_path)
    return seen


def test_download_audio_passes_js_runtime_flags(monkeypatch, tmp_path):
    """The 403 fix: --js-runtimes and --remote-components must be present."""
    seen = _capture_download_audio(monkeypatch, tmp_path)
    cmd = seen["cmd"]

    assert "--js-runtimes" in cmd, (
        "yt-dlp needs --js-runtimes or YouTube extraction fails with "
        "'No supported JavaScript runtime could be found'"
    )
    idx = cmd.index("--js-runtimes")
    assert cmd[idx + 1] == "node", "node is the runtime this machine has"

    assert "--remote-components" in cmd, (
        "without --remote-components ejs:github there is no extractor when no "
        "local JS runtime exists, and the download dies with HTTP 403"
    )
    ridx = cmd.index("--remote-components")
    assert cmd[ridx + 1] == "ejs:github"


def test_download_audio_pins_utf8_encoding(monkeypatch, tmp_path):
    """Repo convention: every text=True subprocess call pins an encoding."""
    seen = _capture_download_audio(monkeypatch, tmp_path)
    kwargs = seen["kwargs"]
    assert kwargs.get("encoding") == "utf-8"
    assert kwargs.get("errors") == "replace"


def test_download_audio_raises_on_failure(monkeypatch, tmp_path):
    from youtube_transcript import audio

    def fake_run(cmd, **kwargs):
        raise subprocess.CalledProcessError(1, cmd, stderr="HTTP Error 403: Forbidden")

    monkeypatch.setattr(audio.subprocess, "run", fake_run)
    with pytest.raises(audio.AudioError, match="403"):
        audio.download_audio("https://youtu.be/x", tmp_path)


def test_download_audio_retries_a_429(monkeypatch, tmp_path):
    """The audio download shares the 429 throttle with the caption pass."""
    from youtube_transcript import audio

    calls: list[list[str]] = []
    sleeps: list[float] = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if len(calls) == 1:
            raise subprocess.CalledProcessError(
                1, cmd, stderr="ERROR: HTTP Error 429: Too Many Requests"
            )
        (tmp_path / "video.mp3").write_bytes(b"fake")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(audio.subprocess, "run", fake_run)
    monkeypatch.setattr(audio.time, "sleep", sleeps.append)

    result = audio.download_audio("https://youtu.be/x", tmp_path)

    assert result.name == "video.mp3"
    assert len(calls) == 2
    assert sleeps == [audio.BACKOFF_SECONDS[0]]


def test_download_audio_does_not_retry_a_403(monkeypatch, tmp_path):
    """A 403 is a refusal, not a throttle; retrying only wastes time."""
    from youtube_transcript import audio

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        raise subprocess.CalledProcessError(
            1, cmd, stderr="HTTP Error 403: Forbidden"
        )

    monkeypatch.setattr(audio.subprocess, "run", fake_run)
    monkeypatch.setattr(audio.time, "sleep", lambda _s: None)

    with pytest.raises(audio.AudioError, match="403"):
        audio.download_audio("https://youtu.be/x", tmp_path)

    assert len(calls) == 1


# --------------------------------------------------------------------------
# 2. Caption parsing
# --------------------------------------------------------------------------

#: Shaped like real yt-dlp auto-caption output: inline word timing tags plus a
#: rolling preview that repeats the same words on following cues.
_YTDLP_VTT = """WEBVTT
Kind: captions
Language: en

00:00:00.000 --> 00:00:02.000 align:start position:0%
hello<00:00:00.480><c> world</c>

00:00:02.000 --> 00:00:04.000 align:start position:0%
hello world
hello<00:00:02.100><c> world</c>

00:00:04.000 --> 00:00:06.000 align:start position:0%
this<00:00:04.100><c> is</c><00:00:04.500><c> fine</c>

00:00:06.000 --> 00:00:08.000 align:start position:0%
this is fine
"""


def test_vtt_strips_timing_tags(tmp_path):
    path = tmp_path / "a.vtt"
    path.write_text(_YTDLP_VTT, encoding="utf-8")
    text = vtt_to_text(path)
    assert "<" not in text and ">" not in text
    assert "hello world" in text
    assert "this is fine" in text


def test_vtt_drops_rolling_preview_duplicates(tmp_path):
    """Each real cue must appear once, not once per preview line."""
    path = tmp_path / "a.vtt"
    path.write_text(_YTDLP_VTT, encoding="utf-8")
    text = vtt_to_text(path)
    assert text.count("hello world") == 1, (
        f"auto-caption previews duplicated the line: {text!r}"
    )
    assert text.count("this is fine") == 1


def test_vtt_skips_header_and_timestamps(tmp_path):
    path = tmp_path / "a.vtt"
    path.write_text(_YTDLP_VTT, encoding="utf-8")
    text = vtt_to_text(path)
    assert "WEBVTT" not in text
    assert "-->" not in text
    assert "Language:" not in text


def test_vtt_empty_file_returns_empty(tmp_path):
    path = tmp_path / "empty.vtt"
    path.write_text("WEBVTT\nKind: captions\n", encoding="utf-8")
    assert vtt_to_text(path) == ""


def test_srt_parses_numbered_cues(tmp_path):
    path = tmp_path / "a.srt"
    path.write_text(
        "1\n00:00:01,000 --> 00:00:02,000\nfirst line\n\n"
        "2\n00:00:02,000 --> 00:00:03,000\nsecond <i>line</i>\n",
        encoding="utf-8",
    )
    text = srt_to_text(path)
    assert text == "first line second line"


def test_subtitle_to_text_dispatches(tmp_path):
    vtt = tmp_path / "a.vtt"
    vtt.write_text(_YTDLP_VTT, encoding="utf-8")
    srt = tmp_path / "b.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nx\n", encoding="utf-8")

    assert subtitle_to_text(vtt) == vtt_to_text(vtt)
    assert subtitle_to_text(srt) == "x"


def test_subtitle_to_text_rejects_unknown_format(tmp_path):
    path = tmp_path / "a.ass"
    path.write_text("hi", encoding="utf-8")
    with pytest.raises(CaptionError, match="unsupported"):
        subtitle_to_text(path)


def test_vtt_handles_utf8_content(tmp_path):
    """Non-ASCII captions must survive the read (repo UTF-8 convention)."""
    path = tmp_path / "u.vtt"
    path.write_text(
        "WEBVTT\n\n00:00:00,000 --> 00:00:01,000\ncafé — 日本語 ✓\n",
        encoding="utf-8",
    )
    assert vtt_to_text(path) == "café — 日本語 ✓"


def test_download_subtitles_returns_empty_when_none(tmp_path, monkeypatch):
    """No captions is a normal outcome, not an error."""

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, "", "no subtitles")

    monkeypatch.setattr(captions.subprocess, "run", fake_run)
    assert captions.download_subtitles("https://youtu.be/x", tmp_path) == []


def test_download_subtitles_requests_one_language(tmp_path, monkeypatch):
    """Asking for ``en.*`` makes yt-dlp fetch variants and one can 429."""
    seen: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen.append(cmd)
        (tmp_path / "v.en.vtt").write_text(_YTDLP_VTT, encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(captions.subprocess, "run", fake_run)
    result = captions.download_subtitles("https://youtu.be/x", tmp_path, lang="en")

    assert result, "the written .vtt must be returned"
    langs = [cmd[cmd.index("--sub-langs") + 1] for cmd in seen if "--sub-langs" in cmd]
    assert all(l == "en" for l in langs), f"expected single language, got {langs}"


def test_download_subtitles_retries_a_429_then_succeeds(tmp_path, monkeypatch):
    """A 429 is a throttle: wait and retry instead of dropping the video.

    This is the exact yt-dlp output from the failing REPL run:
    ``ERROR: Unable to download video subtitles for 'en': HTTP Error 429``.
    """
    calls: list[list[str]] = []
    sleeps: list[float] = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if len(calls) == 1:
            raise subprocess.CalledProcessError(
                1,
                cmd,
                stderr=(
                    "ERROR: Unable to download video subtitles for 'en': "
                    "HTTP Error 429: Too Many Requests"
                ),
            )
        (tmp_path / "v.en.vtt").write_text(_YTDLP_VTT, encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(captions.subprocess, "run", fake_run)
    monkeypatch.setattr(captions.time, "sleep", sleeps.append)

    result = captions.download_subtitles("https://youtu.be/x", tmp_path, lang="en")

    assert result, "the retry must produce the caption file"
    assert len(calls) == 2, f"expected one retry, got {len(calls)} attempts"
    assert sleeps == [captions.BACKOFF_SECONDS[0]]


def test_download_subtitles_gives_up_after_the_backoff(tmp_path, monkeypatch):
    """A 429 that never clears must surface, not loop forever."""
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        raise subprocess.CalledProcessError(
            1, cmd, stderr="ERROR: HTTP Error 429: Too Many Requests"
        )

    monkeypatch.setattr(captions.subprocess, "run", fake_run)
    monkeypatch.setattr(captions.time, "sleep", lambda _s: None)

    with pytest.raises(CaptionError, match="429"):
        captions.download_subtitles("https://youtu.be/x", tmp_path, lang="en")

    assert len(calls) == len(captions.BACKOFF_SECONDS) + 1, (
        f"one attempt per backoff plus the final one, got {len(calls)}"
    )


def test_download_subtitles_tries_auto_after_uploaded_pass_fails(
    tmp_path, monkeypatch
):
    """A failing ``--write-subs`` pass must not skip ``--write-auto-subs``.

    Most videos carry no uploaded captions, so that first pass failing is the
    normal path to the auto-generated track.
    """
    seen: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen.append(cmd)
        if "--write-subs" in cmd:
            raise subprocess.CalledProcessError(1, cmd, stderr="no subtitles")
        (tmp_path / "v.en.vtt").write_text(_YTDLP_VTT, encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(captions.subprocess, "run", fake_run)

    result = captions.download_subtitles("https://youtu.be/x", tmp_path, lang="en")

    assert result, "auto captions must be fetched after the uploaded pass fails"
    assert ["--write-auto-subs" in cmd for cmd in seen] == [False, True]


def test_non_429_failure_is_not_retried(tmp_path, monkeypatch):
    """Retrying a 403 only delays the message; only 429 is a throttle."""
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        raise subprocess.CalledProcessError(
            1, cmd, stderr="ERROR: HTTP Error 403: Forbidden"
        )

    monkeypatch.setattr(captions.subprocess, "run", fake_run)
    monkeypatch.setattr(captions.time, "sleep", lambda _s: None)

    assert captions.download_subtitles("https://youtu.be/x", tmp_path) == []
    # one attempt per pass (uploaded, auto) and no retry for either
    assert len(calls) == 2


def test_get_transcript_falls_back_to_asr_when_captions_are_rate_limited(
    tmp_path, monkeypatch
):
    """A 429 on the caption pass must reach the local Whisper fallback.

    Before the fix the CaptionError escaped ``get_transcript``, so the run
    died with "HTTP Error 429" instead of transcribing the audio locally.
    """

    def fake_download(url, outdir, **kwargs):
        raise CaptionError(
            "yt-dlp failed: ERROR: Unable to download video subtitles for "
            "'en': HTTP Error 429: Too Many Requests"
        )

    def fake_audio(url, outdir, **kwargs):
        p = Path(outdir) / "v.mp3"
        p.write_bytes(b"fake")
        return p

    monkeypatch.setattr(pipeline, "download_subtitles", fake_download)
    monkeypatch.setattr("youtube_transcript.audio.download_audio", fake_audio)
    monkeypatch.setattr(pipeline, "transcribe_file", lambda *a, **k: "asr words")

    result = pipeline.get_transcript(
        "https://youtu.be/x", workdir=tmp_path, engine="auto"
    )

    assert result.source == "local-whisper"
    assert result.text == "asr words"
    assert any("429" in note for note in result.notes)


def test_get_transcript_captions_only_still_reports_the_429(tmp_path, monkeypatch):
    """``engine='captions'`` asks for captions only, so the limit must raise."""

    def fake_download(url, outdir, **kwargs):
        raise CaptionError("yt-dlp failed: HTTP Error 429: Too Many Requests")

    monkeypatch.setattr(pipeline, "download_subtitles", fake_download)

    with pytest.raises(CaptionError, match="429"):
        pipeline.get_transcript(
            "https://youtu.be/x", workdir=tmp_path, engine="captions"
        )


def test_is_rate_limit_matches_the_yt_dlp_wording():
    from youtube_transcript.ytdlp_flags import is_rate_limit

    assert is_rate_limit(
        "ERROR: Unable to download video subtitles for 'en': "
        "HTTP Error 429: Too Many Requests"
    )
    assert is_rate_limit("too many requests")
    assert not is_rate_limit("ERROR: HTTP Error 403: Forbidden")


def test_network_flags_include_impersonation_when_available(monkeypatch):
    """curl_cffi present -> ``--impersonate`` goes on the command line."""
    from youtube_transcript import ytdlp_flags

    monkeypatch.setattr(ytdlp_flags, "impersonate_target", lambda: "chrome")

    flags = ytdlp_flags.network_flags()

    assert "--impersonate" in flags
    assert flags[flags.index("--impersonate") + 1] == "chrome"
    # the JS challenge flags must survive alongside it
    assert "--js-runtimes" in flags and "--remote-components" in flags


def test_network_flags_omit_impersonation_without_curl_cffi(monkeypatch):
    """No curl_cffi -> the flag is dropped, or yt-dlp fails outright.

    yt-dlp prints "no impersonate target is available" and exits when
    ``--impersonate`` is passed but the dependency is missing, so the flag
    must be conditional.
    """
    from youtube_transcript import ytdlp_flags

    monkeypatch.setattr(ytdlp_flags, "impersonate_target", lambda: None)

    flags = ytdlp_flags.network_flags()

    assert "--impersonate" not in flags
    assert "--js-runtimes" in flags


def test_impersonate_target_probes_curl_cffi(monkeypatch):
    """The probe must never import curl_cffi, only look it up."""
    from youtube_transcript import ytdlp_flags

    seen: list[str] = []

    def fake_find_spec(name):
        seen.append(name)
        return object()

    monkeypatch.setattr(ytdlp_flags.importlib.util, "find_spec", fake_find_spec)
    assert ytdlp_flags.impersonate_target() == ytdlp_flags.IMPERSONATE_TARGET
    assert seen == ["curl_cffi"]

    monkeypatch.setattr(
        ytdlp_flags.importlib.util, "find_spec", lambda _n: None
    )
    assert ytdlp_flags.impersonate_target() is None


def test_youtube_transcript_extra_declares_curl_cffi():
    """The 429 fix only works if the impersonation dependency ships."""
    import tomllib

    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    extra = pyproject["project"]["optional-dependencies"]["youtube-transcript"]
    names = [dep.split(">")[0].split("=")[0].strip() for dep in extra]
    assert "curl_cffi" in names, (
        "curl_cffi must be part of the youtube-transcript extra, otherwise "
        "--impersonate can never be used and YouTube keeps answering 429"
    )


# --------------------------------------------------------------------------
# 3. Local ASR: child-process isolation and the OpenMP fix
# --------------------------------------------------------------------------


def test_local_asr_sets_kmp_duplicate_lib_ok():
    """The worker env must carry the OMP workaround or it aborts at import."""
    env = local_asr._child_env()
    assert env.get("KMP_DUPLICATE_LIB_OK") == "TRUE"


def test_parent_module_does_not_import_faster_whisper():
    """Importing faster_whisper in the parent risks the OpenMP clash.

    The probe in :func:`local_asr.is_available` legitimately mentions the name
    inside a ``python -c`` string, so this checks for a real *statement* rather
    than any occurrence of the substring.
    """
    src = (REPO_ROOT / "youtube_transcript" / "local_asr.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(src)
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert "faster_whisper" not in imported, (
        "local_asr.py must not import faster_whisper in the parent process; "
        "run it in the worker child instead (see _whisper_worker.py)"
    )


def test_worker_sets_kmp_before_import():
    """The worker must set the env var before importing faster_whisper."""
    src = (REPO_ROOT / "youtube_transcript" / "_whisper_worker.py").read_text(
        encoding="utf-8"
    )
    assert 'os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")' in src
    assert src.index("KMP_DUPLICATE_LIB_OK") < src.index("from faster_whisper import")


def test_transcribe_file_rejects_missing_audio(tmp_path):
    with pytest.raises(local_asr.TranscriptionError, match="not found"):
        local_asr.transcribe_file(tmp_path / "nope.wav", timeout=30)


def test_transcribe_file_surfaces_worker_failure(tmp_path, monkeypatch):
    """A non-zero worker exit must become a TranscriptionError with detail."""

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd, 3, "", "transcription failed: model not found"
        )

    monkeypatch.setattr(local_asr.subprocess, "run", fake_run)
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF....WAVE")
    with pytest.raises(local_asr.TranscriptionError, match="model not found"):
        local_asr.transcribe_file(audio, timeout=30)


def test_transcribe_file_returns_worker_text(tmp_path, monkeypatch):
    """The happy path: worker writes JSON, parent returns the text."""

    def fake_run(cmd, **kwargs):
        out = Path(cmd[cmd.index("--out") + 1])
        out.write_text(
            json.dumps({"text": "hello from whisper", "language": "en"}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(local_asr.subprocess, "run", fake_run)
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF....WAVE")
    text = local_asr.transcribe_file(audio, timeout=30)
    assert text == "hello from whisper"


def test_transcribe_file_rejects_empty_result(tmp_path, monkeypatch):
    def fake_run(cmd, **kwargs):
        out = Path(cmd[cmd.index("--out") + 1])
        out.write_text(json.dumps({"text": "   "}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(local_asr.subprocess, "run", fake_run)
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF....WAVE")
    with pytest.raises(local_asr.TranscriptionError, match="no text"):
        local_asr.transcribe_file(audio, timeout=30)


def test_worker_main_writes_result(tmp_path):
    """The worker's own main() must produce the JSON contract.

    Uses a real (silent) WAV: ctranslate2 decodes audio through ffmpeg, so a
    stub file fails with "Invalid data found when processing input" and would
    tell us nothing about the contract.
    """
    import wave

    from youtube_transcript import _whisper_worker

    audio = tmp_path / "a.wav"
    with wave.open(str(audio), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        # 0.5 s of silence at 16 kHz.
        w.writeframes(b"\x00\x00" * 8000)

    out = tmp_path / "r.json"
    rc = _whisper_worker.main(
        ["--audio", str(audio), "--model", "tiny", "--out", str(out)]
    )
    # 0 = transcribed, 2 = faster-whisper absent in this environment.
    assert rc in (0, 2), f"unexpected worker exit {rc}"
    if rc == 0:
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert "text" in payload


def test_worker_main_rejects_missing_audio(tmp_path):
    from youtube_transcript import _whisper_worker

    rc = _whisper_worker.main(
        ["--audio", str(tmp_path / "nope.wav"), "--out", str(tmp_path / "r.json")]
    )
    assert rc == 2


# --------------------------------------------------------------------------
# Pipeline ordering: captions before expensive transcription
# --------------------------------------------------------------------------


def test_get_transcript_prefers_captions(tmp_path, monkeypatch):
    """Captions are ~400x cheaper than ASR, so they must win when present."""
    calls: list[str] = []

    def fake_download(url, outdir, **kwargs):
        calls.append("captions")
        p = Path(outdir) / "v.en.vtt"
        p.write_text(_YTDLP_VTT, encoding="utf-8")
        return [p]

    monkeypatch.setattr(pipeline, "download_subtitles", fake_download)
    monkeypatch.setattr(
        pipeline,
        "transcribe_file",
        lambda *a, **k: calls.append("asr") or "should not run",
    )

    result = pipeline.get_transcript(
        "https://youtu.be/x", workdir=tmp_path, engine="auto"
    )
    assert result.source == "captions"
    assert result.word_count > 0
    assert calls == ["captions"], f"ASR must not run when captions exist: {calls}"


def test_get_transcript_falls_back_to_local_asr(tmp_path, monkeypatch):
    """No captions -> download audio and transcribe locally."""
    calls: list[str] = []

    def fake_download(url, outdir, **kwargs):
        calls.append("captions")
        return []

    def fake_audio(url, outdir, **kwargs):
        calls.append("download")
        p = Path(outdir) / "v.mp3"
        p.write_bytes(b"fake")
        return p

    def fake_transcribe(path, **kwargs):
        calls.append("asr")
        return "transcribed words"

    monkeypatch.setattr(pipeline, "download_subtitles", fake_download)
    monkeypatch.setattr("youtube_transcript.audio.download_audio", fake_audio)
    monkeypatch.setattr(pipeline, "transcribe_file", fake_transcribe)

    result = pipeline.get_transcript(
        "https://youtu.be/x", workdir=tmp_path, engine="auto"
    )
    assert result.source == "local-whisper"
    assert result.text == "transcribed words"
    assert calls == ["captions", "download", "asr"]


def test_get_transcript_captions_only_raises(tmp_path, monkeypatch):
    """engine='captions' must refuse to transcribe."""

    def fake_download(url, outdir, **kwargs):
        return []

    monkeypatch.setattr(pipeline, "download_subtitles", fake_download)
    with pytest.raises(CaptionError, match="no 'en' captions"):
        pipeline.get_transcript(
            "https://youtu.be/x", workdir=tmp_path, engine="captions"
        )


def test_transcript_word_count():
    t = pipeline.Transcript(text="one two three", source="captions")
    assert t.word_count == 3


# --------------------------------------------------------------------------
# 4. The requested language reaches Whisper in a code it accepts
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("EN", "en"),
        ("en-US", "en"),
        (" en_GB ", "en"),
        ("DE", "de"),
        ("", None),
        (None, None),
    ],
)
def test_normalize_lang_accepts_what_users_type(raw, expected):
    """``--lang EN`` is typed as readily as ``--lang en``."""
    assert local_asr.normalize_lang(raw) == expected


def test_transcribe_file_passes_only_a_lower_case_code(monkeypatch, tmp_path):
    """faster-whisper rejects 'EN'; the child must never see an upper-case code."""
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF....WAVE")
    seen: dict[str, object] = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        out = Path(cmd[cmd.index("--out") + 1])
        out.write_text(
            json.dumps({"text": "hello from whisper", "language": "en"}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(local_asr.subprocess, "run", fake_run)
    local_asr.transcribe_file(audio, language="EN", timeout=30)

    cmd = list(seen["cmd"])
    assert "--language" in cmd
    assert cmd[cmd.index("--language") + 1] == "en"


def test_get_transcript_normalizes_lang_for_the_asr_fallback(
    tmp_path, monkeypatch
):
    """--lang EN must not leak into either the caption or the ASR call."""
    seen: dict[str, object] = {}

    def fake_download(url, outdir, **kwargs):
        seen["caption_lang"] = kwargs.get("lang")
        return []

    def fake_audio(url, outdir, **kwargs):
        p = Path(outdir) / "v.mp3"
        p.write_bytes(b"fake")
        return p

    def fake_transcribe(path, **kwargs):
        seen["asr_lang"] = kwargs.get("language")
        return "transcribed words"

    monkeypatch.setattr(pipeline, "download_subtitles", fake_download)
    monkeypatch.setattr("youtube_transcript.audio.download_audio", fake_audio)
    monkeypatch.setattr(pipeline, "transcribe_file", fake_transcribe)

    result = pipeline.get_transcript(
        "https://youtu.be/x", workdir=tmp_path, lang="EN", engine="auto"
    )
    assert seen["caption_lang"] == "en"
    assert seen["asr_lang"] == "en"
    assert result.language == "en"
