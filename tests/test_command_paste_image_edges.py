"""Edge-case coverage for the `paste_image` REPL command.

Complements ``tests/test_paste_image.py`` (which pins the file/clipboard happy
paths and the multimodal ``chat_nlp`` message shape): these tests pin the
failures — a missing Pillow, a clipboard that raises, a clipboard holding file
paths instead of an image, an unreadable image file, the ``--desc``/``--prompt``
flag handling, and the quoted-path stripping.

Nothing here needs Pillow to be installed or usable: the clipboard module is
injected through ``sys.modules``, so the branches run on any machine.
"""

from __future__ import annotations

import asyncio
import base64
import sys
import types

import pytest

from agent_core.commands import paste_image_cmd
from agent_core.commands.paste_image_cmd import (
    PasteImageCommand,
    encode_clipboard_image,
)


class _Recorder:
    """Stub agent that records the multimodal dispatch."""

    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def chat_nlp(self, user_input: str, images: list[str] | None = None) -> str:
        self.sent.append({"user_input": user_input, "images": images})
        return "ok"


def _run(args: list[str], agent: _Recorder) -> bool:
    return asyncio.run(PasteImageCommand().execute(list(args), agent))


def _install_fake_pil(monkeypatch: pytest.MonkeyPatch, grabclipboard) -> None:
    """Inject a fake ``PIL.ImageGrab`` so no real Pillow is needed."""
    grab_mod = types.ModuleType("PIL.ImageGrab")
    grab_mod.grabclipboard = grabclipboard
    pil_pkg = types.ModuleType("PIL")
    pil_pkg.ImageGrab = grab_mod
    monkeypatch.setitem(sys.modules, "PIL", pil_pkg)
    monkeypatch.setitem(sys.modules, "PIL.ImageGrab", grab_mod)


class _FakeImage:
    """Clipboard image whose ``save`` writes deterministic bytes."""

    def save(self, buf, format: str = "PNG") -> None:  # noqa: A002 - PIL shape
        buf.write(b"\x89PNG\r\n\x1a\nFAKE")


class _RaisingImage:
    """Clipboard image whose ``save`` fails, as a broken Pillow would."""

    def save(self, buf, format: str = "PNG") -> None:  # noqa: A002 - PIL shape
        raise OSError("encoder unavailable")


def test_metadata_advertises_both_text_flags() -> None:
    cmd = PasteImageCommand()
    assert cmd.name == "paste_image"
    help_text = cmd.help_text
    assert "paste_image" in help_text
    assert "--desc" in help_text and "--prompt" in help_text


def test_clipboard_returns_none_when_pillow_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No Pillow -> degrade to None, never raise at the prompt."""
    monkeypatch.setitem(sys.modules, "PIL", None)
    assert encode_clipboard_image() is None


def test_clipboard_returns_none_when_grab_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom():
        raise RuntimeError("clipboard locked by another process")

    _install_fake_pil(monkeypatch, _boom)
    assert encode_clipboard_image() is None


def test_clipboard_returns_none_when_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_pil(monkeypatch, lambda: None)
    assert encode_clipboard_image() is None


def test_clipboard_returns_none_for_copied_file_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On Windows a copied file yields a path list, not an image."""
    _install_fake_pil(monkeypatch, lambda: ["C:/tmp/a.png"])
    assert encode_clipboard_image() is None


def test_clipboard_returns_none_when_encoding_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_pil(monkeypatch, lambda: _RaisingImage())
    assert encode_clipboard_image() is None


def test_clipboard_encodes_an_image_as_png_data_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_pil(monkeypatch, lambda: _FakeImage())
    url, mime = encode_clipboard_image()  # type: ignore[misc]
    assert mime == "image/png"
    prefix = "data:image/png;base64,"
    assert url.startswith(prefix)
    assert base64.b64decode(url[len(prefix) :]) == b"\x89PNG\r\n\x1a\nFAKE"


def test_quoted_path_is_stripped_before_the_file_check(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`paste_image "img.png"` (REPL quotes) resolves to the real file."""
    image = tmp_path / "shot.png"
    image.write_bytes(b"not-a-real-png")
    agent = _Recorder()
    monkeypatch.setattr(
        paste_image_cmd,
        "encode_image_file",
        lambda _p: ("data:image/png;base64,QQ==", "image/png"),
    )
    assert _run([f'"{image}"'], agent) is True
    assert agent.sent and agent.sent[0]["images"] == ["data:image/png;base64,QQ=="]
    assert "[debug] Path stripped" in capsys.readouterr().out


def test_missing_image_file_is_reported(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    agent = _Recorder()
    missing = tmp_path / "nope.png"
    assert _run([str(missing)], agent) is True
    assert f"Image file not found at absolute path: {missing}" in (
        capsys.readouterr().out
    )
    assert agent.sent == []


def test_unreadable_image_reports_the_read_error(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    image = tmp_path / "shot.png"
    image.write_bytes(b"x")

    def _broken(_path: str):
        raise PermissionError("file is locked")

    monkeypatch.setattr(paste_image_cmd, "encode_image_file", _broken)
    agent = _Recorder()
    assert _run([str(image)], agent) is True
    assert "Could not read image: file is locked" in capsys.readouterr().out
    assert agent.sent == []


def test_empty_clipboard_explains_the_two_ways_forward(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(paste_image_cmd, "encode_clipboard_image", lambda: None)
    agent = _Recorder()
    assert _run([], agent) is True
    out = capsys.readouterr().out
    assert "No image on the clipboard" in out
    assert "paste_image [path]" in out
    assert agent.sent == []


def test_prompt_flag_without_a_value_is_reported(
    capsys: pytest.CaptureFixture[str],
) -> None:
    agent = _Recorder()
    assert _run(["--prompt"], agent) is True
    assert "--prompt requires a quoted text argument" in capsys.readouterr().out
    assert agent.sent == []


def test_clipboard_path_reports_the_encoded_size(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    url = "data:image/png;base64," + "A" * 3000
    monkeypatch.setattr(
        paste_image_cmd, "encode_clipboard_image", lambda: (url, "image/png")
    )
    agent = _Recorder()
    assert _run([], agent) is True
    out = capsys.readouterr().out
    assert "[image] loaded from clipboard (image/png" in out
    assert agent.sent == [{"user_input": "", "images": [url]}]
