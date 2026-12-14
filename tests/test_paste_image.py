"""paste_image command + multimodal chat_history handling (decision: vision).

Regression coverage for:
- ``PasteImageCommand`` encoding a file / clipboard and dispatching to chat_nlp
- ``Agent.chat_nlp`` building an OpenAI-format image_url content block
- ``_strip_image_blocks`` removing base64 blobs from persisted history

Pillow is an optional dependency (``pip install -e .[vision]``); the tests that
need it are skipped with a clear reason when it is absent, mirroring the
library's own graceful degradation in ``paste_image_cmd.encode_clipboard_image``.
"""

import base64
from pathlib import Path
from unittest.mock import patch

import pytest

from agent import Agent
from agent_core.history_compaction import _strip_image_blocks
from agent_core.commands.paste_image_cmd import (
    PasteImageCommand,
    encode_image_file,
)


def _pil_usable() -> bool:
    """True only when Pillow can actually build an image, not just be imported.

    ``import PIL`` succeeds on a half-installed Pillow: the pure-Python package
    and the compiled ``_imaging`` extension can come from different versions
    (two installs on one machine interleaving on ``sys.path``). Importing
    ``PIL`` then works, but ``Image.new`` raises
    ``ImportError: The _imaging extension was built for another version ...``.
    Probing a real operation turns that environmental breakage into a skip
    with a clear reason instead of an error in the middle of the suite.
    """
    try:
        from PIL import Image

        Image.new("RGB", (1, 1)).tobytes()
    except Exception:  # noqa: BLE001 - any failure means "not usable here"
        return False
    return True


_HAS_PIL = _pil_usable()

#: Marker for the tests that genuinely build/decode PNGs via Pillow.
needs_pil = pytest.mark.skipif(
    not _HAS_PIL,
    reason=(
        "pillow not installed or unusable — vision tests need "
        "'pip install -e .[vision]'"
    ),
)


def test_pil_probe_rejects_a_half_installed_pillow():
    """The vision gate must SKIP a broken Pillow, never error mid-suite.

    ``import PIL`` succeeds when the pure-Python package and the compiled
    ``_imaging`` extension come from different Pillow versions (two installs on
    one machine interleaving on ``sys.path``). A gate that only imports
    therefore admitted three tests that then errored inside a full run
    (observed: ``Core version: 13.0.0, Pillow version: 12.3.0``), while the
    same file passed when run alone.

    The failure is reproduced the way it actually happens: the import works and
    the FIRST real image operation raises. Stubbing ``sys.modules`` cannot
    stand in for this — ``from PIL import Image`` returns the attribute already
    bound on the package and never re-consults ``sys.modules``.
    """
    pil_image = pytest.importorskip("PIL.Image")

    def _broken_extension(*_args, **_kwargs):
        raise ImportError(
            "The _imaging extension was built for another version of Pillow"
        )

    with patch.object(pil_image, "new", _broken_extension):
        assert _pil_usable() is False


def _make_png(tmp_path: Path) -> Path:
    """Write a tiny valid PNG and return its path."""
    from PIL import Image

    p = tmp_path / "shot.png"
    Image.new("RGB", (4, 4), color=(10, 20, 30)).save(p, format="PNG")
    return p


@needs_pil
def test_encode_image_file_returns_data_url():
    import io

    from PIL import Image

    p = _make_png(Path("."))  # not used; build bytes directly instead
    p.unlink(missing_ok=True)
    buf = io.BytesIO()
    Image.new("RGB", (2, 2), color=(1, 2, 3)).save(buf, format="PNG")
    data = buf.getvalue()
    path = Path("tests/_tmp_enc.png")
    path.write_bytes(data)
    try:
        url, mime = encode_image_file(str(path))
        assert mime == "image/png"
        assert url.startswith("data:image/png;base64,")
        decoded = base64.b64decode(url.split(",", 1)[1])
        assert decoded == data
    finally:
        path.unlink(missing_ok=True)


def test_encode_image_file_reports_missing_file():
    with pytest.raises(FileNotFoundError):
        encode_image_file("tests/_does_not_exist_12345.png")


def test_strip_image_blocks_drops_pure_image_messages():
    messages = [
        {"role": "system", "content": "SYS"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AAAA"},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,BBBB"},
                },
            ],
        },
        {"role": "assistant", "content": "ok"},
    ]
    stripped = _strip_image_blocks(messages)
    assert len(stripped) == 3
    # system preserved
    assert stripped[0]["role"] == "system"
    # mixed message keeps text, loses image block
    assert stripped[1]["content"] == [{"type": "text", "text": "look"}]
    # assistant preserved
    assert stripped[2]["role"] == "assistant"


def test_strip_image_blocks_leaves_plain_messages_untouched():
    messages = [
        {"role": "user", "content": "plain text"},
        {"role": "assistant", "content": "reply"},
    ]
    assert _strip_image_blocks(messages) == messages


def test_chat_nlp_builds_multimodal_user_message():
    """chat_nlp must attach image_url content blocks when images are passed."""
    agent = Agent(workspace=".")
    captured: dict = {}

    async def fake_llm_chat(messages, tools=None, **kwargs):
        captured["messages"] = messages
        return "image answer"

    agent.llm.chat = fake_llm_chat  # type: ignore[assignment]

    async def fake_run(self, messages, **kwargs):
        # Mirror the real ToolLoopRunner contract: return (text, messages).
        return "image answer", list(messages)

    with patch(
        "agent_core.llm.tool_loop.ToolLoopRunner.run",
        new=fake_run,
    ):
        import asyncio

        asyncio.run(agent.chat_nlp("describe", images=["data:image/png;base64,ZZZ"]))

    # The user turn we appended carries a multimodal content array.
    user_msgs = [m for m in agent._chat_history if m.get("role") == "user"]
    assert user_msgs
    last = user_msgs[-1]["content"]
    assert isinstance(last, list)
    types = [b.get("type") for b in last]
    assert "text" in types
    assert types.count("image_url") == 1
    assert last[-1]["image_url"]["url"] == "data:image/png;base64,ZZZ"


@needs_pil
def test_paste_image_command_reads_file_and_dispatches():
    """paste_image <path> encodes the file and calls chat_nlp with images."""
    agent = Agent(workspace=".")
    img_path = _make_png(Path("tests"))
    sent: dict = {}

    async def fake_chat_nlp(user_input, images=None):
        sent["user_input"] = user_input
        sent["images"] = images

    with patch.object(agent, "chat_nlp", side_effect=fake_chat_nlp):
        import asyncio

        ok = asyncio.run(PasteImageCommand().execute([str(img_path)], agent))
    assert ok is True
    assert sent["images"] and sent["images"][0].startswith("data:image/png;base64,")
    img_path.unlink(missing_ok=True)


def test_paste_image_command_clipboard_fallback():
    """With no path arg, the command grabs the clipboard image."""
    agent = Agent(workspace=".")
    sent: dict = {}

    async def fake_chat_nlp(user_input, images=None):
        sent["images"] = images

    fake_url = "data:image/png;base64,CLIP"
    with (
        patch.object(agent, "chat_nlp", side_effect=fake_chat_nlp),
        patch(
            "agent_core.commands.paste_image_cmd.encode_clipboard_image",
            return_value=(fake_url, "image/png"),
        ),
    ):
        import asyncio

        ok = asyncio.run(PasteImageCommand().execute([], agent))
    assert ok is True
    assert sent["images"] == [fake_url]


def test_paste_image_command_reports_empty_clipboard():
    """No clipboard image and no path → clear error, no dispatch."""
    agent = Agent(workspace=".")
    dispatched = {"called": False}

    async def fake_chat_nlp(user_input, images=None):
        dispatched["called"] = True

    with (
        patch.object(agent, "chat_nlp", side_effect=fake_chat_nlp),
        patch(
            "agent_core.commands.paste_image_cmd.encode_clipboard_image",
            return_value=None,
        ),
    ):
        import asyncio

        ok = asyncio.run(PasteImageCommand().execute([], agent))
    assert ok is True
    assert dispatched["called"] is False


def test_paste_image_desc_flag_no_path_uses_clipboard():
    """`paste_image --desc "..."` (no path) extracts the prompt, uses the clipboard.

    Regression: --desc used to be unrecognised and misread as a file path, so
    the command failed with "Image file not found at absolute path: ...--desc".
    """
    agent = Agent(workspace=".")
    sent: dict = {}

    async def fake_chat_nlp(user_input, images=None):
        sent["user_input"] = user_input
        sent["images"] = images

    fake_url = "data:image/png;base64,CLIP"
    with (
        patch.object(agent, "chat_nlp", side_effect=fake_chat_nlp),
        patch(
            "agent_core.commands.paste_image_cmd.encode_clipboard_image",
            return_value=(fake_url, "image/png"),
        ),
    ):
        import asyncio

        ok = asyncio.run(
            PasteImageCommand().execute(["--desc", "what is in this image?"], agent)
        )
    assert ok is True
    assert sent["user_input"] == "what is in this image?"
    assert sent["images"] == [fake_url]


@needs_pil
def test_paste_image_desc_flag_with_path():
    """`paste_image <path> --desc "..."` extracts both the path and the prompt."""
    agent = Agent(workspace=".")
    img_path = _make_png(Path("tests"))
    sent: dict = {}

    async def fake_chat_nlp(user_input, images=None):
        sent["user_input"] = user_input
        sent["images"] = images

    with patch.object(agent, "chat_nlp", side_effect=fake_chat_nlp):
        import asyncio

        ok = asyncio.run(
            PasteImageCommand().execute([str(img_path), "--desc", "describe it"], agent)
        )
    assert ok is True
    assert sent["user_input"] == "describe it"
    assert sent["images"] and sent["images"][0].startswith("data:image/png;base64,")
    img_path.unlink(missing_ok=True)


def test_paste_image_prompt_flag_still_works():
    """--prompt remains a working alias for the text flag (back-compat)."""
    agent = Agent(workspace=".")
    sent: dict = {}

    async def fake_chat_nlp(user_input, images=None):
        sent["user_input"] = user_input
        sent["images"] = images

    fake_url = "data:image/png;base64,CLIP"
    with (
        patch.object(agent, "chat_nlp", side_effect=fake_chat_nlp),
        patch(
            "agent_core.commands.paste_image_cmd.encode_clipboard_image",
            return_value=(fake_url, "image/png"),
        ),
    ):
        import asyncio

        ok = asyncio.run(PasteImageCommand().execute(["--prompt", "hi"], agent))
    assert ok is True
    assert sent["user_input"] == "hi"
    assert sent["images"] == [fake_url]


def test_paste_image_desc_flag_requires_value():
    """`paste_image --desc` with no value → clear error, no dispatch."""
    agent = Agent(workspace=".")
    dispatched = {"called": False}

    async def fake_chat_nlp(user_input, images=None):
        dispatched["called"] = True

    with patch.object(agent, "chat_nlp", side_effect=fake_chat_nlp):
        import asyncio

        ok = asyncio.run(PasteImageCommand().execute(["--desc"], agent))
    assert ok is True
    assert dispatched["called"] is False
