"""Small-model summariser for the ``[intent N]`` display line.

The INTENT / QUIET / NORMAL transcripts explain *what the agent intends to do*.
For a shell command the heuristic renderer (``tool_loop._run_purpose``) can only
name a handful of families and otherwise prints the generic ``to execute
(command)`` — a line that says nothing about the intent behind the command.

This module turns a raw command into ONE short plain-language sentence using the
same dedicated small model the Jev decision engine uses (``settings.jev_model``,
built with ``single=True`` so it can never silently fall back to the main
reasoning model).  It is a *text* helper, not a Jev decision: Jev answers typed
one-token questions (``jev_engine``), so it cannot produce this sentence.

Everything here is fail-open: an unreachable provider, a timeout, a provider
error string or empty output yields ``""`` and the caller keeps its heuristic
phrase.  Display must never break, and an intent line is never worth a stalled
turn.

``agent_core`` namespace rule: this module never imports ``agent``.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any, Awaitable, Callable

#: Hard cap on the summarized line.  The intent line replaces a generic phrase
#: on screen, so it must stay a line — not a paragraph.
MAX_INTENT_CHARS = 140

#: Input cap for the command text sent to the small model.  A long one-liner
#: (a chained ``cd ... && pytest ... && ruff ...``) is exactly the case that
#: needs summarizing, but it is also the case that would blow a small context.
MAX_COMMAND_CHARS = 1200

#: One sample is enough: this is a deterministic description, not a decision.
_SAMPLES = 1

_SYSTEM = (
    "You describe what a shell command intends to accomplish. "
    "Reply with ONE short sentence of at most 20 words, in plain language. "
    "Say what the command is trying to achieve, not which programs it runs. "
    "No quotes, no markdown, no code, no command text, no tool names."
)

_USER = (
    "Command:\n{command}\n\n"
    "Write the single intent sentence now."
)

#: Strips wrapping quotes a small model often adds around its sentence.
_WRAP_QUOTES = "\"'`*_ \t\r\n"

#: Leading filler some small models emit despite the instruction.
_LEADING_FILLER = re.compile(
    r"^(?:the intent is|intent:|this command|the command)\s*[:\-]?\s*",
    re.IGNORECASE,
)

#: Leaked tool-call or role syntax is never a valid sentence.
_LEAK_MARKERS = ("<|tool_call", "<tool_call", "<tool_response", "assistant:")

_WHITESPACE_RE = re.compile(r"\s+")


def clean_intent_reply(raw: Any) -> str:
    """Normalize a small-model reply into a displayable one-line intent.

    Returns ``""`` when the reply carries nothing usable (provider error,
    leaked tool syntax, empty text), so the caller falls back to its heuristic
    phrase instead of printing a placeholder.
    """
    if not isinstance(raw, str):
        return ""
    text = raw.strip()
    if not text:
        return ""
    lowered = text.lower()
    if lowered.startswith("[error") or lowered.startswith("[lm studio"):
        return ""
    if any(marker in lowered for marker in _LEAK_MARKERS):
        return ""
    # Keep the FIRST non-empty line: a small model sometimes adds a second
    # explanatory paragraph that would flood the transcript.
    text = next((ln for ln in text.splitlines() if ln.strip()), "")
    text = _WHITESPACE_RE.sub(" ", text).strip(_WRAP_QUOTES)
    text = _LEADING_FILLER.sub("", text).strip(_WRAP_QUOTES)
    if not text:
        return ""
    if len(text) > MAX_INTENT_CHARS:
        text = text[: MAX_INTENT_CHARS - 3].rstrip() + "..."
    # A line that merely repeats the command adds nothing over the heuristic.
    if text.lower().startswith(("cd ", "python ", "git ", "pytest")):
        return ""
    return text


class IntentSummarizer:
    """Turn a shell command into a short intent sentence with a small model.

    The provider is injected, so this class knows nothing about settings or
    provider selection (single responsibility) and is trivially testable with a
    fake provider.
    """

    def __init__(
        self,
        provider: Any,
        *,
        timeout: float = 20.0,
        max_tokens: int = 48,
        cache_size: int = 128,
    ) -> None:
        self._provider = provider
        self._timeout = timeout
        self._max_tokens = max_tokens
        self._cache_size = cache_size
        #: command -> sentence.  Display repeats often (the same pytest/ruff
        #: command every round), so one summary per command is enough.
        self._cache: dict[str, str] = {}

    async def summarize(self, command: str) -> str:
        """The intent sentence for *command*, or ``""`` when unavailable."""
        text = str(command or "").strip()
        if not text:
            return ""
        if len(text) > MAX_COMMAND_CHARS:
            text = text[:MAX_COMMAND_CHARS]
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        sentence = clean_intent_reply(await self._ask(text))
        self._remember(text, sentence)
        return sentence

    async def _ask(self, command: str) -> str:
        """One provider call; any failure is an empty answer, never an error."""
        messages = [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": _USER.format(command=command)},
        ]
        try:
            raw = await asyncio.wait_for(
                self._provider.chat(
                    messages,
                    max_tokens=self._max_tokens,
                    disable_thinking=True,
                ),
                timeout=self._timeout,
            )
        except Exception:  # noqa: BLE001 - display must never break a turn
            return ""
        return raw if isinstance(raw, str) else ""

    def _remember(self, command: str, sentence: str) -> None:
        if not sentence:
            return
        if len(self._cache) >= self._cache_size:
            # Plain FIFO eviction: insertion order is the display order, and a
            # stale command is the one least likely to be asked again.
            self._cache.pop(next(iter(self._cache)), None)
        self._cache[command] = sentence

    async def __call__(self, command: str) -> str:
        return await self.summarize(command)


def build_intent_summary_fn(
    settings: Any = None,
) -> Callable[[str], Awaitable[str]] | None:
    """Build the ``command -> intent sentence`` callback, or ``None``.

    ``None`` means "no summariser available" (no Jev model configured, or the
    provider could not be built) and every caller keeps its heuristic phrase —
    the display degrades, it never fails.
    """
    try:
        if settings is None:
            from agent_core.config import load_agent_settings

            settings = load_agent_settings()
        from agent_core.constants import DEFAULT_JEV_MODEL
        from agent_core.llm.provider import build_provider

        model = (
            str(getattr(settings, "jev_model", "") or "") or DEFAULT_JEV_MODEL
        )
        if not model:
            return None
        override = str(getattr(settings, "jev_provider", "") or "") or None
        # single=True: pinned to the small model, no failover to the main one.
        provider = build_provider(
            settings, model, provider_override=override, single=True
        )
        summarizer = IntentSummarizer(
            provider,
            timeout=float(getattr(settings, "jev_timeout", 20.0) or 20.0),
        )
        return summarizer
    except Exception:  # noqa: BLE001 - no summariser is a valid state
        return None


__all__: list[str] = [
    "MAX_INTENT_CHARS",
    "IntentSummarizer",
    "build_intent_summary_fn",
    "clean_intent_reply",
]
