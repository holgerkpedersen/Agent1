"""Warn-once helpers for the optional seams in the monitoring layer.

Several dashboard surfaces can fail without breaking a request: the metrics
refresh hook, the ``git log`` commit panel, the wiki stats panel, the
reasoning/token capture in the chat transport.  Each keeps its fail-open
contract — a broken optional dependency may never 500 a poll — but returning an
empty value with no trace makes "nothing to show" identical to "this seam is
broken".  That ambiguity is how the dead metric references fixed in
``harnessfix.scoring`` survived for months.

These surfaces are also HIGH frequency: the dashboard polls on a timer and the
chat transport runs once per message.  Logging every occurrence would turn one
persistent defect into thousands of identical lines and bury the rest of the
log.  ``warn_once`` therefore logs the FIRST occurrence of a distinct failure
(at WARNING, traceback attached) and stays quiet afterwards; ``seam_ok``
forgets the latch when the seam works again, so a failure that recovers and
later breaks again is reported again.
"""

from __future__ import annotations

import logging
from typing import Dict

#: Seam warnings already emitted, as ``{key: "<ExcType>: <message>"}``.
_WARNED: Dict[str, str] = {}


def warn_once(
    logger: logging.Logger, key: str, what: str, exc: BaseException
) -> None:
    """Log ``what`` plus ``exc`` at WARNING, once per distinct failure.

    Distinct details for the same ``key`` are logged separately, so a seam
    failing in a NEW way is never hidden by a stale latch entry.
    """
    detail = f"{type(exc).__name__}: {exc}"
    if _WARNED.get(key) == detail:
        return
    _WARNED[key] = detail
    logger.warning("%s (%s)", what, detail, exc_info=True)


def seam_ok(key: str) -> None:
    """Forget the latch for ``key``: the seam produced a usable result."""
    _WARNED.pop(key, None)


def reset() -> None:
    """Drop every latch. For tests: the registry otherwise lives on."""
    _WARNED.clear()
