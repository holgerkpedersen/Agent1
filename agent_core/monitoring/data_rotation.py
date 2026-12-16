"""Bounded rotation for append-only JSONL logs.

Several workspace data files are append-only JSONL logs that grow without
bound (``.metrics_events.jsonl``, ``.autonomous_decisions.jsonl``,
``.discrepancies.jsonl``).  This module provides one shared helper that keeps
the newest *max_lines* lines, atomically rewrites the file when it exceeds the
bound, and never raises — bookkeeping must not break the caller.

Design notes:
- Atomic rewrite via ``os.replace`` on a ``.tmp`` sibling (same pattern as
  ``run_utils.append_turn_log``'s 500-line bound).
- Missing files are a no-op; I/O failures are logged and swallowed.
- An actual rotation logs at INFO so the trim is visible, not silent.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def rotate_jsonl(path: Path | str, max_lines: int) -> bool:
    """Trim *path* to its newest *max_lines* lines. Never raises.

    Returns True when the file was rewritten (it had more than *max_lines*
    lines), False otherwise (missing, small, or I/O failure).
    """
    fp = Path(path)
    try:
        if not fp.exists():
            return False
        with open(fp, "r", encoding="utf-8", errors="replace") as fh:
            lines = [ln for ln in fh.read().splitlines() if ln.strip()]
        if len(lines) <= max_lines:
            return False
        kept = lines[-max_lines:]
        tmp = str(fp) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write("\n".join(kept) + "\n")
        os.replace(tmp, fp)
        logger.info(
            "rotated %s: kept newest %d of %d lines", fp.name, max_lines, len(lines)
        )
        return True
    except Exception:  # noqa: BLE001 — rotation must never break the caller
        logger.warning("could not rotate %s", fp, exc_info=True)
        return False


__all__ = ["rotate_jsonl"]
