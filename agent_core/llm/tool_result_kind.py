"""Classification of tool results: error vs. evidence.

Shared by the tool loop (consecutive-failure guard) and the NORMAL display
layer (red ✗ vs. green ✓), so it lives in its own tiny module to avoid a
circular import between ``tool_loop`` and ``tool_loop_display``.
"""

from __future__ import annotations

#: Prefixes the loop itself puts on a FAILED tool result (the string fed back
#: to the model).  Both spellings are recognised: the current one carries the
#: exception type — ``"Tool error (<ExcType>): <msg>"`` (the accepted
#: tool-interface-error-detail repair) — and the legacy bare ``"Tool error:"``
#: is kept so results coming from tools that build the message themselves
#: still count.  Matching only the legacy prefix silently disabled the
#: consecutive-failure guard for every RAISED exception.
_TOOL_ERROR_PREFIXES = ("Tool error:", "Tool error (")


def is_tool_error_result(text: str) -> bool:
    """True if *text* is an error result the loop itself produced.

    Recognises the current ``"Tool error (<ExcType>): ..."`` form as well as
    the legacy ``"Tool error: ..."`` one (see ``_TOOL_ERROR_PREFIXES``).
    """
    return text.startswith(_TOOL_ERROR_PREFIXES)
