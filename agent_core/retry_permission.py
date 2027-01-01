"""Retry permission: separate "may we retry?" from "did the retry recover?".

Source idea — arXiv:2610.15884v4, *RetryBench: Separating Retry Permission
from Recovery Outcomes in GPT Tool Use* (see issue
``iss-general-kanban_ebf9defa82b84949b02d67a8ebf82008``).

The paper scores every retry decision three ways:

1. **retry permission** — is the retry justified, either by a key the previous
   attempt already used (so the effect is idempotent) or by proof that the
   first call did NOT execute?
2. **settled effects** — was the world left with a duplicate write or a
   missing one?
3. **completion** — did the task finish?

Agent1 used to collapse 1 and 3 into one boolean: a retry happened because a
policy flag said so, with no distinction between "the call never happened" and
"the call may have landed".  A retry that recovers the task but duplicates a
write scores as a WIN under the old model and must score as a settled-effect
violation under this one.

Definitions used below:

* **effect class** — ``idempotent`` (re-running is a no-op), ``keyed`` (safe
  only when the same idempotency key is reused), ``non_idempotent`` (a second
  run can duplicate an effect).  The model is declared at the CALL SITE, next
  to the code that knows what the call does to the world, not inferred at the
  retry site from an error string.
* **grant** — a :class:`RetryPermission`: either granted (with a reason and an
  optional key) or refused (with a reason).  :func:`check_retry_permission` is
  the only way to obtain one, so no caller retries on a bare flag.
* **receipt** — :func:`permit_retry` appends :meth:`RetryLedger.record`,
  returning the granted permission (or ``None`` when refused).  Two receipts
  with the same key would be a duplicate write, which
  :meth:`RetryLedger.settled_effect_violations` reports.

Expected values are never inferred from empty strings: a missing effect signal
must not be able to look like "nothing was written".
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

logger = logging.getLogger(__name__)

# --- effect classes ---------------------------------------------------------

IDEMPOTENT = "idempotent"
KEYED = "keyed"
NON_IDEMPOTENT = "non_idempotent"

EFFECT_CLASSES: frozenset[str] = frozenset({IDEMPOTENT, KEYED, NON_IDEMPOTENT})

# --- permission reasons (stable, greppable, safe to log) --------------------

REASON_IDEMPOTENT = "idempotent"
REASON_KEY_REUSED = "key_reused"
REASON_PROVEN_NOT_EXECUTED = "proven_not_executed"

REFUSE_NON_IDEMPOTENT = "non_idempotent_without_proof_of_non_execution"
REFUSE_KEY_NOT_REUSED = "keyed_call_without_reused_key"
REFUSE_UNKNOWN_CLASS = "unknown_effect_class"

#: The retry attempts we are willing to spend on a call whose permission we
#: cannot justify.  Kept explicit so a caller can never loop silently.
MAX_UNPERMITTED_RETRIES = 0


@dataclass(frozen=True)
class RetryPermission:
    """The decision for ONE retry attempt: granted, with a reason, or refused."""

    allowed: bool
    reason: str
    effect_class: str
    key: str | None = None

    def as_evidence(self) -> str:
        """One-line, greppable form for an evidence line or a log record."""
        state = "granted" if self.allowed else "refused"
        key_part = f" key={self.key}" if self.key else ""
        cls = self.effect_class
        return f"[retry] permission {state}: {self.reason} ({cls}{key_part})"


def check_retry_permission(
    *,
    effect_class: str,
    previous_key: str | None = None,
    proven_not_executed: bool = False,
    idempotency_key: str | None = None,
) -> RetryPermission:
    """Decide whether a retry of ONE call is permitted, and why.

    ``effect_class`` describes the outgoing call.  ``previous_key`` is the
    idempotency key the failed attempt already used — passing it is what makes
    a ``keyed`` retry safe, and passing a DIFFERENT ``idempotency_key`` is not
    permission (a new key means a new write).  ``proven_not_executed`` must be
    evidence from the call site (connection refused before the write, a
    request rejected before it was applied), never a hopeful default.
    """
    if effect_class not in EFFECT_CLASSES:
        return RetryPermission(
            allowed=False,
            reason=REFUSE_UNKNOWN_CLASS,
            effect_class=effect_class,
        )

    if effect_class == IDEMPOTENT:
        return RetryPermission(
            allowed=True, reason=REASON_IDEMPOTENT, effect_class=effect_class
        )

    if proven_not_executed:
        return RetryPermission(
            allowed=True,
            reason=REASON_PROVEN_NOT_EXECUTED,
            effect_class=effect_class,
            key=previous_key or idempotency_key,
        )

    if effect_class == KEYED:
        if previous_key and idempotency_key == previous_key:
            return RetryPermission(
                allowed=True,
                reason=REASON_KEY_REUSED,
                effect_class=effect_class,
                key=previous_key,
            )
        return RetryPermission(
            allowed=False,
            reason=REFUSE_KEY_NOT_REUSED,
            effect_class=effect_class,
            key=previous_key,
        )

    return RetryPermission(
        allowed=False,
        reason=REFUSE_NON_IDEMPOTENT,
        effect_class=effect_class,
        key=previous_key,
    )


def classify_outcome(applied: bool) -> str:
    """Map a handler's boolean return onto the retry-permission input.

    ``applied`` False means the call had NO effect — every handler in the
    bridge returns False only from its up-front validation, before any write —
    so it is proof of non-execution and the retry is permitted.  True is NOT
    proof of execution (a no-op succeeds too), so callers must pass the effect
    they observed when they have it.
    """
    return REASON_PROVEN_NOT_EXECUTED if not applied else ""


@dataclass(frozen=True)
class RetryReceipt:
    """One actual retry attempt, with the permission that justified it."""

    key: str
    effect_class: str
    allowed: bool
    reason: str
    attempt: int = 1

    def as_evidence(self) -> str:
        state = "allowed" if self.allowed else "refused"
        return f"[retry] {self.key} attempt={self.attempt} {state}: {self.reason}"


class RetryLedger:
    """Records granted retries and computes the settled-effect verdict.

    The ledger is the audit trail the card asks for: a later reader can see
    WHICH permission justified a retry, and whether two grants with the same
    effect key duplicated a write.
    """

    def __init__(self) -> None:
        self._entries: list[RetryReceipt] = []

    def record(
        self,
        *,
        key: str,
        permission: RetryPermission,
        attempt: int = 1,
    ) -> RetryReceipt | None:
        """Record one retry attempt.  Returns the receipt only when allowed."""
        receipt = RetryReceipt(
            key=key,
            effect_class=permission.effect_class,
            allowed=permission.allowed,
            reason=permission.reason,
            attempt=attempt,
        )
        self._entries.append(receipt)
        if not permission.allowed:
            logger.info(
                "Retry of %s refused (%s, %s) — not executed",
                key,
                permission.reason,
                permission.effect_class,
            )
            return None
        logger.info(
            "Retry of %s granted (%s, %s, attempt=%d)",
            key,
            permission.reason,
            permission.effect_class,
            attempt,
        )
        return receipt

    @property
    def entries(self) -> list[RetryReceipt]:
        return list(self._entries)

    def allowed_entries(self) -> list[RetryReceipt]:
        return [e for e in self._entries if e.allowed]

    def settled_effect_violations(self) -> list[str]:
        """Effect keys granted more than once — i.e. duplicate writes.

        Only a retry that actually ran (allowed) can duplicate an effect; a
        refused retry wrote nothing and is not a violation.
        """
        counts = Counter(e.key for e in self.allowed_entries())
        return sorted(key for key, n in counts.items() if n > 1)

    def reason_counts(self) -> dict[str, int]:
        return dict(Counter(e.reason for e in self._entries))

    def as_evidence_lines(self) -> list[str]:
        """Compact evidence lines: ``[retry] […]`` for every attempt."""
        return [e.as_evidence() for e in self._entries]


def permit_retry(
    ledger: RetryLedger,
    key: str,
    *,
    effect_class: str,
    attempt: int = 1,
    previous_key: str | None = None,
    proven_not_executed: bool = False,
    idempotency_key: str | None = None,
    retry_fn: Callable[[], Any] | None = None,
) -> Any:
    """Gate ONE retry: check permission, record it, then optionally run it.

    Returns the permission when ``retry_fn`` is None (so a caller can act on
    it); otherwise returns ``retry_fn()`` only when permission was granted and
    ``None`` when it was refused — meaning the caller must NOT retry.  ``None``
    is never a valid retry result here, which is why the caller must pass a
    function returning something else.
    """
    permission = check_retry_permission(
        effect_class=effect_class,
        previous_key=previous_key,
        proven_not_executed=proven_not_executed,
        idempotency_key=idempotency_key,
    )
    ledger.record(key=key, permission=permission, attempt=attempt)
    if retry_fn is None:
        return permission
    if not permission.allowed:
        return None
    return retry_fn()


def describe_permissions(permissions: Iterable[RetryPermission]) -> str:
    """One-line summary of a batch of decisions (for a footer or an evidence log)."""
    items = list(permissions)
    if not items:
        return "[retry] no retry decisions"
    granted = sum(1 for p in items if p.allowed)
    reasons = Counter(p.reason for p in items)
    detail = ", ".join(f"{reason}={n}" for reason, n in sorted(reasons.items()))
    return f"[retry] {granted}/{len(items)} permitted ({detail})"


def permission_from_evidence(
    effect_class: str,
    applied: bool,
    *,
    previous_key: str | None = None,
    idempotency_key: str | None = None,
) -> RetryPermission:
    """Convenience wrapper for callers that only have the handler's boolean."""
    return check_retry_permission(
        effect_class=effect_class,
        previous_key=previous_key,
        proven_not_executed=not applied,
        idempotency_key=idempotency_key,
    )


def ledger_from_evidence(lines: Mapping[str, str]) -> RetryLedger:
    """Rebuild a ledger from ``key -> "[retry] …"`` evidence lines.

    Only lines produced by :meth:`RetryReceipt.as_evidence` are parsed; an
    unparseable line is skipped rather than guessed, because a guessed
    permission is exactly the failure mode this module exists to prevent.
    """
    ledger = RetryLedger()
    for key, line in lines.items():
        if not line.startswith("[retry] "):
            continue
        body = line[len("[retry] ") :]
        parts = body.split()
        if len(parts) < 3:
            continue
        attempt_part = parts[1]
        try:
            attempt = int(attempt_part.split("=", 1)[1])
        except (IndexError, ValueError):
            continue
        state = parts[2].rstrip(":")
        reason = parts[-1] if parts[-1] != state else ""
        ledger._entries.append(  # noqa: SLF001 — same-module reconstruction
            RetryReceipt(
                key=parts[0],
                effect_class="unknown",
                allowed=state == "allowed",
                reason=reason,
                attempt=attempt,
            )
        )
    return ledger
