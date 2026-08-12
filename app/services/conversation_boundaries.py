"""Shared deterministic conversation boundary helpers."""

from __future__ import annotations

import re


_APPOINTMENT_SCOPE_BOUNDARY = (
    "I'm focused on appointment-related help, so I can't help with that. "
    "Your appointment request is still in progress whenever you're ready to continue."
)


def appointment_scope_boundary_response(message: str) -> str | None:
    """Return a controlled boundary for clearly unrelated questions.

    This intentionally stays conservative. It catches common general-knowledge
    and non-appointment questions without absorbing malformed field attempts
    such as bad dates, phone numbers, or candidate selections.
    """

    normalized = " ".join(message.casefold().strip(" .!?").split())
    if re.search(
        r"\b(football|cricket|match|score|weather|news|president|movie|"
        r"recipe|joke|capital of|stock|bitcoin)\b",
        normalized,
    ):
        return _APPOINTMENT_SCOPE_BOUNDARY
    if re.search(
        r"\bwho\s+is\b|\bwho\s+is\s+(?:the\s+)?(?:.+\s+)?(?:cm|chief minister)\b",
        normalized,
    ):
        return _APPOINTMENT_SCOPE_BOUNDARY
    if re.search(
        r"\b(?:i\s+(?:want|wanna)\s+to\s+know\s+about|"
        r"tell\s+me\s+about|can\s+you\s+tell\s+me\s+about)\b",
        normalized,
    ) and not re.search(
        r"\b(services?|appointment|appointments|availability|available|"
        r"book|booking|cancel|cancellation|reschedule|view|staff|"
        r"business|office|hours?)\b",
        normalized,
    ):
        return _APPOINTMENT_SCOPE_BOUNDARY
    return None
