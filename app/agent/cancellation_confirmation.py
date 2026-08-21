"""Context-bound customer confirmation policy for cancellation writes."""

import re
from typing import Literal

from app.agent.cancellation import CancellationProposal
from app.services.display_formatting import friendly_date, friendly_time_range

CancellationDecision = Literal["CONFIRM", "REJECT", "AMBIGUOUS"]

_CONFIRM = {
    "yes",
    "yeah",
    "yep",
    "yes please",
    "yes this one",
    "yes confirm",
    "confirm",
    "confirmed",
    "confirm it",
    "go ahead",
    "okay",
    "ok",
    "okay confirm",
    "oki confirm",
    "ok confirm",
    "yeah confirm",
    "please confirm",
    "confirm cancellation",
    "cancel it",
    "yes cancel it",
    "proceed",
    "mhm",
    "mm hmm",
    "uh huh",
}
_REJECT = {
    "no",
    "no thanks",
    "not yet",
    "keep it",
    "dont cancel",
    "do not cancel",
    "never mind",
    "nevermind",
    "stop",
    "forget it",
    "leave it",
    "dont do that",
    "do not do that",
    "thats wrong",
}

# Priority negation signal, checked before the fuzzy confirm-token fallback -
# see app.agent.confirmation for the identical rationale used in booking
# confirmation. Deliberately excludes "cancel"/"cancelled": those words are
# themselves the AFFIRMATIVE intent in this flow ("cancel it" means yes,
# cancel the appointment), unlike in booking confirmation.
_NEGATION_SIGNAL_PATTERN = re.compile(
    r"\b(no|not|dont|wrong|incorrect|mistake|stop|forget|never|leave|keep)\b"
)
_CONFIRM_TOKEN_PATTERN = re.compile(r"\bconfirm(?:ed)?\b")


def _normalize(value: str) -> str:
    normalized = value.strip().casefold().replace("don't", "dont")
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    return " ".join(normalized.split())


def decide_cancellation_with_context(
    value: str,
    cancellation_flow: dict | None,
    pending_proposal: dict | None,
) -> CancellationDecision:
    """Authorize only an exact pending cancellation proposal."""

    if not cancellation_flow or not pending_proposal:
        return "AMBIGUOUS"
    flow_proposal = cancellation_flow.get("proposal") or {}
    pending_id = pending_proposal.get("proposal_id")
    if (
        cancellation_flow.get("confirmation_state") != "pending_confirmation"
        or not pending_id
        or flow_proposal.get("proposal_id") != pending_id
    ):
        return "AMBIGUOUS"
    normalized = _normalize(value)
    if normalized in _REJECT or _NEGATION_SIGNAL_PATTERN.search(normalized):
        return "REJECT"
    if normalized in _CONFIRM:
        return "CONFIRM"
    if _CONFIRM_TOKEN_PATTERN.search(normalized):
        return "CONFIRM"
    return "AMBIGUOUS"


def cancellation_confirmation_summary(proposal: CancellationProposal) -> str:
    appointment = proposal.appointment
    location = appointment.location_name or "Not specified"
    return (
        "Please confirm this appointment cancellation:\n"
        f"Reference: {appointment.appointment_reference}\n"
        f"Service: {appointment.service_name}\n"
        f"Staff: {appointment.staff_name}\n"
        f"Date: {friendly_date(appointment.starts_at)}\n"
        f"Time: {friendly_time_range(appointment.starts_at, appointment.ends_at)}\n"
        f"Location: {location}\n"
        "Would you like me to cancel this appointment? Say yes to cancel, or no to keep it."
    )


def cancellation_confirmation_payload(
    proposal: CancellationProposal,
) -> dict[str, object]:
    appointment = proposal.appointment
    return {
        "type": "cancellation_confirmation",
        "proposal_id": proposal.proposal_id,
        "summary": cancellation_confirmation_summary(proposal),
        "appointment": {
            "reference": appointment.appointment_reference,
            "service": appointment.service_name,
            "staff": appointment.staff_name,
            "date": appointment.starts_at.date().isoformat(),
            "starts_at": appointment.starts_at.isoformat(),
            "ends_at": appointment.ends_at.isoformat(),
            "location": appointment.location_name,
        },
    }
