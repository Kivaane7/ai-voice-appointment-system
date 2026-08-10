"""Deterministic customer confirmation policy for booking writes."""

import re
from typing import Literal

from app.agent.booking import BookingProposal

ConfirmationDecision = Literal["CONFIRM", "REJECT", "CHANGE", "AMBIGUOUS"]

_CONFIRM = {
    "confirm",
    "yes confirm",
    "confirm booking",
    "book it",
    "yes book it",
    "proceed with booking",
}
_REJECT = {
    "reject",
    "cancel this booking",
    "no do not book",
    "dont book it",
}
_CHANGE = {
    "change",
    "change the time",
    "change the slot",
    "choose another time",
}


def _normalized_decision_text(value: str) -> str:
    normalized = value.strip().casefold().replace("’", "'")
    normalized = normalized.replace("don't", "dont")
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    return " ".join(normalized.split())


def parse_confirmation_decision(value: str) -> ConfirmationDecision:
    """Authorize writes only for a narrow, explicit customer vocabulary."""

    normalized = _normalized_decision_text(value)
    if normalized in _CONFIRM:
        return "CONFIRM"
    if normalized in _REJECT:
        return "REJECT"
    if normalized in _CHANGE:
        return "CHANGE"
    return "AMBIGUOUS"


def booking_confirmation_summary(proposal: BookingProposal) -> str:
    """Return the exact customer-safe summary shown before interruption."""

    slot = proposal.selected_slot
    customer_name = (
        proposal.customer_draft.name
        if proposal.customer_draft is not None
        else proposal.existing_customer.provided_name
        if proposal.existing_customer is not None
        else "Not provided"
    )
    location = slot.location_name or "Not specified"
    return (
        "Please confirm these booking details:\n"
        f"Service: {slot.service_name}\n"
        f"Staff: {slot.staff_name}\n"
        f"Date: {slot.start_time.date().isoformat()}\n"
        f"Time: {slot.start_time.strftime('%H:%M')} - "
        f"{slot.end_time.strftime('%H:%M')}\n"
        f"Duration: {slot.duration_minutes} minutes\n"
        f"Location: {location}\n"
        f"Customer: {customer_name}\n"
        "Say 'confirm booking' to create the appointment, or tell me what "
        "you would like to change."
    )


def booking_confirmation_payload(proposal: BookingProposal) -> dict[str, object]:
    """Return safe interrupt metadata without database IDs or hidden reasoning."""

    slot = proposal.selected_slot
    customer_name = (
        proposal.customer_draft.name
        if proposal.customer_draft is not None
        else proposal.existing_customer.provided_name
        if proposal.existing_customer is not None
        else "Not provided"
    )
    return {
        "type": "booking_confirmation",
        "proposal_id": proposal.proposal_id,
        "summary": booking_confirmation_summary(proposal),
        "booking": {
            "service": slot.service_name,
            "staff": slot.staff_name,
            "date": slot.start_time.date().isoformat(),
            "starts_at": slot.start_time.isoformat(),
            "ends_at": slot.end_time.isoformat(),
            "duration_minutes": slot.duration_minutes,
            "location": slot.location_name,
            "customer_name": customer_name,
        },
    }
