"""Deterministic customer confirmation policy for booking writes."""

import re
from typing import Literal

from app.agent.booking import BookingProposal
from app.services.display_formatting import friendly_date, friendly_time_range

ConfirmationDecision = Literal["CONFIRM", "REJECT", "CHANGE", "AMBIGUOUS"]

_CONFIRM = {
    "book it",
    "confirm",
    "confirm it",
    "yes confirm",
    "okay confirm",
    "oki confirm",
    "ok confirm",
    "yeah confirm",
    "yes this one",
    "confirm booking",
    "yes book it",
    "proceed with booking",
}
_REJECT = {
    "reject",
    "cancel this booking",
    "no do not book",
    "dont book it",
    "never mind",
    "nevermind",
    "stop",
    "forget it",
    "leave it",
    "dont do that",
    "do not do that",
}
_CHANGE = {
    "change",
    "change the time",
    "change the slot",
    "choose another time",
}

# Natural short affirmatives and negatives accepted only when the booking
# thread is at an explicit pending confirmation state and the proposal matches.
_NATURAL_AFFIRMATIVES = {
    "book it",
    "confirm",
    "confirm booking",
    "go ahead",
    "ok",
    "okay",
    "oki",
    "sure",
    "yes",
    "yes confirm",
    "yes please",
    "yeah",
    "yep",
    "yes this one",
}

_NATURAL_NEGATIVES = {
    "no",
    "no thanks",
    "dont book it",
    "do not book",
    "cancel this booking",
    "never mind",
    "nevermind",
    "stop",
    "forget it",
    "leave it",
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


def decide_confirmation_with_context(
    value: str,
    booking_flow: dict | None,
    pending_proposal: dict | None,
) -> ConfirmationDecision:
    """Decide confirmation given the current booking context.

    This accepts short natural affirmatives (e.g. "yes", "yeah") only when
    the booking flow is explicitly awaiting confirmation for the same
    proposal and no ambiguity exists. Otherwise it falls back to the
    conservative `parse_confirmation_decision`.
    """

    normalized = _normalized_decision_text(value)

    # If we don't have an explicit pending proposal and booking flow, defer
    # to the conservative parser which will usually return AMBIGUOUS for
    # short affirmatives.
    if not pending_proposal or not booking_flow:
        return parse_confirmation_decision(value)

    # Ensure booking flow claims to be awaiting confirmation and the
    # proposal identifiers match the pending interrupt metadata.
    flow_conf = booking_flow.get("confirmation_state")
    flow_prop = None
    try:
        flow_prop = booking_flow.get("proposal", {}) or {}
    except Exception:
        flow_prop = {}

    prop_id = pending_proposal.get("proposal_id") if isinstance(pending_proposal, dict) else None
    flow_prop_id = flow_prop.get("proposal_id")

    if flow_conf == "pending_confirmation" and prop_id and flow_prop_id == prop_id:
        if normalized in _NATURAL_AFFIRMATIVES:
            return "CONFIRM"
        if normalized in _NATURAL_NEGATIVES:
            return "REJECT"

    # fallback
    return parse_confirmation_decision(value)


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
    customer_phone = (
        proposal.customer_draft.normalized_phone
        if proposal.customer_draft is not None
        else proposal.existing_customer.normalized_phone
        if proposal.existing_customer is not None
        else "Not provided"
    )
    location = slot.location_name or "Not specified"
    date_text = friendly_date(slot.start_time)
    time_text = friendly_time_range(slot.start_time, slot.end_time)
    return (
        "Please confirm these booking details:\n"
        f"Service: {slot.service_name}\n"
        f"Staff: {slot.staff_name}\n"
        f"Date: {date_text}\n"
        f"Time: {time_text}\n"
        f"Duration: {slot.duration_minutes} minutes\n"
        f"Location: {location}\n"
        f"Customer: {customer_name}\n"
        f"Phone: {customer_phone}\n"
        "Would you like me to confirm this booking? You can say 'confirm booking' or simply 'yes', or tell me what you would like to change."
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
    customer_phone = (
        proposal.customer_draft.normalized_phone
        if proposal.customer_draft is not None
        else proposal.existing_customer.normalized_phone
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
            "customer_phone": customer_phone,
        },
    }
