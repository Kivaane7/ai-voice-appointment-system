"""Context-bound confirmation policy and safe summaries for rescheduling."""

import re
from typing import Literal

from app.agent.rescheduling import RescheduleProposal
from app.services.display_formatting import friendly_date, friendly_time_range

RescheduleDecision = Literal["CONFIRM", "REJECT", "AMBIGUOUS"]

_CONFIRM = {
    "yes",
    "yes please",
    "yes this one",
    "confirm reschedule",
    "yes confirm",
    "confirm",
    "confirm it",
    "okay confirm",
    "oki confirm",
    "ok confirm",
    "yeah confirm",
    "please confirm",
    "reschedule it",
    "proceed",
}
_REJECT = {
    "no",
    "no thanks",
    "keep my current appointment",
    "dont reschedule",
    "do not reschedule",
    "never mind",
    "nevermind",
    "stop",
    "forget it",
    "leave it",
    "dont do that",
    "do not do that",
}


def _normalize(value: str) -> str:
    normalized = value.strip().casefold().replace("don't", "dont")
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    return " ".join(normalized.split())


def decide_reschedule_with_context(
    value: str,
    reschedule_flow: dict | None,
    pending_proposal: dict | None,
) -> RescheduleDecision:
    """Authorize only the exact proposal held by the reschedule flow."""

    if not reschedule_flow or not pending_proposal:
        return "AMBIGUOUS"
    flow_proposal = reschedule_flow.get("proposal") or {}
    pending_id = pending_proposal.get("proposal_id")
    if (
        pending_proposal.get("operation_type") != "RESCHEDULE"
        or flow_proposal.get("operation_type") != "RESCHEDULE"
        or
        reschedule_flow.get("confirmation_state") != "pending_confirmation"
        or not pending_id
        or flow_proposal.get("proposal_id") != pending_id
    ):
        return "AMBIGUOUS"
    normalized = _normalize(value)
    if normalized in _CONFIRM:
        return "CONFIRM"
    if normalized in _REJECT:
        return "REJECT"
    return "AMBIGUOUS"


def reschedule_confirmation_summary(proposal: RescheduleProposal) -> str:
    source = proposal.source_appointment
    target = proposal.target_slot
    return (
        "Please confirm this appointment reschedule:\n"
        "Current appointment:\n"
        f"Reference: {source.appointment_reference}\n"
        f"Service: {source.service_name}\n"
        f"Staff: {source.staff_name}\n"
        f"Date: {friendly_date(source.starts_at)}\n"
        f"Time: {friendly_time_range(source.starts_at, source.ends_at)}\n"
        f"Location: {source.location_name or 'Not specified'}\n"
        "Proposed new appointment:\n"
        f"Service: {target.service_name}\n"
        f"Staff: {target.staff_name}\n"
        f"Date: {friendly_date(target.start_time)}\n"
        f"Time: {friendly_time_range(target.start_time, target.end_time)}\n"
        f"Location: {target.location_name or 'Not specified'}\n"
        "Would you like me to reschedule this appointment?"
    )


def reschedule_confirmation_payload(
    proposal: RescheduleProposal,
) -> dict[str, object]:
    source = proposal.source_appointment
    target = proposal.target_slot
    return {
        "type": "reschedule_confirmation",
        "proposal_id": proposal.proposal_id,
        "summary": reschedule_confirmation_summary(proposal),
        "current": {
            "reference": source.appointment_reference,
            "service": source.service_name,
            "staff": source.staff_name,
            "starts_at": source.starts_at.isoformat(),
            "ends_at": source.ends_at.isoformat(),
            "location": source.location_name,
        },
        "proposed": {
            "service": target.service_name,
            "staff": target.staff_name,
            "starts_at": target.start_time.isoformat(),
            "ends_at": target.end_time.isoformat(),
            "location": target.location_name,
        },
    }
