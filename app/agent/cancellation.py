"""Checkpoint-safe contracts for controlled appointment cancellation."""

from __future__ import annotations

from datetime import datetime
from hashlib import sha256
import re
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

from app.agent.booking import normalize_customer_phone
from app.services.customer_input import normalize_public_reference


class AppointmentLookupRequest(BaseModel):
    """Tenant-controlled appointment verification input."""

    organisation_id: int
    appointment_reference: str
    normalized_phone: str

    @field_validator("appointment_reference")
    @classmethod
    def normalize_reference(cls, value: str) -> str:
        return normalize_public_reference(value)

    @field_validator("normalized_phone")
    @classmethod
    def normalize_phone(cls, value: str) -> str:
        return normalize_customer_phone(value)


class VerifiedAppointment(BaseModel):
    """Serializable trusted facts returned after tenant-safe verification."""

    organisation_id: int
    appointment_id: int
    customer_id: int
    service_id: int | None = None
    staff_id: int | None = None
    location_id: int | None = None
    appointment_reference: str
    normalized_phone: str
    status: Literal["PENDING", "CONFIRMED"]
    service_name: str
    staff_name: str
    location_name: str | None = None
    starts_at: datetime
    ends_at: datetime

    @field_validator("appointment_reference")
    @classmethod
    def normalize_reference(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("normalized_phone")
    @classmethod
    def normalize_phone(cls, value: str) -> str:
        return normalize_customer_phone(value)

    @model_validator(mode="after")
    def validate_window(self) -> "VerifiedAppointment":
        if self.starts_at.utcoffset() is None or self.ends_at.utcoffset() is None:
            raise ValueError("Appointment times must be timezone-aware.")
        if self.ends_at <= self.starts_at:
            raise ValueError("Appointment end must follow its start.")
        return self


class AppointmentCandidateSelectionError(ValueError):
    """Raised when displayed appointment selection is unsafe or ambiguous."""


class DisplayedAppointmentCandidate(BaseModel):
    """One server-owned existing appointment option shown to the customer."""

    ordinal: int = Field(ge=1)
    organisation_id: int
    appointment_id: int
    public_reference: str
    service_name: str
    staff_name: str
    start_time: datetime
    end_time: datetime
    status: str
    location_name: str | None = None
    display_timezone: str | None = None

    @field_validator("public_reference")
    @classmethod
    def normalize_public_reference(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not normalized.startswith("APT-"):
            raise ValueError("Appointment reference is invalid.")
        return normalized

    @field_validator("service_name", "staff_name", "status")
    @classmethod
    def require_text(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Appointment candidate text is required.")
        return normalized

    @model_validator(mode="after")
    def validate_window(self) -> "DisplayedAppointmentCandidate":
        if self.start_time.utcoffset() is None or self.end_time.utcoffset() is None:
            raise ValueError("Appointment candidate times must be timezone-aware.")
        if self.end_time <= self.start_time:
            raise ValueError("Appointment candidate end must follow start.")
        return self


_APPOINTMENT_ORDINALS = {
    "first": 1,
    "1st": 1,
    "1": 1,
    "two": 2,
    "second": 2,
    "2nd": 2,
    "2": 2,
    "three": 3,
    "third": 3,
    "3rd": 3,
    "3": 3,
    "four": 4,
    "fourth": 4,
    "4th": 4,
    "five": 5,
    "fifth": 5,
    "5th": 5,
}


def resolve_displayed_appointment_candidate(
    customer_choice: str,
    displayed_candidates: list[DisplayedAppointmentCandidate],
) -> DisplayedAppointmentCandidate:
    """Resolve one customer reference to an exact displayed appointment."""

    if not displayed_candidates:
        raise AppointmentCandidateSelectionError(
            "No displayed appointments are available."
        )
    normalized = " ".join(re.findall(r"[a-z0-9-]+", customer_choice.casefold()))
    reference_match = re.search(r"\bapt-[a-z0-9]{4,28}\b", normalized)
    if reference_match is not None:
        reference = reference_match.group(0).upper()
        matches = [
            candidate
            for candidate in displayed_candidates
            if candidate.public_reference == reference
        ]
        if len(matches) == 1:
            return matches[0]
        raise AppointmentCandidateSelectionError(
            "The appointment reference was not in the displayed list."
        )
    if re.fullmatch(
        r"(?:this|that)(?: appointment| one)?|"
        r"(?:cancel|reschedule|move|change) (?:this|that)(?: appointment| one)?",
        normalized,
    ):
        if len(displayed_candidates) == 1:
            return displayed_candidates[0]
        raise AppointmentCandidateSelectionError(
            "More than one appointment is displayed."
        )
    service_matches = [
        candidate
        for candidate in displayed_candidates
        if " ".join(re.findall(r"[a-z0-9]+", candidate.service_name.casefold()))
        in normalized
    ]
    if not service_matches:
        # Fallback to token-based matching for minor variations (e.g. "initial consultancy" -> "Initial Consultation")
        user_tokens = set(re.findall(r"[a-z0-9]+", customer_choice.casefold())) - {
            "the", "a", "an", "for", "and", "service", "appointment", "option", "reschedule",
            "reschdeule", "reschdule", "cancel", "move", "change"
        }
        if user_tokens:
            token_matches = []
            for candidate in displayed_candidates:
                cand_tokens = set(re.findall(r"[a-z0-9]+", candidate.service_name.casefold()))
                if cand_tokens and cand_tokens.intersection(user_tokens):
                    token_matches.append(candidate)
            if len(token_matches) == 1:
                service_matches = token_matches

    if service_matches:
        if len(service_matches) == 1:
            return service_matches[0]
        raise AppointmentCandidateSelectionError(
            "More than one displayed appointment matched that service."
        )
    ordinals = {
        ordinal
        for token, ordinal in _APPOINTMENT_ORDINALS.items()
        if re.search(rf"\b{re.escape(token)}\b", normalized)
    }
    for numeric in re.findall(
        r"\b(?:option|appointment|number)?\s*(\d+)(?:st|nd|rd|th)?\b",
        normalized,
    ):
        ordinals.add(int(numeric))
    if len(ordinals) != 1:
        raise AppointmentCandidateSelectionError(
            "The appointment selection was not recognized."
        )
    ordinal = ordinals.pop()
    matches = [
        candidate for candidate in displayed_candidates if candidate.ordinal == ordinal
    ]
    if len(matches) != 1:
        raise AppointmentCandidateSelectionError(
            "The selected appointment is out of range."
        )
    return matches[0]


CancellationProposalStatus = Literal[
    "pending_confirmation",
    "rejected",
    "executing",
    "cancelled",
    "failed",
]


class CancellationProposal(BaseModel):
    """Trusted cancellation proposal awaiting explicit customer approval."""

    proposal_id: str = Field(default_factory=lambda: str(uuid4()))
    thread_id: str
    appointment: VerifiedAppointment
    created_at: datetime
    expires_at: datetime | None = None
    status: CancellationProposalStatus = "pending_confirmation"
    idempotency_key: str | None = None

    @field_validator("proposal_id", "thread_id")
    @classmethod
    def require_identifier(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Identifier is required.")
        return normalized

    @model_validator(mode="after")
    def validate_and_identify(self) -> "CancellationProposal":
        if self.created_at.utcoffset() is None:
            raise ValueError("Proposal creation time must be timezone-aware.")
        if self.expires_at is not None:
            if self.expires_at.utcoffset() is None or self.expires_at <= self.created_at:
                raise ValueError("Proposal expiry must follow creation.")
        computed = self.compute_idempotency_key()
        if self.idempotency_key is not None and self.idempotency_key != computed:
            raise ValueError("Cancellation idempotency key does not match.")
        self.idempotency_key = computed
        return self

    def compute_idempotency_key(self) -> str:
        canonical = "|".join(
            (
                self.proposal_id,
                self.thread_id,
                str(self.appointment.organisation_id),
                str(self.appointment.appointment_id),
                self.appointment.appointment_reference,
            )
        )
        return sha256(
            f"cancellation-proposal-v1|{canonical}".encode("utf-8")
        ).hexdigest()


class CancellationFlowState(BaseModel):
    """Serializable deterministic cancellation conversation state."""

    active: bool = False
    appointment_reference: str | None = None
    normalized_phone: str | None = None
    verified_appointment: VerifiedAppointment | None = None
    displayed_appointment_candidates: list[DisplayedAppointmentCandidate] = Field(
        default_factory=list
    )
    proposal: CancellationProposal | None = None
    confirmation_state: str | None = None
    pending_phone_digits: str = ""

    @classmethod
    def new_conversation(cls) -> "CancellationFlowState":
        return cls()
