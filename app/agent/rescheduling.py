"""Checkpoint-safe contracts for controlled appointment rescheduling."""

from __future__ import annotations

from datetime import date, datetime
from hashlib import sha256
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

from app.agent.booking import DisplayedSlotOption, SelectedSlot, TimePreference
from app.agent.cancellation import DisplayedAppointmentCandidate, VerifiedAppointment


RescheduleProposalStatus = Literal[
    "pending_confirmation",
    "rejected",
    "executing",
    "rescheduled",
    "failed",
]


class RescheduleProposal(BaseModel):
    """Trusted source and target facts awaiting explicit customer approval."""

    proposal_id: str = Field(default_factory=lambda: str(uuid4()))
    operation_type: Literal["RESCHEDULE"] = "RESCHEDULE"
    thread_id: str
    source_appointment: VerifiedAppointment
    target_slot: SelectedSlot
    requested_date: date
    time_preference: TimePreference
    created_at: datetime
    expires_at: datetime | None = None
    status: RescheduleProposalStatus = "pending_confirmation"
    idempotency_key: str | None = None

    @field_validator("proposal_id", "thread_id")
    @classmethod
    def require_identifier(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Identifier is required.")
        return normalized

    @model_validator(mode="after")
    def validate_and_identify(self) -> "RescheduleProposal":
        source = self.source_appointment
        target = self.target_slot
        if source.service_id is None or source.staff_id is None:
            raise ValueError("Verified appointment lacks rescheduling identity.")
        if source.organisation_id != target.organisation_id:
            raise ValueError("Source and target organisations do not match.")
        if source.service_id != target.service_id:
            raise ValueError("Rescheduling cannot change the service.")
        if target.start_time.date() != self.requested_date:
            raise ValueError("Target date does not match the requested date.")
        if self.created_at.utcoffset() is None:
            raise ValueError("Proposal creation time must be timezone-aware.")
        if self.expires_at is not None and (
            self.expires_at.utcoffset() is None
            or self.expires_at <= self.created_at
        ):
            raise ValueError("Proposal expiry must follow creation.")
        computed = self.compute_idempotency_key()
        if self.idempotency_key is not None and self.idempotency_key != computed:
            raise ValueError("Reschedule idempotency key does not match.")
        self.idempotency_key = computed
        return self

    def compute_idempotency_key(self) -> str:
        """Identify the exact source-to-target mutation without display text."""

        source = self.source_appointment
        target = self.target_slot
        canonical = "|".join(
            (
                str(source.organisation_id),
                str(source.appointment_id),
                self.operation_type,
                str(target.staff_id),
                str(target.location_id or ""),
                target.start_time.isoformat(),
                target.end_time.isoformat(),
            )
        )
        return sha256(
            f"reschedule-proposal-v1|{canonical}".encode("utf-8")
        ).hexdigest()


class RescheduleFlowState(BaseModel):
    """Serializable deterministic state for one rescheduling conversation."""

    active: bool = False
    appointment_reference: str | None = None
    normalized_phone: str | None = None
    verified_appointment: VerifiedAppointment | None = None
    displayed_appointment_candidates: list[DisplayedAppointmentCandidate] = Field(
        default_factory=list
    )
    requested_date: date | None = None
    time_preference: TimePreference | None = None
    displayed_options: list[DisplayedSlotOption] = Field(default_factory=list)
    selected_slot: SelectedSlot | None = None
    proposal: RescheduleProposal | None = None
    confirmation_state: str | None = None
    pending_phone_digits: str = ""

    def clear_target(self, *, keep_preferences: bool = True) -> "RescheduleFlowState":
        return self.model_copy(
            update={
                "requested_date": self.requested_date if keep_preferences else None,
                "time_preference": self.time_preference if keep_preferences else None,
                "displayed_options": [],
                "selected_slot": None,
                "proposal": None,
                "confirmation_state": None,
            },
            deep=True,
        )

    @classmethod
    def new_conversation(cls) -> "RescheduleFlowState":
        return cls()
