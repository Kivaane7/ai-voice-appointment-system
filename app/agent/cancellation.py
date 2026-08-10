"""Checkpoint-safe contracts for controlled appointment cancellation."""

from __future__ import annotations

from datetime import datetime
from hashlib import sha256
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

from app.agent.booking import normalize_customer_phone


class AppointmentLookupRequest(BaseModel):
    """Tenant-controlled appointment verification input."""

    organisation_id: int
    appointment_reference: str
    normalized_phone: str

    @field_validator("appointment_reference")
    @classmethod
    def normalize_reference(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not normalized.startswith("APT-"):
            raise ValueError("Appointment reference is invalid.")
        return normalized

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
    proposal: CancellationProposal | None = None
    confirmation_state: str | None = None

    @classmethod
    def new_conversation(cls) -> "CancellationFlowState":
        return cls()
