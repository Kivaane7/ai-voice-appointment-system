"""Serializable booking-flow contracts used before appointment writes."""

from __future__ import annotations

from datetime import date, datetime
from hashlib import sha256
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

TimePreference = Literal["morning", "afternoon", "evening", "any"]
ProposalStatus = Literal[
    "draft",
    "ready_for_confirmation",
    "pending_confirmation",
    "rejected",
    "expired",
    "executing",
    "confirmed",
    "failed",
]


class SlotSelectionError(ValueError):
    """Raised when a customer slot selection cannot be resolved safely."""


def _non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} is required.")
    return normalized


def _fingerprint_value(value: object) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    if value is None:
        return ""
    return str(value)


class DisplayedSlotOption(BaseModel):
    """One server-owned availability option that was shown to the customer."""

    ordinal: int = Field(ge=1)
    organisation_id: int
    service_id: int
    service_name: str
    staff_id: int
    staff_name: str
    location_id: int | None = None
    location_name: str | None = None
    start_time: datetime
    end_time: datetime
    duration_minutes: int = Field(gt=0)
    generated_at: datetime
    fingerprint: str | None = None

    @field_validator("service_name", "staff_name")
    @classmethod
    def required_names(cls, value: str) -> str:
        """Require customer-facing names for summary display."""

        return _non_empty(value, "name")

    @field_validator("location_name")
    @classmethod
    def normalize_optional_name(cls, value: str | None) -> str | None:
        """Store optional location names as useful text or null."""

        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    @model_validator(mode="after")
    def validate_slot(self) -> "DisplayedSlotOption":
        """Validate timing and compute the canonical option fingerprint."""

        if self.end_time <= self.start_time:
            raise ValueError("Slot end_time must be after start_time.")
        computed = self.compute_fingerprint()
        if self.fingerprint is not None and self.fingerprint != computed:
            raise ValueError("Slot fingerprint does not match slot identity.")
        self.fingerprint = computed
        return self

    def fingerprint_fields(self) -> tuple[object, ...]:
        """Return the identity fields used for deterministic selection proof."""

        return (
            self.organisation_id,
            self.service_id,
            self.staff_id,
            self.location_id,
            self.start_time,
            self.end_time,
        )

    def compute_fingerprint(self) -> str:
        """Return a deterministic non-secret fingerprint for this slot."""

        canonical = "|".join(
            _fingerprint_value(value) for value in self.fingerprint_fields()
        )
        return sha256(f"booking-slot-v1|{canonical}".encode("utf-8")).hexdigest()


class SelectedSlot(BaseModel):
    """One exact slot selected from displayed server-owned options."""

    organisation_id: int
    service_id: int
    service_name: str
    staff_id: int
    staff_name: str
    location_id: int | None = None
    location_name: str | None = None
    start_time: datetime
    end_time: datetime
    duration_minutes: int = Field(gt=0)
    displayed_option_fingerprint: str

    @field_validator("service_name", "staff_name", "displayed_option_fingerprint")
    @classmethod
    def required_text(cls, value: str) -> str:
        """Require non-empty exact values."""

        return _non_empty(value, "value")

    @model_validator(mode="after")
    def validate_exact_slot(self) -> "SelectedSlot":
        """Reject invalid or ambiguous selected slots."""

        if self.end_time <= self.start_time:
            raise ValueError("Selected slot end_time must be after start_time.")
        ambiguous_markers = (" or ", "/", ",")
        if any(marker in self.staff_name.lower() for marker in ambiguous_markers):
            raise ValueError("Selected slot must contain exactly one staff member.")
        return self

    @classmethod
    def from_displayed_option(cls, option: DisplayedSlotOption) -> "SelectedSlot":
        """Create an exact selected slot from a displayed option."""

        return cls(
            organisation_id=option.organisation_id,
            service_id=option.service_id,
            service_name=option.service_name,
            staff_id=option.staff_id,
            staff_name=option.staff_name,
            location_id=option.location_id,
            location_name=option.location_name,
            start_time=option.start_time,
            end_time=option.end_time,
            duration_minutes=option.duration_minutes,
            displayed_option_fingerprint=option.fingerprint or option.compute_fingerprint(),
        )


class CustomerDraft(BaseModel):
    """Minimum customer identity gathered before booking writes exist."""

    name: str | None = None
    phone: str | None = None
    email: str | None = None

    @field_validator("name", "phone", "email")
    @classmethod
    def normalize_optional_text(cls, value: str | None) -> str | None:
        """Keep optional customer fields serializable and trimmed."""

        if value is None:
            return None
        normalized = value.strip()
        return normalized or None


class BookingProposal(BaseModel):
    """Validated booking workflow proposal; not an appointment write."""

    proposal_id: str = Field(default_factory=lambda: str(uuid4()))
    thread_id: str
    organisation_id: int
    selected_slot: SelectedSlot
    customer: CustomerDraft = Field(default_factory=CustomerDraft)
    created_at: datetime
    expires_at: datetime | None = None
    status: ProposalStatus = "ready_for_confirmation"
    idempotency_key: str | None = None

    @field_validator("proposal_id", "thread_id")
    @classmethod
    def required_identifiers(cls, value: str) -> str:
        """Require stable opaque identifiers."""

        return _non_empty(value, "identifier")

    @model_validator(mode="after")
    def validate_proposal(self) -> "BookingProposal":
        """Validate tenant consistency and derive idempotency identity."""

        if self.organisation_id != self.selected_slot.organisation_id:
            raise ValueError("Proposal organisation does not match selected slot.")
        if self.expires_at is not None and self.expires_at <= self.created_at:
            raise ValueError("Proposal expiry must be after creation.")
        computed = self.compute_idempotency_key()
        if self.idempotency_key is not None and self.idempotency_key != computed:
            raise ValueError("Proposal idempotency key does not match.")
        self.idempotency_key = computed
        return self

    def compute_idempotency_key(self) -> str:
        """Return a stable future DB idempotency identity for this proposal."""

        canonical = "|".join(
            (
                self.proposal_id,
                self.thread_id,
                self.selected_slot.displayed_option_fingerprint,
            )
        )
        return sha256(
            f"booking-proposal-v1|{canonical}".encode("utf-8")
        ).hexdigest()


class BookingFlowState(BaseModel):
    """Serializable booking-flow state intended for later LangGraph storage."""

    service_id: int | None = None
    service_name: str | None = None
    staff_id: int | None = None
    staff_name: str | None = None
    date_preference: date | None = None
    time_preference: TimePreference | None = None
    displayed_options: list[DisplayedSlotOption] = Field(default_factory=list)
    selected_slot: SelectedSlot | None = None
    proposal: BookingProposal | None = None
    confirmation_state: str | None = None

    def on_service_change(
        self,
        *,
        service_id: int | None,
        service_name: str | None,
    ) -> "BookingFlowState":
        """Return state after changing service, clearing dependent context."""

        return BookingFlowState(
            service_id=service_id,
            service_name=service_name.strip() if service_name else None,
        )

    def on_date_change(self, selected_date: date | None) -> "BookingFlowState":
        """Return state after changing date while retaining selected staff."""

        return self.model_copy(
            update={
                "date_preference": selected_date,
                "displayed_options": [],
                "selected_slot": None,
                "proposal": None,
                "confirmation_state": None,
            },
            deep=True,
        )

    def on_time_preference_change(
        self,
        time_preference: TimePreference | None,
    ) -> "BookingFlowState":
        """Return state after changing time preference."""

        return self.model_copy(
            update={
                "time_preference": time_preference,
                "displayed_options": [],
                "selected_slot": None,
                "proposal": None,
                "confirmation_state": None,
            },
            deep=True,
        )

    def on_staff_change(
        self,
        *,
        staff_id: int | None,
        staff_name: str | None,
    ) -> "BookingFlowState":
        """Return state after changing staff."""

        return self.model_copy(
            update={
                "staff_id": staff_id,
                "staff_name": staff_name.strip() if staff_name else None,
                "displayed_options": [],
                "selected_slot": None,
                "proposal": None,
                "confirmation_state": None,
            },
            deep=True,
        )

    @classmethod
    def new_conversation(cls) -> "BookingFlowState":
        """Return completely empty booking state for a new conversation."""

        return cls()


_ORDINALS: dict[str, int] = {
    "first": 1,
    "1st": 1,
    "1": 1,
    "second": 2,
    "2nd": 2,
    "2": 2,
    "third": 3,
    "3rd": 3,
    "3": 3,
}


def resolve_displayed_slot_option(
    customer_choice: str,
    displayed_options: list[DisplayedSlotOption],
) -> DisplayedSlotOption:
    """Resolve a small ordinal vocabulary to an exact displayed option."""

    if not displayed_options:
        raise SlotSelectionError("No displayed options are available.")
    ordinal = _ORDINALS.get(customer_choice.strip().lower())
    if ordinal is None:
        raise SlotSelectionError("The slot selection was not recognized.")
    matches = [option for option in displayed_options if option.ordinal == ordinal]
    if not matches:
        raise SlotSelectionError("The selected option is out of range.")
    if len(matches) > 1:
        raise SlotSelectionError("The selected option is ambiguous.")
    return matches[0]
