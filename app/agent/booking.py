"""Serializable booking-flow contracts used before appointment writes."""

from __future__ import annotations

from datetime import date, datetime
from hashlib import sha256
import re
from typing import Literal
from uuid import uuid4

from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator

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


def normalize_customer_name(value: str) -> str:
    """Return a trimmed customer name with harmless whitespace collapsed."""

    normalized = " ".join(value.split())
    if not normalized:
        raise ValueError("Customer name is required.")
    return normalized


def normalize_customer_phone(value: str) -> str:
    """Normalize presentation separators without guessing a country code."""

    normalized = value.strip()
    if not normalized:
        raise ValueError("Customer phone is required.")

    for separator in (" ", "\t", "\r", "\n", "-", "(", ")", "."):
        normalized = normalized.replace(separator, "")

    if normalized.startswith("00"):
        normalized = f"+{normalized[2:]}"

    digits = normalized[1:] if normalized.startswith("+") else normalized
    if not digits.isdigit() or "+" in digits:
        raise ValueError("Customer phone contains invalid characters.")
    if not 7 <= len(digits) <= 15:
        raise ValueError("Customer phone must contain between 7 and 15 digits.")
    return normalized


def normalize_customer_email(value: str | None) -> str | None:
    """Normalize an optional email without performing mailbox verification."""

    if value is None:
        return None
    normalized = value.strip().casefold()
    if not normalized:
        return None
    if (
        normalized.count("@") != 1
        or normalized.startswith("@")
        or normalized.endswith("@")
        or any(character.isspace() for character in normalized)
    ):
        raise ValueError("Customer email is invalid.")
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


class DisplayedServiceOption(BaseModel):
    """One active service option shown to the customer."""

    ordinal: int = Field(ge=1)
    organisation_id: int
    service_id: int
    service_name: str
    duration_minutes: int = Field(gt=0)

    @field_validator("service_name")
    @classmethod
    def required_service_name(cls, value: str) -> str:
        return _non_empty(value, "service_name")


class DisplayedDateOption(BaseModel):
    """One available date option shown to the customer."""

    ordinal: int = Field(ge=1)
    selected_date: date


class CandidateSelectionError(ValueError):
    """Raised when a displayed candidate selection is unsafe."""


def _resolve_ordinal(
    customer_choice: str,
    *,
    max_ordinal: int,
    noun: str,
) -> int:
    normalized = " ".join(re.findall(r"[a-z0-9]+", customer_choice.casefold()))
    explicit_ordinals = {
        token_ordinal
        for token, token_ordinal in _ORDINALS.items()
        if re.search(rf"\b{re.escape(token)}\b", normalized)
    }
    for numeric in re.findall(
        rf"\b(?:option|{noun}|number)?\s*(\d+)(?:st|nd|rd|th)?\b",
        normalized,
    ):
        explicit_ordinals.add(int(numeric))
    if len(explicit_ordinals) != 1:
        raise CandidateSelectionError("The selection was not recognized.")
    ordinal = explicit_ordinals.pop()
    if ordinal < 1 or ordinal > max_ordinal:
        raise CandidateSelectionError("The selected option is out of range.")
    return ordinal


def resolve_displayed_service_option(
    customer_choice: str,
    displayed_services: list[DisplayedServiceOption],
) -> DisplayedServiceOption:
    """Resolve a customer-visible service ordinal to trusted service identity."""

    if not displayed_services:
        raise CandidateSelectionError("No displayed service options are available.")
    ordinal = _resolve_ordinal(
        customer_choice,
        max_ordinal=max(option.ordinal for option in displayed_services),
        noun="service",
    )
    matches = [option for option in displayed_services if option.ordinal == ordinal]
    if len(matches) != 1:
        raise CandidateSelectionError("The selected service is ambiguous.")
    return matches[0]


def resolve_displayed_date_option(
    customer_choice: str,
    displayed_dates: list[DisplayedDateOption],
) -> DisplayedDateOption:
    """Resolve a customer-visible date selection to a trusted displayed date option."""

    if not displayed_dates:
        raise CandidateSelectionError("No displayed date options are available.")

    normalized = " ".join(re.findall(r"[a-z0-9]+", customer_choice.casefold()))

    # Check for earliest / next available keywords
    if re.search(r"\b(?:next\s+available|first\s+available|earliest)\b", normalized):
        return displayed_dates[0]

    # Extract any day numbers from tokens (e.g. 17 from "17th", "17", "17 th monday", "monday the 17th")
    day_numbers = [
        int(match)
        for match in re.findall(r"\b(\d{1,2})(?:st|nd|rd|th)?\b", normalized)
    ]
    weekday_match = re.search(
        r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
        normalized,
    )
    mentioned_weekday = weekday_match.group(1) if weekday_match else None

    # If an explicit day number is present:
    matching_by_day = [
        option
        for option in displayed_dates
        if any(option.selected_date.day == d for d in day_numbers)
    ]
    if len(matching_by_day) == 1:
        matched = matching_by_day[0]
        # Check weekday safety:
        if mentioned_weekday is not None:
            actual_weekday = matched.selected_date.strftime("%A").casefold()
            if actual_weekday != mentioned_weekday:
                raise CandidateSelectionError(
                    f"The specified weekday ({mentioned_weekday.title()}) and date ({matched.selected_date.strftime('%d %B')}) conflict."
                )
        return matched
    elif len(matching_by_day) > 1:
        if mentioned_weekday is not None:
            weekday_matches = [
                opt
                for opt in matching_by_day
                if opt.selected_date.strftime("%A").casefold() == mentioned_weekday
            ]
            if len(weekday_matches) == 1:
                return weekday_matches[0]
        raise CandidateSelectionError("The selected date is ambiguous.")

    # If weekday only was mentioned without a day number:
    if mentioned_weekday is not None and not day_numbers:
        matching_by_weekday = [
            opt
            for opt in displayed_dates
            if opt.selected_date.strftime("%A").casefold() == mentioned_weekday
        ]
        if len(matching_by_weekday) == 1:
            return matching_by_weekday[0]
        elif len(matching_by_weekday) > 1:
            raise CandidateSelectionError("More than one displayed date matches that weekday.")

    # Otherwise try standard ordinal selection (e.g. "1", "option 2", "first"):
    try:
        ordinal = _resolve_ordinal(
            customer_choice,
            max_ordinal=max(option.ordinal for option in displayed_dates),
            noun="date",
        )
        matches = [option for option in displayed_dates if option.ordinal == ordinal]
        if len(matches) == 1:
            return matches[0]
    except CandidateSelectionError:
        pass

    raise CandidateSelectionError("The selected date was not recognized.")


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
    """Validated new-customer identity; never an ORM object."""

    name: str
    normalized_phone: str = Field(
        validation_alias=AliasChoices("normalized_phone", "phone")
    )
    normalized_email: str | None = Field(
        default=None,
        validation_alias=AliasChoices("normalized_email", "email"),
    )

    @field_validator("name")
    @classmethod
    def normalize_name(cls, value: str) -> str:
        """Require the minimum human identity needed for booking."""

        return normalize_customer_name(value)

    @field_validator("normalized_phone")
    @classmethod
    def normalize_phone(cls, value: str) -> str:
        """Store a deterministic phone identity for future lookup/write use."""

        return normalize_customer_phone(value)

    @field_validator("normalized_email")
    @classmethod
    def normalize_email(cls, value: str | None) -> str | None:
        """Store optional email in a stable comparison form."""

        return normalize_customer_email(value)


class ExistingCustomerReference(BaseModel):
    """Serializable reference to an existing tenant-owned customer."""

    customer_id: int
    organisation_id: int
    stored_name: str
    provided_name: str
    normalized_phone: str
    normalized_email: str | None = None
    name_matches: bool | None = None

    @field_validator("stored_name", "provided_name")
    @classmethod
    def normalize_names(cls, value: str) -> str:
        """Keep both names explicit so differences are never overwritten."""

        return normalize_customer_name(value)

    @field_validator("normalized_phone")
    @classmethod
    def normalize_phone(cls, value: str) -> str:
        """Require the canonical lookup phone in the checkpoint contract."""

        return normalize_customer_phone(value)

    @field_validator("normalized_email")
    @classmethod
    def normalize_email(cls, value: str | None) -> str | None:
        """Normalize optional stored email for safe serialization."""

        return normalize_customer_email(value)

    @model_validator(mode="after")
    def derive_name_match(self) -> "ExistingCustomerReference":
        """Expose name disagreement without mutating the stored customer."""

        expected = self.stored_name.casefold() == self.provided_name.casefold()
        if self.name_matches is not None and self.name_matches != expected:
            raise ValueError("Customer name match flag is inconsistent.")
        self.name_matches = expected
        return self


CustomerResolutionStatus = Literal["FOUND", "NOT_FOUND"]


class CustomerResolution(BaseModel):
    """Read-only, tenant-scoped result of resolving a customer phone."""

    status: CustomerResolutionStatus
    organisation_id: int
    provided_name: str
    normalized_phone: str
    customer: ExistingCustomerReference | None = None

    @field_validator("provided_name")
    @classmethod
    def normalize_name(cls, value: str) -> str:
        return normalize_customer_name(value)

    @field_validator("normalized_phone")
    @classmethod
    def normalize_phone(cls, value: str) -> str:
        return normalize_customer_phone(value)

    @model_validator(mode="after")
    def validate_resolution(self) -> "CustomerResolution":
        """Keep status, customer presence, and tenant identity consistent."""

        if self.status == "FOUND" and self.customer is None:
            raise ValueError("FOUND customer resolution requires a customer.")
        if self.status == "NOT_FOUND" and self.customer is not None:
            raise ValueError("NOT_FOUND customer resolution cannot include a customer.")
        if (
            self.customer is not None
            and self.customer.organisation_id != self.organisation_id
        ):
            raise ValueError("Resolved customer organisation does not match lookup.")
        return self


class BookingProposal(BaseModel):
    """Validated booking workflow proposal; not an appointment write."""

    proposal_id: str = Field(default_factory=lambda: str(uuid4()))
    thread_id: str
    organisation_id: int
    selected_slot: SelectedSlot
    customer_draft: CustomerDraft | None = Field(
        default=None,
        validation_alias=AliasChoices("customer_draft", "customer"),
    )
    existing_customer: ExistingCustomerReference | None = None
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
        if self.customer_draft is not None and self.existing_customer is not None:
            raise ValueError(
                "Proposal cannot contain both an existing customer and a new-customer draft."
            )
        if (
            self.existing_customer is not None
            and self.existing_customer.organisation_id != self.organisation_id
        ):
            raise ValueError("Proposal organisation does not match existing customer.")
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

    active: bool = False
    organisation_id: int | None = None
    service_id: int | None = None
    service_name: str | None = None
    staff_id: int | None = None
    staff_name: str | None = None
    date_preference: date | None = None
    time_preference: TimePreference | None = None
    exact_time_minutes: int | None = None
    displayed_service_options: list[DisplayedServiceOption] = Field(
        default_factory=list
    )
    displayed_date_options: list[DisplayedDateOption] = Field(default_factory=list)
    displayed_options: list[DisplayedSlotOption] = Field(default_factory=list)
    selected_slot: SelectedSlot | None = None
    proposal: BookingProposal | None = None
    confirmation_state: str | None = None
    customer_name: str | None = None
    customer_phone: str | None = None
    identity_name_conflict: bool = False
    existing_customer_name: str | None = None
    clarification_attempts: int = Field(default=0, ge=0)
    # Digits accumulated across multiple spoken phone-number utterances
    # ("zero seven seven" ... "one two three four five six seven") while a
    # single turn's digits are not yet enough to form a valid phone number.
    pending_phone_digits: str = ""

    def on_service_change(
        self,
        *,
        service_id: int | None,
        service_name: str | None,
    ) -> "BookingFlowState":
        """Return state after changing service, clearing dependent context."""

        return self.model_copy(
            update={
                "service_id": service_id,
                "service_name": service_name.strip() if service_name else None,
                "staff_id": None,
                "staff_name": None,
                "date_preference": None,
                "time_preference": None,
                "exact_time_minutes": None,
                "displayed_service_options": [],
                "displayed_date_options": [],
                "displayed_options": [],
                "selected_slot": None,
                "proposal": None,
                "confirmation_state": None,
                "identity_name_conflict": False,
                "existing_customer_name": None,
                "clarification_attempts": 0,
            },
            deep=True,
        )

    def on_date_change(self, selected_date: date | None) -> "BookingFlowState":
        """Return state after changing date while retaining selected staff."""

        return self.model_copy(
            update={
                "date_preference": selected_date,
                "displayed_options": [],
                "displayed_date_options": [],
                "selected_slot": None,
                "proposal": None,
                "confirmation_state": None,
                "clarification_attempts": 0,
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
                "exact_time_minutes": None,
                "displayed_options": [],
                "displayed_date_options": [],
                "selected_slot": None,
                "proposal": None,
                "confirmation_state": None,
                "clarification_attempts": 0,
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
                "clarification_attempts": 0,
            },
            deep=True,
        )

    def with_clarification_attempt(self) -> "BookingFlowState":
        """Track repeated clarification prompts without changing business facts."""

        return self.model_copy(
            update={"clarification_attempts": self.clarification_attempts + 1},
            deep=True,
        )

    def with_progress(self) -> "BookingFlowState":
        """Reset clarification-loop tracking after useful customer progress."""

        return self.model_copy(update={"clarification_attempts": 0}, deep=True)

    @classmethod
    def new_conversation(cls) -> "BookingFlowState":
        """Return completely empty booking state for a new conversation."""

        return cls()


_ORDINALS: dict[str, int] = {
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
    "six": 6,
    "sixth": 6,
    "6th": 6,
    "seven": 7,
    "seventh": 7,
    "7th": 7,
    "eight": 8,
    "eighth": 8,
    "8th": 8,
    "nine": 9,
    "ninth": 9,
    "9th": 9,
    "ten": 10,
    "tenth": 10,
    "10th": 10,
}


def _slot_selection_phrase_ordinals(normalized: str) -> set[int]:
    """Return ordinals from natural slot/option selection phrases only."""

    ordinal_words = {
        1: ("first", "1st"),
        2: ("second", "2nd"),
        3: ("third", "3rd"),
    }
    cardinals = {
        1: ("one", "1"),
        2: ("two", "2"),
        3: ("three", "3"),
    }
    ordinals: set[int] = set()
    for ordinal, variants in ordinal_words.items():
        ordinal_pattern = "|".join(re.escape(variant) for variant in variants)
        if re.fullmatch(
            rf"\b(?:book|select|choose|pick)?\s*(?:the\s+)?"
            rf"(?:slot|option)?\s*(?:{ordinal_pattern})"
            rf"(?:\s+(?:slot|option|one))?\b",
            normalized,
        ):
            ordinals.add(ordinal)
    for ordinal, variants in cardinals.items():
        cardinal_pattern = "|".join(re.escape(variant) for variant in variants)
        if re.fullmatch(
            rf"\b(?:book|select|choose|pick)?\s*(?:the\s+)?"
            rf"(?:slot|option|number)\s+(?:{cardinal_pattern})\b",
            normalized,
        ):
            ordinals.add(ordinal)
    return ordinals


def resolve_displayed_slot_option(
    customer_choice: str,
    displayed_options: list[DisplayedSlotOption],
) -> DisplayedSlotOption:
    """Resolve one customer reference to an exact displayed option."""

    if not displayed_options:
        raise SlotSelectionError("No displayed options are available.")
    normalized = " ".join(
        re.findall(r"[a-z0-9]+", customer_choice.casefold())
    )
    last_requested = bool(
        re.search(
            r"\b(?:last|final)(?:\s+(?:slot|option|one))?\b",
            normalized,
        )
    )
    available_one_requested = bool(
        re.fullmatch(
            r"(?:(?:book|select|choose)\s+)?(?:the\s+)?available(?:\s+(?:slot|option|one))?",
            normalized,
        )
        or re.fullmatch(
            r"(?:(?:book|select|choose)\s+)?(?:that|this)(?:\s+(?:slot|option|one))?",
            normalized,
        )
    )
    explicit_ordinals = {
        token_ordinal
        for token, token_ordinal in _ORDINALS.items()
        if re.search(rf"\b{re.escape(token)}\b", normalized)
    }
    explicit_ordinals.update(_slot_selection_phrase_ordinals(normalized))
    if available_one_requested:
        if len(displayed_options) != 1:
            raise SlotSelectionError("The available slot selection is ambiguous.")
        return displayed_options[0]
    time_match = re.search(
        r"\b(?:the\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)\s+(?:one|slot|option)?\b",
        normalized,
    )
    if time_match is not None:
        hour = int(time_match.group(1))
        minute = int(time_match.group(2) or "0")
        meridiem = time_match.group(3)
        if hour < 1 or hour > 12 or minute > 59:
            raise SlotSelectionError("The slot selection was not recognized.")
        if meridiem == "pm" and hour != 12:
            hour += 12
        if meridiem == "am" and hour == 12:
            hour = 0
        time_matches = [
            option
            for option in displayed_options
            if option.start_time.hour == hour and option.start_time.minute == minute
        ]
        if len(time_matches) == 1:
            return time_matches[0]
        if len(time_matches) > 1:
            raise SlotSelectionError("The time selection is ambiguous.")
        raise SlotSelectionError("The selected time was not displayed.")
    if last_requested and explicit_ordinals:
        raise SlotSelectionError("The slot selection was not recognized.")
    if last_requested:
        ordinal = max(option.ordinal for option in displayed_options)
    elif re.search(r"\b(?:earliest|earlier|first available)\b", normalized):
        ordinal = min(option.ordinal for option in displayed_options)
    elif re.search(r"\b(?:latest|later|last available)\b", normalized):
        ordinal = max(option.ordinal for option in displayed_options)
    else:
        candidates = explicit_ordinals
        for numeric in re.findall(
            r"\b(?:option|slot|number)?\s*(\d+)(?:st|nd|rd|th)?\b",
            normalized,
        ):
            candidates.add(int(numeric))
        if len(candidates) != 1:
            raise SlotSelectionError("The slot selection was not recognized.")
        ordinal = candidates.pop()
    if ordinal < 1:
        raise SlotSelectionError("The slot selection was not recognized.")
    matches = [option for option in displayed_options if option.ordinal == ordinal]
    if not matches:
        raise SlotSelectionError("The selected option is out of range.")
    if len(matches) > 1:
        raise SlotSelectionError("The selected option is ambiguous.")
    return matches[0]
