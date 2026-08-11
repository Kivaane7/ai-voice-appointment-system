"""Deterministic customer identity and tenant-scoped resolver tests."""

from datetime import datetime, timezone
from typing import Any

import pytest
from pydantic import ValidationError

from app.agent.booking import (
    BookingProposal,
    CustomerDraft,
    CustomerResolution,
    ExistingCustomerReference,
    SelectedSlot,
    DisplayedSlotOption,
    normalize_customer_phone,
)
from app.db.models.appointment import Customer
from app.services.customer_identity import CustomerIdentityService


class RecordingReadOnlySession:
    """Minimal scalar-only session double that fails on every write method."""

    def __init__(self, result: Customer | None) -> None:
        self.result = result
        self.statements: list[Any] = []

    def scalar(self, statement: Any) -> Customer | None:
        self.statements.append(statement)
        return self.result

    def add(self, _value: object) -> None:
        raise AssertionError("Customer resolver must not add rows.")

    def flush(self) -> None:
        raise AssertionError("Customer resolver must not flush writes.")

    def commit(self) -> None:
        raise AssertionError("Customer resolver must not commit writes.")


def make_customer(
    *,
    customer_id: int = 41,
    organisation_id: int = 7,
    name: str = "Kivaane Anton",
    phone: str = "+94771234567",
    email: str | None = "KIVAANE@EXAMPLE.COM",
) -> Customer:
    return Customer(
        id=customer_id,
        organisation_id=organisation_id,
        name=name,
        phone=phone,
        email=email,
    )


def make_selected_slot(*, organisation_id: int = 7) -> SelectedSlot:
    start = datetime(2026, 8, 12, 9, 0, tzinfo=timezone.utc)
    option = DisplayedSlotOption(
        ordinal=1,
        organisation_id=organisation_id,
        service_id=10,
        service_name="Initial Consultation",
        staff_id=20,
        staff_name="Asha Perera",
        location_id=30,
        location_name="Main Office",
        start_time=start,
        end_time=start.replace(hour=10),
        duration_minutes=60,
        generated_at=datetime(2026, 8, 10, 8, 0, tzinfo=timezone.utc),
    )
    return SelectedSlot.from_displayed_option(option)


def make_existing_reference(*, organisation_id: int = 7) -> ExistingCustomerReference:
    return ExistingCustomerReference(
        customer_id=41,
        organisation_id=organisation_id,
        stored_name="Kivaane Anton",
        provided_name="Kivaane Anton",
        normalized_phone="+94771234567",
        normalized_email="kivaane@example.com",
    )


def test_valid_customer_name_is_normalized_and_accepted() -> None:
    draft = CustomerDraft(name="  Kivaane   Anton  ", phone="+94771234567")

    assert draft.name == "Kivaane Anton"


def test_blank_customer_name_is_rejected() -> None:
    with pytest.raises(ValidationError, match="name is required"):
        CustomerDraft(name="   ", phone="+94771234567")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (" +94 77-123-4567 ", "+94771234567"),
        ("(+94) 77 123 4567", "+94771234567"),
        ("0094 77 123 4567", "+94771234567"),
        ("077-123-4567", "0771234567"),
    ],
)
def test_phone_normalization_is_deterministic(raw: str, expected: str) -> None:
    assert normalize_customer_phone(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "12345", "+94-call-me", "+9477+1234567"])
def test_empty_or_clearly_invalid_phone_is_rejected(raw: str) -> None:
    with pytest.raises(ValueError):
        normalize_customer_phone(raw)


def test_phone_normalization_does_not_invent_country_code() -> None:
    assert normalize_customer_phone("077 123 4567") == "0771234567"


def test_customer_draft_is_json_safe_and_uses_canonical_field_names() -> None:
    draft = CustomerDraft(
        name="Kivaane Anton",
        phone=" +94 77 123 4567 ",
        email=" KIVAANE@Example.COM ",
    )
    dumped = draft.model_dump(mode="json")

    assert dumped == {
        "name": "Kivaane Anton",
        "normalized_phone": "+94771234567",
        "normalized_email": "kivaane@example.com",
    }
    assert CustomerDraft.model_validate(dumped) == draft


def test_existing_customer_lookup_is_organisation_scoped() -> None:
    session = RecordingReadOnlySession(make_customer())
    result = CustomerIdentityService(session).resolve_existing_customer(
        organisation_id=7,
        normalized_phone="+94771234567",
        provided_name="Kivaane Anton",
    )
    statement_text = str(session.statements[0])
    statement_parameters = session.statements[0].compile().params

    assert result.status == "FOUND"
    assert "customers.organisation_id" in statement_text
    assert "customers.phone" in statement_text
    assert 7 in statement_parameters.values()
    assert "+94771234567" in statement_parameters.values()


def test_same_phone_in_correct_organisation_returns_customer() -> None:
    session = RecordingReadOnlySession(make_customer())

    result = CustomerIdentityService(session).resolve_existing_customer(
        organisation_id=7,
        normalized_phone="+94771234567",
        provided_name="Kivaane Anton",
    )

    assert result.customer is not None
    assert result.customer.customer_id == 41
    assert result.customer.organisation_id == 7


def test_same_phone_from_different_organisation_is_not_exposed() -> None:
    session = RecordingReadOnlySession(make_customer(organisation_id=8))

    result = CustomerIdentityService(session).resolve_existing_customer(
        organisation_id=7,
        normalized_phone="+94771234567",
        provided_name="Kivaane Anton",
    )

    assert result.status == "NOT_FOUND"
    assert result.customer is None


def test_unknown_phone_returns_not_found() -> None:
    session = RecordingReadOnlySession(None)

    result = CustomerIdentityService(session).resolve_existing_customer(
        organisation_id=7,
        normalized_phone="+94770000000",
        provided_name="New Customer",
    )

    assert result == CustomerResolution(
        status="NOT_FOUND",
        organisation_id=7,
        provided_name="New Customer",
        normalized_phone="+94770000000",
    )


def test_customer_resolution_does_not_expose_session_or_orm_objects() -> None:
    session = RecordingReadOnlySession(make_customer())
    result = CustomerIdentityService(session).resolve_existing_customer(
        organisation_id=7,
        normalized_phone="+94771234567",
        provided_name="Kivaane Anton",
    )
    dumped = result.model_dump(mode="json")

    assert "session" not in dumped
    assert dumped["customer"]["customer_id"] == 41
    assert not isinstance(dumped["customer"], Customer)


def test_booking_proposal_accepts_existing_customer_reference() -> None:
    proposal = BookingProposal(
        thread_id="thread-1",
        organisation_id=7,
        selected_slot=make_selected_slot(),
        existing_customer=make_existing_reference(),
        created_at=datetime(2026, 8, 10, 8, 30, tzinfo=timezone.utc),
    )

    assert proposal.existing_customer.customer_id == 41
    assert proposal.customer_draft is None


def test_booking_proposal_accepts_valid_new_customer_draft() -> None:
    proposal = BookingProposal(
        thread_id="thread-1",
        organisation_id=7,
        selected_slot=make_selected_slot(),
        customer_draft=CustomerDraft(name="New Customer", phone="0771234567"),
        created_at=datetime(2026, 8, 10, 8, 30, tzinfo=timezone.utc),
    )

    assert proposal.customer_draft.normalized_phone == "0771234567"
    assert proposal.existing_customer is None


def test_booking_proposal_rejects_contradictory_customer_identity() -> None:
    with pytest.raises(ValidationError, match="cannot contain both"):
        BookingProposal(
            thread_id="thread-1",
            organisation_id=7,
            selected_slot=make_selected_slot(),
            customer_draft=CustomerDraft(name="New Customer", phone="0771234567"),
            existing_customer=make_existing_reference(),
            created_at=datetime(2026, 8, 10, 8, 30, tzinfo=timezone.utc),
        )


def test_booking_proposal_rejects_customer_organisation_mismatch() -> None:
    with pytest.raises(ValidationError, match="existing customer"):
        BookingProposal(
            thread_id="thread-1",
            organisation_id=7,
            selected_slot=make_selected_slot(),
            existing_customer=make_existing_reference(organisation_id=8),
            created_at=datetime(2026, 8, 10, 8, 30, tzinfo=timezone.utc),
        )


def test_customer_identity_survives_proposal_serialization_round_trip() -> None:
    proposal = BookingProposal(
        thread_id="thread-1",
        organisation_id=7,
        selected_slot=make_selected_slot(),
        existing_customer=make_existing_reference(),
        created_at=datetime(2026, 8, 10, 8, 30, tzinfo=timezone.utc),
    )
    dumped = proposal.model_dump(mode="json")

    assert BookingProposal.model_validate(dumped) == proposal


def test_different_supplied_name_is_explicit_and_does_not_mutate_customer() -> None:
    customer = make_customer(name="Kivaane Anton")
    session = RecordingReadOnlySession(customer)

    result = CustomerIdentityService(session).resolve_existing_customer(
        organisation_id=7,
        normalized_phone="+94771234567",
        provided_name="Kivi Anton",
    )

    assert result.customer is not None
    assert result.customer.stored_name == "Kivaane Anton"
    assert result.customer.provided_name == "Kivi Anton"
    assert result.customer.name_matches is False
    assert customer.name == "Kivaane Anton"


def test_customer_resolver_performs_no_database_write() -> None:
    session = RecordingReadOnlySession(make_customer())

    CustomerIdentityService(session).resolve_existing_customer(
        organisation_id=7,
        normalized_phone="+94771234567",
        provided_name="Kivaane Anton",
    )

    assert len(session.statements) == 1
