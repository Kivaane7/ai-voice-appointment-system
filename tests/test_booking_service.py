"""PostgreSQL tests for transactional, idempotent booking execution."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from threading import Barrier
from uuid import uuid4

from alembic import command
from alembic.config import Config
import pytest
from sqlalchemy import create_engine, delete, func, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from app.agent.booking import (
    BookingProposal,
    CustomerDraft,
    DisplayedSlotOption,
    ExistingCustomerReference,
    SelectedSlot,
)
from app.core.config import Settings
from app.db.models.appointment import (
    Appointment,
    AppointmentHold,
    AppointmentStatusHistory,
    AvailabilityRule,
    BlockedPeriod,
    Customer,
    Location,
    Service,
    Staff,
    StaffService,
)
from app.db.models.tenancy import Organisation
from app.services.booking import BookingExecutionService

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXED_NOW = datetime(2026, 8, 10, 8, 0, tzinfo=timezone.utc)
SLOT_START = datetime(2026, 8, 17, 9, 0, tzinfo=timezone.utc)


def require_test_database_url() -> str:
    configured = Settings().test_database_url
    if configured is None:
        pytest.skip("TEST_DATABASE_URL is not configured")
    database_url = configured.get_secret_value()
    if not (make_url(database_url).database or "").endswith("_test"):
        pytest.fail("TEST_DATABASE_URL must target a database ending in _test")
    return database_url


def upgrade_test_database(database_url: str) -> None:
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")


@pytest.fixture
def booking_service_database():
    database_url = require_test_database_url()
    upgrade_test_database(database_url)
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    tenant_slug = f"booking-service-{uuid4().hex}"

    with factory.begin() as session:
        organisation = Organisation(
            name="Booking Service Test",
            slug=tenant_slug,
            timezone="UTC",
        )
        session.add(organisation)
        session.flush()
        location = Location(
            organisation_id=organisation.id,
            name="Test Location",
            timezone="UTC",
            is_active=True,
        )
        service = Service(
            organisation_id=organisation.id,
            name="Initial Consultation",
            duration_minutes=60,
            is_active=True,
        )
        first_staff = Staff(
            organisation_id=organisation.id,
            name="Asha Perera",
            is_active=True,
        )
        second_staff = Staff(
            organisation_id=organisation.id,
            name="Nimal Fernando",
            is_active=True,
        )
        session.add_all([location, service, first_staff, second_staff])
        session.flush()
        session.add_all(
            [
                StaffService(staff_id=first_staff.id, service_id=service.id),
                StaffService(staff_id=second_staff.id, service_id=service.id),
                AvailabilityRule(
                    organisation_id=organisation.id,
                    staff_id=first_staff.id,
                    location_id=location.id,
                    day_of_week=SLOT_START.weekday(),
                    start_time=time(9, 0),
                    end_time=time(17, 0),
                ),
                AvailabilityRule(
                    organisation_id=organisation.id,
                    staff_id=second_staff.id,
                    location_id=location.id,
                    day_of_week=SLOT_START.weekday(),
                    start_time=time(9, 0),
                    end_time=time(17, 0),
                ),
            ]
        )
        ids = {
            "organisation": organisation.id,
            "location": location.id,
            "service": service.id,
            "first_staff": first_staff.id,
            "second_staff": second_staff.id,
        }

    try:
        yield engine, factory, ids
    finally:
        with factory.begin() as session:
            session.execute(
                delete(Organisation).where(Organisation.slug == tenant_slug)
            )
        engine.dispose()


def executor(factory) -> BookingExecutionService:
    return BookingExecutionService(factory, now_factory=lambda: FIXED_NOW)


def create_customer(
    factory,
    ids: dict[str, int],
    *,
    name: str = "Existing Customer",
    phone: str = "+94770000001",
    organisation_id: int | None = None,
) -> Customer:
    with factory.begin() as session:
        customer = Customer(
            organisation_id=organisation_id or ids["organisation"],
            name=name,
            phone=phone,
        )
        session.add(customer)
        session.flush()
        customer_id = customer.id
    with factory() as session:
        return session.get(Customer, customer_id)


def proposal_for(
    ids: dict[str, int],
    *,
    proposal_id: str | None = None,
    start: datetime = SLOT_START,
    staff_key: str = "first_staff",
    organisation_id: int | None = None,
    customer_draft: CustomerDraft | None = None,
    existing_customer: ExistingCustomerReference | None = None,
    service_id: int | None = None,
    location_id: int | None = None,
    duration_minutes: int = 60,
) -> BookingProposal:
    tenant_id = organisation_id or ids["organisation"]
    actual_location_id = ids["location"] if location_id is None else location_id
    option = DisplayedSlotOption(
        ordinal=1,
        organisation_id=tenant_id,
        service_id=service_id or ids["service"],
        service_name="Initial Consultation",
        staff_id=ids[staff_key],
        staff_name="Asha Perera" if staff_key == "first_staff" else "Nimal Fernando",
        location_id=actual_location_id,
        location_name="Test Location",
        start_time=start,
        end_time=start + timedelta(minutes=duration_minutes),
        duration_minutes=duration_minutes,
        generated_at=FIXED_NOW,
    )
    return BookingProposal(
        proposal_id=proposal_id or f"proposal-{uuid4().hex}",
        thread_id=f"thread-{uuid4().hex}",
        organisation_id=tenant_id,
        selected_slot=SelectedSlot.from_displayed_option(option),
        customer_draft=customer_draft,
        existing_customer=existing_customer,
        created_at=FIXED_NOW,
        expires_at=FIXED_NOW + timedelta(days=2),
    )


def existing_reference(customer: Customer, *, provided_name: str | None = None):
    return ExistingCustomerReference(
        customer_id=customer.id,
        organisation_id=customer.organisation_id,
        stored_name=customer.name,
        provided_name=provided_name or customer.name,
        normalized_phone=customer.phone,
        normalized_email=customer.email,
    )


def test_valid_new_customer_booking_commits_customer_appointment_and_history(
    booking_service_database,
) -> None:
    _, factory, ids = booking_service_database
    proposal = proposal_for(
        ids,
        customer_draft=CustomerDraft(
            name="New Customer",
            phone="+94 77 000 0010",
        ),
    )

    result = executor(factory).execute(proposal)

    assert result.status == "SUCCESS"
    assert result.appointment_id is not None
    assert result.appointment_reference
    with factory() as session:
        customer = session.scalar(
            select(Customer).where(
                Customer.organisation_id == ids["organisation"],
                Customer.phone == "+94770000010",
            )
        )
        appointment = session.get(Appointment, result.appointment_id)
        histories = session.scalars(
            select(AppointmentStatusHistory).where(
                AppointmentStatusHistory.appointment_id == result.appointment_id
            )
        ).all()
    assert customer is not None
    assert appointment.status == "CONFIRMED"
    assert appointment.booking_idempotency_key == proposal.idempotency_key
    assert [history.status for history in histories] == ["CONFIRMED"]


def test_existing_customer_is_reused(booking_service_database) -> None:
    _, factory, ids = booking_service_database
    customer = create_customer(factory, ids)
    proposal = proposal_for(ids, existing_customer=existing_reference(customer))

    result = executor(factory).execute(proposal)

    assert result.status == "SUCCESS"
    assert result.customer_id == customer.id
    with factory() as session:
        assert session.scalar(
            select(func.count(Customer.id)).where(
                Customer.organisation_id == ids["organisation"]
            )
        ) == 1


def test_same_tenant_phone_never_creates_duplicate_customer(
    booking_service_database,
) -> None:
    _, factory, ids = booking_service_database
    first = proposal_for(
        ids,
        start=SLOT_START,
        customer_draft=CustomerDraft(name="First Name", phone="0770000020"),
    )
    second = proposal_for(
        ids,
        start=SLOT_START + timedelta(hours=1),
        customer_draft=CustomerDraft(name="Different Name", phone="077-000-0020"),
    )

    assert executor(factory).execute(first).status == "SUCCESS"
    assert executor(factory).execute(second).status == "SUCCESS"
    with factory() as session:
        customers = session.scalars(
            select(Customer).where(
                Customer.organisation_id == ids["organisation"],
                Customer.phone == "0770000020",
            )
        ).all()
    assert len(customers) == 1
    assert customers[0].name == "First Name"


def test_concurrent_same_tenant_phone_reuses_one_customer(
    booking_service_database,
) -> None:
    _, factory, ids = booking_service_database
    shared_phone = "0770000021"
    first = proposal_for(
        ids,
        staff_key="first_staff",
        customer_draft=CustomerDraft(name="First Name", phone=shared_phone),
    )
    second = proposal_for(
        ids,
        staff_key="second_staff",
        customer_draft=CustomerDraft(name="Second Name", phone=shared_phone),
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = list(
            pool.map(
                lambda proposal: executor(factory).execute(proposal).status,
                (first, second),
            )
        )

    assert statuses == ["SUCCESS", "SUCCESS"]
    with factory() as session:
        customers = session.scalars(
            select(Customer).where(
                Customer.organisation_id == ids["organisation"],
                Customer.phone == shared_phone,
            )
        ).all()
        appointments = session.scalars(
            select(Appointment).where(
                Appointment.organisation_id == ids["organisation"]
            )
        ).all()
    assert len(customers) == 1
    assert len(appointments) == 2
    assert {appointment.customer_id for appointment in appointments} == {
        customers[0].id
    }


def test_cross_tenant_existing_customer_is_rejected(
    booking_service_database,
) -> None:
    _, factory, ids = booking_service_database
    with factory.begin() as session:
        other = Organisation(
            name="Other Booking Tenant",
            slug=f"other-booking-{uuid4().hex}",
            timezone="UTC",
        )
        session.add(other)
        session.flush()
        other_customer = Customer(
            organisation_id=other.id,
            name="Other Customer",
            phone="+94770000030",
        )
        session.add(other_customer)
        session.flush()
        other_id = other.id
        wrong_reference = ExistingCustomerReference(
            customer_id=other_customer.id,
            organisation_id=ids["organisation"],
            stored_name=other_customer.name,
            provided_name=other_customer.name,
            normalized_phone=other_customer.phone,
        )

    result = executor(factory).execute(
        proposal_for(ids, existing_customer=wrong_reference)
    )

    assert result.status == "CUSTOMER_CONFLICT"
    with factory.begin() as session:
        session.execute(delete(Organisation).where(Organisation.id == other_id))


@pytest.mark.parametrize("domain_failure", ["inactive_service", "inactive_staff", "assignment"])
def test_inactive_or_unassigned_domain_data_is_rejected(
    booking_service_database,
    domain_failure: str,
) -> None:
    _, factory, ids = booking_service_database
    with factory.begin() as session:
        if domain_failure == "inactive_service":
            session.get(Service, ids["service"]).is_active = False
        elif domain_failure == "inactive_staff":
            session.get(Staff, ids["first_staff"]).is_active = False
        else:
            assignment = session.scalar(
                select(StaffService).where(
                    StaffService.staff_id == ids["first_staff"],
                    StaffService.service_id == ids["service"],
                )
            )
            session.delete(assignment)

    result = executor(factory).execute(
        proposal_for(
            ids,
            customer_draft=CustomerDraft(name="New Customer", phone="0770000040"),
        )
    )

    assert result.status == "VALIDATION_ERROR"


def test_past_interval_is_rejected(booking_service_database) -> None:
    _, factory, ids = booking_service_database
    result = executor(factory).execute(
        proposal_for(
            ids,
            start=FIXED_NOW - timedelta(hours=1),
            customer_draft=CustomerDraft(name="New Customer", phone="0770000050"),
        )
    )

    assert result.status == "VALIDATION_ERROR"


def test_interval_outside_availability_is_rejected(booking_service_database) -> None:
    _, factory, ids = booking_service_database
    result = executor(factory).execute(
        proposal_for(
            ids,
            start=SLOT_START.replace(hour=18),
            customer_draft=CustomerDraft(name="New Customer", phone="0770000060"),
        )
    )

    assert result.status == "SLOT_CONFLICT"


def test_stale_slot_is_rejected_during_final_revalidation(
    booking_service_database,
) -> None:
    _, factory, ids = booking_service_database
    occupying_customer = create_customer(factory, ids, phone="+94770000070")
    with factory.begin() as session:
        session.add(
            Appointment(
                organisation_id=ids["organisation"],
                customer_id=occupying_customer.id,
                service_id=ids["service"],
                staff_id=ids["first_staff"],
                location_id=ids["location"],
                reference=f"OCCUPIED-{uuid4().hex[:16]}",
                start_time=SLOT_START,
                end_time=SLOT_START + timedelta(hours=1),
                status="CONFIRMED",
            )
        )

    result = executor(factory).execute(
        proposal_for(
            ids,
            customer_draft=CustomerDraft(name="New Customer", phone="0770000071"),
        )
    )

    assert result.status == "SLOT_CONFLICT"


@pytest.mark.parametrize("conflict_type", ["hold", "blocked"])
def test_hold_or_blocked_period_is_rejected(
    booking_service_database,
    conflict_type: str,
) -> None:
    _, factory, ids = booking_service_database
    with factory.begin() as session:
        if conflict_type == "hold":
            session.add(
                AppointmentHold(
                    organisation_id=ids["organisation"],
                    staff_id=ids["first_staff"],
                    start_time=SLOT_START,
                    end_time=SLOT_START + timedelta(hours=1),
                    session_id=f"hold-{uuid4().hex}",
                    expires_at=FIXED_NOW + timedelta(days=1),
                )
            )
        else:
            session.add(
                BlockedPeriod(
                    organisation_id=ids["organisation"],
                    staff_id=ids["first_staff"],
                    start_datetime=SLOT_START,
                    end_datetime=SLOT_START + timedelta(hours=1),
                    reason="Test block",
                )
            )

    result = executor(factory).execute(
        proposal_for(
            ids,
            customer_draft=CustomerDraft(name="New Customer", phone="0770000080"),
        )
    )

    assert result.status == "SLOT_CONFLICT"


def test_invalid_location_is_rejected(booking_service_database) -> None:
    _, factory, ids = booking_service_database
    result = executor(factory).execute(
        proposal_for(
            ids,
            location_id=99999999,
            customer_draft=CustomerDraft(name="New Customer", phone="0770000090"),
        )
    )

    assert result.status == "VALIDATION_ERROR"


def test_service_duration_mismatch_is_rejected(booking_service_database) -> None:
    _, factory, ids = booking_service_database
    result = executor(factory).execute(
        proposal_for(
            ids,
            duration_minutes=30,
            customer_draft=CustomerDraft(name="New Customer", phone="0770000100"),
        )
    )

    assert result.status == "VALIDATION_ERROR"


def test_duplicate_execution_returns_existing_without_second_appointment(
    booking_service_database,
) -> None:
    _, factory, ids = booking_service_database
    proposal = proposal_for(
        ids,
        proposal_id="stable-proposal-1",
        customer_draft=CustomerDraft(name="New Customer", phone="0770000110"),
    )

    first = executor(factory).execute(proposal)
    duplicate = executor(factory).execute(proposal)

    assert first.status == "SUCCESS"
    assert duplicate.status == "ALREADY_EXECUTED"
    assert duplicate.appointment_id == first.appointment_id
    with factory() as session:
        assert session.scalar(
            select(func.count(Appointment.id)).where(
                Appointment.organisation_id == ids["organisation"]
            )
        ) == 1


def test_serialized_proposal_preserves_id_and_idempotency_across_restart(
    booking_service_database,
) -> None:
    _, factory, ids = booking_service_database
    proposal = proposal_for(
        ids,
        proposal_id="stable-proposal-2",
        customer_draft=CustomerDraft(name="New Customer", phone="0770000120"),
    )
    restored = BookingProposal.model_validate(proposal.model_dump(mode="json"))

    first = executor(factory).execute(proposal)
    after_restart = executor(factory).execute(restored)

    assert restored.proposal_id == proposal.proposal_id
    assert restored.idempotency_key == proposal.idempotency_key
    assert first.status == "SUCCESS"
    assert after_restart.status == "ALREADY_EXECUTED"
    assert after_restart.appointment_id == first.appointment_id


def test_different_proposal_for_conflicting_time_is_rejected(
    booking_service_database,
) -> None:
    _, factory, ids = booking_service_database
    first = proposal_for(
        ids,
        customer_draft=CustomerDraft(name="First", phone="0770000130"),
    )
    conflicting = proposal_for(
        ids,
        start=SLOT_START + timedelta(minutes=30),
        customer_draft=CustomerDraft(name="Second", phone="0770000131"),
    )

    assert executor(factory).execute(first).status == "SUCCESS"
    assert executor(factory).execute(conflicting).status == "SLOT_CONFLICT"


def test_two_concurrent_conflicting_booking_transactions_commit_at_most_one(
    booking_service_database,
) -> None:
    _, factory, ids = booking_service_database
    barrier = Barrier(2)

    class RacingBookingService(BookingExecutionService):
        def _before_appointment_write(self) -> None:
            barrier.wait(timeout=5)

    first = proposal_for(
        ids,
        customer_draft=CustomerDraft(name="First", phone="0770000140"),
    )
    second = proposal_for(
        ids,
        start=SLOT_START + timedelta(minutes=30),
        customer_draft=CustomerDraft(name="Second", phone="0770000141"),
    )

    def execute(proposal: BookingProposal):
        service = RacingBookingService(factory, now_factory=lambda: FIXED_NOW)
        return service.execute(proposal).status

    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = list(pool.map(execute, (first, second)))

    assert statuses.count("SUCCESS") == 1
    assert statuses.count("SLOT_CONFLICT") == 1
    with factory() as session:
        assert session.scalar(
            select(func.count(Appointment.id)).where(
                Appointment.organisation_id == ids["organisation"]
            )
        ) == 1


def test_database_failure_rolls_back_customer_and_never_returns_success(
    booking_service_database,
) -> None:
    _, factory, ids = booking_service_database

    class FailingBookingService(BookingExecutionService):
        def _after_appointment_flush(self) -> None:
            raise RuntimeError("simulated database boundary failure")

    proposal = proposal_for(
        ids,
        customer_draft=CustomerDraft(name="Rollback Customer", phone="0770000150"),
    )
    service = FailingBookingService(factory, now_factory=lambda: FIXED_NOW)

    result = service.execute(proposal)

    assert result.status == "FAILED"
    assert result.appointment_id is None
    with factory() as session:
        assert session.scalar(
            select(func.count(Appointment.id)).where(
                Appointment.organisation_id == ids["organisation"]
            )
        ) == 0


def test_commit_failure_rolls_back_and_never_returns_false_success(
    booking_service_database,
) -> None:
    engine, factory, ids = booking_service_database

    class FailingCommitSession(Session):
        def commit(self) -> None:
            raise RuntimeError("simulated commit failure")

    failing_factory = sessionmaker(
        bind=engine,
        class_=FailingCommitSession,
        expire_on_commit=False,
    )
    proposal = proposal_for(
        ids,
        customer_draft=CustomerDraft(name="Commit Failure", phone="0770000151"),
    )

    result = BookingExecutionService(
        failing_factory,
        now_factory=lambda: FIXED_NOW,
    ).execute(proposal)

    assert result.status == "FAILED"
    assert result.appointment_id is None
    with factory() as session:
        assert session.scalar(
            select(func.count(Appointment.id)).where(
                Appointment.organisation_id == ids["organisation"]
            )
        ) == 0
        assert session.scalar(
            select(func.count(Customer.id)).where(
                Customer.organisation_id == ids["organisation"],
                Customer.phone == "0770000151",
            )
        ) == 0
        assert session.scalar(
            select(func.count(Customer.id)).where(
                Customer.organisation_id == ids["organisation"],
                Customer.phone == "0770000150",
            )
        ) == 0


def test_wrong_organisation_is_rejected(booking_service_database) -> None:
    _, factory, ids = booking_service_database
    wrong_ids = dict(ids)
    wrong_ids["organisation"] = 99999999

    result = executor(factory).execute(
        proposal_for(
            wrong_ids,
            customer_draft=CustomerDraft(name="New Customer", phone="0770000160"),
        )
    )

    assert result.status == "VALIDATION_ERROR"


def test_malformed_customer_draft_is_rejected_without_write(
    booking_service_database,
) -> None:
    _, factory, ids = booking_service_database
    valid = proposal_for(
        ids,
        customer_draft=CustomerDraft(name="Valid", phone="0770000170"),
    )
    malformed = BookingProposal.model_construct(
        **{
            **valid.model_dump(mode="python"),
            "customer_draft": {
                "name": "",
                "normalized_phone": "not-a-phone",
            },
        }
    )

    result = executor(factory).execute(malformed)

    assert result.status == "VALIDATION_ERROR"
    with factory() as session:
        assert session.scalar(
            select(func.count(Appointment.id)).where(
                Appointment.organisation_id == ids["organisation"]
            )
        ) == 0


def test_existing_customer_name_difference_does_not_overwrite_stored_name(
    booking_service_database,
) -> None:
    _, factory, ids = booking_service_database
    customer = create_customer(factory, ids, name="Stored Customer")
    proposal = proposal_for(
        ids,
        existing_customer=existing_reference(
            customer,
            provided_name="Spoken Customer",
        ),
    )

    result = executor(factory).execute(proposal)

    assert result.status == "SUCCESS"
    with factory() as session:
        assert session.get(Customer, customer.id).name == "Stored Customer"


def test_incomplete_proposal_without_customer_identity_is_rejected(
    booking_service_database,
) -> None:
    _, factory, ids = booking_service_database

    result = executor(factory).execute(proposal_for(ids))

    assert result.status == "CUSTOMER_CONFLICT"
    with factory() as session:
        assert session.scalar(
            select(func.count(Appointment.id)).where(
                Appointment.organisation_id == ids["organisation"]
            )
        ) == 0
