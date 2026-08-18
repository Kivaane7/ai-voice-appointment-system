"""PostgreSQL integrity tests for active appointment overlap protection."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier
from uuid import uuid4

from alembic import command
from alembic.config import Config
import pytest
from sqlalchemy import create_engine, delete, inspect, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.orm import sessionmaker

from app.core.config import Settings
from app.db.models.appointment import (
    Appointment,
    Customer,
    Location,
    Service,
    Staff,
    StaffService,
)
from app.db.models.tenancy import Organisation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_START = datetime(2026, 8, 17, 9, 0, tzinfo=timezone.utc)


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
def booking_database():
    database_url = require_test_database_url()
    upgrade_test_database(database_url)
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    tenant_slug = f"overlap-test-{uuid4().hex}"

    with factory.begin() as session:
        organisation = Organisation(
            name="Overlap Integrity Test",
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
            name="Test Service",
            duration_minutes=60,
            is_active=True,
        )
        first_staff = Staff(
            organisation_id=organisation.id,
            name="First Staff",
            is_active=True,
        )
        second_staff = Staff(
            organisation_id=organisation.id,
            name="Second Staff",
            is_active=True,
        )
        customer = Customer(
            organisation_id=organisation.id,
            name="Test Customer",
            phone=f"+94{uuid4().int % 10**9:09d}",
        )
        session.add_all([location, service, first_staff, second_staff, customer])
        session.flush()
        session.add_all(
            [
                StaffService(staff_id=first_staff.id, service_id=service.id),
                StaffService(staff_id=second_staff.id, service_id=service.id),
            ]
        )
        ids = {
            "organisation": organisation.id,
            "location": location.id,
            "service": service.id,
            "first_staff": first_staff.id,
            "second_staff": second_staff.id,
            "customer": customer.id,
        }

    try:
        yield database_url, engine, factory, ids
    finally:
        with factory.begin() as session:
            session.execute(
                delete(Organisation).where(Organisation.slug == tenant_slug)
            )
        engine.dispose()


def appointment_for(
    ids: dict[str, int],
    *,
    start: datetime,
    end: datetime,
    staff_key: str = "first_staff",
    status: str = "CONFIRMED",
) -> Appointment:
    return Appointment(
        organisation_id=ids["organisation"],
        customer_id=ids["customer"],
        service_id=ids["service"],
        staff_id=ids[staff_key],
        location_id=ids["location"],
        reference=f"TEST-{uuid4().hex[:20]}",
        start_time=start,
        end_time=end,
        status=status,
    )


def commit_appointment(factory, appointment: Appointment) -> None:
    with factory() as session:
        session.add(appointment)
        session.commit()


def test_first_active_appointment_succeeds(booking_database) -> None:
    _, _, factory, ids = booking_database

    commit_appointment(
        factory,
        appointment_for(
            ids,
            start=BASE_START,
            end=BASE_START + timedelta(hours=1),
        ),
    )


@pytest.mark.parametrize(
    ("start_delta", "end_delta"),
    [
        (timedelta(), timedelta(hours=1)),
        (timedelta(minutes=-30), timedelta(minutes=30)),
        (timedelta(minutes=30), timedelta(hours=1, minutes=30)),
        (timedelta(minutes=15), timedelta(minutes=45)),
        (timedelta(minutes=-30), timedelta(hours=1, minutes=30)),
    ],
    ids=["exact", "partial-beginning", "partial-ending", "contained", "containing"],
)
def test_same_staff_active_overlap_is_rejected(
    booking_database,
    start_delta: timedelta,
    end_delta: timedelta,
) -> None:
    _, _, factory, ids = booking_database
    commit_appointment(
        factory,
        appointment_for(
            ids,
            start=BASE_START,
            end=BASE_START + timedelta(hours=1),
        ),
    )

    with pytest.raises(IntegrityError, match="excl_appointments_staff_active_overlap"):
        commit_appointment(
            factory,
            appointment_for(
                ids,
                start=BASE_START + start_delta,
                end=BASE_START + end_delta,
            ),
        )


def test_back_to_back_same_staff_is_allowed(booking_database) -> None:
    _, _, factory, ids = booking_database
    commit_appointment(
        factory,
        appointment_for(ids, start=BASE_START, end=BASE_START + timedelta(hours=1)),
    )
    commit_appointment(
        factory,
        appointment_for(
            ids,
            start=BASE_START + timedelta(hours=1),
            end=BASE_START + timedelta(hours=2),
        ),
    )


def test_different_staff_same_interval_is_allowed(booking_database) -> None:
    _, _, factory, ids = booking_database
    commit_appointment(
        factory,
        appointment_for(ids, start=BASE_START, end=BASE_START + timedelta(hours=1)),
    )
    commit_appointment(
        factory,
        appointment_for(
            ids,
            start=BASE_START,
            end=BASE_START + timedelta(hours=1),
            staff_key="second_staff",
        ),
    )


@pytest.mark.parametrize("status", ["COMPLETED", "CANCELLED", "NO_SHOW", "RESCHEDULED"])
def test_existing_non_blocking_status_allows_overlap(
    booking_database,
    status: str,
) -> None:
    _, _, factory, ids = booking_database
    commit_appointment(
        factory,
        appointment_for(
            ids,
            start=BASE_START,
            end=BASE_START + timedelta(hours=1),
            status=status,
        ),
    )
    commit_appointment(
        factory,
        appointment_for(
            ids,
            start=BASE_START,
            end=BASE_START + timedelta(hours=1),
            status="CONFIRMED",
        ),
    )


def test_invalid_interval_is_rejected(booking_database) -> None:
    _, _, factory, ids = booking_database

    with pytest.raises(IntegrityError, match="valid_appointment_window"):
        commit_appointment(
            factory,
            appointment_for(ids, start=BASE_START, end=BASE_START),
        )


def test_overlap_constraint_exists_in_postgresql(booking_database) -> None:
    _, engine, _, _ = booking_database

    with engine.connect() as connection:
        definition = connection.scalar(
            text(
                """
                SELECT pg_get_constraintdef(oid)
                FROM pg_constraint
                WHERE conname = 'excl_appointments_staff_active_overlap'
                """
            )
        )

    assert definition is not None
    assert "EXCLUDE USING gist" in definition
    assert "[)" in definition


def test_migration_upgrade_reaches_current_head(booking_database) -> None:
    _, engine, _, _ = booking_database

    with engine.connect() as connection:
        assert connection.scalar(text("SELECT version_num FROM alembic_version")) == (
            "e8f1a2b3c4d5"
        )
        assert "appointments" in inspect(connection).get_table_names()
        assert "conversation_outcomes" in inspect(connection).get_table_names()
        assert "voice_sessions" in inspect(connection).get_table_names()



def test_other_tenant_with_different_staff_can_use_same_interval(
    booking_database,
) -> None:
    _, _, factory, ids = booking_database
    commit_appointment(
        factory,
        appointment_for(ids, start=BASE_START, end=BASE_START + timedelta(hours=1)),
    )

    with factory.begin() as session:
        other = Organisation(
            name="Other Tenant",
            slug=f"other-overlap-{uuid4().hex}",
            timezone="UTC",
        )
        session.add(other)
        session.flush()
        other_service = Service(
            organisation_id=other.id,
            name="Other Service",
            duration_minutes=60,
            is_active=True,
        )
        other_staff = Staff(
            organisation_id=other.id,
            name="Other Staff",
            is_active=True,
        )
        other_customer = Customer(
            organisation_id=other.id,
            name="Other Customer",
            phone=f"+94{uuid4().int % 10**9:09d}",
        )
        session.add_all([other_service, other_staff, other_customer])
        session.flush()
        session.add(
            Appointment(
                organisation_id=other.id,
                customer_id=other_customer.id,
                service_id=other_service.id,
                staff_id=other_staff.id,
                reference=f"TEST-{uuid4().hex[:20]}",
                start_time=BASE_START,
                end_time=BASE_START + timedelta(hours=1),
                status="CONFIRMED",
            )
        )
        other_id = other.id

    with factory.begin() as session:
        session.execute(
            delete(Organisation).where(Organisation.id == other_id)
        )


def test_two_independent_sessions_racing_overlap_allow_at_most_one(
    booking_database,
) -> None:
    _, _, factory, ids = booking_database
    barrier = Barrier(2)

    def attempt(offset_minutes: int) -> str:
        with factory() as session:
            session.execute(text("SET LOCAL lock_timeout = '5s'"))
            session.add(
                appointment_for(
                    ids,
                    start=BASE_START + timedelta(minutes=offset_minutes),
                    end=BASE_START + timedelta(hours=1, minutes=offset_minutes),
                )
            )
            barrier.wait(timeout=5)
            try:
                session.commit()
                return "committed"
            except DBAPIError:
                session.rollback()
                return "rejected"

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(attempt, (0, 30)))

    assert results.count("committed") == 1
    assert results.count("rejected") == 1
    with factory() as session:
        count = len(
            session.scalars(
                select(Appointment).where(
                    Appointment.organisation_id == ids["organisation"],
                    Appointment.status == "CONFIRMED",
                )
            ).all()
        )
    assert count == 1
