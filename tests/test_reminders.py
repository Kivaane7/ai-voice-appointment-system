"""Durable reminder and trigger workflow tests."""

from __future__ import annotations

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
from sqlalchemy.orm import sessionmaker

from app.agent.booking import (
    BookingProposal,
    CustomerDraft,
    DisplayedSlotOption,
    SelectedSlot,
)
from app.agent.cancellation import CancellationProposal, VerifiedAppointment
from app.agent.rescheduling import RescheduleProposal
from app.core.config import Settings
from app.db.models.appointment import (
    Appointment,
    AppointmentReminder,
    AvailabilityRule,
    Customer,
    Location,
    Service,
    Staff,
    StaffService,
)
from app.db.models.tenancy import Organisation
from app.services.booking import BookingExecutionService
from app.services.cancellation import CancellationExecutionService
from app.services.notifications import (
    LogNotificationDeliveryAdapter,
    NotificationPayload,
    SmtpEmailNotificationAdapter,
    TwilioSmsNotificationAdapter,
)
from app.services.reminders import ReminderDelivery, ReminderDeliveryAdapter, ReminderService
from app.services.rescheduling import RescheduleExecutionService
from scripts import run_due_reminders, scheduled_reminder_trigger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXED_NOW = datetime(2026, 8, 10, 8, 0, tzinfo=timezone.utc)
APPOINTMENT_START = datetime(2026, 8, 12, 9, 0, tzinfo=timezone.utc)


class RecordingAdapter(ReminderDeliveryAdapter):
    def __init__(self, *, fail: bool = False, provider: str = "recording") -> None:
        self.fail = fail
        self.provider = provider
        self.deliveries: list[ReminderDelivery] = []

    def deliver(self, delivery: ReminderDelivery):
        self.deliveries.append(delivery)
        if self.fail:
            raise RuntimeError("demo adapter failure")
        return type(
            "Result",
            (),
            {
                "provider": self.provider,
                "provider_message_id": f"{self.provider}-{delivery.reminder_id}",
            },
        )()


def notification_payload(*, channel: str = "LOG") -> NotificationPayload:
    return NotificationPayload(
        notification_id=123,
        organisation_id=1,
        appointment_id=2,
        appointment_reference="APT-12345",
        channel=channel,
        notification_type="APPOINTMENT_START",
        subject="Appointment reminder",
        body="Reminder body",
        recipient_phone="+94770000001",
        recipient_email="customer@example.com",
    )


def test_log_notification_adapter_returns_safe_demo_metadata() -> None:
    result = LogNotificationDeliveryAdapter().deliver(notification_payload())

    assert result.provider == "log"
    assert result.provider_message_id == "log-123"


def test_twilio_sms_adapter_uses_mocked_provider_without_real_network() -> None:
    class FakeMessages:
        def __init__(self) -> None:
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            return type("Message", (), {"sid": "SM123"})()

    class FakeClient:
        def __init__(self) -> None:
            self.messages = FakeMessages()

    client = FakeClient()
    adapter = TwilioSmsNotificationAdapter(
        settings=Settings(twilio_phone_number="+15551234567"),
        client=client,
    )

    result = adapter.deliver(notification_payload(channel="SMS"))

    assert result.provider == "twilio"
    assert result.provider_message_id == "SM123"
    assert client.messages.calls == [
        {
            "body": "Reminder body",
            "from_": "+15551234567",
            "to": "+94770000001",
        }
    ]


def test_email_adapter_uses_mocked_smtp_without_real_network() -> None:
    sent_messages = []

    class FakeSmtp:
        def __init__(self, host, port) -> None:
            self.host = host
            self.port = port

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def starttls(self) -> None:
            pass

        def login(self, username, password) -> None:
            pass

        def send_message(self, message):
            sent_messages.append(message)
            return {}

    adapter = SmtpEmailNotificationAdapter(
        settings=Settings(
            notification_from_email="noreply@example.com",
            smtp_host="smtp.example.com",
        ),
        smtp_factory=FakeSmtp,
    )

    result = adapter.deliver(notification_payload(channel="EMAIL"))

    assert result.provider == "smtp"
    assert result.provider_message_id == "smtp-123"
    assert sent_messages[0]["To"] == "customer@example.com"


def require_test_database_url() -> str:
    configured = Settings().test_database_url
    if configured is None:
        pytest.skip("TEST_DATABASE_URL is not configured")
    database_url = configured.get_secret_value()
    if not (make_url(database_url).database or "").endswith("_test"):
        pytest.fail("TEST_DATABASE_URL must target a database ending in _test")
    return database_url


@pytest.fixture
def reminder_database():
    database_url = require_test_database_url()
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    tenant_slug = f"reminders-{uuid4().hex}"
    with factory.begin() as session:
        organisation = Organisation(
            name="Reminder Test",
            slug=tenant_slug,
            timezone="UTC",
        )
        session.add(organisation)
        session.flush()
        location = Location(
            organisation_id=organisation.id,
            name="Main Office",
            timezone="UTC",
            is_active=True,
        )
        service = Service(
            organisation_id=organisation.id,
            name="Initial Consultation",
            duration_minutes=60,
            is_active=True,
        )
        staff = Staff(
            organisation_id=organisation.id,
            name="Asha Perera",
            is_active=True,
        )
        session.add_all([location, service, staff])
        session.flush()
        session.add_all(
            [
                StaffService(staff_id=staff.id, service_id=service.id),
                AvailabilityRule(
                    organisation_id=organisation.id,
                    staff_id=staff.id,
                    location_id=location.id,
                    day_of_week=APPOINTMENT_START.weekday(),
                    start_time=time(8, 0),
                    end_time=time(17, 0),
                ),
            ]
        )
        ids = {
            "organisation": organisation.id,
            "location": location.id,
            "service": service.id,
            "staff": staff.id,
        }
    try:
        yield engine, factory, ids, tenant_slug
    finally:
        with factory.begin() as session:
            session.execute(delete(Organisation).where(Organisation.slug == tenant_slug))
            session.execute(delete(Organisation).where(Organisation.slug.like("other-%")))
        engine.dispose()


def booking_proposal(ids: dict[str, int], *, start=APPOINTMENT_START) -> BookingProposal:
    option = DisplayedSlotOption(
        ordinal=1,
        organisation_id=ids["organisation"],
        service_id=ids["service"],
        service_name="Initial Consultation",
        staff_id=ids["staff"],
        staff_name="Asha Perera",
        location_id=ids["location"],
        location_name="Main Office",
        start_time=start,
        end_time=start + timedelta(hours=1),
        duration_minutes=60,
        generated_at=FIXED_NOW,
    )
    return BookingProposal(
        proposal_id=f"proposal-{uuid4().hex}",
        thread_id=f"thread-{uuid4().hex}",
        organisation_id=ids["organisation"],
        selected_slot=SelectedSlot.from_displayed_option(option),
        customer_draft=CustomerDraft(name="Demo Customer", phone="+94770000001"),
        created_at=FIXED_NOW,
        expires_at=FIXED_NOW + timedelta(days=1),
    )


def verified_from_appointment(appointment: Appointment, customer: Customer) -> VerifiedAppointment:
    return VerifiedAppointment(
        organisation_id=appointment.organisation_id,
        appointment_id=appointment.id,
        customer_id=appointment.customer_id,
        service_id=appointment.service_id,
        staff_id=appointment.staff_id,
        location_id=appointment.location_id,
        appointment_reference=appointment.reference,
        normalized_phone=customer.phone,
        status="CONFIRMED",
        service_name="Initial Consultation",
        staff_name="Asha Perera",
        location_name="Main Office",
        starts_at=appointment.start_time,
        ends_at=appointment.end_time,
    )


def create_confirmed_appointment(factory, ids: dict[str, int]) -> Appointment:
    result = BookingExecutionService(
        factory,
        now_factory=lambda: FIXED_NOW,
    ).execute(booking_proposal(ids))
    assert result.status == "SUCCESS"
    with factory() as session:
        appointment = session.get(Appointment, result.appointment_id)
        assert appointment is not None
        return appointment


def test_successful_booking_creates_one_tenant_scoped_reminder(reminder_database) -> None:
    _, factory, ids, _ = reminder_database
    proposal = booking_proposal(ids)

    result = BookingExecutionService(factory, now_factory=lambda: FIXED_NOW).execute(proposal)
    duplicate = BookingExecutionService(factory, now_factory=lambda: FIXED_NOW).execute(proposal)

    assert result.status == "SUCCESS"
    assert duplicate.status == "ALREADY_EXECUTED"
    with factory() as session:
        reminders = session.scalars(
            select(AppointmentReminder).where(
                AppointmentReminder.organisation_id == ids["organisation"]
            )
        ).all()
    assert len(reminders) == 1
    reminder = reminders[0]
    assert reminder.organisation_id == ids["organisation"]
    assert reminder.appointment_id == result.appointment_id
    assert reminder.status == "PENDING"
    assert reminder.channel == "LOG"
    assert reminder.reminder_type == "APPOINTMENT_START"
    assert reminder.scheduled_for == APPOINTMENT_START - timedelta(hours=24)


def test_failed_booking_does_not_create_reminder(reminder_database) -> None:
    _, factory, ids, _ = reminder_database
    proposal = booking_proposal(
        ids,
        start=FIXED_NOW - timedelta(days=1),
    )

    result = BookingExecutionService(factory, now_factory=lambda: FIXED_NOW).execute(proposal)

    assert result.status == "VALIDATION_ERROR"
    with factory() as session:
        assert (
            session.scalar(
                select(func.count())
                .select_from(AppointmentReminder)
                .where(AppointmentReminder.organisation_id == ids["organisation"])
            )
            == 0
        )


def test_due_processing_is_idempotent_and_revalidates_appointment(reminder_database) -> None:
    _, factory, ids, _ = reminder_database
    appointment = create_confirmed_appointment(factory, ids)
    adapter = RecordingAdapter()
    service = ReminderService(
        delivery_adapter=adapter,
        now_factory=lambda: FIXED_NOW,
    )
    with factory.begin() as session:
        future = service.run_due(session, now=FIXED_NOW)
    assert future.due == 0
    assert adapter.deliveries == []

    due_time = appointment.start_time - timedelta(hours=24)
    with factory.begin() as session:
        first = service.run_due(session, now=due_time)
    with factory.begin() as session:
        second = service.run_due(session, now=due_time)

    assert first.sent == 1
    assert second.due == 0
    assert len(adapter.deliveries) == 1
    with factory() as session:
        reminder = session.scalar(
            select(AppointmentReminder).where(
                AppointmentReminder.organisation_id == ids["organisation"]
            )
        )
    assert reminder.status == "SENT"
    assert reminder.attempt_count == 1
    assert reminder.sent_at == due_time
    assert reminder.provider == "recording"
    assert reminder.provider_message_id == f"recording-{reminder.id}"


def test_delivery_failure_persists_failed_state(reminder_database) -> None:
    _, factory, ids, _ = reminder_database
    appointment = create_confirmed_appointment(factory, ids)
    service = ReminderService(
        delivery_adapter=RecordingAdapter(fail=True),
        now_factory=lambda: FIXED_NOW,
    )

    with factory.begin() as session:
        summary = service.run_due(
            session,
            now=appointment.start_time - timedelta(hours=24),
        )

    assert summary.failed == 1
    with factory() as session:
        reminder = session.scalar(
            select(AppointmentReminder).where(
                AppointmentReminder.organisation_id == ids["organisation"]
            )
        )
    assert reminder.status == "FAILED"
    assert reminder.attempt_count == 1
    assert "demo adapter failure" in reminder.failure_reason


def test_cancellation_invalidates_pending_reminder_and_prevents_send(reminder_database) -> None:
    _, factory, ids, _ = reminder_database
    appointment = create_confirmed_appointment(factory, ids)
    with factory() as session:
        customer = session.get(Customer, appointment.customer_id)
        verified = verified_from_appointment(appointment, customer)
    proposal = CancellationProposal(
        thread_id="cancel-thread",
        appointment=verified,
        created_at=FIXED_NOW,
        expires_at=FIXED_NOW + timedelta(days=1),
    )

    result = CancellationExecutionService(
        factory,
        now_factory=lambda: FIXED_NOW,
    ).execute(proposal)

    assert result.status == "SUCCESS"
    with factory.begin() as session:
        summary = ReminderService(
            delivery_adapter=RecordingAdapter(),
            now_factory=lambda: FIXED_NOW,
        ).run_due(session, now=appointment.start_time - timedelta(hours=24))
        reminder = session.scalar(
            select(AppointmentReminder).where(
                AppointmentReminder.organisation_id == ids["organisation"]
            )
        )
    assert summary.due == 0
    assert reminder.status == "CANCELLED"


def test_reschedule_invalidates_old_reminder_and_creates_new_one(reminder_database) -> None:
    _, factory, ids, _ = reminder_database
    source = create_confirmed_appointment(factory, ids)
    with factory() as session:
        customer = session.get(Customer, source.customer_id)
        verified = verified_from_appointment(source, customer)
    target_start = APPOINTMENT_START + timedelta(hours=2)
    target_option = DisplayedSlotOption(
        ordinal=1,
        organisation_id=ids["organisation"],
        service_id=ids["service"],
        service_name="Initial Consultation",
        staff_id=ids["staff"],
        staff_name="Asha Perera",
        location_id=ids["location"],
        location_name="Main Office",
        start_time=target_start,
        end_time=target_start + timedelta(hours=1),
        duration_minutes=60,
        generated_at=FIXED_NOW,
    )
    proposal = RescheduleProposal(
        thread_id="reschedule-thread",
        source_appointment=verified,
        target_slot=SelectedSlot.from_displayed_option(target_option),
        requested_date=target_start.date(),
        time_preference="morning",
        created_at=FIXED_NOW,
        expires_at=FIXED_NOW + timedelta(days=1),
    )

    result = RescheduleExecutionService(
        factory,
        now_factory=lambda: FIXED_NOW,
    ).execute(proposal)

    assert result.status == "SUCCESS"
    with factory() as session:
        reminders = session.scalars(
            select(AppointmentReminder)
            .where(AppointmentReminder.organisation_id == ids["organisation"])
            .order_by(AppointmentReminder.appointment_id)
        ).all()
    assert len(reminders) == 2
    old, new = reminders
    assert old.appointment_id == source.id
    assert old.status == "CANCELLED"
    assert new.appointment_id == result.replacement_appointment_id
    assert new.status == "PENDING"


def test_tenant_scoped_run_due_only_processes_selected_tenant(reminder_database) -> None:
    _, factory, ids, _ = reminder_database
    first = create_confirmed_appointment(factory, ids)
    with factory.begin() as session:
        other = Organisation(name="Other", slug=f"other-{uuid4().hex}", timezone="UTC")
        session.add(other)
        session.flush()
        other_location = Location(
            organisation_id=other.id,
            name="Other Office",
            timezone="UTC",
            is_active=True,
        )
        other_service = Service(
            organisation_id=other.id,
            name="Other Consultation",
            duration_minutes=60,
            is_active=True,
        )
        other_staff = Staff(
            organisation_id=other.id,
            name="Other Staff",
            is_active=True,
        )
        session.add_all([other_location, other_service, other_staff])
        session.flush()
        session.add(
            StaffService(staff_id=other_staff.id, service_id=other_service.id)
        )
        customer = Customer(organisation_id=other.id, name="Other Customer", phone="+94770000002")
        session.add(customer)
        session.flush()
        appointment = Appointment(
            organisation_id=other.id,
            customer_id=customer.id,
            service_id=other_service.id,
            staff_id=other_staff.id,
            location_id=other_location.id,
            reference=f"APT-{uuid4().hex[:20].upper()}",
            start_time=first.start_time,
            end_time=first.end_time,
            status="CONFIRMED",
        )
        session.add(appointment)
        session.flush()
        ReminderService(now_factory=lambda: FIXED_NOW).create_for_appointment(session, appointment)
        other_id = other.id
    adapter = RecordingAdapter()
    with factory.begin() as session:
        summary = ReminderService(
            delivery_adapter=adapter,
            now_factory=lambda: FIXED_NOW,
        ).run_due(
            session,
            organisation_id=ids["organisation"],
            now=first.start_time - timedelta(hours=24),
        )

    assert summary.sent == 1
    assert len(adapter.deliveries) == 1
    assert adapter.deliveries[0].organisation_id == ids["organisation"]
    with factory() as session:
        other_reminder = session.scalar(
            select(AppointmentReminder).where(
                AppointmentReminder.organisation_id == other_id
            )
        )
    assert other_reminder.status == "PENDING"


def test_concurrent_due_runs_deliver_once(reminder_database) -> None:
    _, factory, ids, _ = reminder_database
    appointment = create_confirmed_appointment(factory, ids)
    due_time = appointment.start_time - timedelta(hours=24)
    adapter = RecordingAdapter()
    barrier = Barrier(2)

    def worker() -> int:
        service = ReminderService(
            delivery_adapter=adapter,
            now_factory=lambda: FIXED_NOW,
        )
        barrier.wait(timeout=10)
        with factory.begin() as session:
            return service.run_due(
                session,
                organisation_id=ids["organisation"],
                now=due_time,
            ).sent

    with ThreadPoolExecutor(max_workers=2) as pool:
        sent_counts = list(pool.map(lambda _: worker(), range(2)))

    assert sum(sent_counts) == 1
    assert len(adapter.deliveries) == 1
    with factory() as session:
        reminder = session.scalar(
            select(AppointmentReminder).where(
                AppointmentReminder.organisation_id == ids["organisation"]
            )
        )
    assert reminder.status == "SENT"


def test_manual_and_scheduled_triggers_delegate_to_same_service(monkeypatch) -> None:
    calls: list[str] = []

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def commit(self) -> None:
            calls.append("commit")

    class FakeService:
        def due_count(self, session):
            calls.append(f"due:{type(session).__name__}")
            return 1

        def run_due(self, session):
            calls.append(f"run:{type(session).__name__}")
            return type(
                "Summary",
                (),
                {"processed": 1, "skipped": 0, "failed": 0},
            )()

    monkeypatch.setattr(run_due_reminders, "ReminderService", FakeService)
    monkeypatch.setattr(run_due_reminders, "get_session_factory", lambda: lambda: FakeSession())
    monkeypatch.setattr(scheduled_reminder_trigger, "run", run_due_reminders.run)

    run_due_reminders.run()
    scheduled_reminder_trigger.run()

    assert calls == [
        "due:FakeSession",
        "run:FakeSession",
        "commit",
        "due:FakeSession",
        "run:FakeSession",
        "commit",
    ]
