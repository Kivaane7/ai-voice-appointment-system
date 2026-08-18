"""Calendar synchronization outbox tests."""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.agent.rescheduling import RescheduleProposal
from app.agent.cancellation import CancellationProposal
from app.core.config import Settings
from app.db.models.appointment import Appointment, CalendarSync, Customer
from app.db.models.tenancy import Organisation
from app.main import create_app
from app.services.booking import BookingExecutionService
from app.services.calendar_sync import (
    CalendarEventPayload,
    CalendarSyncResult,
    CalendarSyncService,
    GoogleCalendarAdapter,
)
from app.services.cancellation import CancellationExecutionService
from app.services.rescheduling import RescheduleExecutionService
from scripts import run_calendar_sync, run_due_reminders
from tests.test_reminders import (
    APPOINTMENT_START,
    FIXED_NOW,
    booking_proposal,
    create_confirmed_appointment,
    reminder_database,
    verified_from_appointment,
)


class FakeCalendarAdapter:
    provider = "GOOGLE"

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.created: list[CalendarEventPayload] = []
        self.cancelled: list[str] = []

    def create_event(self, payload: CalendarEventPayload) -> CalendarSyncResult:
        self.created.append(payload)
        if self.fail:
            raise RuntimeError("google calendar unavailable")
        return CalendarSyncResult(external_event_id=payload.event_id)

    def cancel_event(self, external_event_id: str) -> CalendarSyncResult:
        self.cancelled.append(external_event_id)
        if self.fail:
            raise RuntimeError("google calendar unavailable")
        return CalendarSyncResult(external_event_id=external_event_id)


def test_confirmed_booking_creates_calendar_sync_request(reminder_database) -> None:
    _, factory, ids, _ = reminder_database

    result = BookingExecutionService(factory, now_factory=lambda: FIXED_NOW).execute(
        booking_proposal(ids)
    )

    assert result.status == "SUCCESS"
    with factory() as session:
        sync = session.scalar(select(CalendarSync))
        assert sync is not None
        assert sync.operation == "CREATE"
        assert sync.status == "PENDING"
        assert sync.provider == "GOOGLE"


def test_calendar_sync_success_persists_external_event_id(reminder_database) -> None:
    _, factory, ids, _ = reminder_database
    appointment = create_confirmed_appointment(factory, ids)
    adapter = FakeCalendarAdapter()

    with factory.begin() as session:
        sync = CalendarSyncService(now_factory=lambda: FIXED_NOW).request_create(
            session,
            session.get(Appointment, appointment.id),
        )
        outcome = CalendarSyncService(
            adapter=adapter,
            now_factory=lambda: FIXED_NOW,
        ).process(session, sync)

    assert outcome == "SYNCED"
    assert len(adapter.created) == 1
    with factory() as session:
        sync = session.get(CalendarSync, sync.id)
        assert sync.status == "SYNCED"
        assert sync.external_event_id == adapter.created[0].event_id
        assert sync.attempt_count == 1


def test_provider_failure_does_not_rollback_confirmed_appointment_and_retry_succeeds(reminder_database) -> None:
    _, factory, ids, _ = reminder_database
    appointment = create_confirmed_appointment(factory, ids)
    failing = FakeCalendarAdapter(fail=True)

    with factory.begin() as session:
        sync = CalendarSyncService(now_factory=lambda: FIXED_NOW).request_create(
            session,
            session.get(Appointment, appointment.id),
        )
        outcome = CalendarSyncService(
            adapter=failing,
            now_factory=lambda: FIXED_NOW,
        ).process(session, sync)

    assert outcome == "FAILED"
    with factory() as session:
        assert session.get(Appointment, appointment.id).status == "CONFIRMED"
        failed = session.get(CalendarSync, sync.id)
        assert failed.status == "FAILED"
        assert failed.attempt_count == 1

    successful = FakeCalendarAdapter()
    with factory.begin() as session:
        failed = session.get(CalendarSync, sync.id)
        outcome = CalendarSyncService(
            adapter=successful,
            now_factory=lambda: FIXED_NOW + timedelta(minutes=1),
        ).process(session, failed)

    assert outcome == "SYNCED"
    assert len(successful.created) == 1


def test_google_sync_without_config_cannot_mark_synced_or_fake_event_id(reminder_database) -> None:
    _, factory, ids, _ = reminder_database
    appointment = create_confirmed_appointment(factory, ids)

    with factory.begin() as session:
        sync = CalendarSyncService(now_factory=lambda: FIXED_NOW).request_create(
            session,
            session.get(Appointment, appointment.id),
        )
        outcome = CalendarSyncService(
            now_factory=lambda: FIXED_NOW,
            settings=Settings(google_calendar_enabled=False),
        ).process(session, sync)

    assert outcome == "FAILED"
    with factory() as session:
        appointment_row = session.get(Appointment, appointment.id)
        failed = session.get(CalendarSync, sync.id)

    assert appointment_row.status == "CONFIRMED"
    assert failed.provider == "GOOGLE"
    assert failed.status == "FAILED"
    assert failed.external_event_id is None
    assert failed.attempt_count == 1
    assert "Google Calendar is not enabled" in failed.last_error

    adapter = FakeCalendarAdapter()
    with factory.begin() as session:
        retryable = session.get(CalendarSync, sync.id)
        retry_outcome = CalendarSyncService(
            adapter=adapter,
            now_factory=lambda: FIXED_NOW + timedelta(minutes=1),
        ).process(session, retryable)

    assert retry_outcome == "SYNCED"
    assert len(adapter.created) == 1


def test_retry_does_not_duplicate_synced_event(reminder_database) -> None:
    _, factory, ids, _ = reminder_database
    appointment = create_confirmed_appointment(factory, ids)
    adapter = FakeCalendarAdapter()
    with factory.begin() as session:
        sync = CalendarSyncService(now_factory=lambda: FIXED_NOW).request_create(
            session,
            session.get(Appointment, appointment.id),
        )
        service = CalendarSyncService(adapter=adapter, now_factory=lambda: FIXED_NOW)
        assert service.process(session, sync) == "SYNCED"
        assert service.process(session, sync) == "SYNCED"

    assert len(adapter.created) == 1


def test_cancellation_queues_calendar_cancel_and_provider_failure_keeps_cancelled(reminder_database) -> None:
    _, factory, ids, _ = reminder_database
    appointment = create_confirmed_appointment(factory, ids)
    with factory.begin() as session:
        created_sync = CalendarSyncService(now_factory=lambda: FIXED_NOW).request_create(
            session,
            session.get(Appointment, appointment.id),
        )
        CalendarSyncService(
            adapter=FakeCalendarAdapter(),
            now_factory=lambda: FIXED_NOW,
        ).process(session, created_sync)
    with factory() as session:
        appointment = session.get(Appointment, appointment.id)
        customer = session.get(Customer, appointment.customer_id)
        verified = verified_from_appointment(appointment, customer)
    proposal = CancellationProposal(
        thread_id="cancel-calendar",
        appointment=verified,
        created_at=FIXED_NOW,
        expires_at=FIXED_NOW + timedelta(days=1),
    )

    result = CancellationExecutionService(factory, now_factory=lambda: FIXED_NOW).execute(proposal)

    assert result.status == "SUCCESS"
    with factory.begin() as session:
        cancel_sync = session.scalar(
            select(CalendarSync).where(CalendarSync.operation == "CANCEL")
        )
        outcome = CalendarSyncService(
            adapter=FakeCalendarAdapter(fail=True),
            now_factory=lambda: FIXED_NOW,
        ).process(session, cancel_sync)
        appointment = session.get(Appointment, result.appointment_id)

    assert outcome == "FAILED"
    assert appointment.status == "CANCELLED"


def test_reschedule_cancels_old_event_and_creates_new_event(reminder_database) -> None:
    _, factory, ids, _ = reminder_database
    source = create_confirmed_appointment(factory, ids)
    with factory() as session:
        customer = session.get(Customer, source.customer_id)
        verified = verified_from_appointment(source, customer)
    proposal = booking_proposal(ids, start=APPOINTMENT_START + timedelta(hours=2))
    reschedule = RescheduleProposal(
        thread_id="reschedule-calendar",
        source_appointment=verified,
        target_slot=proposal.selected_slot,
        requested_date=proposal.selected_slot.start_time.date(),
        time_preference="morning",
        created_at=FIXED_NOW,
        expires_at=FIXED_NOW + timedelta(days=1),
    )

    result = RescheduleExecutionService(factory, now_factory=lambda: FIXED_NOW).execute(
        reschedule
    )

    assert result.status == "SUCCESS"
    with factory() as session:
        operations = session.scalars(
            select(CalendarSync.operation).order_by(CalendarSync.id)
        ).all()
    assert operations.count("CANCEL") == 1
    assert operations.count("CREATE") == 2


def test_calendar_sync_tenant_scoped_run_pending(reminder_database) -> None:
    _, factory, ids, _ = reminder_database
    first = create_confirmed_appointment(factory, ids)
    with factory.begin() as session:
        service = CalendarSyncService(now_factory=lambda: FIXED_NOW)
        service.request_create(session, session.get(Appointment, first.id))
        other_org = Organisation(
            name="Calendar Other",
            slug=f"calendar-other-{uuid4().hex}",
            timezone="UTC",
        )
        session.add(other_org)
        session.flush()
        other = CalendarSync(
            organisation_id=other_org.id,
            appointment_id=first.id,
            provider="GOOGLE",
            operation="CREATE",
            status="PENDING",
            idempotency_key=f"other-{uuid4().hex}",
            requested_at=FIXED_NOW,
        )
        session.add(other)
    adapter = FakeCalendarAdapter()
    with factory.begin() as session:
        summary = CalendarSyncService(
            adapter=adapter,
            now_factory=lambda: FIXED_NOW,
        ).run_pending(session, organisation_id=ids["organisation"])

    assert summary["synced"] == 1
    assert len(adapter.created) == 1


def test_missing_google_credentials_does_not_break_startup_or_chat() -> None:
    app = create_app(runtime_factory=lambda _: SimpleNamespace(close=lambda: None))

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert (
        CalendarSyncService.provider_configured(
            Settings(
                _env_file=None,
                google_calendar_enabled=False,
                google_calendar_credentials_file=None,
            )
        )
        is False
    )


def test_google_adapter_uses_official_event_shape_with_mock_service() -> None:
    captured = {}

    class FakeEvents:
        def insert(self, *, calendarId, body):
            captured["calendarId"] = calendarId
            captured["body"] = body
            return self

        def execute(self):
            return {"id": "event-1"}

    class FakeService:
        def events(self):
            return FakeEvents()

    payload = CalendarEventPayload(
        event_id="event-1",
        summary="Initial Consultation - APT-1",
        description="safe",
        location="Main Office",
        start_time=APPOINTMENT_START,
        end_time=APPOINTMENT_START + timedelta(hours=1),
        timezone="Asia/Colombo",
    )

    result = GoogleCalendarAdapter(
        settings=Settings(google_calendar_id="primary"),
        service=FakeService(),
    ).create_event(payload)

    assert result.external_event_id == "event-1"
    assert captured["calendarId"] == "primary"
    assert captured["body"]["id"] == "event-1"
    assert captured["body"]["start"]["timeZone"] == "Asia/Colombo"


def test_calendar_trigger_delegates_to_calendar_sync_service(monkeypatch) -> None:
    calls: list[str] = []

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def commit(self) -> None:
            calls.append("commit")

    class FakeService:
        def run_pending(self, session):
            calls.append(f"run:{type(session).__name__}")
            return {"due": 1, "processed": 1, "synced": 1, "failed": 0, "skipped": 0}

    monkeypatch.setattr(run_calendar_sync, "CalendarSyncService", FakeService)
    monkeypatch.setattr(run_calendar_sync, "get_session_factory", lambda: lambda: FakeSession())

    run_calendar_sync.run()

    assert calls == ["run:FakeSession", "commit"]


def test_reminder_trigger_still_uses_reminder_service(monkeypatch) -> None:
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
            calls.append("due")
            return 0

        def run_due(self, session):
            calls.append("run")
            return type("Summary", (), {"processed": 0, "skipped": 0, "failed": 0})()

    monkeypatch.setattr(run_due_reminders, "ReminderService", FakeService)
    monkeypatch.setattr(run_due_reminders, "get_session_factory", lambda: lambda: FakeSession())

    run_due_reminders.run()

    assert calls == ["due", "run", "commit"]
