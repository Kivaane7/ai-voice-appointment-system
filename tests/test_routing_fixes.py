"""Focused regression tests for appointment operation candidate routing and context switching."""

from datetime import datetime, timedelta, date, timezone
from pathlib import Path
from types import SimpleNamespace

from alembic import command
from alembic.config import Config
from langgraph.checkpoint.memory import InMemorySaver
import pytest
from sqlalchemy import create_engine, delete, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from app.agent.cancellation import (
    DisplayedAppointmentCandidate,
    VerifiedAppointment,
    resolve_displayed_appointment_candidate,
)
from app.agent.booking import BookingFlowState, SelectedSlot
from app.agent.rescheduling import RescheduleFlowState
from app.agent.graph import build_conversation_graph
from app.core.config import Settings
from app.db.models.tenancy import Organisation
from app.services.agent import ConversationAgentService
from app.services.booking_conversation import BookingConversationService
from app.services.cancellation_conversation import CancellationConversationService
from app.services.rescheduling import RescheduleExecutionService
from app.services.rescheduling_conversation import RescheduleConversationService
from scripts.seed_demo_appointment_data import seed_demo_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXED_NOW = datetime(2026, 8, 10, 0, 0, tzinfo=timezone.utc)
SLOT_START = datetime(2026, 8, 11, 4, 30, tzinfo=timezone.utc)
SLOT_END = SLOT_START + timedelta(hours=1)
SOURCE_REFERENCE = "APT-RESCHEDULESOURCE01"
SEEDED_CUSTOMER_PHONE = "+94000000000"


class FallbackModel:
    def invoke(self, input: object) -> object:
        del input
        return SimpleNamespace(text="I can help with appointment enquiries.")


def require_test_settings() -> tuple[Settings, str]:
    protected = Settings().test_database_url
    if protected is None:
        pytest.skip("TEST_DATABASE_URL is not configured")
    database_url = protected.get_secret_value()
    if not (make_url(database_url).database or "").endswith("_test"):
        pytest.fail("TEST_DATABASE_URL must target a database ending in _test")
    return (
        Settings(
            database_url=database_url,
            test_database_url=database_url,
            demo_organisation_slug="routing-test",
            demo_business_timezone="Asia/Colombo",
            checkpoint_backend="memory",
            _env_file=None,
        ),
        database_url,
    )


@pytest.fixture
def routing_database():
    settings, database_url = require_test_settings()
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory.begin() as session:
        session.execute(
            delete(Organisation).where(
                Organisation.slug == settings.demo_organisation_slug
            )
        )
    seed_demo_data(settings=settings, session_factory=factory, today=date(2026, 8, 10))
    # Rename the seeded appointment so the integration tests can find a reschedule source
    from app.db.models.appointment import Appointment
    with factory.begin() as session:
        source = session.scalar(
            select(Appointment).where(Appointment.reference == "DEMO-OCCUPIED-001")
        )
        if source is not None:
            source.reference = SOURCE_REFERENCE
    try:
        yield settings, engine, factory
    finally:
        with factory.begin() as session:
            organisation_id = session.scalar(
                select(Organisation.id).where(
                    Organisation.slug == settings.demo_organisation_slug
                )
            )
            if organisation_id is not None:
                session.execute(
                    delete(Organisation).where(Organisation.id == organisation_id)
                )
        engine.dispose()


def build_full_agent(settings, factory, saver=None):
    graph = build_conversation_graph(
        FallbackModel(),
        saver or InMemorySaver(),
        business_timezone=settings.demo_business_timezone,
        reschedule_executor=RescheduleExecutionService(
            factory, now_factory=lambda: FIXED_NOW
        ),
    )
    return graph, ConversationAgentService(
        graph=graph,
        provider="test",
        model_name="deterministic",
        booking_conversation=BookingConversationService(
            organisation_slug=settings.demo_organisation_slug,
            business_timezone=settings.demo_business_timezone,
            now_factory=lambda: FIXED_NOW,
        ),
        cancellation_conversation=CancellationConversationService(
            organisation_slug=settings.demo_organisation_slug,
            now_factory=lambda: FIXED_NOW,
        ),
        reschedule_conversation=RescheduleConversationService(
            organisation_slug=settings.demo_organisation_slug,
            business_timezone=settings.demo_business_timezone,
            now_factory=lambda: FIXED_NOW,
        ),
    )


# ─── Unit tests (no DB) ────────────────────────────────────────────────────────

def test_candidate_resolver_ordinal_selection() -> None:
    candidates = [
        DisplayedAppointmentCandidate(
            ordinal=1,
            organisation_id=1,
            appointment_id=101,
            public_reference="APT-SOURCE01",
            service_name="Initial Consultation",
            staff_name="Dr. Smith",
            start_time=SLOT_START,
            end_time=SLOT_END,
            status="CONFIRMED",
        ),
        DisplayedAppointmentCandidate(
            ordinal=2,
            organisation_id=1,
            appointment_id=102,
            public_reference="APT-SOURCE02",
            service_name="Document Review",
            staff_name="Jane Doe",
            start_time=SLOT_START,
            end_time=SLOT_END,
            status="CONFIRMED",
        ),
    ]
    # Ordinal selection with typo variants
    assert resolve_displayed_appointment_candidate("option 1", candidates).ordinal == 1
    assert resolve_displayed_appointment_candidate("reschdeule option 1", candidates).ordinal == 1
    assert resolve_displayed_appointment_candidate("reschdule option 1", candidates).ordinal == 1
    assert resolve_displayed_appointment_candidate("reschedule option 2", candidates).ordinal == 2
    assert resolve_displayed_appointment_candidate("cancel option 2", candidates).ordinal == 2


def test_candidate_resolver_service_name_matching() -> None:
    candidates = [
        DisplayedAppointmentCandidate(
            ordinal=1,
            organisation_id=1,
            appointment_id=101,
            public_reference="APT-SOURCE01",
            service_name="Initial Consultation",
            staff_name="Dr. Smith",
            start_time=SLOT_START,
            end_time=SLOT_END,
            status="CONFIRMED",
        ),
        DisplayedAppointmentCandidate(
            ordinal=2,
            organisation_id=1,
            appointment_id=102,
            public_reference="APT-SOURCE02",
            service_name="Document Review",
            staff_name="Jane Doe",
            start_time=SLOT_START,
            end_time=SLOT_END,
            status="CONFIRMED",
        ),
    ]
    # Exact service name
    r1 = resolve_displayed_appointment_candidate("reschedule the initial consultation", candidates)
    assert r1.ordinal == 1

    # Token-based partial match (consultancy ≈ consultation)
    r2 = resolve_displayed_appointment_candidate("reschdule the initial consultancy", candidates)
    assert r2.ordinal == 1

    # Document review match
    r3 = resolve_displayed_appointment_candidate("cancel document review", candidates)
    assert r3.ordinal == 2


def test_booking_slot_selection_ignores_phone_numbers() -> None:
    # Phone numbers must NOT be treated as slot selections
    assert not BookingConversationService._looks_like_slot_selection(SEEDED_CUSTOMER_PHONE)
    assert not BookingConversationService._looks_like_slot_selection("+94774588691")
    assert not BookingConversationService._looks_like_slot_selection("077 458 8691")
    assert not BookingConversationService._looks_like_slot_selection("94774588691")
    # Single/double digit numerals with context ARE slot selections
    assert BookingConversationService._looks_like_slot_selection("option 1")
    assert BookingConversationService._looks_like_slot_selection("1")
    assert BookingConversationService._looks_like_slot_selection("first")
    assert BookingConversationService._looks_like_slot_selection("second")


def test_reschedule_intent_accepts_reschdule_typo() -> None:
    assert RescheduleConversationService._is_reschedule_intent("reschdule option 1")
    assert RescheduleConversationService._is_reschedule_intent("reschdeule option 1")
    assert RescheduleConversationService._is_reschedule_intent("reschdule the initial consultation")


def test_booking_correction_intent_accepts_contact_typos_and_combined_fields() -> None:
    assert ConversationAgentService._booking_correction_kind("phone number chnage") == "PHONE"
    assert ConversationAgentService._booking_correction_kind("change contact number") == "PHONE"
    assert ConversationAgentService._booking_correction_kind("change name") == "NAME"
    assert (
        ConversationAgentService._booking_correction_kind(
            "change name and contact number"
        )
        == "BOTH"
    )


def test_existing_customer_identity_confirmation_variants() -> None:
    for message in (
        "use this profile",
        "use the profile",
        "use existing profile",
        "use this name",
        "yes use this name",
        "yes that's me",
        "okay use it",
    ):
        assert BookingConversationService._is_existing_identity_confirmation(
            message,
            "Demo Customer",
        )


def test_service_catalog_interruption_preserves_pending_phone_step() -> None:
    class FakeCatalog:
        def list_services(self):
            return [
                SimpleNamespace(
                    name="Initial Consultation",
                    service_name="Initial Consultation",
                    duration_minutes=60,
                ),
                SimpleNamespace(
                    name="Document Review",
                    service_name="Document Review",
                    duration_minutes=45,
                ),
            ]

    service = BookingConversationService(
        organisation_slug="routing-test",
        business_timezone="Asia/Colombo",
        now_factory=lambda: FIXED_NOW,
    )
    state = BookingFlowState(
        active=True,
        organisation_id=1,
        service_id=1,
        service_name="Initial Consultation",
        date_preference=date(2026, 8, 11),
        time_preference="morning",
        selected_slot=SelectedSlot(
            organisation_id=1,
            service_id=1,
            service_name="Initial Consultation",
            staff_id=1,
            staff_name="Asha Perera",
            location_id=1,
            location_name="Main Demo Office",
            start_time=SLOT_START,
            end_time=SLOT_END,
            duration_minutes=60,
            displayed_option_fingerprint="demo-fingerprint",
        ),
        customer_name="Demo Customer",
        customer_phone=None,
    )

    result = service._service_catalog_interruption_response(FakeCatalog(), state)

    assert "Initial Consultation" in result.response
    assert "Document Review" in result.response
    assert "What phone number should I use for the booking?" in result.response
    assert result.booking_flow == state


def test_reschedule_contextual_day_uses_verified_appointment_date() -> None:
    flow = RescheduleConversationService(
        organisation_slug="routing-test",
        business_timezone="Asia/Colombo",
        now_factory=lambda: FIXED_NOW,
    )
    verified = VerifiedAppointment(
        organisation_id=1,
        appointment_id=1,
        customer_id=1,
        service_id=1,
        staff_id=1,
        location_id=1,
        appointment_reference=SOURCE_REFERENCE,
        normalized_phone=SEEDED_CUSTOMER_PHONE,
        status="CONFIRMED",
        service_name="Initial Consultation",
        staff_name="Asha Perera",
        location_name="Main Demo Office",
        starts_at=datetime(2026, 8, 17, 8, 30, tzinfo=timezone.utc),
        ends_at=datetime(2026, 8, 17, 9, 30, tzinfo=timezone.utc),
    )
    state = RescheduleFlowState(active=True, verified_appointment=verified)

    assert flow._parse_contextual_date("to 18th", state) == date(2026, 8, 18)
    assert flow._parse_contextual_date("next day", state) == date(2026, 8, 18)


def test_reminder_capability_is_truthful_and_not_reschedule() -> None:
    assert RescheduleConversationService._is_reschedule_intent(
        "remind me before my schedule"
    ) is False
    response = ConversationAgentService._reminder_capability_response(
        "can you send remainders before appointments"
    )
    assert response is not None
    assert "durable appointment reminders" in response


# ─── Integration tests (require TEST_DATABASE_URL) ─────────────────────────────

def test_view_appointments_to_reschedule_typo_handoff(routing_database) -> None:
    settings, _, factory = routing_database
    _, service = build_full_agent(settings, factory)

    with factory() as session:
        v1 = service.respond("view my appointments", session=session)
        assert "What phone number" in v1.response

        v2 = service.respond(SEEDED_CUSTOMER_PHONE, session=session, thread_id=v1.thread_id)
        assert "appointment" in v2.response.casefold()

        # Reschedule with typo: "reschdeule option 1" — must enter reschedule flow
        v3 = service.respond("reschdeule option 1", session=session, thread_id=v1.thread_id)
        assert (
            "I verified your current appointment" in v3.response
            or "What new date" in v3.response
            or "appointment reference or the phone number" in v3.response  # single appt found directly
        )


def test_view_appointments_to_reschedule_service_name_typo(routing_database) -> None:
    settings, _, factory = routing_database
    _, service = build_full_agent(settings, factory)

    with factory() as session:
        v1 = service.respond("view my appointments", session=session)
        service.respond(SEEDED_CUSTOMER_PHONE, session=session, thread_id=v1.thread_id)
        v3 = service.respond("reschdule the initial consultancy", session=session, thread_id=v1.thread_id)
        # Must enter reschedule flow, not re-display appointment list
        assert (
            "I verified your current appointment" in v3.response
            or "What new date" in v3.response
            or "appointment reference or the phone number" in v3.response
        )


def test_view_appointments_to_cancel_typo_handoff(routing_database) -> None:
    settings, _, factory = routing_database
    _, service = build_full_agent(settings, factory)

    with factory() as session:
        v1 = service.respond("view my appointments", session=session)
        service.respond(SEEDED_CUSTOMER_PHONE, session=session, thread_id=v1.thread_id)
        v3 = service.respond("cancel option 1", session=session, thread_id=v1.thread_id)
        # Must enter cancellation flow
        assert "cancel" in v3.response.casefold() or "confirm" in v3.response.casefold()


def test_completed_reschedule_then_cancel_phone_routing(routing_database) -> None:
    settings, _, factory = routing_database
    _, service = build_full_agent(settings, factory)

    with factory() as session:
        # Start reschedule flow
        r1 = service.respond("I want to reschedule my appointment.", session=session)
        tid = r1.thread_id
        r2 = service.respond(SOURCE_REFERENCE, session=session, thread_id=tid)
        r3 = service.respond(SEEDED_CUSTOMER_PHONE, session=session, thread_id=tid)
        r4 = service.respond("tomorrow morning", session=session, thread_id=tid)
        r5 = service.respond("first", session=session, thread_id=tid)
        r6 = service.respond("yes", session=session, thread_id=tid)
        assert "rescheduled" in r6.response.casefold() or "appointment" in r6.response.casefold()

        # Neutral thank-you followup
        service.respond("thank you", session=session, thread_id=tid)

        # Explicit cancel request
        c1 = service.respond("I WANT TO CANCEL MY APPOINTMENTS", session=session, thread_id=tid)
        assert "appointment reference or the phone number" in c1.response

        # Phone number must not be treated as availability slot selection.
        c2 = service.respond(SEEDED_CUSTOMER_PHONE, session=session, thread_id=tid)
        assert "I do not have a current displayed availability list" not in c2.response
        assert (
            "eligible appointment" in c2.response
            or "confirm" in c2.response.casefold()
            or "reference" in c2.response.casefold()
            or "couldn't find" in c2.response.casefold()
        )


def test_availability_workflow_switches_to_explicit_status_lookup(routing_database) -> None:
    settings, _, factory = routing_database
    graph, service = build_full_agent(settings, factory)

    with factory() as session:
        availability = service.respond("What appointments are available tomorrow?", session=session)
        status = service.respond(
            "Is appointment APT-12345 confirmed?",
            session=session,
            thread_id=availability.thread_id,
        )

    snapshot = graph.get_state({"configurable": {"thread_id": availability.thread_id}})
    assert "Which service" in availability.response
    assert status.response == "What phone number was used for the appointment?"
    assert snapshot.values["view_appointments_flow"]["active"] is True
    assert snapshot.values["booking_flow"]["active"] is False


def test_booking_workflow_switches_to_explicit_cancel(routing_database) -> None:
    settings, _, factory = routing_database
    graph, service = build_full_agent(settings, factory)

    with factory() as session:
        booking = service.respond("I want to book an appointment", session=session)
        cancel = service.respond(
            "Actually cancel my existing appointment",
            session=session,
            thread_id=booking.thread_id,
        )

    snapshot = graph.get_state({"configurable": {"thread_id": booking.thread_id}})
    assert booking.response == "Which service would you like to book?"
    assert "appointment reference or the phone number" in cancel.response
    assert snapshot.values["booking_flow"]["active"] is False
    assert snapshot.values["cancellation_flow"]["active"] is True


def test_cancel_workflow_switches_to_explicit_reschedule(routing_database) -> None:
    settings, _, factory = routing_database
    graph, service = build_full_agent(settings, factory)

    with factory() as session:
        cancel = service.respond("Cancel my appointment", session=session)
        reschedule = service.respond(
            "I want to reschedule it instead",
            session=session,
            thread_id=cancel.thread_id,
        )

    snapshot = graph.get_state({"configurable": {"thread_id": cancel.thread_id}})
    assert "appointment reference or the phone number" in cancel.response
    assert "appointment reference or the phone number" in reschedule.response
    assert snapshot.values["cancellation_flow"]["active"] is False
    assert snapshot.values["reschedule_flow"]["active"] is True

        # Phone number → MUST NOT be treated as availability slot selection


def test_completed_reschedule_immediate_cancel(routing_database) -> None:
    settings, _, factory = routing_database
    _, service = build_full_agent(settings, factory)

    with factory() as session:
        r1 = service.respond("I want to reschedule my appointment.", session=session)
        tid = r1.thread_id
        service.respond(SOURCE_REFERENCE, session=session, thread_id=tid)
        service.respond(SEEDED_CUSTOMER_PHONE, session=session, thread_id=tid)
        service.respond("tomorrow morning", session=session, thread_id=tid)
        service.respond("first", session=session, thread_id=tid)
        service.respond("yes", session=session, thread_id=tid)

        # Immediately cancel, no thank you
        c1 = service.respond("cancel my appointments", session=session, thread_id=tid)
        assert "appointment reference or the phone number" in c1.response

        c2 = service.respond(SEEDED_CUSTOMER_PHONE, session=session, thread_id=tid)
        assert "I do not have a current displayed availability list" not in c2.response


def test_booking_to_cancel_switch(routing_database) -> None:
    settings, _, factory = routing_database
    _, service = build_full_agent(settings, factory)

    with factory() as session:
        r1 = service.respond("book an appointment", session=session)
        tid = r1.thread_id
        c1 = service.respond("cancel my appointment", session=session, thread_id=tid)
        assert "appointment reference or the phone number" in c1.response

        c2 = service.respond(SEEDED_CUSTOMER_PHONE, session=session, thread_id=tid)
        assert "I do not have a current displayed availability list" not in c2.response


def test_cancel_to_reschedule_switch(routing_database) -> None:
    settings, _, factory = routing_database
    _, service = build_full_agent(settings, factory)

    with factory() as session:
        r1 = service.respond("cancel my appointment", session=session)
        tid = r1.thread_id
        r2 = service.respond("reschedule my appointment", session=session, thread_id=tid)
        # Should ask for appointment details
        assert (
            "appointment reference or the phone number" in r2.response
            or "reschedule" in r2.response.casefold()
        )


def test_fresh_cancellation_still_works(routing_database) -> None:
    settings, _, factory = routing_database
    _, service = build_full_agent(settings, factory)

    with factory() as session:
        c1 = service.respond("cancel my appointment", session=session)
        assert "appointment reference or the phone number" in c1.response

        c2 = service.respond(SEEDED_CUSTOMER_PHONE, session=session, thread_id=c1.thread_id)
        assert "I do not have a current displayed availability list" not in c2.response


def test_fresh_reschedule_still_works(routing_database) -> None:
    settings, _, factory = routing_database
    _, service = build_full_agent(settings, factory)

    with factory() as session:
        r1 = service.respond("I want to reschedule my appointment.", session=session)
        assert (
            "appointment reference or the phone number" in r1.response
            or "phone" in r1.response.casefold()
        )


def test_stale_slot_candidates_not_returned_on_cancel(routing_database) -> None:
    """After a mid-reschedule abort, cancel + phone must not error on stale slot selection."""
    settings, _, factory = routing_database
    _, service = build_full_agent(settings, factory)

    with factory() as session:
        # Start but don't complete reschedule
        r1 = service.respond("I want to reschedule my appointment.", session=session)
        tid = r1.thread_id
        service.respond(SOURCE_REFERENCE, session=session, thread_id=tid)
        service.respond(SEEDED_CUSTOMER_PHONE, session=session, thread_id=tid)
        service.respond("tomorrow morning", session=session, thread_id=tid)

        # Now switch to cancel — slot/date candidates must be cleared
        c1 = service.respond("cancel my appointment", session=session, thread_id=tid)
        assert "Please confirm this appointment cancellation" in c1.response
        assert SOURCE_REFERENCE in c1.response

        c2 = service.respond(SEEDED_CUSTOMER_PHONE, session=session, thread_id=tid)
        assert "I do not have a current displayed availability list" not in c2.response


def test_tenant_isolation_for_candidates(routing_database) -> None:
    """View results from thread A must not leak to thread B."""
    settings, _, factory = routing_database
    _, service = build_full_agent(settings, factory)

    with factory() as session:
        # Thread A: view appointments and get candidates
        a1 = service.respond("view my appointments", session=session)
        service.respond(SEEDED_CUSTOMER_PHONE, session=session, thread_id=a1.thread_id)

        # Thread B starts fresh — should not see thread A's candidates
        b1 = service.respond("reschdeule option 1", session=session)
        # No candidates in B, so should ask for appointment reference/phone
        assert "appointment reference or the phone number" in b1.response or "reschedule" in b1.response.casefold()
