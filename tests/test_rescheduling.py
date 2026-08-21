"""Protected PostgreSQL and graph tests for controlled rescheduling."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from uuid import uuid4
from zoneinfo import ZoneInfo

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
import pytest
from sqlalchemy import create_engine, delete, func, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from app.agent import checkpoint
from app.agent.booking import (
    BookingProposal,
    CustomerDraft,
    DisplayedSlotOption,
    SelectedSlot,
)
from app.agent.graph import build_conversation_graph
from app.agent.rescheduling import RescheduleFlowState, RescheduleProposal
from app.agent.rescheduling_confirmation import decide_reschedule_with_context
from app.agent.runtime import AgentRuntime
from app.core.config import Settings
from app.db.models import AIConversation
from app.db.models.appointment import (
    Appointment,
    AppointmentHold,
    AppointmentOperation,
    AppointmentStatusHistory,
    BlockedPeriod,
    Customer,
    Location,
    Service,
    Staff,
)
from app.db.models.tenancy import Organisation
from app.db.session import get_db_session
from app.main import create_app
from app.services.agent import ConversationAgentService
from app.services.availability import AvailabilityService
from app.services.booking import BookingExecutionService
from app.services.cancellation import CancellationVerificationService
from app.services.cancellation_conversation import CancellationConversationService
from app.services.rescheduling import RescheduleExecutionService
from app.services.rescheduling_conversation import RescheduleConversationService
from scripts.seed_demo_appointment_data import seed_demo_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXED_NOW = datetime(2026, 8, 10, 0, 0, tzinfo=timezone.utc)
SOURCE_REFERENCE = "APT-RESCHEDULESOURCE01"


class FallbackModel:
    def invoke(self, input: object) -> object:
        del input
        return SimpleNamespace(text="I can help with appointment enquiries.")


@pytest.mark.parametrize(
    "message",
    [
        "anytime",
        "anything available",
        "whenever",
        "doesn't matter",
    ],
)
def test_reschedule_time_preference_accepts_natural_anytime_aliases(message) -> None:
    assert RescheduleConversationService._parse_time_preference(message) == "any"


def require_reschedule_settings() -> tuple[Settings, str]:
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
            demo_organisation_slug="reschedule-test",
            demo_business_timezone="Asia/Colombo",
            checkpoint_backend="postgres",
            checkpoint_database_url=protected,
            checkpoint_setup_on_startup=False,
            _env_file=None,
        ),
        database_url,
    )


@pytest.fixture
def reschedule_database():
    settings, database_url = require_reschedule_settings()
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    seed_demo_data(settings=settings, session_factory=factory, today=date(2026, 8, 10))
    with factory.begin() as session:
        source = session.scalar(
            select(Appointment).where(Appointment.reference == "DEMO-OCCUPIED-001")
        )
        assert source is not None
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


def verified(settings, factory):
    with factory() as session:
        result = CancellationVerificationService(
            session,
            organisation_slug=settings.demo_organisation_slug,
            now_factory=lambda: FIXED_NOW,
        ).verify(
            appointment_reference=SOURCE_REFERENCE,
            normalized_phone="+94000000000",
        )
    assert result is not None
    return result


def option_for(settings, factory, *, ordinal=1, staff_name="Asha Perera", hour=9):
    source = verified(settings, factory)
    with factory() as session:
        slots = AvailabilityService(
            session,
            source.organisation_id,
            now_factory=lambda: FIXED_NOW,
        ).get_available_slots(
            service_id=source.service_id,
            requested_date=date(2026, 8, 11),
            exclude_appointment_id=source.appointment_id,
            limit=50,
        )
    slot = next(
        item
        for item in slots
        if item.staff_name == staff_name and item.starts_at.hour == hour
    )
    return DisplayedSlotOption(
        ordinal=ordinal,
        organisation_id=source.organisation_id,
        service_id=source.service_id,
        service_name=source.service_name,
        staff_id=slot.staff_id,
        staff_name=slot.staff_name,
        location_id=slot.location_id,
        location_name=slot.location_name,
        start_time=slot.starts_at,
        end_time=slot.ends_at,
        duration_minutes=60,
        generated_at=FIXED_NOW,
    )


def proposal_for(
    settings,
    factory,
    *,
    target: DisplayedSlotOption | None = None,
    source=None,
    thread_id="reschedule-thread",
):
    target = target or option_for(settings, factory)
    return RescheduleProposal(
        thread_id=thread_id,
        source_appointment=source or verified(settings, factory),
        target_slot=SelectedSlot.from_displayed_option(target),
        requested_date=target.start_time.date(),
        time_preference="morning",
        created_at=FIXED_NOW,
        expires_at=FIXED_NOW + timedelta(days=1),
    )


def runtime(settings, factory, saver=None):
    graph = build_conversation_graph(
        FallbackModel(),
        saver or InMemorySaver(),
        business_timezone=settings.demo_business_timezone,
        reschedule_executor=RescheduleExecutionService(
            factory, now_factory=lambda: FIXED_NOW
        ),
    )
    service = ConversationAgentService(
        graph=graph,
        provider="test",
        model_name="deterministic",
        reschedule_conversation=RescheduleConversationService(
            organisation_slug=settings.demo_organisation_slug,
            business_timezone=settings.demo_business_timezone,
            now_factory=lambda: FIXED_NOW,
        ),
    )
    return graph, service


def runtime_with_view_lookup(settings, factory):
    graph = build_conversation_graph(
        FallbackModel(),
        InMemorySaver(),
        business_timezone=settings.demo_business_timezone,
        reschedule_executor=RescheduleExecutionService(
            factory, now_factory=lambda: FIXED_NOW
        ),
    )
    service = ConversationAgentService(
        graph=graph,
        provider="test",
        model_name="deterministic",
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
    return graph, service


def complete_pending(service, factory, *, first_message="I want to reschedule my appointment."):
    with factory() as session:
        intent = service.respond(first_message, session=session)
        reference = service.respond(
            SOURCE_REFERENCE, session=session, thread_id=intent.thread_id
        )
        phone = service.respond(
            "+94000000000", session=session, thread_id=intent.thread_id
        )
        requested_date = service.respond(
            "tomorrow", session=session, thread_id=intent.thread_id
        )
        availability = service.respond(
            "morning", session=session, thread_id=intent.thread_id
        )
        pending = service.respond(
            "first", session=session, thread_id=intent.thread_id
        )
    return {
        "intent": intent,
        "reference": reference,
        "phone": phone,
        "date": requested_date,
        "availability": availability,
        "pending": pending,
    }


def test_viewed_single_appointment_can_be_rescheduled_as_this_appointment(
    reschedule_database,
) -> None:
    settings, _, factory = reschedule_database
    graph, service = runtime_with_view_lookup(settings, factory)
    with factory() as session:
        lookup = service.respond("view my appointments", session=session)
        viewed = service.respond(
            "+94 000-000-000",
            session=session,
            thread_id=lookup.thread_id,
        )
        reschedule = service.respond(
            "reschedule this appointment",
            session=session,
            thread_id=lookup.thread_id,
        )
        date_choice = service.respond(
            "tomorrow",
            session=session,
            thread_id=lookup.thread_id,
        )
        slots = service.respond(
            "anytime",
            session=session,
            thread_id=lookup.thread_id,
        )

    assert lookup.response == "What phone number was used for the appointment?"
    assert "I found this future active appointment" in viewed.response
    assert SOURCE_REFERENCE in viewed.response
    assert "I verified your current appointment" in reschedule.response
    assert "What new date" in reschedule.response
    assert date_choice.response == (
        "Do you prefer morning, afternoon, evening, or any available time?"
    )
    assert "available replacement times" in slots.response
    snapshot = graph.get_state({"configurable": {"thread_id": lookup.thread_id}})
    state = RescheduleFlowState.model_validate(snapshot.values["reschedule_flow"])
    assert state.appointment_reference == SOURCE_REFERENCE
    assert state.verified_appointment is not None
    assert state.time_preference == "any"


def test_same_date_reschedule_can_fall_back_to_available_times(
    reschedule_database,
) -> None:
    settings, _, factory = reschedule_database
    graph, service = runtime(settings, factory)
    with factory() as session:
        intent = service.respond("I want to reschedule my appointment.", session=session)
        reference = service.respond(
            f"Reference: {SOURCE_REFERENCE}.",
            session=session,
            thread_id=intent.thread_id,
        )
        phone = service.respond(
            "+94 000-000-000",
            session=session,
            thread_id=intent.thread_id,
        )
        evening = service.respond(
            "same date evening time",
            session=session,
            thread_id=intent.thread_id,
        )
        fallback = service.respond(
            "tell me available time",
            session=session,
            thread_id=intent.thread_id,
        )

    assert intent.response == (
        "Please provide your appointment reference or the phone number used for the booking."
    )
    assert reference.response == "What phone number was used for the appointment?"
    assert "I verified your current appointment" in phone.response
    assert "What new date" in phone.response
    assert "What new date" not in evening.response
    assert (
        "available replacement times" in evening.response
        or "no matching evening slots" in evening.response.casefold()
    )
    assert "available replacement times" in fallback.response

    snapshot = graph.get_state({"configurable": {"thread_id": intent.thread_id}})
    state = RescheduleFlowState.model_validate(snapshot.values["reschedule_flow"])
    assert state.appointment_reference == SOURCE_REFERENCE
    assert state.verified_appointment is not None
    assert state.requested_date == state.verified_appointment.starts_at.astimezone(
        ZoneInfo(settings.demo_business_timezone)
    ).date()
    assert state.time_preference == "any"
    assert state.displayed_options


def test_phone_first_reschedule_and_compound_target(
    reschedule_database,
) -> None:
    settings, _, factory = reschedule_database
    graph, service = runtime(settings, factory)
    with factory() as session:
        intent = service.respond("I want to reschedule my appointment.", session=session)
        verified_turn = service.respond(
            "+94 000-000-000",
            session=session,
            thread_id=intent.thread_id,
        )
        availability = service.respond(
            "move it to tomorrow afternoon",
            session=session,
            thread_id=intent.thread_id,
        )

    assert intent.response == (
        "Please provide your appointment reference or the phone number used for the booking."
    )
    assert "I verified your current appointment" in verified_turn.response
    assert "What new date" in verified_turn.response
    assert "available replacement times" in availability.response
    assert "What new date" not in availability.response
    assert "morning, afternoon" not in availability.response

    snapshot = graph.get_state({"configurable": {"thread_id": intent.thread_id}})
    state = RescheduleFlowState.model_validate(snapshot.values["reschedule_flow"])
    assert state.verified_appointment is not None
    assert state.requested_date == date(2026, 8, 11)
    assert state.time_preference == "afternoon"
    assert state.displayed_options


def test_reschedule_phone_fragments_accumulate_across_turns(
    reschedule_database,
) -> None:
    """Same shared phone-fragment-accumulation contract as booking and
    cancellation - a phone spoken in pieces must accumulate rather than
    repeatedly re-asking for the number."""

    settings, _, factory = reschedule_database
    graph, service = runtime(settings, factory)
    with factory() as session:
        intent = service.respond("I want to reschedule my appointment.", session=session)
        first = service.respond(
            "nine four zero zero zero",
            session=session,
            thread_id=intent.thread_id,
        )
        assert "continue with the rest" in first.response.casefold()

        second = service.respond(
            "zero zero zero zero zero zero",
            session=session,
            thread_id=intent.thread_id,
        )

    assert "I verified your current appointment" in second.response
    snapshot = graph.get_state({"configurable": {"thread_id": intent.thread_id}})
    state = RescheduleFlowState.model_validate(snapshot.values["reschedule_flow"])
    assert state.verified_appointment is not None
    assert state.pending_phone_digits == ""


def test_reschedule_informational_interruption_preserves_replacement_candidates(
    reschedule_database,
) -> None:
    settings, _, factory = reschedule_database
    graph, service = runtime(settings, factory)
    with factory() as session:
        intent = service.respond("I want to reschedule my appointment.", session=session)
        service.respond(
            "+94 000-000-000",
            session=session,
            thread_id=intent.thread_id,
        )
        availability = service.respond(
            "move it to tomorrow afternoon",
            session=session,
            thread_id=intent.thread_id,
        )
        duration = service.respond(
            "How long is this service?",
            session=session,
            thread_id=intent.thread_id,
        )
        selected = service.respond(
            "choose three",
            session=session,
            thread_id=intent.thread_id,
        )

    assert "available replacement times" in availability.response
    assert duration.response == "Initial Consultation is 60 minutes."
    assert "confirm this appointment reschedule" in selected.response
    snapshot = graph.get_state({"configurable": {"thread_id": intent.thread_id}})
    state = RescheduleFlowState.model_validate(snapshot.values["reschedule_flow"])
    assert state.selected_slot is not None
    assert state.selected_slot.displayed_option_fingerprint == (
        state.displayed_options[2].fingerprint
    )


def test_reschedule_unrelated_interruption_preserves_date_and_slot_stages(
    reschedule_database,
) -> None:
    settings, _, factory = reschedule_database
    graph, service = runtime(settings, factory)
    with factory() as session:
        intent = service.respond("I want to reschedule my appointment.", session=session)
        service.respond(
            SOURCE_REFERENCE,
            session=session,
            thread_id=intent.thread_id,
        )
        verified_turn = service.respond(
            "+94 000-000-000",
            session=session,
            thread_id=intent.thread_id,
        )
        date_boundary = service.respond(
            "who is vijay",
            session=session,
            thread_id=intent.thread_id,
        )
        date_turn = service.respond(
            "tomorrow",
            session=session,
            thread_id=intent.thread_id,
        )
        slots = service.respond(
            "morning",
            session=session,
            thread_id=intent.thread_id,
        )
        slot_boundary = service.respond(
            "who is tamil nadu cm",
            session=session,
            thread_id=intent.thread_id,
        )
        selected = service.respond(
            "first",
            session=session,
            thread_id=intent.thread_id,
        )

    assert "What new date" in verified_turn.response
    assert "focused on appointment-related help" in date_boundary.response
    assert "What new date" not in date_boundary.response
    assert date_turn.response == (
        "Do you prefer morning, afternoon, evening, or any available time?"
    )
    assert "available replacement times" in slots.response
    assert "focused on appointment-related help" in slot_boundary.response
    assert "displayed options" not in slot_boundary.response
    assert "confirm this appointment reschedule" in selected.response

    snapshot = graph.get_state({"configurable": {"thread_id": intent.thread_id}})
    state = RescheduleFlowState.model_validate(snapshot.values["reschedule_flow"])
    assert state.verified_appointment is not None
    assert state.requested_date == date(2026, 8, 11)
    assert state.time_preference == "morning"
    assert state.selected_slot is not None


def test_reschedule_other_dates_preserves_verified_source(
    reschedule_database,
) -> None:
    settings, _, factory = reschedule_database
    graph, service = runtime(settings, factory)
    with factory() as session:
        intent = service.respond("I want to reschedule my appointment.", session=session)
        verified_turn = service.respond(
            "+94 000-000-000",
            session=session,
            thread_id=intent.thread_id,
        )
        other_dates = service.respond(
            "what other dates are available?",
            session=session,
            thread_id=intent.thread_id,
        )
        selected = service.respond(
            "earliest",
            session=session,
            thread_id=intent.thread_id,
        )

    assert "I verified your current appointment" in verified_turn.response
    assert "next available replacement times on other dates" in other_dates.response
    assert "confirm this appointment reschedule" in selected.response
    snapshot = graph.get_state({"configurable": {"thread_id": intent.thread_id}})
    state = RescheduleFlowState.model_validate(snapshot.values["reschedule_flow"])
    assert state.verified_appointment is not None
    assert state.verified_appointment.appointment_reference == SOURCE_REFERENCE
    assert state.displayed_options
    assert state.selected_slot is not None
    assert state.selected_slot.displayed_option_fingerprint == (
        state.displayed_options[0].fingerprint
    )


@pytest.mark.parametrize(
    "message",
    [
        "I want to reschedule my appointment.",
        f"Reschedule appointment {SOURCE_REFERENCE}",
        f"I need to move {SOURCE_REFERENCE}",
    ],
)
def test_reschedule_intent_detection(message) -> None:
    assert RescheduleConversationService._is_reschedule_intent(message)


def test_reschedule_proposal_is_checkpoint_safe_and_exact_target_identity(
    reschedule_database,
) -> None:
    settings, _, factory = reschedule_database
    proposal = proposal_for(settings, factory)
    restored = RescheduleProposal.model_validate(proposal.model_dump(mode="json"))
    other = proposal_for(
        settings,
        factory,
        target=option_for(settings, factory, staff_name="Asha Perera", hour=10),
    )
    assert restored == proposal
    assert restored.idempotency_key == proposal.idempotency_key
    assert other.idempotency_key != proposal.idempotency_key


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("yes", "CONFIRM"),
        ("yes confirm", "CONFIRM"),
        ("confirm", "CONFIRM"),
        ("please confirm", "CONFIRM"),
        ("yes please", "CONFIRM"),
        ("confirm reschedule", "CONFIRM"),
        ("reschedule it", "CONFIRM"),
        ("proceed", "CONFIRM"),
        ("no", "REJECT"),
        ("no thanks", "REJECT"),
        ("keep my current appointment", "REJECT"),
        ("don't reschedule", "REJECT"),
        ("do not reschedule", "REJECT"),
        ("maybe", "AMBIGUOUS"),
        ("probably", "AMBIGUOUS"),
        ("not sure", "AMBIGUOUS"),
    ],
)
def test_confirmation_vocabulary_is_context_bound(
    reschedule_database, value, expected
) -> None:
    settings, _, factory = reschedule_database
    proposal = proposal_for(settings, factory)
    flow = RescheduleFlowState(
        active=True,
        appointment_reference=SOURCE_REFERENCE,
        normalized_phone="+94000000000",
        verified_appointment=proposal.source_appointment,
        requested_date=proposal.requested_date,
        time_preference=proposal.time_preference,
        selected_slot=proposal.target_slot,
        proposal=proposal,
        confirmation_state="pending_confirmation",
    )
    assert decide_reschedule_with_context(
        value, flow.model_dump(mode="json"), proposal.model_dump(mode="json")
    ) == expected
    assert decide_reschedule_with_context(value, None, None) == "AMBIGUOUS"


def test_booking_or_cancellation_proposal_cannot_authorize_reschedule(
    reschedule_database,
) -> None:
    settings, _, factory = reschedule_database
    proposal = proposal_for(settings, factory)
    flow = RescheduleFlowState(
        active=True,
        proposal=proposal,
        confirmation_state="pending_confirmation",
    ).model_dump(mode="json")
    pending = proposal.model_dump(mode="json")
    for wrong_operation in ("BOOK", "CANCEL", None):
        wrong_flow = {**flow, "proposal": {**flow["proposal"], "operation_type": wrong_operation}}
        wrong_pending = {**pending, "operation_type": wrong_operation}
        assert decide_reschedule_with_context(
            "yes", wrong_flow, wrong_pending
        ) == "AMBIGUOUS"


@pytest.mark.parametrize(
    ("status", "future", "eligible"),
    [
        ("PENDING", True, True),
        ("CONFIRMED", True, True),
        ("COMPLETED", True, False),
        ("CANCELLED", True, False),
        ("NO_SHOW", True, False),
        ("RESCHEDULED", True, False),
        ("CONFIRMED", False, False),
    ],
)
def test_verification_reuses_active_future_lifecycle(
    reschedule_database, status, future, eligible
) -> None:
    settings, _, factory = reschedule_database
    with factory.begin() as session:
        source = session.scalar(
            select(Appointment).where(Appointment.reference == SOURCE_REFERENCE)
        )
        source.status = status
        if not future:
            source.start_time = FIXED_NOW - timedelta(hours=2)
            source.end_time = FIXED_NOW - timedelta(hours=1)
    with factory() as session:
        result = CancellationVerificationService(
            session,
            organisation_slug=settings.demo_organisation_slug,
            now_factory=lambda: FIXED_NOW,
        ).verify(
            appointment_reference=SOURCE_REFERENCE,
            normalized_phone="+94000000000",
        )
    assert (result is not None) is eligible


@pytest.mark.parametrize("wrong_value", ["APT-NOTREAL0001", "+94999999999"])
def test_failed_verification_is_neutral_and_leaks_no_details(
    reschedule_database, wrong_value
) -> None:
    settings, _, factory = reschedule_database
    flow = RescheduleConversationService(
        organisation_slug=settings.demo_organisation_slug,
        business_timezone=settings.demo_business_timezone,
        now_factory=lambda: FIXED_NOW,
    )
    with factory() as session:
        first = flow.process(
            session=session,
            thread_id="neutral",
            user_message="I want to reschedule my appointment",
            current_state=None,
        )
        second = flow.process(
            session=session,
            thread_id="neutral",
            user_message=(wrong_value if wrong_value.startswith("APT-") else SOURCE_REFERENCE),
            current_state=first.reschedule_flow,
        )
        third = flow.process(
            session=session,
            thread_id="neutral",
            user_message=("+94000000000" if wrong_value.startswith("APT-") else wrong_value),
            current_state=second.reschedule_flow,
        )
    assert "couldn't verify an active appointment" in third.response
    for secret in ("Demo Customer", "Initial Consultation", "Nimal Fernando", "15:00"):
        assert secret not in third.response


def test_compound_intent_retains_reference_date_and_time(reschedule_database) -> None:
    settings, _, factory = reschedule_database
    flow = RescheduleConversationService(
        organisation_slug=settings.demo_organisation_slug,
        business_timezone=settings.demo_business_timezone,
        now_factory=lambda: FIXED_NOW,
    )
    with factory() as session:
        result = flow.process(
            session=session,
            thread_id="compound",
            user_message=(
                f"I need to move {SOURCE_REFERENCE} to next Tuesday morning"
            ),
            current_state=None,
        )
    assert result.reschedule_flow.appointment_reference == SOURCE_REFERENCE
    assert result.reschedule_flow.requested_date == date(2026, 8, 11)
    assert result.reschedule_flow.time_preference == "morning"
    assert "phone number" in result.response


def test_cross_tenant_verification_returns_same_neutral_boundary(
    reschedule_database,
) -> None:
    settings, _, factory = reschedule_database
    with factory() as session:
        result = CancellationVerificationService(
            session,
            organisation_slug="another-tenant",
            now_factory=lambda: FIXED_NOW,
        ).verify(
            appointment_reference=SOURCE_REFERENCE,
            normalized_phone="+94000000000",
        )
    assert result is None


def test_service_changing_reschedule_is_rejected_safely(reschedule_database) -> None:
    settings, _, factory = reschedule_database
    flow = RescheduleConversationService(
        organisation_slug=settings.demo_organisation_slug,
        business_timezone=settings.demo_business_timezone,
        now_factory=lambda: FIXED_NOW,
    )
    with factory() as session:
        first = flow.process(
            session=session,
            thread_id="same-service",
            user_message="I want to reschedule my appointment",
            current_state=None,
        )
        result = flow.process(
            session=session,
            thread_id="same-service",
            user_message="change the service to Document Review",
            current_state=first.reschedule_flow,
        )
    assert "keeps the same service" in result.response


def test_availability_excludes_only_source_and_normal_booking_is_unchanged(
    reschedule_database,
) -> None:
    settings, _, factory = reschedule_database
    source = verified(settings, factory)
    with factory() as session:
        service = AvailabilityService(
            session, source.organisation_id, now_factory=lambda: FIXED_NOW
        )
        normal = service.get_available_slots(
            service_id=source.service_id,
            requested_date=source.starts_at.date(),
            staff_id=source.staff_id,
            limit=50,
        )
        reschedule = service.get_available_slots(
            service_id=source.service_id,
            requested_date=source.starts_at.date(),
            staff_id=source.staff_id,
            exclude_appointment_id=source.appointment_id,
            limit=50,
        )
    assert not any(slot.starts_at == source.starts_at for slot in normal)
    assert any(slot.starts_at == source.starts_at for slot in reschedule)


@pytest.mark.parametrize("blocker", ["appointment", "hold", "blocked"])
def test_other_occupancy_still_blocks_when_source_is_excluded(
    reschedule_database, blocker
) -> None:
    settings, _, factory = reschedule_database
    source = verified(settings, factory)
    target = option_for(settings, factory)
    with factory.begin() as session:
        if blocker == "appointment":
            session.add(
                Appointment(
                    organisation_id=source.organisation_id,
                    customer_id=source.customer_id,
                    service_id=source.service_id,
                    staff_id=target.staff_id,
                    location_id=target.location_id,
                    reference=f"APT-BLOCK-{uuid4().hex[:12].upper()}",
                    start_time=target.start_time,
                    end_time=target.end_time,
                    status="CONFIRMED",
                )
            )
        elif blocker == "hold":
            session.add(
                AppointmentHold(
                    organisation_id=source.organisation_id,
                    staff_id=target.staff_id,
                    start_time=target.start_time,
                    end_time=target.end_time,
                    session_id=f"hold-{uuid4().hex}",
                    expires_at=FIXED_NOW + timedelta(days=1),
                )
            )
        else:
            session.add(
                BlockedPeriod(
                    organisation_id=source.organisation_id,
                    staff_id=target.staff_id,
                    start_datetime=target.start_time,
                    end_datetime=target.end_time,
                    reason="reschedule test",
                )
            )
    with factory() as session:
        slots = AvailabilityService(
            session, source.organisation_id, now_factory=lambda: FIXED_NOW
        ).get_available_slots(
            service_id=source.service_id,
            requested_date=target.start_time.date(),
            staff_id=target.staff_id,
            exclude_appointment_id=source.appointment_id,
            limit=50,
        )
    assert not any(slot.starts_at == target.start_time for slot in slots)


def test_cross_tenant_id_cannot_be_used_as_exclusion(reschedule_database) -> None:
    settings, _, factory = reschedule_database
    source = verified(settings, factory)
    with factory.begin() as session:
        other = Organisation(name="Other", slug=f"other-{uuid4().hex}", timezone="UTC")
        session.add(other)
        session.flush()
        other_id = other.id
    with factory() as session:
        normal = AvailabilityService(
            session, source.organisation_id, now_factory=lambda: FIXED_NOW
        ).get_available_slots(
            service_id=source.service_id,
            requested_date=source.starts_at.date(),
            staff_id=source.staff_id,
            exclude_appointment_id=99_999_999,
            limit=50,
        )
    assert not any(slot.starts_at == source.starts_at for slot in normal)


def test_same_slot_is_a_no_op_without_operation(reschedule_database) -> None:
    settings, _, factory = reschedule_database
    source = verified(settings, factory)
    same = DisplayedSlotOption(
        ordinal=1,
        organisation_id=source.organisation_id,
        service_id=source.service_id,
        service_name=source.service_name,
        staff_id=source.staff_id,
        staff_name=source.staff_name,
        location_id=source.location_id,
        location_name=source.location_name,
        start_time=source.starts_at,
        end_time=source.ends_at,
        duration_minutes=60,
        generated_at=FIXED_NOW,
    )
    result = RescheduleExecutionService(
        factory, now_factory=lambda: FIXED_NOW
    ).execute(proposal_for(settings, factory, target=same, source=source))
    assert result.status == "NO_CHANGE"
    with factory() as session:
        assert session.scalar(select(func.count()).select_from(AppointmentOperation)) == 0


def test_success_creates_lineage_and_exact_histories_once(reschedule_database) -> None:
    settings, _, factory = reschedule_database
    proposal = proposal_for(settings, factory)
    service = RescheduleExecutionService(factory, now_factory=lambda: FIXED_NOW)
    first = service.execute(proposal)
    duplicate = service.execute(
        RescheduleProposal.model_validate(proposal.model_dump(mode="json"))
    )
    assert first.status == "SUCCESS"
    assert duplicate.status == "ALREADY_EXECUTED"
    assert duplicate.replacement_appointment_id == first.replacement_appointment_id
    with factory() as session:
        source = session.get(Appointment, first.source_appointment_id)
        replacement = session.get(Appointment, first.replacement_appointment_id)
        operation = session.scalar(
            select(AppointmentOperation).where(
                AppointmentOperation.operation_type == "RESCHEDULE"
            )
        )
        source_history = session.scalar(
            select(func.count()).select_from(AppointmentStatusHistory).where(
                AppointmentStatusHistory.appointment_id == source.id,
                AppointmentStatusHistory.status == "RESCHEDULED",
            )
        )
        replacement_history = session.scalar(
            select(func.count()).select_from(AppointmentStatusHistory).where(
                AppointmentStatusHistory.appointment_id == replacement.id,
                AppointmentStatusHistory.status == "CONFIRMED",
            )
        )
    assert source.status == "RESCHEDULED"
    assert replacement.status == "CONFIRMED"
    assert replacement.reference.startswith("APT-")
    assert replacement.service_id == source.service_id
    assert operation.appointment_id == source.id
    assert operation.result_appointment_id == replacement.id
    assert operation.status == "SUCCEEDED"
    assert source_history == replacement_history == 1


def test_stale_target_rolls_back_source_and_returns_real_alternatives(
    reschedule_database,
) -> None:
    settings, _, factory = reschedule_database
    proposal = proposal_for(settings, factory)
    source = proposal.source_appointment
    target = proposal.target_slot
    with factory.begin() as session:
        session.add(
            Appointment(
                organisation_id=source.organisation_id,
                customer_id=source.customer_id,
                service_id=source.service_id,
                staff_id=target.staff_id,
                location_id=target.location_id,
                reference=f"APT-STALE-{uuid4().hex[:12].upper()}",
                start_time=target.start_time,
                end_time=target.end_time,
                status="CONFIRMED",
            )
        )
    result = RescheduleExecutionService(
        factory, now_factory=lambda: FIXED_NOW
    ).execute(proposal)
    assert result.status == "SLOT_CONFLICT"
    assert all(
        option.start_time != target.start_time or option.staff_id != target.staff_id
        for option in result.alternatives
    )
    with factory() as session:
        current = session.get(Appointment, source.appointment_id)
        replacements = session.scalar(
            select(func.count()).select_from(AppointmentOperation).where(
                AppointmentOperation.operation_type == "RESCHEDULE"
            )
        )
    assert current.status == "CONFIRMED"
    assert replacements == 0


@pytest.mark.parametrize("invalid_domain", ["service", "staff", "location"])
def test_final_domain_revalidation_rejects_inactive_target(
    reschedule_database, invalid_domain
) -> None:
    settings, _, factory = reschedule_database
    proposal = proposal_for(settings, factory)
    with factory.begin() as session:
        if invalid_domain == "service":
            session.get(Service, proposal.target_slot.service_id).is_active = False
        elif invalid_domain == "staff":
            session.get(Staff, proposal.target_slot.staff_id).is_active = False
        else:
            session.get(Location, proposal.target_slot.location_id).is_active = False
    result = RescheduleExecutionService(
        factory, now_factory=lambda: FIXED_NOW
    ).execute(proposal)
    assert result.status == "NOT_ELIGIBLE"
    with factory() as session:
        assert session.get(
            Appointment, proposal.source_appointment.appointment_id
        ).status == "CONFIRMED"


def test_hitl_keeps_db_unchanged_until_yes_and_duplicate_yes_is_safe(
    reschedule_database,
) -> None:
    settings, _, factory = reschedule_database
    graph, service = runtime(settings, factory)
    turns = complete_pending(service, factory)
    assert "confirm this appointment reschedule" in turns["pending"].response
    with factory() as session:
        assert session.scalar(
            select(Appointment.status).where(Appointment.reference == SOURCE_REFERENCE)
        ) == "CONFIRMED"
        confirmed = service.respond(
            "yes", session=session, thread_id=turns["intent"].thread_id
        )
        repeated = service.respond(
            "yes", session=session, thread_id=turns["intent"].thread_id
        )
    assert "has been rescheduled" in confirmed.response
    assert "has been rescheduled" not in repeated.response
    with factory() as session:
        assert session.scalar(
            select(func.count()).select_from(AppointmentOperation).where(
                AppointmentOperation.operation_type == "RESCHEDULE",
                AppointmentOperation.status == "SUCCEEDED",
            )
        ) == 1
    assert graph.get_state(
        {"configurable": {"thread_id": turns["intent"].thread_id}}
    ).next == ()


def test_reschedule_pending_summary_uses_customer_friendly_date_and_time(
    reschedule_database,
) -> None:
    settings, _, factory = reschedule_database
    _, service = runtime(settings, factory)
    turns = complete_pending(service, factory)

    assert "Please confirm this appointment reschedule" in turns["pending"].response
    assert "Date: Tuesday, 11 August 2026" in turns["pending"].response
    assert "Time: 9:00 AM - 10:00 AM" in turns["pending"].response
    assert "2026-08-11" not in turns["pending"].response
    assert "09:00" not in turns["pending"].response


@pytest.mark.parametrize(
    "confirmation",
    ["yes", "yes confirm", "confirm", "please confirm", "confirm reschedule"],
)
def test_reschedule_confirmation_variants_work_only_after_pending_proposal(
    reschedule_database,
    confirmation,
) -> None:
    settings, _, factory = reschedule_database
    _, service = runtime(settings, factory)
    turns = complete_pending(service, factory)

    with factory() as session:
        result = service.respond(
            confirmation,
            session=session,
            thread_id=turns["intent"].thread_id,
        )

    assert "Your appointment has been rescheduled." in result.response
    assert "Date: Tuesday, 11 August 2026" in result.response
    assert "Time: 9:00 AM - 10:00 AM" in result.response


def test_yes_confirm_does_not_reschedule_without_pending_context(
    reschedule_database,
) -> None:
    settings, _, factory = reschedule_database
    _, service = runtime(settings, factory)

    with factory() as session:
        result = service.respond("yes confirm", session=session)
        operation_count = session.scalar(
            select(func.count()).select_from(AppointmentOperation)
        )

    assert "Your appointment has been rescheduled." not in result.response
    assert operation_count == 0


def test_stale_slot_resume_clears_proposal_and_refreshes_options(
    reschedule_database,
) -> None:
    settings, _, factory = reschedule_database
    graph, service = runtime(settings, factory)
    turns = complete_pending(service, factory)
    thread_id = turns["intent"].thread_id
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    proposal = RescheduleProposal.model_validate(
        snapshot.values["pending_reschedule_proposal"]
    )
    target = proposal.target_slot
    source = proposal.source_appointment
    with factory.begin() as session:
        session.add(
            Appointment(
                organisation_id=source.organisation_id,
                customer_id=source.customer_id,
                service_id=source.service_id,
                staff_id=target.staff_id,
                location_id=target.location_id,
                reference=f"APT-STALEFLOW{uuid4().hex[:10].upper()}",
                start_time=target.start_time,
                end_time=target.end_time,
                status="CONFIRMED",
            )
        )
    with factory() as session:
        result = service.respond("yes", session=session, thread_id=thread_id)
    after = graph.get_state({"configurable": {"thread_id": thread_id}})
    state = RescheduleFlowState.model_validate(after.values["reschedule_flow"])
    assert "no longer available" in result.response
    assert state.selected_slot is None
    assert state.proposal is None
    assert state.requested_date == proposal.requested_date
    assert state.time_preference == proposal.time_preference
    assert state.displayed_options
    with factory() as session:
        assert session.get(Appointment, source.appointment_id).status == "CONFIRMED"
        assert session.scalar(
            select(func.count()).select_from(AppointmentOperation).where(
                AppointmentOperation.operation_type == "RESCHEDULE"
            )
        ) == 0


def test_success_response_is_customer_safe_and_contains_no_internal_ids(
    reschedule_database,
) -> None:
    settings, _, factory = reschedule_database
    _, service = runtime(settings, factory)
    turns = complete_pending(service, factory)
    with factory() as session:
        result = service.respond(
            "confirm reschedule",
            session=session,
            thread_id=turns["intent"].thread_id,
        )
    assert "New reference: APT-" in result.response
    assert "Initial Consultation" in result.response
    assert "Asha Perera" in result.response
    assert "Main Demo Office" in result.response
    assert "operation_id" not in result.response
    assert "appointment_id" not in result.response


@pytest.mark.parametrize("decision", ["no", "no thanks", "maybe"])
def test_negative_or_ambiguous_confirmation_never_writes(
    reschedule_database, decision
) -> None:
    settings, _, factory = reschedule_database
    _, service = runtime(settings, factory)
    turns = complete_pending(service, factory)
    with factory() as session:
        result = service.respond(
            decision, session=session, thread_id=turns["intent"].thread_id
        )
    with factory() as session:
        source_status = session.scalar(
            select(Appointment.status).where(Appointment.reference == SOURCE_REFERENCE)
        )
        operation_count = session.scalar(
            select(func.count()).select_from(AppointmentOperation)
        )
    assert source_status == "CONFIRMED"
    assert operation_count == 0
    if decision == "maybe":
        assert "Please say" in result.response
    else:
        assert "won't make that change" in result.response


def test_different_source_same_target_concurrency_allows_exactly_one(
    reschedule_database,
) -> None:
    settings, _, factory = reschedule_database
    first = proposal_for(settings, factory)
    with factory.begin() as session:
        source = session.get(Appointment, first.source_appointment.appointment_id)
        second_source = Appointment(
            organisation_id=source.organisation_id,
            customer_id=source.customer_id,
            service_id=source.service_id,
            staff_id=source.staff_id,
            location_id=source.location_id,
            reference=f"APT-SOURCE-{uuid4().hex[:12].upper()}",
            start_time=source.end_time + timedelta(hours=1),
            end_time=source.end_time + timedelta(hours=2),
            status="CONFIRMED",
        )
        session.add(second_source)
        session.flush()
        second_id = second_source.id
    with factory() as session:
        second_verified = CancellationVerificationService(
            session,
            organisation_slug=settings.demo_organisation_slug,
            now_factory=lambda: FIXED_NOW,
        ).verify(
            appointment_reference=second_source.reference,
            normalized_phone="+94000000000",
        )
    second = proposal_for(
        settings,
        factory,
        target=option_for(settings, factory),
        source=second_verified,
        thread_id="second-source",
    )
    barrier = Barrier(2)

    class RacingReschedule(RescheduleExecutionService):
        def _before_replacement_write(self) -> None:
            barrier.wait(timeout=5)

    def execute(item):
        return RacingReschedule(
            factory, now_factory=lambda: FIXED_NOW
        ).execute(item).status

    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = list(pool.map(execute, (first, second)))
    assert statuses.count("SUCCESS") == 1
    assert statuses.count("SLOT_CONFLICT") == 1
    with factory() as session:
        assert session.scalar(
            select(func.count()).select_from(AppointmentOperation).where(
                AppointmentOperation.operation_type == "RESCHEDULE",
                AppointmentOperation.status == "SUCCEEDED",
            )
        ) == 1
        assert session.get(Appointment, second_id) is not None


def test_same_source_concurrency_creates_at_most_one_replacement(
    reschedule_database,
) -> None:
    settings, _, factory = reschedule_database
    first = proposal_for(settings, factory)
    second = proposal_for(
        settings,
        factory,
        target=option_for(settings, factory, hour=10),
        thread_id="same-source-second",
    )

    def execute(item):
        return RescheduleExecutionService(
            factory, now_factory=lambda: FIXED_NOW
        ).execute(item).status

    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = list(pool.map(execute, (first, second)))
    assert statuses.count("SUCCESS") == 1
    assert len([status for status in statuses if status != "SUCCESS"]) == 1
    with factory() as session:
        assert session.scalar(
            select(func.count()).select_from(AppointmentOperation).where(
                AppointmentOperation.operation_type == "RESCHEDULE",
                AppointmentOperation.status == "SUCCEEDED",
            )
        ) == 1


def test_booking_and_reschedule_race_for_same_target_allows_exactly_one(
    reschedule_database,
) -> None:
    settings, _, factory = reschedule_database
    target = option_for(settings, factory)
    reschedule = proposal_for(settings, factory, target=target)
    booking = BookingProposal(
        thread_id="booking-race",
        organisation_id=target.organisation_id,
        selected_slot=SelectedSlot.from_displayed_option(target),
        customer_draft=CustomerDraft(name="Race Customer", phone="+94770000999"),
        created_at=FIXED_NOW,
        expires_at=FIXED_NOW + timedelta(days=1),
    )
    barrier = Barrier(2)

    class RacingBooking(BookingExecutionService):
        def _before_appointment_write(self) -> None:
            barrier.wait(timeout=5)

    class RacingReschedule(RescheduleExecutionService):
        def _before_replacement_write(self) -> None:
            barrier.wait(timeout=5)

    def book():
        return RacingBooking(factory, now_factory=lambda: FIXED_NOW).execute(booking).status

    def move():
        return RacingReschedule(factory, now_factory=lambda: FIXED_NOW).execute(reschedule).status

    with ThreadPoolExecutor(max_workers=2) as pool:
        book_future = pool.submit(book)
        move_future = pool.submit(move)
        statuses = [book_future.result(), move_future.result()]
    assert statuses.count("SUCCESS") == 1
    assert statuses.count("SLOT_CONFLICT") == 1


def test_back_to_back_target_remains_valid(reschedule_database) -> None:
    settings, _, factory = reschedule_database
    first = option_for(settings, factory, hour=9)
    proposal = proposal_for(
        settings,
        factory,
        target=option_for(settings, factory, hour=10),
    )
    with factory.begin() as session:
        session.add(
            Appointment(
                organisation_id=first.organisation_id,
                customer_id=proposal.source_appointment.customer_id,
                service_id=first.service_id,
                staff_id=first.staff_id,
                location_id=first.location_id,
                reference=f"APT-BACK-{uuid4().hex[:12].upper()}",
                start_time=first.start_time,
                end_time=first.end_time,
                status="CONFIRMED",
            )
        )
    result = RescheduleExecutionService(
        factory, now_factory=lambda: FIXED_NOW
    ).execute(proposal)
    assert result.status == "SUCCESS"


def test_no_unrestricted_reschedule_tool_is_registered() -> None:
    from app.agent.tools import create_readonly_receptionist_tools

    names = {
        tool.name
        for tool in create_readonly_receptionist_tools(
            session_factory=SimpleNamespace(), organisation_slug="unused"
        )
    }
    assert "reschedule_appointment" not in names


def test_postgres_checkpoint_restart_resumes_pending_reschedule_once(
    reschedule_database,
) -> None:
    settings, _, factory = reschedule_database
    checkpoint.setup_test_checkpoint_database(settings)
    first_resource = checkpoint.create_checkpoint_resource(settings)
    second_resource = None
    thread_id = None
    try:
        _, first_service = runtime(settings, factory, first_resource.checkpointer)

        def test_session():
            with factory() as session:
                yield session

        first_app = create_app(
            settings,
            runtime_factory=lambda _: AgentRuntime(
                service=first_service, checkpoint_resource=first_resource
            ),
        )
        first_app.dependency_overrides[get_db_session] = test_session
        with TestClient(first_app) as client:
            first = client.post(
                "/agent/message", json={"message": f"Reschedule {SOURCE_REFERENCE}"}
            )
            thread_id = first.json()["thread_id"]
            for message in ("+94000000000", "tomorrow", "morning", "first"):
                pending = client.post(
                    "/agent/message",
                    json={"message": message, "thread_id": thread_id},
                )
                assert pending.status_code == 200
            assert "confirm this appointment reschedule" in pending.json()["response"]

        first_resource.close()
        second_resource = checkpoint.create_checkpoint_resource(settings)
        _, second_service = runtime(settings, factory, second_resource.checkpointer)
        second_app = create_app(
            settings,
            runtime_factory=lambda _: AgentRuntime(
                service=second_service, checkpoint_resource=second_resource
            ),
        )
        second_app.dependency_overrides[get_db_session] = test_session
        with TestClient(second_app) as client:
            confirmed = client.post(
                "/agent/message",
                json={"message": "yes", "thread_id": thread_id},
            )
            assert confirmed.status_code == 200
            assert "has been rescheduled" in confirmed.json()["response"]
        with factory() as session:
            assert session.scalar(
                select(func.count()).select_from(AppointmentOperation).where(
                    AppointmentOperation.operation_type == "RESCHEDULE",
                    AppointmentOperation.status == "SUCCEEDED",
                )
            ) == 1
    finally:
        first_resource.close()
        if second_resource is not None:
            second_resource.close()
        if thread_id is not None:
            conninfo = checkpoint._test_checkpoint_database_url(settings)
            from psycopg import connect

            with connect(conninfo, autocommit=True) as connection:
                with connection.cursor() as cursor:
                    for table_name in (
                        "checkpoint_writes",
                        "checkpoint_blobs",
                        "checkpoints",
                    ):
                        cursor.execute(
                            f"DELETE FROM {table_name} WHERE thread_id = %s",
                            (thread_id,),
                        )
            with factory.begin() as session:
                session.execute(
                    delete(AIConversation).where(AIConversation.thread_id == thread_id)
                )
