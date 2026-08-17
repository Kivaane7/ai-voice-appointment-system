"""Protected integration tests for natural controlled booking conversation."""

from datetime import date, datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from alembic import command
from alembic.config import Config
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from psycopg import connect
import pytest
from sqlalchemy import create_engine, delete, func, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from app.agent import checkpoint
from app.agent.booking import BookingFlowState, DisplayedSlotOption, SelectedSlot
from app.agent.graph import build_conversation_graph
from app.agent.tools import create_readonly_receptionist_tools
from app.core.config import Settings
from app.db.models import AIConversation
from app.db.models.appointment import (
    Appointment,
    AppointmentStatusHistory,
    BlockedPeriod,
    Service,
    Staff,
    StaffService,
)
from app.db.models.tenancy import Organisation
from app.services.agent import ConversationAgentService
from app.services.booking import BookingExecutionService
from app.services.booking_conversation import (
    BookingConversationResult,
    BookingConversationService,
)
from app.services.cancellation_conversation import CancellationConversationService
from app.services.customer_input import CustomerInputError
from scripts.seed_demo_appointment_data import seed_demo_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXED_NOW = datetime(2026, 8, 10, 0, 0, tzinfo=timezone.utc)


class FallbackModel:
    """Handle only non-booking turns in these deterministic tests."""

    def invoke(self, input: object) -> object:
        del input
        return SimpleNamespace(text="I can help with appointment enquiries.")


class DiscoveryBookingModel:
    """Deterministic model for discovery-to-booking continuity tests."""

    def bind_tools(self, tools):
        self.tool_names = {item.name for item in tools}
        return self

    def invoke(self, messages):
        latest = messages[-1]
        if isinstance(latest, ToolMessage):
            payload = json.loads(str(latest.content))
            if latest.name == "list_services":
                names = [item["name"] for item in payload["services"]]
                return AIMessage(content="We offer " + ", ".join(names) + ".")
            if latest.name == "find_staff":
                return AIMessage(
                    content="Asha Perera can help. Would you like availability?"
                )
            if latest.name == "find_availability":
                lines = ["Available times:"]
                for index, slot in enumerate(payload["slots"], start=1):
                    lines.append(
                        f"{index}. {slot['starts_at']} - {slot['staff_name']}"
                    )
                return AIMessage(content="\n".join(lines))

        latest_user = next(
            message.content
            for message in reversed(messages)
            if isinstance(message, HumanMessage)
        ).casefold()
        if "services" in latest_user:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "list_services",
                        "args": {},
                        "id": "services-1",
                        "type": "tool_call",
                    }
                ],
            )
        if "initial consultation" in latest_user:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "find_staff",
                        "args": {"service_name": "Initial Consultation"},
                        "id": "staff-1",
                        "type": "tool_call",
                    }
                ],
            )
        if "tomorrow" in latest_user:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "find_availability",
                        "args": {
                            "service_name": "Initial Consultation",
                            "requested_date": "2026-08-11",
                        },
                        "id": "availability-1",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="Please tell me how I can help.")


@pytest.mark.parametrize(
    "message",
    [
        "anytime",
        "anything available",
        "whenever",
        "doesn't matter",
    ],
)
def test_booking_time_preference_accepts_natural_anytime_aliases(message) -> None:
    assert BookingConversationService._parse_time_preference(message) == "any"


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Kivaane", "Kivaane"),
        ("yes its kivaane", "kivaane"),
        ("yes, it's Kivaane", "Kivaane"),
        ("yes Kivaane", "Kivaane"),
        ("it's Kivaane", "Kivaane"),
        ("use Kivaane", "Kivaane"),
        ("Kivaane please", "Kivaane"),
        ("my name is Kivaane", "Kivaane"),
        ("The name is Kivaane", "Kivaane"),
    ],
)
def test_identity_conflict_confirmation_extracts_explicit_name(
    message: str,
    expected: str,
) -> None:
    assert BookingConversationService._confirmed_customer_name(message) == expected


@pytest.mark.parametrize(
    "message",
    [
        "yes",
        "yeah",
        "correct",
        "that's right",
        "sure",
        "yes that's right",
    ],
)
def test_identity_conflict_confirmation_rejects_bare_affirmation(
    message: str,
) -> None:
    with pytest.raises(CustomerInputError):
        BookingConversationService._confirmed_customer_name(message)


def test_identity_conflict_confirmation_does_not_change_general_name_parser() -> None:
    assert BookingConversationService._customer_name("yes its kivaane") == (
        "yes its kivaane"
    )


def _identity_conflict_state() -> BookingFlowState:
    slot_start = datetime(2026, 8, 11, 9, 0, tzinfo=timezone.utc)
    displayed_slot = DisplayedSlotOption(
        ordinal=1,
        organisation_id=1,
        service_id=10,
        service_name="Initial Consultation",
        staff_id=20,
        staff_name="Asha Perera",
        location_id=30,
        location_name="Main Office",
        start_time=slot_start,
        end_time=slot_start.replace(hour=10),
        duration_minutes=60,
        generated_at=FIXED_NOW,
    )
    return BookingFlowState(
        active=True,
        organisation_id=1,
        service_id=10,
        service_name="Initial Consultation",
        date_preference=date(2026, 8, 11),
        time_preference="morning",
        displayed_options=[displayed_slot],
        selected_slot=SelectedSlot(
            organisation_id=1,
            service_id=10,
            service_name="Initial Consultation",
            staff_id=20,
            staff_name="Asha Perera",
            location_id=30,
            location_name="Main Office",
            start_time=slot_start,
            end_time=slot_start.replace(hour=10),
            duration_minutes=60,
            displayed_option_fingerprint=displayed_slot.fingerprint or "",
        ),
        customer_name="Different Demo Name",
        customer_phone="+94774588691",
        identity_name_conflict=True,
        existing_customer_name="Kivaane",
    )


def test_identity_conflict_confirmation_advances_when_name_is_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = BookingConversationService(
        organisation_slug="booking-conversation-test",
        business_timezone="Asia/Colombo",
    )
    state = _identity_conflict_state()
    captured: dict[str, BookingFlowState] = {}

    monkeypatch.setattr(
        service,
        "_extract_turn_facts",
        lambda message, catalog: BookingConversationService.BookingTurnFacts(
            service_name=None,
            service_id=None,
            organisation_id=None,
            date=None,
            time_preference=None,
            exact_time_minutes=None,
            staff_text=None,
            ordinal_text=None,
        ),
    )

    def fake_create_proposal(
        session,
        thread_id: str,
        updated: BookingFlowState,
    ) -> object:
        del session, thread_id
        captured["state"] = updated
        return BookingConversationResult("proposal-ready", updated)

    monkeypatch.setattr(service, "_create_proposal", fake_create_proposal)

    result = service.process(
        session=object(),
        thread_id="thread-1",
        user_message="yes use the existing name",
        current_state=state,
    )

    assert result is not None
    assert result.response == "proposal-ready"
    assert captured["state"].customer_name == "Kivaane"
    assert captured["state"].identity_name_conflict is False


def test_identity_conflict_confirmation_advances_for_bare_yes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bare 'yes' must now accept the existing profile, not loop forever."""

    service = BookingConversationService(
        organisation_slug="booking-conversation-test",
        business_timezone="Asia/Colombo",
    )
    state = _identity_conflict_state()
    monkeypatch.setattr(
        service,
        "_extract_turn_facts",
        lambda message, catalog: BookingConversationService.BookingTurnFacts(
            service_name=None,
            service_id=None,
            organisation_id=None,
            date=None,
            time_preference=None,
            exact_time_minutes=None,
            staff_text=None,
            ordinal_text=None,
        ),
    )
    captured: dict[str, BookingFlowState] = {}

    def fake_create_proposal(
        session,
        thread_id: str,
        updated: BookingFlowState,
    ) -> object:
        del session, thread_id
        captured["state"] = updated
        return BookingConversationResult("proposal-ready", updated)

    monkeypatch.setattr(service, "_create_proposal", fake_create_proposal)

    # "yes" is now a valid affirmative that selects the existing authoritative profile
    result = service.process(
        session=object(),
        thread_id="thread-1",
        user_message="yes",
        current_state=state,
    )

    assert result is not None
    # "yes" now correctly advances to proposal using existing_customer_name
    assert result.response == "proposal-ready"
    assert captured["state"].customer_name == "Kivaane"
    assert captured["state"].identity_name_conflict is False


def require_booking_test_settings() -> tuple[Settings, str]:
    configured = Settings().test_database_url
    if configured is None:
        pytest.skip("TEST_DATABASE_URL is not configured")
    database_url = configured.get_secret_value()
    database_name = make_url(database_url).database or ""
    if not database_name.endswith("_test"):
        pytest.fail("TEST_DATABASE_URL must target a database ending in _test")
    return (
        Settings(
            database_url=database_url,
            test_database_url=database_url,
            demo_organisation_slug="booking-conversation-test",
            demo_business_timezone="Asia/Colombo",
            catalog_result_limit=5,
            checkpoint_backend="postgres",
            checkpoint_database_url=configured,
            checkpoint_setup_on_startup=False,
            _env_file=None,
        ),
        database_url,
    )


def booking_runtime(settings: Settings, session_factory):
    graph = build_conversation_graph(
        FallbackModel(),
        InMemorySaver(),
        business_timezone=settings.demo_business_timezone,
        booking_executor=BookingExecutionService(
            session_factory,
            now_factory=lambda: FIXED_NOW,
        ),
    )
    service = ConversationAgentService(
        graph=graph,
        provider="test",
        model_name="deterministic",
        booking_conversation=BookingConversationService(
            organisation_slug=settings.demo_organisation_slug,
            business_timezone=settings.demo_business_timezone,
            result_limit=5,
            demo_phone_region=settings.demo_phone_region,
            now_factory=lambda: FIXED_NOW,
        ),
    )
    return graph, service


def booking_runtime_with_cancellation(settings: Settings, session_factory):
    graph = build_conversation_graph(
        FallbackModel(),
        InMemorySaver(),
        business_timezone=settings.demo_business_timezone,
        booking_executor=BookingExecutionService(
            session_factory,
            now_factory=lambda: FIXED_NOW,
        ),
    )
    service = ConversationAgentService(
        graph=graph,
        provider="test",
        model_name="deterministic",
        booking_conversation=BookingConversationService(
            organisation_slug=settings.demo_organisation_slug,
            business_timezone=settings.demo_business_timezone,
            result_limit=5,
            demo_phone_region=settings.demo_phone_region,
            now_factory=lambda: FIXED_NOW,
        ),
        cancellation_conversation=CancellationConversationService(
            organisation_slug=settings.demo_organisation_slug,
            now_factory=lambda: FIXED_NOW,
        ),
    )
    return graph, service


def postgres_booking_runtime(settings: Settings, session_factory):
    resource = checkpoint.create_checkpoint_resource(settings)
    graph = build_conversation_graph(
        FallbackModel(),
        resource.checkpointer,
        business_timezone=settings.demo_business_timezone,
        booking_executor=BookingExecutionService(
            session_factory,
            now_factory=lambda: FIXED_NOW,
        ),
    )
    service = ConversationAgentService(
        graph=graph,
        provider="test",
        model_name="deterministic",
        booking_conversation=BookingConversationService(
            organisation_slug=settings.demo_organisation_slug,
            business_timezone=settings.demo_business_timezone,
            result_limit=5,
            demo_phone_region=settings.demo_phone_region,
            now_factory=lambda: FIXED_NOW,
        ),
    )
    return resource, graph, service


def clean_checkpoint_thread(settings: Settings, thread_id: str) -> None:
    conninfo = checkpoint._test_checkpoint_database_url(settings)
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


@pytest.mark.integration
def test_readonly_discovery_hands_exact_last_slot_to_booking_flow() -> None:
    settings, database_url = require_booking_test_settings()
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    seed_demo_data(
        settings=settings,
        session_factory=factory,
        today=date(2026, 8, 10),
    )
    with factory() as session:
        initial_appointment_count = session.scalar(
            select(func.count()).select_from(Appointment)
        )
    tools = create_readonly_receptionist_tools(
        session_factory=factory,
        organisation_slug=settings.demo_organisation_slug,
        result_limit=5,
    )
    graph = build_conversation_graph(
        DiscoveryBookingModel(),
        InMemorySaver(),
        tools=tools,
        business_timezone=settings.demo_business_timezone,
        booking_executor=BookingExecutionService(
            factory,
            now_factory=lambda: FIXED_NOW,
        ),
    )
    service = ConversationAgentService(
        graph=graph,
        provider="test",
        model_name="discovery-booking",
        booking_conversation=BookingConversationService(
            organisation_slug=settings.demo_organisation_slug,
            business_timezone=settings.demo_business_timezone,
            result_limit=5,
            demo_phone_region=settings.demo_phone_region,
            now_factory=lambda: FIXED_NOW,
        ),
    )
    try:
        with factory() as session:
            services = service.respond(
                "What services do you offer?",
                session=session,
            )
            service_list_variant = service.respond(
                "tell me about your services",
                session=session,
            )
            staff = service.respond(
                "Initial Consultation",
                session=session,
                thread_id=services.thread_id,
            )
            date_question = service.respond(
                "tomorrow",
                session=session,
                thread_id=services.thread_id,
            )
            availability = service.respond(
                "afternoon",
                session=session,
                thread_id=services.thread_id,
            )

        assert "Initial Consultation" in service_list_variant.response
        assert "Document Review" in service_list_variant.response

        before_selection = graph.get_state(
            {"configurable": {"thread_id": services.thread_id}}
        )
        discovery = BookingFlowState.model_validate(
            before_selection.values.get("booking_discovery")
            or before_selection.values["booking_flow"]
        )
        expected_last = discovery.displayed_options[-1]

        with factory() as session:
            selection = service.respond(
                "book the last slot",
                session=session,
                thread_id=services.thread_id,
            )
            isolated = service.respond(
                "book the last slot",
                session=session,
            )

            invalidation_start = service.respond(
                "Initial Consultation",
                session=session,
            )
            service.respond(
                "tomorrow",
                session=session,
                thread_id=invalidation_start.thread_id,
            )
            service.respond(
                "afternoon",
                session=session,
                thread_id=invalidation_start.thread_id,
            )
            service.respond(
                "What services do you offer?",
                session=session,
                thread_id=invalidation_start.thread_id,
            )
            invalidated_selection = service.respond(
                "book the last slot",
                session=session,
                thread_id=invalidation_start.thread_id,
            )

        after_selection = graph.get_state(
            {"configurable": {"thread_id": services.thread_id}}
        )
        booking_flow = BookingFlowState.model_validate(
            after_selection.values["booking_flow"]
        )

        assert "Initial Consultation" in services.response
        assert staff.response == "What date would you prefer for Initial Consultation?"
        assert date_question.response == (
            "Do you prefer morning, afternoon, evening, or any available time?"
        )
        assert "available appointment times" in availability.response
        assert selection.response == "What name should I use for this appointment?"
        assert booking_flow.selected_slot is not None
        assert booking_flow.selected_slot.displayed_option_fingerprint == (
            expected_last.fingerprint
        )
        assert after_selection.values["booking_discovery"] is None
        assert "current displayed availability list" in isolated.response
        assert "I only showed 3 services" in invalidated_selection.response
        with factory() as session:
            assert (
                session.scalar(select(func.count()).select_from(Appointment))
                == initial_appointment_count
            )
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


@pytest.mark.integration
def test_readonly_service_number_is_consumed_once_after_services_list() -> None:
    settings, database_url = require_booking_test_settings()
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    seed_demo_data(
        settings=settings,
        session_factory=factory,
        today=date(2026, 8, 10),
    )
    tools = create_readonly_receptionist_tools(
        session_factory=factory,
        organisation_slug=settings.demo_organisation_slug,
        result_limit=5,
    )
    graph = build_conversation_graph(
        DiscoveryBookingModel(),
        InMemorySaver(),
        tools=tools,
        business_timezone=settings.demo_business_timezone,
        booking_executor=BookingExecutionService(
            factory,
            now_factory=lambda: FIXED_NOW,
        ),
    )
    service = ConversationAgentService(
        graph=graph,
        provider="test",
        model_name="discovery-booking",
        booking_conversation=BookingConversationService(
            organisation_slug=settings.demo_organisation_slug,
            business_timezone=settings.demo_business_timezone,
            result_limit=5,
            demo_phone_region=settings.demo_phone_region,
            now_factory=lambda: FIXED_NOW,
        ),
    )
    try:
        with factory() as session:
            greeting = service.respond("hi", session=session)
            services = service.respond(
                "What services do you offer?",
                session=session,
                thread_id=greeting.thread_id,
            )
            service_choice = service.respond(
                "1",
                session=session,
                thread_id=services.thread_id,
            )

        assert services.thread_id == greeting.thread_id
        assert "1. Document Review" in services.response
        assert service_choice.response == (
            "What date would you prefer for Document Review?"
        )
        snapshot = graph.get_state(
            {"configurable": {"thread_id": services.thread_id}}
        )
        flow = BookingFlowState.model_validate(snapshot.values["booking_flow"])
        assert flow.active is True
        assert flow.service_name == "Document Review"
        assert snapshot.values["booking_discovery"] is None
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


def complete_proposal(
    service,
    session_factory,
    *,
    phone: str,
    name: str = "Kivaane Demo",
):
    with session_factory() as session:
        intent = service.respond(
            "I want to book an appointment.",
            session=session,
        )
        service_turn = service.respond(
            "Initial Consultation",
            session=session,
            thread_id=intent.thread_id,
        )
        date_turn = service.respond(
            "Tomorrow",
            session=session,
            thread_id=intent.thread_id,
        )
        time_turn = service.respond(
            "Morning",
            session=session,
            thread_id=intent.thread_id,
        )
        selection_turn = service.respond(
            "Second",
            session=session,
            thread_id=intent.thread_id,
        )
        name_turn = service.respond(
            name,
            session=session,
            thread_id=intent.thread_id,
        )
        proposal_turn = service.respond(
            phone,
            session=session,
            thread_id=intent.thread_id,
        )
    return {
        "intent": intent,
        "service": service_turn,
        "date": date_turn,
        "time": time_turn,
        "selection": selection_turn,
        "name": name_turn,
        "proposal": proposal_turn,
    }


@pytest.mark.integration
def test_booking_collection_uses_structured_slots_and_does_not_infer_morning() -> None:
    settings, database_url = require_booking_test_settings()
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    seed_demo_data(
        settings=settings,
        session_factory=factory,
        today=date(2026, 8, 10),
    )
    graph, service = booking_runtime(settings, factory)
    try:
        turns = complete_proposal(
            service,
            factory,
            phone="+94771110001",
        )
        thread_id = turns["intent"].thread_id
        config_for_thread = {"configurable": {"thread_id": thread_id}}
        snapshot = graph.get_state(config_for_thread)
        flow = BookingFlowState.model_validate(snapshot.values["booking_flow"])

        assert turns["intent"].response == "Which service would you like to book?"
        assert turns["service"].response == (
            "What date would you prefer for Initial Consultation?"
        )
        assert turns["date"].response == (
            "Do you prefer morning, afternoon, evening, or any available time?"
        )
        assert "available appointment times" in turns["time"].response
        assert "1." in turns["time"].response
        assert "2." in turns["time"].response
        assert turns["selection"].response == (
            "What name should I use for this appointment?"
        )
        assert turns["name"].response == (
            "What phone number should I use for the booking?"
        )
        assert "Please confirm these booking details" in turns["proposal"].response

        assert flow.date_preference == date(2026, 8, 11)
        assert flow.time_preference == "morning"
        assert len(flow.displayed_options) >= 2
        assert flow.selected_slot is not None
        assert flow.selected_slot.staff_id == flow.displayed_options[1].staff_id
        assert flow.selected_slot.start_time == flow.displayed_options[1].start_time
        assert flow.selected_slot.displayed_option_fingerprint == (
            flow.displayed_options[1].fingerprint
        )
        assert flow.customer_name == "Kivaane Demo"
        assert flow.customer_phone == "+94771110001"
        assert flow.proposal is not None
        assert flow.proposal.customer_draft is not None
        assert flow.proposal.existing_customer is None
        assert snapshot.next == ("await_booking_confirmation",)

        with factory() as session:
            appointments = session.scalar(
                select(func.count())
                .select_from(Appointment)
                .where(
                    Appointment.booking_idempotency_key
                    == flow.proposal.idempotency_key
                )
            )
        assert appointments == 0

        existing_turns = complete_proposal(
            service,
            factory,
            phone="+94000000000",
            name="Demo Customer",
        )
        existing_snapshot = graph.get_state(
            {
                "configurable": {
                    "thread_id": existing_turns["intent"].thread_id
                }
            }
        )
        existing_flow = BookingFlowState.model_validate(
            existing_snapshot.values["booking_flow"]
        )
        assert existing_flow.proposal is not None
        assert existing_flow.proposal.existing_customer is not None
        assert existing_flow.proposal.customer_draft is None

        mismatch_turns = complete_proposal(
            service,
            factory,
            phone="+94000000000",
            name="Different Demo Name",
        )
        assert "different name" in mismatch_turns["proposal"].response
        mismatch_snapshot = graph.get_state(
            {
                "configurable": {
                    "thread_id": mismatch_turns["intent"].thread_id
                }
            }
        )
        mismatch_flow = BookingFlowState.model_validate(
            mismatch_snapshot.values["booking_flow"]
        )
        assert mismatch_flow.identity_name_conflict is True
        assert mismatch_flow.proposal is None
        assert mismatch_snapshot.next == ()

        with factory() as session:
            catalog_thread = service.respond(
                "I want to book an appointment.",
                session=session,
            )
            service_list = service.respond(
                "What services do you offer?",
                session=session,
                thread_id=catalog_thread.thread_id,
            )
            fuzzy_choice = service.respond(
                "initial consultancy",
                session=session,
                thread_id=catalog_thread.thread_id,
            )

        assert "Initial Consultation" in service_list.response
        assert "Document Review" in service_list.response
        assert "3. Initial Consultation" in service_list.response
        assert fuzzy_choice.response == (
            "What date would you prefer for Initial Consultation?"
        )

        with factory() as session:
            numbered_thread = service.respond(
                "I want to book an appointment.",
                session=session,
            )
            numbered_services = service.respond(
                "What services do you offer?",
                session=session,
                thread_id=numbered_thread.thread_id,
            )
            numbered_choice = service.respond(
                "1",
                session=session,
                thread_id=numbered_thread.thread_id,
            )
            numbered_dates = service.respond(
                "What dates are available?",
                session=session,
                thread_id=numbered_thread.thread_id,
            )
            numbered_date_choice = service.respond(
                "1",
                session=session,
                thread_id=numbered_thread.thread_id,
            )

        assert "1. Document Review" in numbered_services.response
        assert numbered_choice.response == (
            "What date would you prefer for Document Review?"
        )
        assert "next dates with availability" in numbered_dates.response.casefold()
        assert "1." in numbered_dates.response
        assert numbered_date_choice.response == (
            "Do you prefer morning, afternoon, evening, or any available time?"
        )

        with factory() as session:
            natural_thread = service.respond(
                "I want to book an appointment.",
                session=session,
            )
            natural_services = service.respond(
                "What services do you offer?",
                session=session,
                thread_id=natural_thread.thread_id,
            )
            choose_three = service.respond(
                "Choose three",
                session=session,
                thread_id=natural_thread.thread_id,
            )
            select_three_thread = service.respond(
                "I want to book an appointment.",
                session=session,
            )
            service.respond(
                "What services do you offer?",
                session=session,
                thread_id=select_three_thread.thread_id,
            )
            select_three = service.respond(
                "select three",
                session=session,
                thread_id=select_three_thread.thread_id,
            )
            option_three_thread = service.respond(
                "I want to book an appointment.",
                session=session,
            )
            service.respond(
                "What services do you offer?",
                session=session,
                thread_id=option_three_thread.thread_id,
            )
            option_three = service.respond(
                "option three",
                session=session,
                thread_id=option_three_thread.thread_id,
            )
            number_three_thread = service.respond(
                "I want to book an appointment.",
                session=session,
            )
            service.respond(
                "What services do you offer?",
                session=session,
                thread_id=number_three_thread.thread_id,
            )
            number_three = service.respond(
                "number three",
                session=session,
                thread_id=number_three_thread.thread_id,
            )

        assert "3. Initial Consultation" in natural_services.response
        assert choose_three.response == (
            "What date would you prefer for Initial Consultation?"
        )
        assert select_three.response == (
            "What date would you prefer for Initial Consultation?"
        )
        assert option_three.response == (
            "What date would you prefer for Initial Consultation?"
        )
        assert number_three.response == (
            "What date would you prefer for Initial Consultation?"
        )
        with factory() as session:
            selected_day = service.respond(
                "17",
                session=session,
                thread_id=number_three_thread.thread_id,
            )
        assert selected_day.response == (
            "Do you prefer morning, afternoon, evening, or any available time?"
        )
        snapshot = graph.get_state(
            {"configurable": {"thread_id": number_three_thread.thread_id}}
        )
        selected_day_flow = BookingFlowState.model_validate(
            snapshot.values["booking_flow"]
        )
        assert selected_day_flow.date_preference == date(2026, 8, 17)

        with factory() as session:
            date_without_service = service.respond(
                "I want to book an appointment.",
                session=session,
            )
            missing_service = service.respond(
                "What dates are available?",
                session=session,
                thread_id=date_without_service.thread_id,
            )

        assert missing_service.response == "Which service would you like to check dates for?"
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


@pytest.mark.integration
def test_explicit_confirmation_creates_exactly_one_real_appointment() -> None:
    settings, database_url = require_booking_test_settings()
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    seed_demo_data(
        settings=settings,
        session_factory=factory,
        today=date(2026, 8, 10),
    )
    graph, service = booking_runtime(settings, factory)
    try:
        turns = complete_proposal(
            service,
            factory,
            phone="+94771110002",
        )
        thread_id = turns["intent"].thread_id
        snapshot = graph.get_state(
            {"configurable": {"thread_id": thread_id}}
        )
        flow = BookingFlowState.model_validate(snapshot.values["booking_flow"])
        assert flow.proposal is not None
        proposal = flow.proposal

        with factory() as session:
            before = session.scalar(
                select(func.count())
                .select_from(Appointment)
                .where(
                    Appointment.booking_idempotency_key
                    == proposal.idempotency_key
                )
            )
            confirmed = service.respond(
                "Confirm booking",
                session=session,
                thread_id=thread_id,
            )
            repeated = service.respond(
                "Confirm booking",
                session=session,
                thread_id=thread_id,
            )

        assert before == 0
        assert confirmed.response.startswith("Your appointment has been confirmed.")
        assert repeated.response == (
            "There is no booking awaiting confirmation, so no appointment was created."
        )

        with factory() as session:
            appointments = session.scalars(
                select(Appointment).where(
                    Appointment.booking_idempotency_key
                    == proposal.idempotency_key
                )
            ).all()
            assert len(appointments) == 1
            appointment = appointments[0]
            histories = session.scalars(
                select(AppointmentStatusHistory).where(
                    AppointmentStatusHistory.appointment_id == appointment.id
                )
            ).all()

        slot = proposal.selected_slot
        assert appointment.organisation_id == proposal.organisation_id
        assert appointment.service_id == slot.service_id
        assert appointment.staff_id == slot.staff_id
        assert appointment.location_id == slot.location_id
        assert appointment.start_time == slot.start_time
        assert appointment.end_time == slot.end_time
        assert appointment.status == "CONFIRMED"
        assert appointment.booking_idempotency_key == proposal.idempotency_key
        assert [history.status for history in histories] == ["CONFIRMED"]

        with factory() as session:
            conversation = session.scalar(
                select(AIConversation).where(
                    AIConversation.thread_id == thread_id
                )
            )
        assert conversation is not None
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


@pytest.mark.integration
def test_rejection_and_invalid_ordinal_create_no_appointment() -> None:
    settings, database_url = require_booking_test_settings()
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    seed_demo_data(
        settings=settings,
        session_factory=factory,
        today=date(2026, 8, 10),
    )
    graph, service = booking_runtime(settings, factory)
    try:
        with factory() as session:
            first = service.respond("I want to book an appointment", session=session)
            service.respond("Initial Consultation", session=session, thread_id=first.thread_id)
            service.respond("Tomorrow", session=session, thread_id=first.thread_id)
            slots = service.respond("Morning", session=session, thread_id=first.thread_id)
            invalid = service.respond("tenth", session=session, thread_id=first.thread_id)
            changed_service = service.respond(
                "change service to Document Review",
                session=session,
                thread_id=first.thread_id,
            )
        assert "available appointment times" in slots.response
        assert invalid.response.startswith("Please choose one of the displayed options")
        assert changed_service.response == (
            "What date would you prefer for Document Review?"
        )
        changed_flow = BookingFlowState.model_validate(
            graph.get_state(
                {"configurable": {"thread_id": first.thread_id}}
            ).values["booking_flow"]
        )
        assert changed_flow.service_name == "Document Review"
        assert changed_flow.date_preference is None
        assert changed_flow.time_preference is None
        assert changed_flow.displayed_options == []
        assert changed_flow.selected_slot is None
        assert changed_flow.proposal is None

        turns = complete_proposal(
            service,
            factory,
            phone="+94771110003",
        )
        thread_id = turns["intent"].thread_id
        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
        flow = BookingFlowState.model_validate(snapshot.values["booking_flow"])
        assert flow.proposal is not None
        with factory() as session:
            rejected = service.respond(
                "Don't book it",
                session=session,
                thread_id=thread_id,
            )
            count = session.scalar(
                select(func.count())
                .select_from(Appointment)
                .where(
                    Appointment.booking_idempotency_key
                    == flow.proposal.idempotency_key
                )
            )
        assert rejected.response == "Okay. What would you like to change?"
        assert count == 0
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


@pytest.mark.integration
def test_pending_booking_resumes_once_after_postgres_runtime_restart() -> None:
    settings, database_url = require_booking_test_settings()
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    checkpoint.setup_test_checkpoint_database(settings)
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    seed_demo_data(
        settings=settings,
        session_factory=factory,
        today=date(2026, 8, 10),
    )
    thread_id: str | None = None
    first_resource = None
    second_resource = None
    try:
        first_resource, first_graph, first_service = postgres_booking_runtime(
            settings,
            factory,
        )
        turns = complete_proposal(
            first_service,
            factory,
            phone="+94771110004",
        )
        thread_id = turns["intent"].thread_id
        first_snapshot = first_graph.get_state(
            {"configurable": {"thread_id": thread_id}}
        )
        proposal = BookingFlowState.model_validate(
            first_snapshot.values["booking_flow"]
        ).proposal
        assert proposal is not None
        assert first_snapshot.next == ("await_booking_confirmation",)

        first_resource.close()
        second_resource, second_graph, second_service = postgres_booking_runtime(
            settings,
            factory,
        )
        second_snapshot = second_graph.get_state(
            {"configurable": {"thread_id": thread_id}}
        )
        assert second_snapshot.next == ("await_booking_confirmation",)

        with factory() as session:
            before = session.scalar(
                select(func.count())
                .select_from(Appointment)
                .where(
                    Appointment.booking_idempotency_key
                    == proposal.idempotency_key
                )
            )
            confirmed = second_service.respond(
                "confirm booking",
                session=session,
                thread_id=thread_id,
            )

        assert before == 0
        assert confirmed.response.startswith("Your appointment has been confirmed.")
        with factory() as session:
            appointments = session.scalars(
                select(Appointment).where(
                    Appointment.booking_idempotency_key
                    == proposal.idempotency_key
                )
            ).all()
        assert len(appointments) == 1
        assert appointments[0].status == "CONFIRMED"
        assert second_graph.get_state(
            {"configurable": {"thread_id": thread_id}}
        ).next == ()
    finally:
        if first_resource is not None:
            first_resource.close()
        if second_resource is not None:
            second_resource.close()
        if thread_id is not None:
            clean_checkpoint_thread(settings, thread_id)
            with factory.begin() as session:
                session.execute(
                    delete(AIConversation).where(
                        AIConversation.thread_id == thread_id
                    )
                )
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


@pytest.mark.integration
def test_one_line_compound_booking_extracts_service_date_and_time() -> None:
    settings, database_url = require_booking_test_settings()
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    seed_demo_data(
        settings=settings,
        session_factory=factory,
        today=date(2026, 8, 10),
    )
    graph, service = booking_runtime(settings, factory)
    try:
        # Single user utterance contains intent, service, date, and time.
        with factory() as session:
            turn = service.respond(
                "I want to book an Initial Consultation tomorrow morning.",
                session=session,
            )
        # The system should not ask repeatedly for service/date/time and
        # should show available appointment times.
        assert "available appointment times" in turn.response
        snapshot = graph.get_state({"configurable": {"thread_id": turn.thread_id}})
        flow = BookingFlowState.model_validate(snapshot.values["booking_flow"])
        assert flow.service_name == "Initial Consultation"
        assert flow.date_preference == date(2026, 8, 11)
        assert flow.time_preference == "morning"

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


@pytest.mark.integration
def test_compound_typo_service_absolute_date_and_daypart_in_one_turn() -> None:
    settings, database_url = require_booking_test_settings()
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    seed_demo_data(
        settings=settings,
        session_factory=factory,
        today=date(2026, 8, 10),
    )
    graph, service = booking_runtime(settings, factory)
    try:
        with factory() as session:
            turn = service.respond(
                "I want to book an initial consultatnt on 17th august morning",
                session=session,
            )

        assert "Which service" not in turn.response
        assert "What date" not in turn.response
        assert "Do you prefer morning" not in turn.response
        assert (
            "available appointment times" in turn.response
            or "no morning slots" in turn.response.casefold()
        )
        snapshot = graph.get_state({"configurable": {"thread_id": turn.thread_id}})
        flow = BookingFlowState.model_validate(snapshot.values["booking_flow"])
        assert flow.service_name == "Initial Consultation"
        assert flow.date_preference == date(2026, 8, 17)
        assert flow.time_preference == "morning"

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


@pytest.mark.integration
def test_follow_up_time_preference_requeries_and_offers_only_real_alternatives() -> None:
    settings, database_url = require_booking_test_settings()
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    seed_demo_data(
        settings=settings,
        session_factory=factory,
        today=date(2026, 8, 10),
    )
    graph, service = booking_runtime(settings, factory)
    try:
        with factory() as session:
            morning = service.respond(
                "I want to book an Initial Consultation tomorrow morning.",
                session=session,
            )
            evening = service.respond(
                "ok evening",
                session=session,
                thread_id=morning.thread_id,
            )

        assert "available appointment times" in morning.response
        assert "no evening slots" in evening.response.casefold()
        assert "available times on that date" in evening.response.casefold()
        snapshot = graph.get_state(
            {"configurable": {"thread_id": morning.thread_id}}
        )
        flow = BookingFlowState.model_validate(snapshot.values["booking_flow"])
        assert flow.service_name == "Initial Consultation"
        assert flow.date_preference == date(2026, 8, 11)
        assert flow.time_preference == "any"
        assert flow.displayed_options
        assert flow.selected_slot is None
        assert flow.proposal is None

        with factory() as session:
            any_time = service.respond(
                "any available time",
                session=session,
                thread_id=morning.thread_id,
            )
        assert "available appointment times" in any_time.response
        any_snapshot = graph.get_state(
            {"configurable": {"thread_id": morning.thread_id}}
        )
        any_flow = BookingFlowState.model_validate(
            any_snapshot.values["booking_flow"]
        )
        assert any_flow.time_preference == "any"
        assert any_flow.displayed_options
    finally:
        with factory.begin() as session:
            organisation_id = session.scalar(
                select(Organisation.id).where(
                    Organisation.slug == settings.demo_organisation_slug
                )
            )
            if organisation_id is not None:
                session.execute(
                    delete(Organisation).where(
                        Organisation.id == organisation_id
                    )
                )
        engine.dispose()


@pytest.mark.integration
def test_full_morning_names_real_afternoon_fallback_without_inventing_evening() -> None:
    settings, database_url = require_booking_test_settings()
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    seed_demo_data(
        settings=settings,
        session_factory=factory,
        today=date(2026, 8, 10),
    )
    graph, service = booking_runtime(settings, factory)
    try:
        with factory.begin() as session:
            organisation = session.scalar(
                select(Organisation).where(
                    Organisation.slug == settings.demo_organisation_slug
                )
            )
            assert organisation is not None
            initial_consultation = session.scalar(
                select(Service).where(
                    Service.organisation_id == organisation.id,
                    Service.name == "Initial Consultation",
                )
            )
            assert initial_consultation is not None
            qualified_staff = session.scalars(
                select(Staff)
                .join(StaffService, StaffService.staff_id == Staff.id)
                .where(
                    Staff.organisation_id == organisation.id,
                    StaffService.service_id == initial_consultation.id,
                )
            ).all()
            for staff in qualified_staff:
                session.add(
                    BlockedPeriod(
                        organisation_id=organisation.id,
                        staff_id=staff.id,
                        start_datetime=datetime(
                            2026,
                            8,
                            11,
                            9,
                            0,
                            tzinfo=ZoneInfo("Asia/Colombo"),
                        ),
                        end_datetime=datetime(
                            2026,
                            8,
                            11,
                            12,
                            0,
                            tzinfo=ZoneInfo("Asia/Colombo"),
                        ),
                        reason="Test morning exhaustion",
                    )
                )

        with factory() as session:
            turn = service.respond(
                "I want to book an Initial Consultation tomorrow morning.",
                session=session,
            )

        response = turn.response.casefold()
        assert "no morning slots" in response
        assert "initial consultation" in response
        assert "tuesday, 11 august 2026" in response
        assert "available times on that date" in response
        assert "evening" not in response
        snapshot = graph.get_state(
            {"configurable": {"thread_id": turn.thread_id}}
        )
        flow = BookingFlowState.model_validate(snapshot.values["booking_flow"])
        assert flow.time_preference == "any"
        assert flow.displayed_options
    finally:
        with factory.begin() as session:
            organisation_id = session.scalar(
                select(Organisation.id).where(
                    Organisation.slug == settings.demo_organisation_slug
                )
            )
            if organisation_id is not None:
                session.execute(
                    delete(Organisation).where(
                        Organisation.id == organisation_id
                    )
                )
        engine.dispose()


@pytest.mark.integration
def test_demo_phone_rejection_and_acceptance() -> None:
    settings, database_url = require_booking_test_settings()
    # enable demo phone region for this test
    # Ensure the booking flow's demo phone region is visible to runtime code
    settings = Settings(**{**settings.model_dump(), "demo_phone_region": "LK"})
    # Override the global cached settings used by get_settings() so the
    # booking conversation validator sees the demo region in this test.
    import app.core.config as _cfg
    _cfg.get_settings.cache_clear()
    _cfg.get_settings = lambda: settings
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    seed_demo_data(
        settings=settings,
        session_factory=factory,
        today=date(2026, 8, 10),
    )
    graph, service = booking_runtime(settings, factory)
    try:
        # Start a booking that reaches the phone prompt.
        with factory() as session:
            intent = service.respond("I want to book an appointment.", session=session)
            service.respond("Initial Consultation", session=session, thread_id=intent.thread_id)
            service.respond("Tomorrow", session=session, thread_id=intent.thread_id)
            service.respond("Morning", session=session, thread_id=intent.thread_id)
            service.respond("First", session=session, thread_id=intent.thread_id)
            service.respond("Demo Customer", session=session, thread_id=intent.thread_id)
            # Provide an invalid local demo phone
            invalid = service.respond("077665544332", session=session, thread_id=intent.thread_id)
            assert "doesn't look valid" in invalid.response or "valid phone number" in invalid.response
            too_long = service.respond("07756554326", session=session, thread_id=intent.thread_id)
            assert "doesn't look valid" in too_long.response or "valid phone number" in too_long.response
            # Now provide a valid local demo phone
            accepted = service.respond("0771234567", session=session, thread_id=intent.thread_id)
            assert "Please confirm these booking details" in accepted.response or "Please confirm" in accepted.response
            assert "Phone: +94771234567" in accepted.response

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


@pytest.mark.integration
def test_compound_booking_and_customer_details_are_not_reasked() -> None:
    settings, database_url = require_booking_test_settings()
    settings = Settings(**{**settings.model_dump(), "demo_phone_region": "LK"})
    import app.core.config as _cfg

    if hasattr(_cfg.get_settings, "cache_clear"):
        _cfg.get_settings.cache_clear()
    _cfg.get_settings = lambda: settings
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    seed_demo_data(
        settings=settings,
        session_factory=factory,
        today=date(2026, 8, 10),
    )
    graph, service = booking_runtime(settings, factory)
    try:
        with factory() as session:
            slots = service.respond(
                "I want Initial Consultation tomorrow afternoon",
                session=session,
            )
            selected = service.respond("1", session=session, thread_id=slots.thread_id)
            review = service.respond(
                "Kivaane 0774588691",
                session=session,
                thread_id=slots.thread_id,
            )

        assert "available appointment times" in slots.response
        assert "Which service" not in slots.response
        assert "What date" not in slots.response
        assert "morning, afternoon" not in slots.response
        assert selected.response == "What name should I use for this appointment?"
        assert "Please confirm these booking details" in review.response
        assert "Customer: Kivaane" in review.response
        assert "Phone: +94774588691" in review.response

        snapshot = graph.get_state({"configurable": {"thread_id": slots.thread_id}})
        flow = BookingFlowState.model_validate(snapshot.values["booking_flow"])
        assert flow.service_name == "Initial Consultation"
        assert flow.date_preference == date(2026, 8, 11)
        assert flow.time_preference == "afternoon"
        assert flow.customer_name == "Kivaane"
        assert flow.customer_phone == "+94774588691"
        assert flow.proposal is not None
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


@pytest.mark.integration
def test_booking_informational_interruption_preserves_slot_candidates() -> None:
    settings, database_url = require_booking_test_settings()
    settings = Settings(**{**settings.model_dump(), "demo_phone_region": "LK"})
    import app.core.config as _cfg

    if hasattr(_cfg.get_settings, "cache_clear"):
        _cfg.get_settings.cache_clear()
    _cfg.get_settings = lambda: settings
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    seed_demo_data(
        settings=settings,
        session_factory=factory,
        today=date(2026, 8, 10),
    )
    graph, service = booking_runtime(settings, factory)
    try:
        with factory() as session:
            slots = service.respond(
                "I want Initial Consultation tomorrow afternoon",
                session=session,
            )
            duration = service.respond(
                "How long is this service?",
                session=session,
                thread_id=slots.thread_id,
            )
            selected = service.respond(
                "Choose three",
                session=session,
                thread_id=slots.thread_id,
            )

            location_thread = service.respond(
                "I want Initial Consultation tomorrow afternoon",
                session=session,
            )
            location = service.respond(
                "where is this appointment?",
                session=session,
                thread_id=location_thread.thread_id,
            )
            second = service.respond(
                "second one",
                session=session,
                thread_id=location_thread.thread_id,
            )

        assert "available appointment times" in slots.response
        assert duration.response == "Initial Consultation is 60 minutes."
        assert selected.response == "What name should I use for this appointment?"
        snapshot = graph.get_state({"configurable": {"thread_id": slots.thread_id}})
        flow = BookingFlowState.model_validate(snapshot.values["booking_flow"])
        assert flow.selected_slot is not None
        assert flow.selected_slot.displayed_option_fingerprint == (
            flow.displayed_options[2].fingerprint
        )

        assert "displayed appointment options are at" in location.response
        assert second.response == "What name should I use for this appointment?"
        location_snapshot = graph.get_state(
            {"configurable": {"thread_id": location_thread.thread_id}}
        )
        location_flow = BookingFlowState.model_validate(
            location_snapshot.values["booking_flow"]
        )
        assert location_flow.selected_slot is not None
        assert location_flow.selected_slot.displayed_option_fingerprint == (
            location_flow.displayed_options[1].fingerprint
        )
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


@pytest.mark.integration
def test_booking_single_field_customer_details_ask_only_missing_field() -> None:
    settings, database_url = require_booking_test_settings()
    settings = Settings(**{**settings.model_dump(), "demo_phone_region": "LK"})
    import app.core.config as _cfg

    if hasattr(_cfg.get_settings, "cache_clear"):
        _cfg.get_settings.cache_clear()
    _cfg.get_settings = lambda: settings
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    seed_demo_data(
        settings=settings,
        session_factory=factory,
        today=date(2026, 8, 10),
    )
    graph, service = booking_runtime(settings, factory)
    try:
        with factory() as session:
            name_turns = complete_proposal(
                service,
                factory,
                phone="0774588691",
                name="Kivaane",
            )
            intent = service.respond(
                "I want Initial Consultation tomorrow afternoon",
                session=session,
            )
            service.respond("1", session=session, thread_id=intent.thread_id)
            phone_only = service.respond(
                "0774588691",
                session=session,
                thread_id=intent.thread_id,
            )

        assert name_turns["name"].response == (
            "What phone number should I use for the booking?"
        )
        assert "Please confirm these booking details" in name_turns["proposal"].response
        assert phone_only.response == "What name should I use for this appointment?"
        snapshot = graph.get_state({"configurable": {"thread_id": intent.thread_id}})
        flow = BookingFlowState.model_validate(snapshot.values["booking_flow"])
        assert flow.customer_phone == "+94774588691"
        assert flow.customer_name is None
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


@pytest.mark.integration
def test_new_booking_service_number_is_consumed_once_and_slots_start_at_one() -> None:
    settings, database_url = require_booking_test_settings()
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    seed_demo_data(
        settings=settings,
        session_factory=factory,
        today=date(2026, 8, 10),
    )
    graph, service = booking_runtime(settings, factory)
    try:
        with factory() as session:
            services = service.respond("new booking", session=session)
            service_choice = service.respond(
                "3",
                session=session,
                thread_id=services.thread_id,
            )
            date_choice = service.respond(
                "tomorrow",
                session=session,
                thread_id=services.thread_id,
            )
            slots = service.respond(
                "afternoon",
                session=session,
                thread_id=services.thread_id,
            )
            slot_choice = service.respond(
                "slot 3",
                session=session,
                thread_id=services.thread_id,
            )

        assert "1. Document Review" in services.response
        assert "3. Initial Consultation" in services.response
        assert service_choice.response == (
            "What date would you prefer for Initial Consultation?"
        )
        assert service_choice.response != "Which service would you like to book?"
        assert date_choice.response == (
            "Do you prefer morning, afternoon, evening, or any available time?"
        )
        slot_lines = [
            line
            for line in slots.response.splitlines()
            if line[:1].isdigit() and ". " in line
        ]
        assert slot_lines[0].startswith("1. ")
        assert slot_lines[1].startswith("2. ")
        assert slot_lines[2].startswith("3. ")

        snapshot = graph.get_state({"configurable": {"thread_id": services.thread_id}})
        flow = BookingFlowState.model_validate(snapshot.values["booking_flow"])
        expected_third = flow.displayed_options[2]
        assert slot_choice.response == "What name should I use for this appointment?"
        selected_snapshot = graph.get_state(
            {"configurable": {"thread_id": services.thread_id}}
        )
        selected_flow = BookingFlowState.model_validate(
            selected_snapshot.values["booking_flow"]
        )
        assert selected_flow.selected_slot is not None
        assert selected_flow.selected_slot.displayed_option_fingerprint == (
            expected_third.fingerprint
        )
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


@pytest.mark.integration
def test_slot_out_of_range_does_not_select_hidden_availability() -> None:
    settings, database_url = require_booking_test_settings()
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    seed_demo_data(
        settings=settings,
        session_factory=factory,
        today=date(2026, 8, 10),
    )
    graph, service = booking_runtime(settings, factory)
    try:
        with factory() as session:
            turn = service.respond(
                "I want Initial Consultation tomorrow afternoon",
                session=session,
            )
            bad_choice = service.respond(
                "slot 11",
                session=session,
                thread_id=turn.thread_id,
            )

        assert "available appointment times" in turn.response
        assert "Please choose one of the displayed options" in bad_choice.response
        snapshot = graph.get_state({"configurable": {"thread_id": turn.thread_id}})
        flow = BookingFlowState.model_validate(snapshot.values["booking_flow"])
        assert len(flow.displayed_options) <= 5
        assert flow.selected_slot is None
        assert flow.proposal is None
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


@pytest.mark.integration
def test_pending_booking_phone_correction_preserves_slot_and_rebuilds_review() -> None:
    settings, database_url = require_booking_test_settings()
    settings = Settings(**{**settings.model_dump(), "demo_phone_region": "LK"})
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    seed_demo_data(
        settings=settings,
        session_factory=factory,
        today=date(2026, 8, 10),
    )
    graph, service = booking_runtime(settings, factory)
    try:
        turns = complete_proposal(
            service,
            factory,
            phone="0774588691",
            name="Kivaane Demo",
        )
        with factory() as session:
            ask_phone = service.respond(
                "the phone number is wrong",
                session=session,
                thread_id=turns["intent"].thread_id,
            )
            corrected = service.respond(
                "change my phone to 0771112223",
                session=session,
                thread_id=turns["intent"].thread_id,
            )

        assert ask_phone.response == "What phone number should I use for the booking?"
        assert "Please confirm these booking details" in corrected.response
        assert "Phone: +94771112223" in corrected.response
        assert "Service: Initial Consultation" in corrected.response
        assert "Staff:" in corrected.response
        snapshot = graph.get_state(
            {"configurable": {"thread_id": turns["intent"].thread_id}}
        )
        flow = BookingFlowState.model_validate(snapshot.values["booking_flow"])
        assert flow.selected_slot is not None
        assert flow.customer_phone == "+94771112223"
        assert snapshot.values["pending_booking_proposal"] is not None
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


@pytest.mark.integration
def test_pending_booking_name_correction_preserves_slot_and_rebuilds_review() -> None:
    settings, database_url = require_booking_test_settings()
    settings = Settings(**{**settings.model_dump(), "demo_phone_region": "LK"})
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    seed_demo_data(
        settings=settings,
        session_factory=factory,
        today=date(2026, 8, 10),
    )
    graph, service = booking_runtime(settings, factory)
    try:
        turns = complete_proposal(
            service,
            factory,
            phone="0774588691",
            name="Kivaane Demo",
        )
        with factory() as session:
            corrected = service.respond(
                "use Kivaane Anton instead",
                session=session,
                thread_id=turns["intent"].thread_id,
            )

        assert "Please confirm these booking details" in corrected.response
        assert "Customer: Kivaane Anton" in corrected.response
        assert "Phone: +94774588691" in corrected.response
        snapshot = graph.get_state(
            {"configurable": {"thread_id": turns["intent"].thread_id}}
        )
        flow = BookingFlowState.model_validate(snapshot.values["booking_flow"])
        assert flow.selected_slot is not None
        assert flow.customer_name == "Kivaane Anton"
        assert snapshot.values["pending_booking_proposal"] is not None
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


@pytest.mark.integration
def test_never_mind_during_booking_clears_state_without_mutation() -> None:
    settings, database_url = require_booking_test_settings()
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    seed_demo_data(
        settings=settings,
        session_factory=factory,
        today=date(2026, 8, 10),
    )
    graph, service = booking_runtime(settings, factory)
    try:
        with factory() as session:
            initial_count = session.scalar(select(func.count()).select_from(Appointment))
            intent = service.respond("I want to book an appointment.", session=session)
            service.respond(
                "Initial Consultation",
                session=session,
                thread_id=intent.thread_id,
            )
            stopped = service.respond(
                "never mind",
                session=session,
                thread_id=intent.thread_id,
            )
            final_count = session.scalar(select(func.count()).select_from(Appointment))

        assert stopped.response == "Okay. I stopped this booking. No appointment was created."
        assert final_count == initial_count
        snapshot = graph.get_state({"configurable": {"thread_id": intent.thread_id}})
        flow = BookingFlowState.model_validate(snapshot.values["booking_flow"])
        assert flow == BookingFlowState.new_conversation()
        assert snapshot.values.get("pending_booking_proposal") is None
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


@pytest.mark.integration
def test_booking_waiting_for_date_preserves_flow_on_unrelated_questions() -> None:
    settings, database_url = require_booking_test_settings()
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    seed_demo_data(
        settings=settings,
        session_factory=factory,
        today=date(2026, 8, 10),
    )
    graph, service = booking_runtime(settings, factory)
    try:
        with factory() as session:
            intent = service.respond("I want to book an appointment.", session=session)
            service_turn = service.respond(
                "Initial Consultation",
                session=session,
                thread_id=intent.thread_id,
            )
            unrelated = service.respond(
                "who is vijay",
                session=session,
                thread_id=intent.thread_id,
            )
            about_unrelated = service.respond(
                "i want to know about vijay",
                session=session,
                thread_id=intent.thread_id,
            )
            repeated_unrelated = service.respond(
                "who is tamil nadu cm",
                session=session,
                thread_id=intent.thread_id,
            )
            malformed_date = service.respond(
                "32nd August",
                session=session,
                thread_id=intent.thread_id,
            )
            date_turn = service.respond(
                "tomorrow",
                session=session,
                thread_id=intent.thread_id,
            )

        assert service_turn.response == "What date would you prefer for Initial Consultation?"
        assert "focused on appointment-related help" in unrelated.response
        assert "Initial Consultation booking is still in progress" in unrelated.response
        assert "What date would you prefer" not in unrelated.response
        assert "focused on appointment-related help" in about_unrelated.response
        assert "Initial Consultation booking is still in progress" in about_unrelated.response
        assert "What date would you prefer" not in about_unrelated.response
        assert "focused on appointment-related help" in repeated_unrelated.response
        assert "What date would you prefer" not in repeated_unrelated.response
        assert "I couldn't understand that date" in malformed_date.response
        assert date_turn.response == (
            "Do you prefer morning, afternoon, evening, or any available time?"
        )
        snapshot = graph.get_state({"configurable": {"thread_id": intent.thread_id}})
        flow = BookingFlowState.model_validate(snapshot.values["booking_flow"])
        assert flow.active is True
        assert flow.service_name == "Initial Consultation"
        assert flow.date_preference == date(2026, 8, 11)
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


@pytest.mark.integration
def test_booking_active_field_boundaries_and_switches_remain_safe() -> None:
    settings, database_url = require_booking_test_settings()
    settings = Settings(**{**settings.model_dump(), "demo_phone_region": "LK"})
    import app.core.config as _cfg

    if hasattr(_cfg.get_settings, "cache_clear"):
        _cfg.get_settings.cache_clear()
    _cfg.get_settings = lambda: settings
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    seed_demo_data(
        settings=settings,
        session_factory=factory,
        today=date(2026, 8, 10),
    )
    graph, service = booking_runtime_with_cancellation(settings, factory)
    try:
        with factory() as session:
            intent = service.respond("I want to book an appointment.", session=session)
            service.respond("Initial Consultation", session=session, thread_id=intent.thread_id)
            service.respond("Tomorrow", session=session, thread_id=intent.thread_id)
            slots = service.respond("Morning", session=session, thread_id=intent.thread_id)
            duration = service.respond(
                "How long is this service?",
                session=session,
                thread_id=intent.thread_id,
            )
            selected = service.respond("First", session=session, thread_id=intent.thread_id)
            name_boundary = service.respond(
                "what is the capital of france",
                session=session,
                thread_id=intent.thread_id,
            )
            name_turn = service.respond(
                "Demo Customer",
                session=session,
                thread_id=intent.thread_id,
            )
            phone_boundary = service.respond(
                "who is vijay",
                session=session,
                thread_id=intent.thread_id,
            )
            proposal = service.respond(
                "0771234567",
                session=session,
                thread_id=intent.thread_id,
            )
            hitl_unrelated = service.respond(
                "who is vijay",
                session=session,
                thread_id=intent.thread_id,
            )

            switch_intent = service.respond(
                "I want to book an appointment.",
                session=session,
            )
            service.respond(
                "Initial Consultation",
                session=session,
                thread_id=switch_intent.thread_id,
            )
            switched = service.respond(
                "Actually I want to cancel my appointment",
                session=session,
                thread_id=switch_intent.thread_id,
            )

        assert "available appointment times" in slots.response
        assert duration.response == "Initial Consultation is 60 minutes."
        assert selected.response == "What name should I use for this appointment?"
        assert "focused on appointment-related help" in name_boundary.response
        assert "What name should I use" not in name_boundary.response
        assert name_turn.response == "What phone number should I use for the booking?"
        assert "focused on appointment-related help" in phone_boundary.response
        assert "phone number" not in phone_boundary.response.casefold()
        assert "Please confirm these booking details" in proposal.response
        assert "Please say 'confirm booking'" in hitl_unrelated.response
        assert switched.response == (
            "Please provide your appointment reference or the phone number used for the booking."
        )

        snapshot = graph.get_state({"configurable": {"thread_id": intent.thread_id}})
        flow = BookingFlowState.model_validate(snapshot.values["booking_flow"])
        assert flow.customer_name == "Demo Customer"
        assert flow.customer_phone == "+94771234567"
        assert flow.confirmation_state == "pending_confirmation"

        switched_snapshot = graph.get_state(
            {"configurable": {"thread_id": switch_intent.thread_id}}
        )
        switched_booking = BookingFlowState.model_validate(
            switched_snapshot.values["booking_flow"]
        )
        assert switched_booking == BookingFlowState.new_conversation()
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
