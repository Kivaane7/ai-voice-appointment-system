"""Protected tests for deterministic HITL appointment cancellation."""

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
import pytest
from sqlalchemy import create_engine, delete, func, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from app.agent import checkpoint
from app.agent.cancellation import (
    CancellationFlowState,
    CancellationProposal,
)
from app.agent.cancellation_confirmation import decide_cancellation_with_context
from app.agent.graph import build_conversation_graph
from app.agent.runtime import AgentRuntime
from app.core.config import Settings
from app.db.models import AIConversation
from app.db.models.appointment import (
    Appointment,
    AppointmentOperation,
    AppointmentStatusHistory,
)
from app.db.models.tenancy import Organisation
from app.db.session import get_db_session
from app.main import create_app
from app.services.agent import ConversationAgentService
from app.services.booking import BookingExecutionService
from app.services.booking_conversation import BookingConversationService
from app.services.cancellation import (
    CancellationExecutionService,
    CancellationVerificationService,
)
from app.services.cancellation_conversation import CancellationConversationService
from scripts.seed_demo_appointment_data import seed_demo_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXED_NOW = datetime(2026, 8, 10, 0, 0, tzinfo=timezone.utc)
TEST_REFERENCE = "APT-76FA8C1769914BEE93B9"


class FallbackModel:
    def invoke(self, input: object) -> object:
        del input
        return SimpleNamespace(text="I can help with appointment enquiries.")


def require_cancellation_settings() -> tuple[Settings, str]:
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
            demo_organisation_slug="cancellation-test",
            demo_business_timezone="Asia/Colombo",
            checkpoint_backend="postgres",
            checkpoint_database_url=protected,
            checkpoint_setup_on_startup=False,
            _env_file=None,
        ),
        database_url,
    )


@pytest.fixture
def cancellation_database():
    settings, database_url = require_cancellation_settings()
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
    with factory.begin() as session:
        seeded = session.scalar(
            select(Appointment).where(
                Appointment.reference == "DEMO-OCCUPIED-001"
            )
        )
        assert seeded is not None
        seeded.reference = TEST_REFERENCE
    try:
        yield settings, factory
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


def verified_appointment(settings, factory):
    with factory() as session:
        verified = CancellationVerificationService(
            session,
            organisation_slug=settings.demo_organisation_slug,
            now_factory=lambda: FIXED_NOW,
        ).verify(
            appointment_reference=TEST_REFERENCE,
            normalized_phone="+94000000000",
        )
    assert verified is not None
    return verified


def cancellation_proposal(settings, factory, *, thread_id="cancel-thread"):
    return CancellationProposal(
        thread_id=thread_id,
        appointment=verified_appointment(settings, factory),
        created_at=FIXED_NOW,
        expires_at=FIXED_NOW + timedelta(minutes=15),
    )


def cancellation_runtime(settings, factory, checkpointer=None):
    graph = build_conversation_graph(
        FallbackModel(),
        checkpointer or InMemorySaver(),
        business_timezone=settings.demo_business_timezone,
        cancellation_executor=CancellationExecutionService(
            factory,
            now_factory=lambda: FIXED_NOW,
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
    )
    return graph, service


def appointment_management_runtime(settings, factory, checkpointer=None):
    graph = build_conversation_graph(
        FallbackModel(),
        checkpointer or InMemorySaver(),
        business_timezone=settings.demo_business_timezone,
        booking_executor=BookingExecutionService(
            factory,
            now_factory=lambda: FIXED_NOW,
        ),
        cancellation_executor=CancellationExecutionService(
            factory,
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
            now_factory=lambda: FIXED_NOW,
        ),
        cancellation_conversation=CancellationConversationService(
            organisation_slug=settings.demo_organisation_slug,
            now_factory=lambda: FIXED_NOW,
        ),
    )
    return graph, service


@pytest.mark.parametrize(
    "message",
    [
        "I want to cancel my appointment",
        "cancel my appointment",
        "cancel appointment",
        "I need to cancel",
        "cancel booking",
    ],
)
def test_supported_cancellation_intents_route_to_controlled_flow(
    cancellation_database,
    message,
) -> None:
    settings, factory = cancellation_database
    _, service = appointment_management_runtime(settings, factory)
    with factory() as session:
        result = service.respond(message, session=session)

    assert result.response == (
        "Please provide your appointment reference or the phone number used for the booking."
    )
    assert "not enabled yet" not in result.response


def test_cancellation_proposal_is_checkpoint_safe_and_context_bound(
    cancellation_database,
) -> None:
    settings, factory = cancellation_database
    proposal = cancellation_proposal(settings, factory)
    restored = CancellationProposal.model_validate(
        proposal.model_dump(mode="json")
    )
    flow = CancellationFlowState(
        active=True,
        appointment_reference=proposal.appointment.appointment_reference,
        normalized_phone=proposal.appointment.normalized_phone,
        verified_appointment=proposal.appointment,
        proposal=proposal,
        confirmation_state="pending_confirmation",
    )

    assert restored == proposal
    assert restored.idempotency_key == proposal.idempotency_key
    assert decide_cancellation_with_context(
        "yes",
        flow.model_dump(mode="json"),
        proposal.model_dump(mode="json"),
    ) == "CONFIRM"
    assert decide_cancellation_with_context(
        "Yes, cancel it.",
        flow.model_dump(mode="json"),
        proposal.model_dump(mode="json"),
    ) == "CONFIRM"
    assert decide_cancellation_with_context("yes", None, None) == "AMBIGUOUS"
    assert decide_cancellation_with_context(
        "maybe",
        flow.model_dump(mode="json"),
        proposal.model_dump(mode="json"),
    ) == "AMBIGUOUS"


def test_cancellation_confirmation_negation_and_mangled_confirm(
    cancellation_database,
) -> None:
    """Safe affirmative variants must confirm, negation must take priority
    over any confirm-shaped word, and background/noise text must not be
    accepted as confirmation."""

    settings, factory = cancellation_database
    proposal = cancellation_proposal(settings, factory)
    flow = CancellationFlowState(
        active=True,
        appointment_reference=proposal.appointment.appointment_reference,
        normalized_phone=proposal.appointment.normalized_phone,
        verified_appointment=proposal.appointment,
        proposal=proposal,
        confirmation_state="pending_confirmation",
    )
    flow_dump = flow.model_dump(mode="json")
    proposal_dump = proposal.model_dump(mode="json")

    for affirmative in ("yeah", "go ahead", "confirm cancellation", "confirmed", "mhm", "mm-hmm", "uh-huh"):
        assert (
            decide_cancellation_with_context(affirmative, flow_dump, proposal_dump)
            == "CONFIRM"
        )
    assert (
        decide_cancellation_with_context("don't cancel", flow_dump, proposal_dump)
        == "REJECT"
    )
    assert (
        decide_cancellation_with_context(
            "The content number is 1-800-800-800.", flow_dump, proposal_dump
        )
        == "AMBIGUOUS"
    )


@pytest.mark.parametrize(
    ("status", "make_past", "expected"),
    [
        ("CONFIRMED", False, True),
        ("PENDING", False, True),
        ("COMPLETED", False, False),
        ("CANCELLED", False, False),
        ("NO_SHOW", False, False),
        ("RESCHEDULED", False, False),
        ("CONFIRMED", True, False),
    ],
)
def test_verification_enforces_future_active_lifecycle(
    cancellation_database,
    status,
    make_past,
    expected,
) -> None:
    settings, factory = cancellation_database
    with factory.begin() as session:
        appointment = session.scalar(
            select(Appointment).where(
                Appointment.reference == TEST_REFERENCE
            )
        )
        assert appointment is not None
        appointment.status = status
        if make_past:
            appointment.start_time = FIXED_NOW - timedelta(hours=2)
            appointment.end_time = FIXED_NOW - timedelta(hours=1)

    with factory() as session:
        result = CancellationVerificationService(
            session,
            organisation_slug=settings.demo_organisation_slug,
            now_factory=lambda: FIXED_NOW,
        ).verify(
            appointment_reference=TEST_REFERENCE,
            normalized_phone="+94000000000",
        )
    assert (result is not None) is expected


def test_verification_reuses_phone_normalization_and_is_tenant_safe(
    cancellation_database,
) -> None:
    settings, factory = cancellation_database
    conversation = CancellationConversationService(
        organisation_slug=settings.demo_organisation_slug,
        now_factory=lambda: FIXED_NOW,
    )
    with factory() as session:
        intent = conversation.process(
            session=session,
            thread_id="verify-thread",
            user_message=f"Cancel appointment {TEST_REFERENCE}",
            current_state=None,
        )
        assert intent is not None
        verified = conversation.process(
            session=session,
            thread_id="verify-thread",
            user_message="+94 000-000-000",
            current_state=intent.cancellation_flow,
        )
        cross_tenant = CancellationVerificationService(
            session,
            organisation_slug="another-tenant",
            now_factory=lambda: FIXED_NOW,
        ).verify(
            appointment_reference=TEST_REFERENCE,
            normalized_phone="+94000000000",
        )

    assert verified is not None
    assert verified.pending_proposal is not None
    assert verified.cancellation_flow.appointment_reference == TEST_REFERENCE
    assert verified.cancellation_flow.normalized_phone == "+94000000000"
    assert cross_tenant is None


@pytest.mark.parametrize(
    ("reference", "phone"),
    [
        ("APT-NOTREAL9999", "+94000000000"),
        (TEST_REFERENCE, "+94999999999"),
    ],
)
def test_failed_verification_is_neutral_and_leaks_no_details(
    cancellation_database,
    reference,
    phone,
) -> None:
    settings, factory = cancellation_database
    conversation = CancellationConversationService(
        organisation_slug=settings.demo_organisation_slug,
        now_factory=lambda: FIXED_NOW,
    )
    with factory() as session:
        result = conversation.process(
            session=session,
            thread_id="safe-failure",
            user_message=f"Cancel appointment {reference} using {phone}",
            current_state=None,
        )
    assert result is not None
    assert result.response.startswith(
        "I couldn't verify an active appointment using those details."
    )
    for private_detail in (
        "Demo Customer",
        "Initial Consultation",
        "Nimal Fernando",
        "Main Demo Office",
        "15:00",
    ):
        assert private_detail not in result.response


def test_execution_cancels_once_with_one_history_and_operation(
    cancellation_database,
) -> None:
    settings, factory = cancellation_database
    proposal = cancellation_proposal(settings, factory)
    executor = CancellationExecutionService(
        factory,
        now_factory=lambda: FIXED_NOW,
    )

    first = executor.execute(proposal)
    duplicate = executor.execute(proposal)

    assert first.status == "SUCCESS"
    assert duplicate.status == "ALREADY_EXECUTED"
    with factory() as session:
        appointment = session.get(Appointment, proposal.appointment.appointment_id)
        histories = session.scalars(
            select(AppointmentStatusHistory).where(
                AppointmentStatusHistory.appointment_id == appointment.id,
                AppointmentStatusHistory.status == "CANCELLED",
            )
        ).all()
        operations = session.scalars(
            select(AppointmentOperation).where(
                AppointmentOperation.appointment_id == appointment.id,
                AppointmentOperation.operation_type == "CANCEL",
            )
        ).all()
    assert appointment.status == "CANCELLED"
    assert len(histories) == 1
    assert len(operations) == 1
    assert operations[0].status == "SUCCEEDED"


def test_hitl_keeps_db_unchanged_until_yes_and_yes_cannot_repeat_write(
    cancellation_database,
) -> None:
    settings, factory = cancellation_database
    graph, service = cancellation_runtime(settings, factory)
    with factory() as session:
        intent = service.respond("I want to cancel my appointment.", session=session)
        reference = service.respond(
                TEST_REFERENCE,
            session=session,
            thread_id=intent.thread_id,
        )
        proposal = service.respond(
            "+94000000000",
            session=session,
            thread_id=intent.thread_id,
        )
    assert intent.response == (
        "Please provide your appointment reference or the phone number used for the booking."
    )
    assert reference.response == "What phone number was used for the appointment?"
    assert "Please confirm this appointment cancellation" in proposal.response
    assert "Initial Consultation" in proposal.response
    with factory() as session:
        before = session.scalar(
            select(Appointment.status).where(
                Appointment.reference == TEST_REFERENCE
            )
        )
        ambiguous = service.respond(
            "maybe",
            session=session,
            thread_id=intent.thread_id,
        )
        still_before = session.scalar(
            select(Appointment.status).where(
                Appointment.reference == TEST_REFERENCE
            )
        )
        confirmed = service.respond(
            "yes",
            session=session,
            thread_id=intent.thread_id,
        )
        repeated = service.respond(
            "yes",
            session=session,
            thread_id=intent.thread_id,
        )
    assert before == still_before == "CONFIRMED"
    assert "Please say 'yes'" in ambiguous.response
    assert confirmed.response.startswith("Your appointment has been cancelled.")
    assert "cancelled" not in repeated.response.casefold()
    snapshot = graph.get_state(
        {"configurable": {"thread_id": intent.thread_id}}
    )
    assert snapshot.next == ()
    with factory() as session:
        assert session.scalar(
            select(func.count())
            .select_from(AppointmentOperation)
            .where(AppointmentOperation.operation_type == "CANCEL")
        ) == 1
        assert session.scalar(
            select(func.count())
            .select_from(AppointmentStatusHistory)
            .join(Appointment, Appointment.id == AppointmentStatusHistory.appointment_id)
            .where(
                Appointment.reference == TEST_REFERENCE,
                AppointmentStatusHistory.status == "CANCELLED",
            )
        ) == 1


def test_cancellation_accepts_reference_with_trailing_punctuation(
    cancellation_database,
) -> None:
    settings, factory = cancellation_database
    _, service = cancellation_runtime(settings, factory)
    with factory() as session:
        intent = service.respond("I want to cancel my appointment.", session=session)
        reference = service.respond(
            f"Reference: {TEST_REFERENCE}.",
            session=session,
            thread_id=intent.thread_id,
        )
        proposal = service.respond(
            "+94 000-000-000",
            session=session,
            thread_id=intent.thread_id,
        )

    assert intent.response == (
        "Please provide your appointment reference or the phone number used for the booking."
    )
    assert reference.response == "What phone number was used for the appointment?"
    assert "Please confirm this appointment cancellation" in proposal.response
    assert TEST_REFERENCE in proposal.response


def test_phone_first_unique_cancellation_and_yes_this_one(
    cancellation_database,
) -> None:
    settings, factory = cancellation_database
    graph, service = cancellation_runtime(settings, factory)
    with factory() as session:
        intent = service.respond("I want to cancel my appointment.", session=session)
        proposal = service.respond(
            "+94 000-000-000",
            session=session,
            thread_id=intent.thread_id,
        )
        confirmed = service.respond(
            "yes this one",
            session=session,
            thread_id=intent.thread_id,
        )
        repeated = service.respond(
            "is it cancelled?",
            session=session,
            thread_id=intent.thread_id,
        )

    assert intent.response == (
        "Please provide your appointment reference or the phone number used for the booking."
    )
    assert "Please confirm this appointment cancellation" in proposal.response
    assert TEST_REFERENCE in proposal.response
    assert confirmed.response.startswith("Your appointment has been cancelled.")
    assert repeated.response == f"Yes. Appointment {TEST_REFERENCE} is cancelled."
    snapshot = graph.get_state({"configurable": {"thread_id": intent.thread_id}})
    assert snapshot.next == ()
    with factory() as session:
        assert session.scalar(
            select(func.count())
            .select_from(AppointmentOperation)
            .where(AppointmentOperation.operation_type == "CANCEL")
        ) == 1


def test_cancellation_phone_fragments_accumulate_across_turns(
    cancellation_database,
) -> None:
    """Real human evidence: saying a phone number in pieces during
    cancellation ("077" ... "123" ... "1234") repeatedly re-asked for the
    phone number instead of accumulating - only typing the whole number at
    once worked. This must accumulate the same way booking does."""

    settings, factory = cancellation_database
    graph, service = cancellation_runtime(settings, factory)
    with factory() as session:
        intent = service.respond("I want to cancel my appointment.", session=session)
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
        assert "Please confirm this appointment cancellation" in second.response
        assert TEST_REFERENCE in second.response


def test_phone_first_multiple_cancellation_disambiguates(
    cancellation_database,
) -> None:
    settings, factory = cancellation_database
    with factory.begin() as session:
        source = session.scalar(
            select(Appointment).where(Appointment.reference == TEST_REFERENCE)
        )
        assert source is not None
        session.add(
            Appointment(
                organisation_id=source.organisation_id,
                customer_id=source.customer_id,
                service_id=source.service_id,
                staff_id=source.staff_id,
                location_id=source.location_id,
                reference="APT-MULTICANCEL0001",
                start_time=source.start_time + timedelta(days=1),
                end_time=source.end_time + timedelta(days=1),
                status="CONFIRMED",
            )
        )

    _, service = cancellation_runtime(settings, factory)
    with factory() as session:
        intent = service.respond("I want to cancel my appointment.", session=session)
        candidates = service.respond(
            "+94 000-000-000",
            session=session,
            thread_id=intent.thread_id,
        )
        proposal = service.respond(
            "1",
            session=session,
            thread_id=intent.thread_id,
        )

    assert "more than one eligible appointment" in candidates.response
    assert "1." in candidates.response
    assert "2." in candidates.response
    assert "Please confirm this appointment cancellation" in proposal.response


def test_view_appointments_phone_input_does_not_route_to_slot_resolver(
    cancellation_database,
) -> None:
    settings, factory = cancellation_database
    _, service = appointment_management_runtime(settings, factory)

    with factory() as session:
        booking = service.respond(
            "I want to book an appointment.",
            session=session,
        )
        service.respond(
            "Initial Consultation",
            session=session,
            thread_id=booking.thread_id,
        )
        service.respond(
            "Tomorrow",
            session=session,
            thread_id=booking.thread_id,
        )
        service.respond(
            "Morning",
            session=session,
            thread_id=booking.thread_id,
        )
        lookup = service.respond(
            "I want to view my appointments.",
            session=session,
            thread_id=booking.thread_id,
        )
        viewed = service.respond(
            "+94 000-000-000",
            session=session,
            thread_id=booking.thread_id,
        )

    assert lookup.response == "What phone number was used for the appointment?"
    assert "current displayed availability list" not in viewed.response
    assert "I found this future active appointment" in viewed.response
    assert TEST_REFERENCE in viewed.response
    assert "Initial Consultation" in viewed.response


def test_view_appointments_typo_is_not_routed_to_intro_or_booking(
    cancellation_database,
) -> None:
    settings, factory = cancellation_database
    _, service = appointment_management_runtime(settings, factory)

    with factory() as session:
        lookup = service.respond(
            "show my appoinments",
            session=session,
        )
        viewed = service.respond(
            "+94 000-000-000",
            session=session,
            thread_id=lookup.thread_id,
        )

    assert lookup.response == "What phone number was used for the appointment?"
    assert "Which service would you like to book?" not in lookup.response
    assert "Hello" not in lookup.response
    assert "I found this future active appointment" in viewed.response
    assert TEST_REFERENCE in viewed.response


def test_wrong_phone_after_known_reference_preserves_reference_and_reasks_phone(
    cancellation_database,
) -> None:
    settings, factory = cancellation_database
    _, service = cancellation_runtime(settings, factory)

    with factory() as session:
        start = service.respond(
            f"Cancel appointment {TEST_REFERENCE}",
            session=session,
        )
        wrong_phone = service.respond(
            "+94 999-999-999",
            session=session,
            thread_id=start.thread_id,
        )
        correct_phone = service.respond(
            "+94 000-000-000",
            session=session,
            thread_id=start.thread_id,
        )

    assert start.response == "What phone number was used for the appointment?"
    assert wrong_phone.response == (
        "I couldn't verify that phone number for this appointment. "
        "Please enter the phone number used for the booking."
    )
    assert "appointment reference and phone number again" not in wrong_phone.response
    assert "Please confirm this appointment cancellation" in correct_phone.response
    assert TEST_REFERENCE in correct_phone.response


def test_cancellation_phone_input_does_not_route_to_stale_slot_resolver(
    cancellation_database,
) -> None:
    settings, factory = cancellation_database
    _, service = appointment_management_runtime(settings, factory)

    with factory() as session:
        booking = service.respond(
            "I want to book an appointment.",
            session=session,
        )
        service.respond(
            "Initial Consultation",
            session=session,
            thread_id=booking.thread_id,
        )
        service.respond(
            "Tomorrow",
            session=session,
            thread_id=booking.thread_id,
        )
        service.respond(
            "Morning",
            session=session,
            thread_id=booking.thread_id,
        )
        cancel = service.respond(
            "I want to cancel my appointment.",
            session=session,
            thread_id=booking.thread_id,
        )
        proposal = service.respond(
            "+94 000-000-000",
            session=session,
            thread_id=booking.thread_id,
        )

    assert cancel.response == (
        "Please provide your appointment reference or the phone number used for the booking."
    )
    assert "current displayed availability list" not in proposal.response
    assert "Please confirm this appointment cancellation" in proposal.response
    assert TEST_REFERENCE in proposal.response


def test_no_rejects_cancellation_without_write(cancellation_database) -> None:
    settings, factory = cancellation_database
    _, service = cancellation_runtime(settings, factory)
    with factory() as session:
        first = service.respond(
            f"Cancel appointment {TEST_REFERENCE}",
            session=session,
        )
        proposal = service.respond(
            "+94000000000",
            session=session,
            thread_id=first.thread_id,
        )
        rejected = service.respond(
            "no thanks",
            session=session,
            thread_id=first.thread_id,
        )
    assert "confirm" in proposal.response.casefold()
    assert rejected.response == "Okay, I won't cancel the appointment."
    with factory() as session:
        assert session.scalar(
            select(Appointment.status).where(
                Appointment.reference == TEST_REFERENCE
            )
        ) == "CONFIRMED"
        assert session.scalar(
            select(func.count()).select_from(AppointmentOperation)
        ) == 0


def test_postgres_checkpoint_restart_resumes_pending_cancellation_once(
    cancellation_database,
) -> None:
    settings, factory = cancellation_database
    checkpoint.setup_test_checkpoint_database(settings)
    first_resource = checkpoint.create_checkpoint_resource(settings)
    second_resource = None
    thread_id = None
    try:
        _, first_service = cancellation_runtime(
            settings,
            factory,
            first_resource.checkpointer,
        )

        def test_session():
            with factory() as session:
                yield session

        first_app = create_app(
            settings,
            runtime_factory=lambda _: AgentRuntime(
                service=first_service,
                checkpoint_resource=first_resource,
            ),
        )
        first_app.dependency_overrides[get_db_session] = test_session
        with TestClient(first_app) as client:
            first = client.post(
                "/agent/message",
                json={"message": f"Cancel appointment {TEST_REFERENCE}"},
            )
            assert first.status_code == 200
            thread_id = first.json()["thread_id"]
            pending = client.post(
                "/agent/message",
                json={"message": "+94000000000", "thread_id": thread_id},
            )
            assert pending.status_code == 200
            assert "confirm this appointment cancellation" in pending.json()[
                "response"
            ]

        second_resource = checkpoint.create_checkpoint_resource(settings)
        _, second_service = cancellation_runtime(
            settings,
            factory,
            second_resource.checkpointer,
        )
        second_app = create_app(
            settings,
            runtime_factory=lambda _: AgentRuntime(
                service=second_service,
                checkpoint_resource=second_resource,
            ),
        )
        second_app.dependency_overrides[get_db_session] = test_session
        with TestClient(second_app) as client:
            confirmed = client.post(
                "/agent/message",
                json={"message": "yes", "thread_id": thread_id},
            )
            assert confirmed.status_code == 200
            assert confirmed.json()["response"].startswith(
                "Your appointment has been cancelled."
            )
        with factory() as session:
            assert session.scalar(
                select(func.count())
                .select_from(AppointmentOperation)
                .where(AppointmentOperation.operation_type == "CANCEL")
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
                    delete(AIConversation).where(
                        AIConversation.thread_id == thread_id
                    )
                )


def test_no_unrestricted_cancellation_tool_is_registered() -> None:
    from app.agent.tools import create_readonly_receptionist_tools

    source_names = {
        tool.name
        for tool in create_readonly_receptionist_tools(
            session_factory=SimpleNamespace(),
            organisation_slug="unused",
        )
    }
    assert "cancel_appointment" not in source_names
