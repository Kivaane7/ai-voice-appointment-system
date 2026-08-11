"""Live PostgreSQL tests for durable LangGraph checkpoint resources."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
from types import SimpleNamespace
from uuid import uuid4

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from psycopg import connect
import pytest
from sqlalchemy import create_engine, delete, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from app.agent import checkpoint
from app.agent.booking import (
    BookingFlowState,
    BookingProposal,
    CustomerDraft,
    DisplayedSlotOption,
    SelectedSlot,
)
from app.agent.graph import INTRODUCTION, build_conversation_graph
from app.agent.runtime import create_agent_runtime
from app.core.config import Settings
from app.db.models import AIConversation, AIEvent, AIMessage
from app.db.session import get_db_session
from app.main import create_app
from app.services.agent import (
    AgentExecutionError,
    ConversationAgentService,
    ConversationNotFoundError,
)
from app.services.booking import BookingResult

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_TABLES = {
    "checkpoint_migrations",
    "checkpoints",
    "checkpoint_blobs",
    "checkpoint_writes",
}


class ContextModel:
    """Return deterministic replies from the exact model-visible messages."""

    def __init__(self) -> None:
        self.calls: list[list[object]] = []

    def invoke(self, input: object) -> object:
        messages = list(input) if isinstance(input, list) else []
        self.calls.append(messages)
        human_text = " ".join(
            str(message.content)
            for message in messages
            if isinstance(message, HumanMessage)
        )
        latest = str(messages[-1].content) if messages else ""
        if latest == "What is my name?":
            match = re.search(r"\bmy name is ([\w'-]+)", human_text, re.I)
            text = (
                f"Your name is {match.group(1)}."
                if match
                else "You have not told me your name."
            )
        elif latest == "What did I say I needed?":
            match = re.search(
                r"\bI need (?:an? )?([^.!?]+)",
                human_text,
                re.I,
            )
            text = (
                f"You said that you needed {match.group(1)}."
                if match
                else "You have not told me what you need."
            )
        else:
            text = "I noted your appointment request."
        return SimpleNamespace(text=text)


class RestartRecordingBookingExecutor:
    """Record a resumed write-boundary call after saver reconstruction."""

    def __init__(self) -> None:
        self.proposals: list[BookingProposal] = []

    def execute(self, proposal: BookingProposal) -> BookingResult:
        self.proposals.append(proposal)
        return BookingResult(
            status="SUCCESS",
            message="Your appointment is confirmed.",
            appointment_id=501,
            appointment_reference="APT-RESTART-501",
        )


def restart_booking_proposal(thread_id: str) -> BookingProposal:
    """Build one complete proposal without any process-local resources."""

    created_at = datetime(2032, 2, 3, 8, 0, tzinfo=timezone.utc)
    displayed = DisplayedSlotOption(
        ordinal=1,
        organisation_id=1,
        service_id=11,
        service_name="Initial Consultation",
        staff_id=21,
        staff_name="Asha",
        location_id=31,
        location_name="Main Office",
        start_time=datetime(2032, 2, 4, 9, 0, tzinfo=timezone.utc),
        end_time=datetime(2032, 2, 4, 9, 30, tzinfo=timezone.utc),
        duration_minutes=30,
        generated_at=created_at,
    )
    return BookingProposal(
        proposal_id=f"proposal-{thread_id}",
        thread_id=thread_id,
        organisation_id=1,
        selected_slot=SelectedSlot.from_displayed_option(displayed),
        customer_draft=CustomerDraft(name="Restart Test", phone="+94770000001"),
        created_at=created_at,
        expires_at=created_at + timedelta(minutes=20),
    )


def require_checkpoint_test_settings() -> tuple[Settings, str]:
    """Bind checkpoint verification explicitly to the protected test URL."""

    protected_url = Settings().test_database_url
    if protected_url is None:
        pytest.skip("TEST_DATABASE_URL is not configured")
    application_url = protected_url.get_secret_value()
    database_name = make_url(application_url).database or ""
    if not database_name.endswith("_test"):
        pytest.fail("TEST_DATABASE_URL must target a database ending in _test")
    settings = Settings(
        checkpoint_backend="postgres",
        checkpoint_database_url=protected_url,
        checkpoint_pool_min_size=1,
        checkpoint_pool_max_size=2,
        checkpoint_setup_on_startup=False,
        _env_file=None,
    )
    return settings, application_url


def checkpoint_config(thread_id: str) -> dict[str, dict[str, str]]:
    """Return the minimum configuration for one checkpoint thread."""

    return {"configurable": {"thread_id": thread_id}}


def checkpoint_ids(checkpointer, thread_id: str) -> list[str]:
    """Return every durable checkpoint ID for one thread."""

    return [
        item.config["configurable"]["checkpoint_id"]
        for item in checkpointer.list(checkpoint_config(thread_id))
    ]


def checkpoint_row_count(settings: Settings, thread_id: str) -> int:
    """Count only durable checkpoint rows owned by one test thread."""

    conninfo = checkpoint._test_checkpoint_database_url(settings)
    with connect(conninfo) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT COUNT(*) FROM checkpoints WHERE thread_id = %s",
                (thread_id,),
            )
            return cursor.fetchone()[0]


def clean_checkpoint_threads(settings: Settings, thread_ids: list[str]) -> None:
    """Remove only checkpoint rows created by the supplied test threads."""

    conninfo = checkpoint._test_checkpoint_database_url(settings)
    with connect(conninfo, autocommit=True) as connection:
        with connection.cursor() as cursor:
            for table_name in (
                "checkpoint_writes",
                "checkpoint_blobs",
                "checkpoints",
            ):
                cursor.execute(
                    f"DELETE FROM {table_name} WHERE thread_id = ANY(%s)",
                    (thread_ids,),
                )


def prepare_application_schema(application_url: str) -> None:
    """Apply only the existing application migration to the test database."""

    alembic_config = Config(str(PROJECT_ROOT / "alembic.ini"))
    alembic_config.attributes["database_url"] = application_url
    command.upgrade(alembic_config, "head")


@pytest.mark.integration
def test_booking_interrupt_resumes_once_after_postgres_resource_restart() -> None:
    """A fresh graph process can resume one durable customer confirmation."""

    settings, _ = require_checkpoint_test_settings()
    checkpoint.setup_test_checkpoint_database(settings)
    thread_id = f"booking-restart-{uuid4()}"
    config = checkpoint_config(thread_id)
    proposal = restart_booking_proposal(thread_id)
    flow = BookingFlowState(
        service_id=proposal.selected_slot.service_id,
        service_name=proposal.selected_slot.service_name,
        staff_id=proposal.selected_slot.staff_id,
        staff_name=proposal.selected_slot.staff_name,
        date_preference=proposal.selected_slot.start_time.date(),
        time_preference="morning",
        selected_slot=proposal.selected_slot,
        proposal=proposal,
        confirmation_state="pending_confirmation",
    )
    first_executor = RestartRecordingBookingExecutor()
    first_resource = checkpoint.create_checkpoint_resource(settings)
    try:
        first_graph = build_conversation_graph(
            ContextModel(),
            first_resource.checkpointer,
            booking_executor=first_executor,
        )
        first_output = first_graph.invoke(
            {
                "history": [],
                "user_message": "Prepare the appointment.",
                "include_introduction": False,
                "booking_flow": flow.model_dump(mode="json"),
                "pending_booking_proposal": proposal.model_dump(mode="json"),
            },
            config=config,
        )
        assert "Please confirm these booking details" in first_output["response"]
        assert first_executor.proposals == []
        assert checkpoint_row_count(settings, thread_id) > 0
    finally:
        first_resource.close()

    second_executor = RestartRecordingBookingExecutor()
    second_resource = checkpoint.create_checkpoint_resource(settings)
    try:
        second_graph = build_conversation_graph(
            ContextModel(),
            second_resource.checkpointer,
            booking_executor=second_executor,
        )
        snapshot = second_graph.get_state(config)
        assert snapshot.next == ("await_booking_confirmation",)

        output = second_graph.invoke(
            Command(
                resume={
                    "decision": "CONFIRM",
                    "proposal_id": proposal.proposal_id,
                }
            ),
            config=config,
        )

        assert output["response"] == (
            "Your appointment has been confirmed. "
            "Reference: APT-RESTART-501."
        )
        assert second_executor.proposals == [proposal]
        assert second_graph.get_state(config).next == ()
    finally:
        second_resource.close()
        clean_checkpoint_threads(settings, [thread_id])


@pytest.mark.integration
def test_controlled_setup_creates_only_expected_checkpoint_tables() -> None:
    settings, _ = require_checkpoint_test_settings()

    checkpoint.setup_test_checkpoint_database(settings)

    conninfo = checkpoint._test_checkpoint_database_url(settings)
    with connect(conninfo) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT tablename FROM pg_tables "
                "WHERE schemaname = current_schema() AND tablename = ANY(%s)",
                (list(CHECKPOINT_TABLES),),
            )
            present_tables = {row[0] for row in cursor.fetchall()}

    assert present_tables == CHECKPOINT_TABLES


@pytest.mark.integration
def test_postgres_checkpoints_survive_resource_reconstruction() -> None:
    settings, application_url = require_checkpoint_test_settings()
    checkpoint.setup_test_checkpoint_database(settings)
    prepare_application_schema(application_url)
    engine = create_engine(application_url)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    created_thread_ids: list[str] = []

    first_resource = checkpoint.create_checkpoint_resource(settings)
    first_model = ContextModel()
    first_graph = build_conversation_graph(
        first_model,
        first_resource.checkpointer,
    )
    first_service = ConversationAgentService(
        graph=first_graph,
        provider="test",
        model_name="deterministic",
    )
    try:
        with session_factory() as session:
            first = first_service.respond(
                "My name is Rowan and I need an appointment.",
                session=session,
            )
        created_thread_ids.append(first.thread_id)
        assert first.response == (
            f"{INTRODUCTION} I noted your appointment request."
        )
        first_tuple = first_resource.checkpointer.get_tuple(
            checkpoint_config(first.thread_id)
        )
        assert first_tuple is not None
        first_versions = checkpoint_ids(
            first_resource.checkpointer,
            first.thread_id,
        )
        assert first_versions
    finally:
        first_resource.close()

    second_resource = checkpoint.create_checkpoint_resource(settings)
    second_model = ContextModel()
    second_graph = build_conversation_graph(
        second_model,
        second_resource.checkpointer,
    )
    second_service = ConversationAgentService(
        graph=second_graph,
        provider="test",
        model_name="deterministic",
    )
    try:
        restored_tuple = second_resource.checkpointer.get_tuple(
            checkpoint_config(first.thread_id)
        )
        assert restored_tuple is not None
        assert restored_tuple.checkpoint["channel_values"]["user_message"] == (
            "My name is Rowan and I need an appointment."
        )

        with session_factory() as session:
            follow_up = second_service.respond(
                "What is my name?",
                session=session,
                thread_id=first.thread_id,
            )
            separate = second_service.respond(
                "What is my name?",
                session=session,
            )
        created_thread_ids.append(separate.thread_id)

        later_versions = checkpoint_ids(
            second_resource.checkpointer,
            first.thread_id,
        )
        assert len(later_versions) > len(first_versions)
        assert later_versions[0] != first_versions[0]
        assert follow_up.thread_id == first.thread_id
        assert follow_up.response == "Your name is Rowan."
        assert INTRODUCTION not in follow_up.response
        assert separate.thread_id != first.thread_id
        assert separate.response == (
            f"{INTRODUCTION} You have not told me your name."
        )

        visible_human_messages = [
            message.content
            for message in second_model.calls[0]
            if isinstance(message, HumanMessage)
        ]
        assert visible_human_messages == [
            "My name is Rowan and I need an appointment.",
            "What is my name?",
        ]

        latest_first = second_resource.checkpointer.get_tuple(
            checkpoint_config(first.thread_id)
        )
        latest_separate = second_resource.checkpointer.get_tuple(
            checkpoint_config(separate.thread_id)
        )
        assert latest_first is not None
        assert latest_separate is not None
        assert latest_first.checkpoint["channel_values"]["history"] == [
            {
                "role": "user",
                "content": "My name is Rowan and I need an appointment.",
            },
            {
                "role": "assistant",
                "content": (
                    f"{INTRODUCTION} I noted your appointment request."
                ),
            },
        ]
        assert latest_separate.checkpoint["channel_values"]["history"] == []

        unknown_thread = str(uuid4())
        with session_factory() as session:
            with pytest.raises(
                ConversationNotFoundError,
                match="thread was not found",
            ):
                second_service.respond(
                    "Continue",
                    session=session,
                    thread_id=unknown_thread,
                )
        assert second_resource.checkpointer.get_tuple(
            checkpoint_config(unknown_thread)
        ) is None
        assert checkpoint_row_count(settings, unknown_thread) == 0
    finally:
        second_resource.close()
        if created_thread_ids:
            clean_checkpoint_threads(settings, created_thread_ids)
            with session_factory.begin() as session:
                session.execute(
                    delete(AIConversation).where(
                        AIConversation.thread_id.in_(created_thread_ids)
                    )
                )
        engine.dispose()


@pytest.mark.integration
def test_fastapi_restart_resumes_durable_checkpoint_thread() -> None:
    """Resume one API conversation across two complete app lifecycles."""

    settings, application_url = require_checkpoint_test_settings()
    checkpoint.setup_test_checkpoint_database(settings)
    prepare_application_schema(application_url)
    engine = create_engine(application_url)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    created_thread_ids: list[str] = []
    lifecycle_observations: list[dict[str, object]] = []

    def build_test_application():
        observation: dict[str, object] = {}

        def checkpoint_factory(runtime_settings: Settings):
            resource = checkpoint.create_checkpoint_resource(runtime_settings)
            observation["resource"] = resource
            return resource

        def model_factory(runtime_settings: Settings):
            del runtime_settings
            model = ContextModel()
            observation["model"] = model
            return model

        def runtime_factory(runtime_settings: Settings):
            runtime = create_agent_runtime(
                runtime_settings,
                checkpoint_factory=checkpoint_factory,
                model_factory=model_factory,
            )
            observation["runtime"] = runtime
            return runtime

        application = create_app(settings, runtime_factory=runtime_factory)

        def test_db_session():
            with session_factory() as session:
                yield session

        application.dependency_overrides[get_db_session] = test_db_session
        lifecycle_observations.append(observation)
        return application, observation

    first_application, first_observation = build_test_application()
    first_thread_id: str | None = None
    separate_thread_id: str | None = None
    unknown_thread_id = str(uuid4())
    first_conversation_id: int | None = None
    first_versions: list[str] = []
    first_resource = None
    first_pool = None
    first_runtime = None
    first_graph = None
    first_model = None
    try:
        with TestClient(first_application) as client:
            first_response = client.post(
                "/agent/message",
                json={
                    "message": "My name is Kivi and I need an appointment."
                },
            )
            assert first_response.status_code == 200
            first_payload = first_response.json()
            first_thread_id = first_payload["thread_id"]
            first_conversation_id = first_payload["conversation_id"]
            created_thread_ids.append(first_thread_id)
            assert first_payload["response"] == (
                f"{INTRODUCTION} I noted your appointment request."
            )

            name_response = client.post(
                "/agent/message",
                json={
                    "message": "What is my name?",
                    "thread_id": first_thread_id,
                },
            )
            assert name_response.status_code == 200
            name_payload = name_response.json()
            assert name_payload["conversation_id"] == first_conversation_id
            assert name_payload["thread_id"] == first_thread_id
            assert name_payload["response"] == "Your name is Kivi."
            assert INTRODUCTION not in name_payload["response"]

            first_resource = first_observation["resource"]
            first_runtime = first_observation["runtime"]
            first_model = first_observation["model"]
            first_pool = first_resource.checkpointer.conn
            first_graph = first_runtime.service._graph
            first_versions = checkpoint_ids(
                first_resource.checkpointer,
                first_thread_id,
            )
            assert first_versions
            assert first_resource.checkpointer.get_tuple(
                checkpoint_config(first_thread_id)
            ) is not None

        assert first_application.state.agent_runtime is None
        assert first_resource._closed is True
        assert first_pool.closed is True

        second_application, second_observation = build_test_application()
        assert second_application is not first_application
        with TestClient(second_application) as client:
            second_resource = second_observation["resource"]
            second_runtime = second_observation["runtime"]
            second_model = second_observation["model"]
            second_pool = second_resource.checkpointer.conn
            second_graph = second_runtime.service._graph

            assert second_runtime is not first_runtime
            assert second_resource is not first_resource
            assert second_resource.checkpointer is not first_resource.checkpointer
            assert second_pool is not first_pool
            assert second_graph is not first_graph
            assert second_model is not first_model
            assert second_resource.checkpointer.get_tuple(
                checkpoint_config(first_thread_id)
            ) is not None

            need_response = client.post(
                "/agent/message",
                json={
                    "message": "What did I say I needed?",
                    "thread_id": first_thread_id,
                },
            )
            assert need_response.status_code == 200
            need_payload = need_response.json()
            assert need_payload["conversation_id"] == first_conversation_id
            assert need_payload["thread_id"] == first_thread_id
            assert need_payload["response"] == (
                "You said that you needed appointment."
            )
            assert INTRODUCTION not in need_payload["response"]

            later_versions = checkpoint_ids(
                second_resource.checkpointer,
                first_thread_id,
            )
            assert len(later_versions) > len(first_versions)
            assert later_versions[0] != first_versions[0]

            separate_response = client.post(
                "/agent/message",
                json={"message": "What is my name?"},
            )
            assert separate_response.status_code == 200
            separate_payload = separate_response.json()
            separate_thread_id = separate_payload["thread_id"]
            created_thread_ids.append(separate_thread_id)
            assert separate_payload["conversation_id"] != first_conversation_id
            assert separate_thread_id != first_thread_id
            assert separate_payload["response"] == (
                f"{INTRODUCTION} You have not told me your name."
            )

            unknown_response = client.post(
                "/agent/message",
                json={
                    "message": "Please continue.",
                    "thread_id": unknown_thread_id,
                },
            )
            assert unknown_response.status_code == 404
            assert unknown_response.json() == {
                "detail": "Conversation thread was not found."
            }
            assert second_resource.checkpointer.get_tuple(
                checkpoint_config(unknown_thread_id)
            ) is None
            assert checkpoint_row_count(settings, unknown_thread_id) == 0

            visible_human_messages = [
                message.content
                for message in second_model.calls[0]
                if isinstance(message, HumanMessage)
            ]
            assert visible_human_messages == [
                "My name is Kivi and I need an appointment.",
                "What is my name?",
                "What did I say I needed?",
            ]
            separate_human_messages = [
                message.content
                for message in second_model.calls[1]
                if isinstance(message, HumanMessage)
            ]
            assert separate_human_messages == ["What is my name?"]

        assert second_application.state.agent_runtime is None
        assert second_resource._closed is True
        assert second_pool.closed is True
        second_runtime.close()
        assert second_resource._closed is True
        assert second_pool.closed is True

        with session_factory() as session:
            conversation = session.scalar(
                select(AIConversation).where(
                    AIConversation.thread_id == first_thread_id
                )
            )
            assert conversation is not None
            assert conversation.id == first_conversation_id
            messages = session.scalars(
                select(AIMessage)
                .where(AIMessage.conversation_id == first_conversation_id)
                .order_by(AIMessage.id)
            ).all()

        assert [(message.role, message.content) for message in messages] == [
            (
                "user",
                "My name is Kivi and I need an appointment.",
            ),
            (
                "assistant",
                f"{INTRODUCTION} I noted your appointment request.",
            ),
            ("user", "What is my name?"),
            ("assistant", "Your name is Kivi."),
            ("user", "What did I say I needed?"),
            (
                "assistant",
                "You said that you needed appointment.",
            ),
        ]
        assert sum(
            message.content == "What did I say I needed?"
            for message in messages
        ) == 1
        assert sum(
            message.role == "assistant" and INTRODUCTION in message.content
            for message in messages
        ) == 1
        assert len(lifecycle_observations) == 2
    finally:
        for observation in lifecycle_observations:
            resource = observation.get("resource")
            if resource is not None:
                resource.close()
        if created_thread_ids:
            clean_checkpoint_threads(settings, created_thread_ids)
            with session_factory.begin() as session:
                session.execute(
                    delete(AIConversation).where(
                        AIConversation.thread_id.in_(created_thread_ids)
                    )
                )
        engine.dispose()


@pytest.mark.integration
def test_closed_checkpoint_pool_records_failure_without_assistant() -> None:
    settings, application_url = require_checkpoint_test_settings()
    checkpoint.setup_test_checkpoint_database(settings)
    prepare_application_schema(application_url)
    engine = create_engine(application_url)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    resource = checkpoint.create_checkpoint_resource(settings)
    graph = build_conversation_graph(ContextModel(), resource.checkpointer)
    service = ConversationAgentService(
        graph=graph,
        provider="test",
        model_name="deterministic",
    )
    thread_id: str | None = None
    try:
        with session_factory() as session:
            first = service.respond(
                "My name is Quinn and I need an appointment.",
                session=session,
            )
            thread_id = first.thread_id

        resource.close()

        with session_factory() as session:
            with pytest.raises(
                AgentExecutionError,
                match="provider request failed",
            ):
                service.respond(
                    "Please continue.",
                    session=session,
                    thread_id=thread_id,
                )

        with session_factory() as session:
            conversation = session.scalar(
                select(AIConversation).where(
                    AIConversation.thread_id == thread_id
                )
            )
            assert conversation is not None
            messages = session.scalars(
                select(AIMessage)
                .where(AIMessage.conversation_id == conversation.id)
                .order_by(AIMessage.id)
            ).all()
            events = session.scalars(
                select(AIEvent)
                .where(AIEvent.conversation_id == conversation.id)
                .order_by(AIEvent.id)
            ).all()

        assert [message.role for message in messages] == [
            "user",
            "assistant",
            "user",
        ]
        assert [event.status for event in events] == ["succeeded", "failed"]
        assert events[-1].error_message is not None
        assert "password" not in events[-1].error_message.lower()
        assert "postgresql" not in events[-1].error_message.lower()
    finally:
        resource.close()
        if thread_id is not None:
            clean_checkpoint_threads(settings, [thread_id])
            with session_factory.begin() as session:
                session.execute(
                    delete(AIConversation).where(
                        AIConversation.thread_id == thread_id
                    )
                )
        engine.dispose()
