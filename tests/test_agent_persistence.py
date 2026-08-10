"""Live PostgreSQL persistence tests for stateful mocked agent turns."""

from pathlib import Path
import re
from types import SimpleNamespace
from uuid import uuid4

from alembic import command
from alembic.config import Config
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from app.agent.graph import INTRODUCTION, build_conversation_graph
from app.core.config import Settings
from app.db.models import AIConversation, AIEvent, AIMessage
from app.services.agent import (
    AgentExecutionError,
    ConversationAgentService,
    ConversationNotFoundError,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RecordingGraph:
    """Recall arbitrary test facts while retaining supplied graph states."""

    def __init__(self) -> None:
        self.calls: list[object] = []
        self.configs: list[object | None] = []

    def invoke(
        self,
        input: object,
        config: object | None = None,
    ) -> dict[str, object]:
        self.calls.append(input)
        self.configs.append(config)
        state = input if isinstance(input, dict) else {}
        history = state.get("history", [])
        user_messages = [
            message["content"]
            for message in history
            if isinstance(message, dict) and message.get("role") == "user"
        ]
        user_text = " ".join(user_messages)
        current_message = state.get("user_message")

        if current_message == "What is my name?":
            name_match = re.search(r"\bmy name is ([\w'-]+)", user_text, re.I)
            if name_match is None:
                response = "You have not told me your name."
                if state.get("include_introduction"):
                    response = f"{INTRODUCTION} {response}"
                return {"response": response}
            return {"response": f"Your name is {name_match.group(1)}."}
        if current_message == "What did I say I needed?":
            need_match = re.search(r"\bI need (?:an? )?([^.!?]+)", user_text, re.I)
            if need_match is None:
                return {"response": "You have not told me what you need."}
            return {"response": f"You said you needed {need_match.group(1)}."}
        if state.get("include_introduction"):
            return {
                "response": (
                    f"{INTRODUCTION} I have noted your name and appointment need."
                )
            }
        return {"response": "I can help with your appointment request."}


class FailingGraph:
    """Raise a provider-like error for persistence failure-path coverage."""

    def invoke(
        self,
        input: object,
        config: object | None = None,
    ) -> dict[str, object]:
        del input, config
        raise RuntimeError("provider unavailable")


class PendingConfirmationGraph:
    """Expose one pending interrupt to exercise service resume policy."""

    def __init__(self) -> None:
        self.calls: list[object] = []
        self.configs: list[object | None] = []

    def get_state(self, config: object) -> object:
        del config
        return SimpleNamespace(
            values={
                "pending_booking_proposal": {
                    "proposal_id": "proposal-service-test"
                }
            },
            tasks=(SimpleNamespace(interrupts=(object(),)),),
        )

    def invoke(
        self,
        input: object,
        config: object | None = None,
    ) -> dict[str, object]:
        self.calls.append(input)
        self.configs.append(config)
        return {
            "response": (
                "Your appointment has been confirmed. Reference: APT-TEST-1."
            ),
            "booking_events": [
                {
                    "event_type": "booking_confirmation_approved",
                    "status": "succeeded",
                },
                {
                    "event_type": "booking_execution_succeeded",
                    "status": "succeeded",
                },
            ],
        }


class ContextRecordingModel:
    """Deterministic model that records the exact model-visible messages."""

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
            name_match = re.search(r"\bmy name is ([\w'-]+)", human_text, re.I)
            response = (
                f"Your name is {name_match.group(1)}."
                if name_match
                else "You have not told me your name."
            )
        elif latest == "What did I say I needed?":
            need_match = re.search(
                r"\bI need (?:an? )?([^.!?]+)",
                human_text,
                re.I,
            )
            response = (
                f"You said you needed {need_match.group(1)}."
                if need_match
                else "You have not told me what you need."
            )
        else:
            response = "I have noted your name and appointment need."
        return SimpleNamespace(text=response)


def require_test_database_url() -> str:
    """Return only the dedicated integration database URL."""

    protected_url = Settings().test_database_url
    if protected_url is None:
        pytest.skip("TEST_DATABASE_URL is not configured")
    database_url = protected_url.get_secret_value()
    database_name = make_url(database_url).database or ""
    if not database_name.endswith("_test"):
        pytest.fail("TEST_DATABASE_URL must target a database ending in _test")
    return database_url


@pytest.mark.integration
def test_pending_confirmation_requires_explicit_service_authorization() -> None:
    """Ambiguous text is persisted but cannot resume the write boundary."""

    database_url = require_test_database_url()
    alembic_config = Config(str(PROJECT_ROOT / "alembic.ini"))
    alembic_config.attributes["database_url"] = database_url
    engine = create_engine(database_url)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    graph = PendingConfirmationGraph()

    command.upgrade(alembic_config, "head")
    try:
        with session_factory() as session:
            service = ConversationAgentService(
                graph=graph,
                provider="gemini",
                model_name="gemini-3.5-flash-lite",
            )
            ambiguous = service.respond("okay", session=session)
            confirmed = service.respond(
                "confirm booking",
                session=session,
                thread_id=ambiguous.thread_id,
            )

        assert graph.calls and len(graph.calls) == 1
        assert isinstance(graph.calls[0], Command)
        assert ambiguous.response == (
            "Please say 'confirm booking' if you would like me to create this "
            "appointment, or tell me what you would like to change."
        )
        assert confirmed.response.endswith("Reference: APT-TEST-1.")

        with session_factory() as session:
            messages = session.scalars(
                select(AIMessage)
                .where(AIMessage.conversation_id == ambiguous.conversation_id)
                .order_by(AIMessage.id)
            ).all()
            events = session.scalars(
                select(AIEvent)
                .where(AIEvent.conversation_id == ambiguous.conversation_id)
                .order_by(AIEvent.id)
            ).all()

        assert [(message.role, message.content) for message in messages] == [
            ("user", "okay"),
            ("assistant", ambiguous.response),
            ("user", "confirm booking"),
            ("assistant", confirmed.response),
        ]
        assert [event.event_type for event in events] == [
            "booking_confirmation_resume",
            "booking_confirmation_resume",
            "booking_confirmation_approved",
            "booking_execution_succeeded",
        ]
        assert all(event.error_message is None for event in events)
    finally:
        command.downgrade(alembic_config, "base")
        engine.dispose()


@pytest.mark.integration
def test_stateful_service_reuses_conversation_and_isolates_threads() -> None:
    database_url = require_test_database_url()
    alembic_config = Config(str(PROJECT_ROOT / "alembic.ini"))
    alembic_config.attributes["database_url"] = database_url
    engine = create_engine(database_url)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    graph = RecordingGraph()

    command.upgrade(alembic_config, "head")
    try:
        with session_factory() as session:
            service = ConversationAgentService(
                graph=graph,
                provider="gemini",
                model_name="gemini-3.5-flash-lite",
            )
            before_unknown = session.scalar(
                select(func.count()).select_from(AIConversation)
            )
            before_unknown_graph_calls = len(graph.calls)
            with pytest.raises(
                ConversationNotFoundError,
                match="thread was not found",
            ):
                service.respond(
                    "Continue",
                    session=session,
                    thread_id=str(uuid4()),
                )
            after_unknown = session.scalar(
                select(func.count()).select_from(AIConversation)
            )
            assert after_unknown == before_unknown
            assert len(graph.calls) == before_unknown_graph_calls
            assert graph.configs == []

            first = service.respond(
                "My name is Asha and I need a consultation.",
                session=session,
            )
            name_follow_up = service.respond(
                "What is my name?",
                session=session,
                thread_id=first.thread_id,
            )
            need_follow_up = service.respond(
                "What did I say I needed?",
                session=session,
                thread_id=first.thread_id,
            )
            separate = service.respond("What is my name?", session=session)

        assert name_follow_up.conversation_id == first.conversation_id
        assert name_follow_up.thread_id == first.thread_id
        assert name_follow_up.response == "Your name is Asha."
        assert need_follow_up.conversation_id == first.conversation_id
        assert need_follow_up.thread_id == first.thread_id
        assert need_follow_up.response == "You said you needed consultation."
        assert separate.conversation_id != first.conversation_id
        assert separate.thread_id != first.thread_id
        assert separate.response == f"{INTRODUCTION} You have not told me your name."
        assert graph.calls == [
            {
                "history": [],
                "user_message": "My name is Asha and I need a consultation.",
                "include_introduction": True,
            },
            {
                "history": [
                    {
                        "role": "user",
                        "content": "My name is Asha and I need a consultation.",
                    },
                    {
                        "role": "assistant",
                        "content": (
                            f"{INTRODUCTION} I have noted your name and "
                            "appointment need."
                        ),
                    },
                ],
                "user_message": "What is my name?",
                "include_introduction": False,
            },
            {
                "history": [
                    {
                        "role": "user",
                        "content": "My name is Asha and I need a consultation.",
                    },
                    {
                        "role": "assistant",
                        "content": (
                            f"{INTRODUCTION} I have noted your name and "
                            "appointment need."
                        ),
                    },
                    {"role": "user", "content": "What is my name?"},
                    {"role": "assistant", "content": "Your name is Asha."},
                ],
                "user_message": "What did I say I needed?",
                "include_introduction": False,
            },
            {
                "history": [],
                "user_message": "What is my name?",
                "include_introduction": True,
            },
        ]
        assert graph.configs == [
            {"configurable": {"thread_id": first.thread_id}},
            {"configurable": {"thread_id": first.thread_id}},
            {"configurable": {"thread_id": first.thread_id}},
            {"configurable": {"thread_id": separate.thread_id}},
        ]

        with session_factory() as session:
            conversation = session.get(AIConversation, first.conversation_id)
            messages = session.scalars(
                select(AIMessage)
                .where(AIMessage.conversation_id == first.conversation_id)
                .order_by(AIMessage.id)
            ).all()
            events = session.scalars(
                select(AIEvent)
                .where(AIEvent.conversation_id == first.conversation_id)
                .order_by(AIEvent.id)
            ).all()

            assert conversation is not None
            assert conversation.status == "completed"
            assert [(message.role, message.content) for message in messages] == [
                ("user", "My name is Asha and I need a consultation."),
                (
                    "assistant",
                    f"{INTRODUCTION} I have noted your name and appointment need.",
                ),
                ("user", "What is my name?"),
                ("assistant", "Your name is Asha."),
                ("user", "What did I say I needed?"),
                ("assistant", "You said you needed consultation."),
            ]
            assert [event.status for event in events] == [
                "succeeded",
                "succeeded",
                "succeeded",
            ]
            assert all(event.node_name == "respond_with_history" for event in events)
    finally:
        command.downgrade(alembic_config, "base")
        engine.dispose()


@pytest.mark.integration
def test_in_memory_checkpoints_use_application_thread_uuid() -> None:
    database_url = require_test_database_url()
    alembic_config = Config(str(PROJECT_ROOT / "alembic.ini"))
    alembic_config.attributes["database_url"] = database_url
    engine = create_engine(database_url)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    checkpointer = InMemorySaver()
    model = ContextRecordingModel()
    graph = build_conversation_graph(model, checkpointer)

    command.upgrade(alembic_config, "head")
    try:
        with session_factory() as session:
            service = ConversationAgentService(
                graph=graph,
                provider="gemini",
                model_name="gemini-3.5-flash-lite",
            )
            unknown_thread = str(uuid4())
            unknown_config = {"configurable": {"thread_id": unknown_thread}}
            with pytest.raises(ConversationNotFoundError):
                service.respond(
                    "Continue",
                    session=session,
                    thread_id=unknown_thread,
                )
            assert checkpointer.get_tuple(unknown_config) is None

            first = service.respond(
                "My name is Kivi and I need an appointment.",
                session=session,
            )
            name_follow_up = service.respond(
                "What is my name?",
                session=session,
                thread_id=first.thread_id,
            )
            need_follow_up = service.respond(
                "What did I say I needed?",
                session=session,
                thread_id=first.thread_id,
            )
            separate = service.respond("What is my name?", session=session)

        first_config = {"configurable": {"thread_id": first.thread_id}}
        separate_config = {"configurable": {"thread_id": separate.thread_id}}
        assert checkpointer.get_tuple(first_config) is not None
        assert checkpointer.get_tuple(separate_config) is not None
        assert first.thread_id == name_follow_up.thread_id
        assert first.thread_id == need_follow_up.thread_id
        assert first.thread_id != separate.thread_id
        assert name_follow_up.response == "Your name is Kivi."
        assert need_follow_up.response == "You said you needed appointment."
        assert separate.response == (
            f"{INTRODUCTION} You have not told me your name."
        )

        first_call_humans = [
            message.content
            for message in model.calls[0]
            if isinstance(message, HumanMessage)
        ]
        name_call_humans = [
            message.content
            for message in model.calls[1]
            if isinstance(message, HumanMessage)
        ]
        need_call_humans = [
            message.content
            for message in model.calls[2]
            if isinstance(message, HumanMessage)
        ]
        separate_call_humans = [
            message.content
            for message in model.calls[3]
            if isinstance(message, HumanMessage)
        ]
        assert first_call_humans == [
            "My name is Kivi and I need an appointment."
        ]
        assert name_call_humans == [
            "My name is Kivi and I need an appointment.",
            "What is my name?",
        ]
        assert need_call_humans == [
            "My name is Kivi and I need an appointment.",
            "What is my name?",
            "What did I say I needed?",
        ]
        assert separate_call_humans == ["What is my name?"]
    finally:
        command.downgrade(alembic_config, "base")
        engine.dispose()


@pytest.mark.integration
def test_existing_conversation_records_provider_failure_safely() -> None:
    database_url = require_test_database_url()
    alembic_config = Config(str(PROJECT_ROOT / "alembic.ini"))
    alembic_config.attributes["database_url"] = database_url
    engine = create_engine(database_url)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)

    command.upgrade(alembic_config, "head")
    try:
        with session_factory() as session:
            first = ConversationAgentService(
                graph=RecordingGraph(),
                provider="gemini",
                model_name="gemini-3.5-flash-lite",
            ).respond("My name is Kivi.", session=session)

            with pytest.raises(AgentExecutionError, match="provider request failed"):
                ConversationAgentService(
                    graph=FailingGraph(),
                    provider="gemini",
                    model_name="gemini-3.5-flash-lite",
                ).respond(
                    "Please continue.",
                    session=session,
                    thread_id=first.thread_id,
                )

        with session_factory() as session:
            conversation = session.get(AIConversation, first.conversation_id)
            messages = session.scalars(
                select(AIMessage)
                .where(AIMessage.conversation_id == first.conversation_id)
                .order_by(AIMessage.id)
            ).all()
            events = session.scalars(
                select(AIEvent)
                .where(AIEvent.conversation_id == first.conversation_id)
                .order_by(AIEvent.id)
            ).all()

            assert conversation is not None
            assert conversation.status == "failed"
            assert [message.role for message in messages] == [
                "user",
                "assistant",
                "user",
            ]
            assert [event.status for event in events] == ["succeeded", "failed"]
            assert events[-1].error_message == "Agent execution failed: RuntimeError"
    finally:
        command.downgrade(alembic_config, "base")
        engine.dispose()
