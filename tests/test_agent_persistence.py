"""Live PostgreSQL persistence test for one mocked agent turn."""

from pathlib import Path

from alembic import command
from alembic.config import Config
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from app.core.config import Settings
from app.db.models import AIConversation, AIEvent, AIMessage
from app.services.agent import SingleTurnAgentService

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FakeGraph:
    """Avoid a live provider request while exercising real persistence."""

    def invoke(self, input: object) -> dict[str, object]:
        assert input == {"user_message": "Hello"}
        return {
            "response": "Hello, I'm the AI appointment assistant. I can help."
        }


@pytest.mark.integration
def test_single_turn_service_persists_ai_records() -> None:
    protected_url = Settings().test_database_url
    if protected_url is None:
        pytest.skip("TEST_DATABASE_URL is not configured")
    database_url = protected_url.get_secret_value()

    database_name = make_url(database_url).database or ""
    if not database_name.endswith("_test"):
        pytest.fail("TEST_DATABASE_URL must target a database ending in _test")

    alembic_config = Config(str(PROJECT_ROOT / "alembic.ini"))
    alembic_config.attributes["database_url"] = database_url
    engine = create_engine(database_url)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)

    command.upgrade(alembic_config, "head")
    try:
        with session_factory() as session:
            result = SingleTurnAgentService(
                session=session,
                graph=FakeGraph(),
                provider="gemini",
                model_name="gemini-3.5-flash-lite",
            ).respond("Hello")

        with session_factory() as session:
            conversation = session.get(AIConversation, result.conversation_id)
            messages = session.scalars(
                select(AIMessage)
                .where(AIMessage.conversation_id == result.conversation_id)
                .order_by(AIMessage.id)
            ).all()
            event = session.scalar(
                select(AIEvent).where(
                    AIEvent.conversation_id == result.conversation_id
                )
            )

            assert conversation is not None
            assert conversation.status == "completed"
            assert [(message.role, message.content) for message in messages] == [
                ("user", "Hello"),
                (
                    "assistant",
                    "Hello, I'm the AI appointment assistant. I can help.",
                ),
            ]
            assert event is not None
            assert event.status == "succeeded"
            assert event.node_name == "introduce_and_respond"
            assert event.model_name == "gemini-3.5-flash-lite"
    finally:
        command.downgrade(alembic_config, "base")
        engine.dispose()
