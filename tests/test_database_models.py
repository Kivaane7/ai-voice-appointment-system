"""Unit tests for the minimal AI persistence model metadata."""

import pytest

from app.core.config import Settings
from app.db.base import Base
from app.db.models import AIConversation, AIEvent, AIMessage  # noqa: F401
from app.db.session import require_database_url


def test_minimal_ai_tables_are_registered() -> None:
    assert set(Base.metadata.tables) == {
        "ai_conversations", "ai_messages", "ai_events",
        "conversation_outcomes",
        "voice_sessions",
        "human_handoffs",
        "organisations", "users",
        "locations", "services", "staff", "staff_services",
        "availability_rules", "blocked_periods", "customers",
        "appointments", "appointment_status_history", "appointment_holds",
        "appointment_operations", "appointment_reminders", "calendar_syncs",
        "knowledge_documents", "knowledge_chunks",
    }



def test_ai_child_tables_cascade_on_conversation_delete() -> None:
    for table_name in ("ai_messages", "ai_events"):
        foreign_keys = list(Base.metadata.tables[table_name].foreign_keys)
        assert len(foreign_keys) == 1
        assert foreign_keys[0].target_fullname == "ai_conversations.id"
        assert foreign_keys[0].ondelete == "CASCADE"


def test_database_url_is_required_and_secret() -> None:
    with pytest.raises(RuntimeError, match="DATABASE_URL is required"):
        require_database_url(Settings(database_url=None, _env_file=None))

    settings = Settings(
        database_url="postgresql+psycopg://user:private@localhost/example",
        _env_file=None,
    )
    assert "private" not in repr(settings)
    assert require_database_url(settings).endswith("/example")
