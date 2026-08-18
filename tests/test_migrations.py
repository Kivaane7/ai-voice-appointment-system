"""Offline and optional live tests for the Alembic migration chain."""

from io import StringIO
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
import pytest
from sqlalchemy import create_engine, inspect
from sqlalchemy.engine import make_url

from app.core.config import Settings

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_TABLES = {
    "ai_conversations", "ai_messages", "ai_events", "organisations", "users",
    "locations", "services", "staff", "staff_services",
    "availability_rules", "blocked_periods", "customers",
    "appointments", "appointment_status_history", "appointment_holds"
}
EXPECTED_TABLES.add("appointment_operations")
EXPECTED_TABLES.add("appointment_reminders")
EXPECTED_TABLES.add("calendar_syncs")


def make_alembic_config(*, output_buffer: StringIO | None = None) -> Config:
    return Config(
        str(PROJECT_ROOT / "alembic.ini"),
        output_buffer=output_buffer,
    )


def test_migration_chain_has_one_reviewed_head() -> None:
    scripts = ScriptDirectory.from_config(make_alembic_config())
    assert scripts.get_current_head() == "e8f1a2b3c4d5"



def test_initial_migration_renders_postgresql_sql() -> None:
    output = StringIO()
    config = make_alembic_config(output_buffer=output)
    config.attributes["database_url"] = (
        "postgresql+psycopg://user:placeholder@localhost/ai_appointment_test"
    )

    command.upgrade(config, "head", sql=True)
    rendered_sql = output.getvalue()

    for table_name in EXPECTED_TABLES:
        assert f"CREATE TABLE {table_name}" in rendered_sql
    assert "DROP TABLE" not in rendered_sql
    assert "ON DELETE CASCADE" in rendered_sql
    assert "CREATE INDEX ix_ai_messages_conversation_id" in rendered_sql
    assert "CREATE INDEX ix_ai_events_conversation_id" in rendered_sql
    assert "CREATE EXTENSION IF NOT EXISTS btree_gist" in rendered_sql
    assert "excl_appointments_staff_active_overlap" in rendered_sql
    assert "tstzrange(start_time, end_time, '[)') WITH &&" in rendered_sql
    assert "booking_idempotency_key VARCHAR(64)" in rendered_sql
    assert "uq_appointments_booking_idempotency_key" in rendered_sql
    assert "CREATE TABLE appointment_operations" in rendered_sql
    assert "uq_appointment_operations_idempotency_key" in rendered_sql
    assert "valid_appointment_operation_type" in rendered_sql
    assert "CREATE TABLE appointment_reminders" in rendered_sql
    assert "uq_appointment_reminders_idempotency_key" in rendered_sql
    assert "valid_appointment_reminder_status" in rendered_sql
    assert "provider_message_id" in rendered_sql
    assert "CREATE TABLE calendar_syncs" in rendered_sql
    assert "uq_calendar_syncs_idempotency_key" in rendered_sql
    assert "valid_calendar_sync_operation" in rendered_sql
    assert "valid_appointment_operation_status" in rendered_sql
    assert "CREATE INDEX ix_appointment_operations_organisation_id" in rendered_sql
    assert "CREATE INDEX ix_appointment_operations_appointment_id" in rendered_sql
    assert "CREATE INDEX ix_appointment_operations_result_appointment_id" in rendered_sql


def test_initial_migration_renders_reversible_downgrade_sql() -> None:
    output = StringIO()
    config = make_alembic_config(output_buffer=output)
    config.attributes["database_url"] = (
        "postgresql+psycopg://user:placeholder@localhost/ai_appointment_test"
    )

    command.downgrade(config, "head:base", sql=True)
    rendered_sql = output.getvalue()

    for table_name in EXPECTED_TABLES:
        assert f"DROP TABLE {table_name}" in rendered_sql


@pytest.mark.integration
def test_postgresql_upgrade_and_downgrade() -> None:
    protected_url = Settings().test_database_url
    if protected_url is None:
        pytest.skip("TEST_DATABASE_URL is not configured")
    database_url = protected_url.get_secret_value()

    database_name = make_url(database_url).database or ""
    if not database_name.endswith("_test"):
        pytest.fail("TEST_DATABASE_URL must target a database ending in _test")

    config = make_alembic_config()
    config.attributes["database_url"] = database_url
    engine = create_engine(database_url)

    try:
        command.upgrade(config, "head")
        with engine.connect() as connection:
            assert EXPECTED_TABLES <= set(inspect(connection).get_table_names())
    finally:
        command.downgrade(config, "base")

    with engine.connect() as connection:
        assert EXPECTED_TABLES.isdisjoint(inspect(connection).get_table_names())
