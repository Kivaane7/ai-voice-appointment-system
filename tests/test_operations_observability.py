"""Focused regression tests for conversation outcomes and operations observability."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.routes.agent import get_conversation_agent_service
from app.api.routes.control import (
    get_handoff_service,
    get_knowledge_service,
    get_outcome_service,
)
from app.core.config import Settings
from app.db.base import Base
from app.db.models import (
    AIConversation,
    AIEvent,
    AIMessage,
    Appointment,
    AppointmentReminder,
    CalendarSync,
    ConversationOutcome,
    Customer,
    HumanHandoff,
    Location,
    Organisation,
    Service,
    Staff,
    User,
    VoiceSession,
)
from app.db.session import get_db_session
from app.main import create_app
from app.services.handoff import HumanHandoffService
from app.services.knowledge import KnowledgeService
from app.services.outcomes import (
    ConversationOutcomeService,
    mask_phone_number,
    mask_pii_in_text,
)


def _outcome_session_factory():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    with engine.begin() as conn:
        for statement in (
            """
            CREATE TABLE organisations (
                id INTEGER PRIMARY KEY,
                name VARCHAR(255) NOT NULL,
                slug VARCHAR(255) NOT NULL,
                timezone VARCHAR(64) NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL
            )
            """,
            """
            CREATE TABLE users (
                id INTEGER PRIMARY KEY,
                organisation_id INTEGER NOT NULL,
                email VARCHAR(255) NOT NULL,
                password_hash VARCHAR(255) NOT NULL DEFAULT 'test',
                full_name VARCHAR(255) NOT NULL DEFAULT 'Test User',
                role VARCHAR(32) NOT NULL,
                is_active BOOLEAN NOT NULL DEFAULT 1,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL
            )
            """,
            """
            CREATE TABLE locations (
                id INTEGER PRIMARY KEY,
                organisation_id INTEGER NOT NULL,
                name VARCHAR(255) NOT NULL,
                address TEXT,
                timezone VARCHAR(64) NOT NULL,
                is_active BOOLEAN NOT NULL
            )
            """,
            """
            CREATE TABLE services (
                id INTEGER PRIMARY KEY,
                organisation_id INTEGER NOT NULL,
                name VARCHAR(255) NOT NULL,
                description TEXT,
                duration_minutes INTEGER NOT NULL,
                price FLOAT,
                is_active BOOLEAN NOT NULL
            )
            """,
            """
            CREATE TABLE staff (
                id INTEGER PRIMARY KEY,
                organisation_id INTEGER NOT NULL,
                user_id INTEGER,
                name VARCHAR(255) NOT NULL,
                is_active BOOLEAN NOT NULL
            )
            """,
            """
            CREATE TABLE customers (
                id INTEGER PRIMARY KEY,
                organisation_id INTEGER NOT NULL,
                name VARCHAR(255) NOT NULL,
                phone VARCHAR(32) NOT NULL,
                email VARCHAR(255)
            )
            """,
            """
            CREATE TABLE appointments (
                id INTEGER PRIMARY KEY,
                organisation_id INTEGER NOT NULL,
                customer_id INTEGER NOT NULL,
                service_id INTEGER NOT NULL,
                staff_id INTEGER NOT NULL,
                location_id INTEGER,
                reference VARCHAR(32) NOT NULL,
                booking_idempotency_key VARCHAR(64),
                start_time DATETIME NOT NULL,
                end_time DATETIME NOT NULL,
                status VARCHAR(32) NOT NULL,
                notes TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL
            )
            """,
            """
            CREATE TABLE appointment_reminders (
                id INTEGER PRIMARY KEY,
                organisation_id INTEGER NOT NULL,
                appointment_id INTEGER NOT NULL,
                reminder_type VARCHAR(64) NOT NULL,
                channel VARCHAR(32) NOT NULL,
                provider VARCHAR(64),
                provider_message_id VARCHAR(255),
                scheduled_for DATETIME NOT NULL,
                status VARCHAR(32) NOT NULL DEFAULT 'PENDING',
                idempotency_key VARCHAR(160) NOT NULL,
                attempt_count INTEGER NOT NULL DEFAULT 0,
                processed_at DATETIME,
                sent_at DATETIME,
                failure_reason TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL
            )
            """,
            """
            CREATE TABLE calendar_syncs (
                id INTEGER PRIMARY KEY,
                organisation_id INTEGER NOT NULL,
                appointment_id INTEGER NOT NULL,
                provider VARCHAR(32) NOT NULL,
                operation VARCHAR(32) NOT NULL,
                status VARCHAR(32) NOT NULL DEFAULT 'PENDING',
                external_event_id VARCHAR(255),
                idempotency_key VARCHAR(180) NOT NULL,
                attempt_count INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                requested_at DATETIME NOT NULL,
                processed_at DATETIME,
                synced_at DATETIME,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL
            )
            """,
            """
            CREATE TABLE ai_conversations (
                id INTEGER PRIMARY KEY,
                thread_id VARCHAR(128) NOT NULL,
                status VARCHAR(32) NOT NULL DEFAULT 'active',
                started_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL
            )
            """,
            """
            CREATE TABLE ai_messages (
                id INTEGER PRIMARY KEY,
                conversation_id INTEGER NOT NULL,
                role VARCHAR(32) NOT NULL,
                content TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL
            )
            """,
            """
            CREATE TABLE human_handoffs (
                id INTEGER PRIMARY KEY,
                organisation_id INTEGER NOT NULL,
                conversation_id INTEGER,
                thread_id VARCHAR(80) NOT NULL,
                channel VARCHAR(32) NOT NULL,
                reason VARCHAR(120) NOT NULL,
                status VARCHAR(32) NOT NULL DEFAULT 'REQUESTED',
                customer_reference VARCHAR(80),
                callback_requested BOOLEAN NOT NULL DEFAULT 0,
                context_summary TEXT,
                requested_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
                acknowledged_at DATETIME,
                resolved_at DATETIME,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL
            )
            """,
            """
            CREATE TABLE conversation_outcomes (
                id INTEGER PRIMARY KEY,
                organisation_id INTEGER NOT NULL,
                conversation_id INTEGER,
                thread_id VARCHAR(128) NOT NULL,
                channel VARCHAR(32) NOT NULL DEFAULT 'CHAT',
                outcome_type VARCHAR(64) NOT NULL,
                status VARCHAR(32) NOT NULL DEFAULT 'SUCCESS',
                summary TEXT,
                appointment_id INTEGER,
                handoff_id INTEGER,
                failure_code VARCHAR(64),
                failure_reason TEXT,
                idempotency_key VARCHAR(180) NOT NULL UNIQUE,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS voice_sessions (
                id INTEGER PRIMARY KEY,
                organisation_id INTEGER NOT NULL,
                conversation_id INTEGER,
                final_outcome_id INTEGER,
                voice_session_id VARCHAR(80) NOT NULL UNIQUE,
                thread_id VARCHAR(128),
                channel VARCHAR(32) NOT NULL DEFAULT 'WEBRTC',
                status VARCHAR(32) NOT NULL DEFAULT 'IDLE',
                interruption_count INTEGER NOT NULL DEFAULT 0,
                duration_seconds FLOAT,
                failure_category VARCHAR(64),
                failure_message TEXT,
                speech_end_to_transcript_ms FLOAT,
                transcript_to_agent_response_ms FLOAT,
                agent_response_to_first_audio_ms FLOAT,
                speech_end_to_first_audio_ms FLOAT,
                started_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
                ended_at DATETIME,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL
            )
            """,
        ):
            conn.execute(text(statement))

    return sessionmaker(bind=engine, autoflush=True, expire_on_commit=False)


def _seed_test_org(session, *, slug: str = "techorin-demo", id_: int = 1) -> Organisation:
    organisation = Organisation(id=id_, name=slug, slug=slug, timezone="Asia/Colombo")
    session.add(organisation)
    session.commit()
    return organisation


def test_integration_status_reflects_active_model_profile_not_default() -> None:
    """Control's 'Active model' display must track the resolved AI_MODEL_PROFILE,
    not the vestigial static gemini_model config field, so switching profiles for
    manual comparison is visible in the UI."""

    default_status = ConversationOutcomeService.get_integration_statuses(
        Settings(google_api_key="test-key", _env_file=None)
    )
    ai_provider = next(item for item in default_status if item.name == "AI Provider")
    assert "gemini-3.5-flash-lite" in ai_provider.details

    switched_status = ConversationOutcomeService.get_integration_statuses(
        Settings(google_api_key="test-key", ai_model_profile="model_4", _env_file=None)
    )
    ai_provider_switched = next(
        item for item in switched_status if item.name == "AI Provider"
    )
    assert "gemini-3.7-flash" in ai_provider_switched.details


def test_mask_phone_number_and_pii_helpers() -> None:
    assert mask_phone_number("+94770000003") == "********0003"
    assert mask_phone_number("0771234567") == "******4567"
    assert mask_phone_number("123") == "****"
    assert mask_phone_number(None) is None

    text_with_phone = "Please call customer back at +94771234567 regarding appointment."
    masked = mask_pii_in_text(text_with_phone)
    assert "+94771234567" not in masked
    assert "4567" in masked


def test_record_outcome_idempotency_and_safe_execution() -> None:
    Session = _outcome_session_factory()
    db = Session()
    organisation = _seed_test_org(db)

    service = ConversationOutcomeService(organisation_slug=organisation.slug)
    # 1. First write succeeds
    out1 = service.record_outcome(
        db,
        thread_id="thread-test-1",
        outcome_type="BOOKED",
        status="SUCCESS",
        summary="Booked Initial Consultation.",
        idempotency_key="book_idemp_001",
    )
    db.commit()
    assert out1 is not None
    assert out1.outcome_type == "BOOKED"
    assert out1.status == "SUCCESS"

    # 2. Duplicate retry returns existing without creating duplicate
    out2 = service.record_outcome(
        db,
        thread_id="thread-test-1",
        outcome_type="BOOKED",
        status="SUCCESS",
        summary="Booked Initial Consultation.",
        idempotency_key="book_idemp_001",
    )
    assert out2 is not None
    assert out2.id == out1.id

    from sqlalchemy import func
    count = db.scalar(select(func.count(ConversationOutcome.id)))
    assert count == 1


def test_tenant_isolation_for_outcomes() -> None:
    Session = _outcome_session_factory()
    db = Session()
    org1 = _seed_test_org(db)
    org2 = Organisation(id=2, name="Other Clinic", slug="other-clinic", timezone="Asia/Colombo")
    db.add(org2)
    db.commit()

    service1 = ConversationOutcomeService(organisation_slug="techorin-demo")
    service2 = ConversationOutcomeService(organisation_slug="other-clinic")

    service1.record_outcome(
        db,
        thread_id="thread-org1",
        outcome_type="BOOKED",
        idempotency_key="key-org1",
    )
    service2.record_outcome(
        db,
        thread_id="thread-org2",
        outcome_type="CANCELLED",
        idempotency_key="key-org2",
    )
    db.commit()

    summary1 = service1.get_operations_summary(db)
    summary2 = service2.get_operations_summary(db)

    assert summary1.booked_count == 1
    assert summary1.cancelled_count == 0
    assert summary2.booked_count == 0
    assert summary2.cancelled_count == 1


def test_control_api_recent_conversations_and_detail_with_safe_transcript() -> None:
    Session = _outcome_session_factory()
    db = Session()
    organisation = _seed_test_org(db)
    now = datetime.now(timezone.utc)

    # Seed an AIConversation with user & assistant messages
    conv = AIConversation(
        id=1,
        thread_id="thread-abc-123",
        status="completed",
        started_at=now - timedelta(minutes=5),
        updated_at=now,
    )
    db.add(conv)
    db.flush()

    msg1 = AIMessage(
        id=1,
        conversation_id=conv.id,
        role="user",
        content="Hi, my phone is +94770000003 and I want to book an appointment.",
        created_at=now - timedelta(minutes=4),
    )
    msg2 = AIMessage(
        id=2,
        conversation_id=conv.id,
        role="assistant",
        content="I can help with that. What service do you need?",
        created_at=now - timedelta(minutes=3),
    )
    msg3 = AIMessage(
        id=3,
        conversation_id=conv.id,
        role="user",
        content="Initial Consultation please.",
        created_at=now - timedelta(minutes=2),
    )
    db.add_all([msg1, msg2, msg3])

    # Seed outcome
    outcome_service = ConversationOutcomeService(organisation_slug="techorin-demo")
    outcome_service.record_outcome(
        db,
        thread_id=conv.thread_id,
        outcome_type="BOOKED",
        status="SUCCESS",
        summary="Booked Initial Consultation.",
        idempotency_key="book-key-123",
    )
    db.commit()

    app = create_app(runtime_factory=lambda _: SimpleNamespace(close=lambda: None))
    app.dependency_overrides[get_db_session] = lambda: db
    app.dependency_overrides[get_outcome_service] = lambda: outcome_service
    app.dependency_overrides[get_conversation_agent_service] = lambda: object()

    with TestClient(app) as client:
        recent_res = client.get("/control/api/conversations/recent")
        detail_res = client.get(f"/control/api/conversations/{conv.thread_id}")

    assert recent_res.status_code == 200
    recent_body = recent_res.json()
    assert len(recent_body["conversations"]) == 1
    c_item = recent_body["conversations"][0]
    assert c_item["thread_id"] == "thread-abc-123"
    assert c_item["outcome_type"] == "BOOKED"
    assert c_item["message_count"] == 3

    assert detail_res.status_code == 200
    detail_body = detail_res.json()
    assert detail_body["thread_id"] == "thread-abc-123"
    assert len(detail_body["messages"]) == 3
    # Verify PII masking in messages
    assert "+94770000003" not in detail_body["messages"][0]["content"]
    assert "0003" in detail_body["messages"][0]["content"]
    assert detail_body["messages"][1]["role"] == "assistant"


def test_control_api_operations_summary_and_failures() -> None:
    Session = _outcome_session_factory()
    db = Session()
    organisation = _seed_test_org(db)

    outcome_service = ConversationOutcomeService(organisation_slug="techorin-demo")
    outcome_service.record_outcome(
        db,
        thread_id="t1",
        outcome_type="BOOKED",
        status="SUCCESS",
        idempotency_key="k1",
    )
    outcome_service.record_outcome(
        db,
        thread_id="t2",
        outcome_type="RESCHEDULED",
        status="SUCCESS",
        idempotency_key="k2",
    )
    outcome_service.record_outcome(
        db,
        thread_id="t3",
        outcome_type="CANCELLED",
        status="SUCCESS",
        idempotency_key="k3",
    )
    outcome_service.record_outcome(
        db,
        thread_id="t4",
        outcome_type="FAILED",
        status="FAILED",
        failure_code="PROVIDER_ERROR",
        failure_reason="AI model timeout",
        idempotency_key="k4",
    )
    db.commit()

    app = create_app(runtime_factory=lambda _: SimpleNamespace(close=lambda: None))
    app.dependency_overrides[get_db_session] = lambda: db
    app.dependency_overrides[get_outcome_service] = lambda: outcome_service
    app.dependency_overrides[get_conversation_agent_service] = lambda: object()

    with TestClient(app) as client:
        summary_res = client.get("/control/api/operations/summary")
        failures_res = client.get("/control/api/operations/failures")
        integrations_res = client.get("/control/api/operations/integrations")

    assert summary_res.status_code == 200
    summary = summary_res.json()
    assert summary["booked_count"] == 1
    assert summary["rescheduled_count"] == 1
    assert summary["cancelled_count"] == 1
    assert summary["failed_interactions"] == 1

    assert failures_res.status_code == 200
    failures = failures_res.json()["failures"]
    assert len(failures) == 1
    assert failures[0]["component"] == "Conversation Agent"
    assert failures[0]["safe_error_message"] == "AI model timeout"

    assert integrations_res.status_code == 200
    integrations = integrations_res.json()["integrations"]
    assert any(item["name"] == "AI Provider" for item in integrations)
    assert any(item["name"] == "Google Calendar" for item in integrations)


def test_control_ui_static_contains_new_sections() -> None:
    app = create_app(runtime_factory=lambda _: SimpleNamespace(close=lambda: None))
    app.dependency_overrides[get_conversation_agent_service] = lambda: object()

    with TestClient(app) as client:
        html = client.get("/control/").text
        js = client.get("/control/app.js").text

    assert "Operations Overview" in html
    assert "Conversations & Outcomes" in html
    assert "System Health" in html
    assert "transcript-modal" in html
    assert "OPERATIONS_SUMMARY_ENDPOINT" in js
    assert "CONVERSATIONS_RECENT_ENDPOINT" in js
    assert "openTranscriptModal" in js
