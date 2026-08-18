"""Operator control UI and API tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from sqlalchemy import text

from app.api.routes.agent import get_conversation_agent_service
from app.api.routes.control import get_handoff_service, get_knowledge_service
from app.core.config import Settings
from app.db.models import (
    AIConversation,
    Appointment,
    AppointmentReminder,
    CalendarSync,
    Customer,
    HumanHandoff,
    KnowledgeChunk,
    KnowledgeDocument,
    Location,
    Organisation,
    Service,
    Staff,
    User,
)
from app.db.session import get_db_session
from app.main import create_app
from app.services.handoff import HumanHandoffService
from app.services.knowledge import KnowledgeRepository, KnowledgeSeedDocument, KnowledgeService
from tests.test_handoff import _seed_org, _session_factory


def _create_reminder_control_tables(db) -> None:
    for table_name in (
        "voice_sessions",
        "conversation_outcomes",
        "ai_conversations",
        "calendar_syncs",
        "appointment_reminders",
        "appointments",
        "customers",
        "staff",
        "services",
        "locations",
    ):
        db.execute(text(f"DROP TABLE IF EXISTS {table_name}"))

    for statement in (
        """
        CREATE TABLE IF NOT EXISTS locations (
            id INTEGER PRIMARY KEY,
            organisation_id INTEGER NOT NULL,
            name VARCHAR(255) NOT NULL,
            address TEXT,
            timezone VARCHAR(64) NOT NULL,
            is_active BOOLEAN NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS services (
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
        CREATE TABLE IF NOT EXISTS staff (
            id INTEGER PRIMARY KEY,
            organisation_id INTEGER NOT NULL,
            user_id INTEGER,
            name VARCHAR(255) NOT NULL,
            is_active BOOLEAN NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS customers (
            id INTEGER PRIMARY KEY,
            organisation_id INTEGER NOT NULL,
            name VARCHAR(255) NOT NULL,
            phone VARCHAR(32) NOT NULL,
            email VARCHAR(255)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS appointments (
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
        CREATE TABLE IF NOT EXISTS appointment_reminders (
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
        CREATE TABLE IF NOT EXISTS calendar_syncs (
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
        CREATE TABLE IF NOT EXISTS ai_conversations (
            id INTEGER PRIMARY KEY,
            thread_id VARCHAR(128) NOT NULL,
            status VARCHAR(32) NOT NULL DEFAULT 'active',
            started_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS conversation_outcomes (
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
        db.execute(text(statement))
    db.commit()


def test_control_index_static_assets_are_served() -> None:
    app = create_app(runtime_factory=lambda _: SimpleNamespace(close=lambda: None))
    app.dependency_overrides[get_conversation_agent_service] = lambda: object()

    with TestClient(app) as client:
        html = client.get("/control/")
        css = client.get("/control/style.css")
        js = client.get("/control/app.js")

    assert html.status_code == 200
    assert "Techorin AI Receptionist" in html.text
    assert "Operator Control" in html.text
    assert "knowledge-question" in html.text
    assert "handoff-list" in html.text
    assert "Automation / notifications" in html.text
    assert "Calendar sync" in html.text
    assert "Voice sessions" in html.text
    assert css.status_code == 200
    assert "--panel" in css.text
    assert js.status_code == 200
    assert 'const KNOWLEDGE_STATUS_ENDPOINT = "/control/api/knowledge/status";' in js.text
    assert 'const HANDOFFS_ENDPOINT = "/control/api/handoffs";' in js.text
    assert 'const REMINDER_SUMMARY_ENDPOINT = "/control/api/reminders/summary";' in js.text
    assert 'const CALENDAR_SUMMARY_ENDPOINT = "/control/api/calendar/summary";' in js.text
    assert 'const VOICE_SESSIONS_RECENT_ENDPOINT = "/control/api/voice-sessions/recent";' in js.text


def test_control_static_assets_do_not_expose_secret_names() -> None:
    app = create_app(runtime_factory=lambda _: SimpleNamespace(close=lambda: None))
    app.dependency_overrides[get_conversation_agent_service] = lambda: object()

    with TestClient(app) as client:
        rendered = "\n".join(
            [
                client.get("/control/").text,
                client.get("/control/app.js").text,
                client.get("/control/style.css").text,
            ]
        )

    forbidden = ["GOOGLE_API_KEY", "TWILIO_AUTH_TOKEN", "DATABASE_URL", "GEMINI_API_KEY"]
    assert not any(secret_name in rendered for secret_name in forbidden)


def test_control_knowledge_status_and_search_use_real_database() -> None:
    Session = _session_factory()
    db = Session()
    organisation = _seed_org(db)
    KnowledgeRepository().upsert_document(
        db,
        organisation_id=organisation.id,
        document=KnowledgeSeedDocument(
            source_key="hours",
            title="Hours",
            category="hours",
            content="Demo opening hours are Monday to Friday from 09:00 to 17:00.",
            source_label="Operator test",
        ),
    )
    db.commit()
    knowledge_service = KnowledgeService(organisation_slug="techorin-demo")
    app = create_app(runtime_factory=lambda _: SimpleNamespace(close=lambda: None))
    app.dependency_overrides[get_db_session] = lambda: db
    app.dependency_overrides[get_knowledge_service] = lambda: knowledge_service
    app.dependency_overrides[get_conversation_agent_service] = lambda: object()

    with TestClient(app) as client:
        status = client.get("/control/api/knowledge/status")
        search = client.post(
            "/control/api/knowledge/search",
            json={"question": "What are your opening hours?"},
        )

    assert status.status_code == 200
    assert status.json()["document_count"] == 1
    assert status.json()["chunk_count"] == 1
    assert status.json()["categories"] == ["hours"]
    assert search.status_code == 200
    assert search.json()["fallback"] is False
    assert "Monday to Friday" in search.json()["answer"]
    assert search.json()["sources"][0]["title"] == "Hours"
    assert search.json()["sources"][0]["category"] == "hours"
    assert search.json()["sources"][0]["score"] > 0
    assert search.json()["top_score"] > 0


def test_control_knowledge_search_rejects_empty_question() -> None:
    Session = _session_factory()
    db = Session()
    _seed_org(db)
    app = create_app(runtime_factory=lambda _: SimpleNamespace(close=lambda: None))
    app.dependency_overrides[get_db_session] = lambda: db
    app.dependency_overrides[get_knowledge_service] = lambda: KnowledgeService(
        organisation_slug="techorin-demo"
    )
    app.dependency_overrides[get_conversation_agent_service] = lambda: object()

    with TestClient(app) as client:
        response = client.post("/control/api/knowledge/search", json={"question": "  "})

    assert response.status_code == 422
    assert response.json()["detail"] == "Question is required."


def test_control_handoff_api_empty_queue_is_truthful() -> None:
    Session = _session_factory()
    db = Session()
    _create_reminder_control_tables(db)
    _seed_org(db)
    service = HumanHandoffService(organisation_slug="techorin-demo")
    app = create_app(runtime_factory=lambda _: SimpleNamespace(close=lambda: None))
    app.dependency_overrides[get_db_session] = lambda: db
    app.dependency_overrides[get_handoff_service] = lambda: service
    app.dependency_overrides[get_conversation_agent_service] = lambda: object()

    with TestClient(app) as client:
        response = client.get("/control/api/handoffs")

    assert response.status_code == 200
    assert response.json() == {"handoffs": []}


def test_control_reminder_summary_empty_state_is_truthful() -> None:
    Session = _session_factory()
    db = Session()
    _create_reminder_control_tables(db)
    _seed_org(db)
    app = create_app(runtime_factory=lambda _: SimpleNamespace(close=lambda: None))
    app.dependency_overrides[get_db_session] = lambda: db
    app.dependency_overrides[get_conversation_agent_service] = lambda: object()

    with TestClient(app) as client:
        response = client.get("/control/api/reminders/summary")

    assert response.status_code == 200
    assert response.json() == {
        "organisation_slug": "techorin-demo",
        "scheduler_integration": "cron-compatible",
        "trigger_command": "python -m scripts.scheduled_reminder_trigger",
        "counts": [],
    }


def test_control_recent_reminders_returns_safe_real_data() -> None:
    Session = _session_factory()
    db = Session()
    _create_reminder_control_tables(db)
    organisation = _seed_org(db)
    now = datetime.now(timezone.utc)
    location = Location(
        organisation_id=organisation.id,
        name="Control Reminder Office",
        timezone="UTC",
        is_active=True,
    )
    service = Service(
        organisation_id=organisation.id,
        name="Control Reminder Service",
        duration_minutes=30,
        is_active=True,
    )
    staff = Staff(
        organisation_id=organisation.id,
        name="Control Staff",
        is_active=True,
    )
    db.add_all([location, service, staff])
    db.flush()
    customer = Customer(
        organisation_id=organisation.id,
        name="Control Customer",
        phone="+94770000003",
        email="customer@example.com",
    )
    db.add(customer)
    db.flush()
    appointment = Appointment(
        organisation_id=organisation.id,
        customer_id=customer.id,
        service_id=service.id,
        staff_id=staff.id,
        location_id=location.id,
        reference="APT-CONTROL123",
        start_time=now + timedelta(days=1),
        end_time=now + timedelta(days=1, minutes=30),
        status="CONFIRMED",
    )
    db.add(appointment)
    db.flush()
    db.add(
        AppointmentReminder(
            organisation_id=organisation.id,
            appointment_id=appointment.id,
            reminder_type="APPOINTMENT_START",
            channel="LOG",
            provider="log",
            provider_message_id="log-control",
            scheduled_for=now,
            status="SENT",
            idempotency_key=f"control-{appointment.id}",
            attempt_count=1,
            sent_at=now,
        )
    )
    db.commit()
    app = create_app(runtime_factory=lambda _: SimpleNamespace(close=lambda: None))
    app.dependency_overrides[get_db_session] = lambda: db
    app.dependency_overrides[get_conversation_agent_service] = lambda: object()

    with TestClient(app) as client:
        summary = client.get("/control/api/reminders/summary")
        recent = client.get("/control/api/reminders/recent")

    assert summary.status_code == 200
    assert {"status": "SENT", "count": 1} in summary.json()["counts"]
    assert recent.status_code == 200
    body = recent.json()
    assert body["reminders"][0]["appointment_reference"] == "APT-CONTROL123"
    assert body["reminders"][0]["provider"] == "log"
    assert "SECRET" not in recent.text


def test_control_calendar_summary_empty_state_reports_provider_setup() -> None:
    Session = _session_factory()
    db = Session()
    _create_reminder_control_tables(db)
    _seed_org(db)
    app = create_app(
        settings=Settings(
            _env_file=None,
            google_calendar_enabled=False,
            google_calendar_credentials_file=None,
        ),
        runtime_factory=lambda _: SimpleNamespace(close=lambda: None),
    )
    app.dependency_overrides[get_db_session] = lambda: db
    app.dependency_overrides[get_conversation_agent_service] = lambda: object()

    with TestClient(app) as client:
        response = client.get("/control/api/calendar/summary")

    assert response.status_code == 200
    body = response.json()
    assert body["provider"] == "Google Calendar"
    assert body["provider_status"] == "MANUAL SETUP REQUIRED"
    assert body["trigger_command"] == "python -m scripts.run_calendar_sync"
    assert body["counts"] == []


def test_control_recent_calendar_sync_returns_safe_real_data() -> None:
    Session = _session_factory()
    db = Session()
    _create_reminder_control_tables(db)
    organisation = _seed_org(db)
    now = datetime.now(timezone.utc)
    appointment = Appointment(
        id=99,
        organisation_id=organisation.id,
        customer_id=1,
        service_id=1,
        staff_id=1,
        reference="APT-CALENDAR123",
        start_time=now + timedelta(days=1),
        end_time=now + timedelta(days=1, minutes=30),
        status="CONFIRMED",
    )
    db.add(appointment)
    db.add(
        CalendarSync(
            organisation_id=organisation.id,
            appointment_id=99,
            provider="GOOGLE",
            operation="CREATE",
            status="FAILED",
            external_event_id=None,
            idempotency_key="calendar-control-99",
            attempt_count=1,
            last_error="safe provider failure",
            requested_at=now,
        )
    )
    db.commit()
    app = create_app(runtime_factory=lambda _: SimpleNamespace(close=lambda: None))
    app.dependency_overrides[get_db_session] = lambda: db
    app.dependency_overrides[get_conversation_agent_service] = lambda: object()

    with TestClient(app) as client:
        summary = client.get("/control/api/calendar/summary")
        recent = client.get("/control/api/calendar/recent")

    assert summary.status_code == 200
    assert {"status": "FAILED", "count": 1} in summary.json()["counts"]
    assert recent.status_code == 200
    body = recent.json()
    assert body["syncs"][0]["appointment_reference"] == "APT-CALENDAR123"
    assert body["syncs"][0]["last_error"] == "safe provider failure"
    assert "SECRET" not in recent.text


def test_control_dashboard_js_uses_clean_placeholders_and_hides_resolved_actions() -> None:
    js = Path("static/control/app.js").read_text(encoding="utf-8")

    assert "Ã" not in js
    assert "â" not in js
    assert "\\u2014" in js
    assert 'item.status === "RESOLVED"' in js
    assert "Resolved \\u2014 no further actions." in js


def test_control_dashboard_navigation_and_streamlined_layout() -> None:
    html = Path("static/control/index.html").read_text(encoding="utf-8")
    css = Path("static/control/style.css").read_text(encoding="utf-8")
    js = Path("static/control/app.js").read_text(encoding="utf-8")

    # Section navigation
    assert 'class="nav-bar"' in html
    assert 'href="#section-overview"' in html
    assert 'href="#section-conversations"' in html
    assert 'href="#section-voice-sessions"' in html
    assert 'href="#section-issues"' in html
    assert 'href="#section-knowledge"' in html
    assert 'href="#section-handoffs"' in html
    assert 'href="#section-automation"' in html
    assert 'href="#section-calendar"' in html

    # Streamlined compact layout
    assert 'id="btn-toggle-conversations"' in html
    assert 'id="voice-session-list"' in html
    assert 'scrollable-list' in html
    assert 'align-items: start;' in css
    assert 'scroll-behavior: smooth;' in css
    assert 'isConversationsExpanded' in js
    assert 'items.slice(0, 5)' in js
    assert 'renderVoiceSessions' in js


def test_control_voice_sessions_ui_empty_and_recent_states_exist() -> None:
    js = Path("static/control/app.js").read_text(encoding="utf-8")

    assert "No browser voice sessions recorded yet." in js
    assert 'data-voice-session-id="${escapeHtml(item.voice_session_id)}"' in js
    assert "Interruptions:" in js
    assert "Latency total:" in js
    assert "openVoiceSessionModal" in js
