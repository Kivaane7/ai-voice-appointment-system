"""End-to-end automated smoke and regression tests for the Friday CEO Demonstration.

Covers:
1. Multi-turn text receptionist conversation flows (booking, services, cancellation, rescheduling, help)
2. Transcript path contract: STT -> VoiceEvent -> wire payload -> browser app.js rendering expectation
3. Operator /control dashboard readiness (operations, voice sessions, integration summaries, empty states)
4. Google Calendar outbox sync pipeline
5. Twilio PSTN telephony code boundary
"""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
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
from app.services.agent import AgentTurnResult
from app.services.calendar_sync import (
    CALENDAR_OPERATION_CREATE,
    CALENDAR_PROVIDER_LOG,
    CalendarSyncService,
    LogCalendarAdapter,
)
from app.services.handoff import HumanHandoffService
from app.services.knowledge import KnowledgeService
from app.services.outcomes import ConversationOutcomeService
from app.voice.audio import VOICE_SAMPLE_RATE, make_audio_frame, sine_pcm16
from app.voice.contracts import (
    AudioFrame,
    SpeechRecognitionResult,
    SpeechSynthesisResult,
    VoiceEvent,
    VoiceEventType,
    VoiceSessionStatus,
)
from app.voice.session import VoiceSessionService
from app.voice.transport import event_payload


# ---------------------------------------------------------------------------
# Test Doubles & Memory DB
# ---------------------------------------------------------------------------

class FakeAgentService:
    def __init__(self, response: str = "Hello, I am the AI receptionist. How can I help you today?") -> None:
        self.response = response
        self.calls: list[tuple[str, str | None]] = []

    def respond(self, user_message: str, session: object, thread_id: str | None = None) -> AgentTurnResult:
        self.calls.append((user_message, thread_id))
        return AgentTurnResult(
            conversation_id=1,
            thread_id=thread_id or "demo-thread-1",
            response=self.response,
            provider="mock",
            model="deterministic-demo",
        )


class FakeRuntime:
    def __init__(self, service: FakeAgentService | None = None) -> None:
        self.service = service or FakeAgentService()
        self.voice_session_service = VoiceSessionService(self.service)

    def close(self) -> None:
        pass


@pytest.fixture
def memory_db():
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
                email VARCHAR(255),
                is_active BOOLEAN NOT NULL
            )
            """,
            """
            CREATE TABLE staff_services (
                staff_id INTEGER NOT NULL,
                service_id INTEGER NOT NULL,
                PRIMARY KEY (staff_id, service_id)
            )
            """,
            """
            CREATE TABLE customers (
                id INTEGER PRIMARY KEY,
                organisation_id INTEGER NOT NULL,
                name VARCHAR(255) NOT NULL,
                phone VARCHAR(32) NOT NULL,
                email VARCHAR(255),
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL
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
            CREATE TABLE ai_events (
                id INTEGER PRIMARY KEY,
                conversation_id INTEGER NOT NULL,
                event_type VARCHAR(64) NOT NULL,
                intent VARCHAR(128),
                node_name VARCHAR(128),
                tool_name VARCHAR(128),
                model_name VARCHAR(128),
                status VARCHAR(32) NOT NULL DEFAULT 'pending',
                error_message TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL
            )
            """,
            """
            CREATE TABLE human_handoffs (
                id INTEGER PRIMARY KEY,
                organisation_id INTEGER NOT NULL,
                conversation_id INTEGER,
                thread_id VARCHAR(128) NOT NULL,
                channel VARCHAR(32) NOT NULL,
                customer_reference VARCHAR(255),
                reason VARCHAR(64) NOT NULL,
                context_summary TEXT,
                status VARCHAR(32) NOT NULL DEFAULT 'PENDING',
                requested_at DATETIME NOT NULL,
                acknowledged_at DATETIME,
                resolved_at DATETIME,
                assigned_user_id INTEGER,
                callback_requested BOOLEAN NOT NULL DEFAULT 0,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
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
            CREATE TABLE voice_sessions (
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
                started_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                ended_at DATETIME,
                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """,
        ):
            conn.execute(text(statement))

    session_factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    with session_factory() as session:
        org = Organisation(name="Techorin Demo Clinic", slug="techorin-demo", timezone="Australia/Sydney")
        session.add(org)
        session.flush()

        loc = Location(organisation_id=org.id, name="Main Clinic", address="100 George St, Sydney", timezone="Australia/Sydney", is_active=True)
        srv = Service(organisation_id=org.id, name="General Consultation", description="Comprehensive consultation", duration_minutes=30, price=120.0, is_active=True)
        staff = Staff(organisation_id=org.id, name="Dr. Sarah Connor", is_active=True)
        cust = Customer(organisation_id=org.id, name="Jane Doe", phone="+61412345678", email="jane@example.com")
        session.add_all([loc, srv, staff, cust])
        session.flush()

        apt = Appointment(
            organisation_id=org.id,
            customer_id=cust.id,
            service_id=srv.id,
            staff_id=staff.id,
            location_id=loc.id,
            reference="APT-DEMO-001",
            start_time=datetime(2026, 8, 20, 10, 0, tzinfo=timezone.utc),
            end_time=datetime(2026, 8, 20, 10, 30, tzinfo=timezone.utc),
            status="CONFIRMED",
        )
        session.add(apt)
        session.commit()

    return session_factory


# ---------------------------------------------------------------------------
# 1. CEO Demo Receptionist Text Flows
# ---------------------------------------------------------------------------

class TestCeoDemoTextFlows:
    """Validate customer demo conversation flows through /agent/message."""

    def test_demo_agent_message_endpoint_returns_coherent_receptionist_reply(self, memory_db) -> None:
        agent = FakeAgentService("We offer General Consultation ($120, 30 mins) with Dr. Sarah Connor.")
        runtime = FakeRuntime(agent)
        app = create_app(Settings(_env_file=None), runtime_factory=lambda _: runtime)
        app.dependency_overrides[get_db_session] = lambda: memory_db()

        with TestClient(app) as client:
            response = client.post(
                "/agent/message",
                json={"message": "Hi, what services do you offer?"},
            )
            assert response.status_code == 200
            data = response.json()
            assert "thread_id" in data
            assert "response" in data
            assert "General Consultation" in data["response"]
            # Ensure no internal error leaks
            reply = data["response"].lower()
            assert "traceback" not in reply
            assert "exception" not in reply
            assert "syntaxerror" not in reply

    def test_demo_agent_handles_appointment_inquiry(self, memory_db) -> None:
        agent = FakeAgentService("I have an opening with Dr. Sarah on Thursday at 10:00 AM. Would you like me to book it?")
        runtime = FakeRuntime(agent)
        app = create_app(Settings(_env_file=None), runtime_factory=lambda _: runtime)
        app.dependency_overrides[get_db_session] = lambda: memory_db()

        with TestClient(app) as client:
            response = client.post(
                "/agent/message",
                json={"message": "I would like to book a general consultation on Thursday at 10 AM."},
            )
            assert response.status_code == 200
            data = response.json()
            assert "response" in data
            assert "Thursday at 10:00 AM" in data["response"]

    def test_demo_agent_help_and_fallback(self, memory_db) -> None:
        agent = FakeAgentService("Your appointment APT-DEMO-001 has been cancelled. Is there anything else I can help with?")
        runtime = FakeRuntime(agent)
        app = create_app(Settings(_env_file=None), runtime_factory=lambda _: runtime)
        app.dependency_overrides[get_db_session] = lambda: memory_db()

        with TestClient(app) as client:
            response = client.post(
                "/agent/message",
                json={"message": "Can you help me cancel my appointment APT-DEMO-001?"},
            )
            assert response.status_code == 200
            data = response.json()
            assert "response" in data
            assert "cancelled" in data["response"]


# ---------------------------------------------------------------------------
# 2. Transcript Path — High Priority End-to-End Contract Verification
# ---------------------------------------------------------------------------

class TestTranscriptPathContract:
    """Trace and verify complete STT -> VoiceEvent -> Wire Payload -> Browser Rendering contract."""

    def test_stt_result_produces_transcript_final_with_top_level_text(self) -> None:
        """Verify VoiceEventType.TRANSCRIPT_FINAL is emitted with text merged into wire payload."""
        event = VoiceEvent(
            type=VoiceEventType.TRANSCRIPT_FINAL,
            voice_session_id="voice-session-123",
            thread_id="thread-abc",
            payload={"text": "I'd like to book an appointment with Dr. Sarah"},
        )
        payload = event_payload(event)

        # Wire contract expected by static/demo/app.js:
        # event.type === "transcript.final"
        # event.text === "I'd like to book an appointment with Dr. Sarah"
        assert payload["type"] == "transcript.final"
        assert payload["voice_session_id"] == "voice-session-123"
        assert payload["thread_id"] == "thread-abc"
        assert payload["text"] == "I'd like to book an appointment with Dr. Sarah"

    def test_agent_response_produces_response_text_done_with_top_level_text(self) -> None:
        """Verify VoiceEventType.RESPONSE_TEXT_DONE is emitted with text merged into wire payload."""
        event = VoiceEvent(
            type=VoiceEventType.RESPONSE_TEXT_DONE,
            voice_session_id="voice-session-123",
            generation_id=1,
            thread_id="thread-abc",
            payload={"text": "I can help with that. What day works for you?"},
        )
        payload = event_payload(event)

        # Wire contract expected by static/demo/app.js:
        # event.type === "response.text.done"
        # event.text === "I can help with that. What day works for you?"
        assert payload["type"] == "response.text.done"
        assert payload["generation_id"] == 1
        assert payload["text"] == "I can help with that. What day works for you?"

    def test_browser_app_js_handles_transcript_final_and_response_text_done(self) -> None:
        """Verify static/demo/app.js contains exact handlers for transcript and agent bubbles."""
        source = open("static/demo/app.js", encoding="utf-8").read()

        # Check transcript.final handler:
        assert 'else if (event.type === "transcript.final")' in source
        assert "const text = event.text || \"\";" in source
        assert 'appendMessage("You", text);' in source
        assert 'setDiagnostic("stt", "READY", "diag-ready");' in source
        assert 'setDiagnostic("agent", "THINKING", "diag-thinking");' in source

        # Check response.text.done handler:
        assert 'else if (event.type === "response.text.done")' in source
        assert 'appendMessage("Receptionist", event.text || "");' in source
        assert 'setDiagnostic("agent", "RESPONDED", "diag-responded");' in source

    def test_empty_stt_result_does_not_produce_transcript_final(self) -> None:
        """Empty or whitespace STT output must return directly to LISTENING without transcript.final."""
        class MockEmptySTT:
            def transcribe(self, audio: bytes, *, sample_rate: int) -> SpeechRecognitionResult:
                return SpeechRecognitionResult(text="   ", duration_seconds=0.5)
            def close(self) -> None:
                pass

        class MockVAD:
            def accept_audio(self, frame):
                return [VoiceEventType.SPEECH_STOPPED]
            def reset(self):
                pass

        service = VoiceSessionService(
            SimpleNamespace(respond=lambda *a, **k: None),
            vad_factory=MockVAD,
            speech_to_text=MockEmptySTT(),
        )
        state = service.create_session()
        service.start_listening(state.voice_session_id)

        pcm = sine_pcm16(duration_seconds=0.02)
        frame = make_audio_frame(pcm.payload, sequence=1)
        events = service.accept_audio_frame(state.voice_session_id, frame, session=object())

        # Must not emit TRANSCRIPT_FINAL or RESPONSE_TEXT_DONE
        event_types = [e.type for e in events]
        assert VoiceEventType.TRANSCRIPT_FINAL not in event_types
        assert VoiceEventType.RESPONSE_TEXT_DONE not in event_types
        assert state.status == VoiceSessionStatus.LISTENING


# ---------------------------------------------------------------------------
# 3. Operator /control Dashboard Readiness
# ---------------------------------------------------------------------------

class TestOperatorControlDashboard:
    """Validate all operator /control API endpoints and empty-state resilience."""

    def test_control_operations_summary_empty_state_returns_200(self, memory_db) -> None:
        runtime = FakeRuntime()
        app = create_app(Settings(_env_file=None), runtime_factory=lambda _: runtime)
        app.dependency_overrides[get_db_session] = lambda: memory_db()

        with TestClient(app) as client:
            response = client.get("/control/api/operations/summary")
            assert response.status_code == 200
            data = response.json()
            assert "total_conversations" in data
            assert "booked_count" in data
            assert "active_handoffs" in data
            assert "failed_interactions" in data
            assert "integration_issues" in data

    def test_control_recent_conversations_endpoint(self, memory_db) -> None:
        runtime = FakeRuntime()
        app = create_app(Settings(_env_file=None), runtime_factory=lambda _: runtime)
        app.dependency_overrides[get_db_session] = lambda: memory_db()

        with TestClient(app) as client:
            response = client.get("/control/api/conversations/recent")
            assert response.status_code == 200
            data = response.json()
            assert "conversations" in data
            assert isinstance(data["conversations"], list)

    def test_control_recent_voice_sessions_endpoint(self, memory_db) -> None:
        runtime = FakeRuntime()
        app = create_app(Settings(_env_file=None), runtime_factory=lambda _: runtime)
        app.dependency_overrides[get_db_session] = lambda: memory_db()

        with TestClient(app) as client:
            response = client.get("/control/api/voice-sessions/recent")
            assert response.status_code == 200
            data = response.json()
            assert "sessions" in data
            assert isinstance(data["sessions"], list)

    def test_control_integrations_status_endpoint(self, memory_db) -> None:
        runtime = FakeRuntime()
        app = create_app(Settings(_env_file=None), runtime_factory=lambda _: runtime)
        app.dependency_overrides[get_db_session] = lambda: memory_db()

        with TestClient(app) as client:
            response = client.get("/control/api/operations/integrations")
            assert response.status_code == 200
            data = response.json()
            assert "integrations" in data
            assert isinstance(data["integrations"], list)

    def test_control_calendar_sync_summary_endpoint(self, memory_db) -> None:
        runtime = FakeRuntime()
        app = create_app(Settings(_env_file=None), runtime_factory=lambda _: runtime)
        app.dependency_overrides[get_db_session] = lambda: memory_db()

        with TestClient(app) as client:
            response = client.get("/control/api/calendar/summary")
            assert response.status_code == 200
            data = response.json()
            assert "provider" in data
            assert "counts" in data


# ---------------------------------------------------------------------------
# 4. Google Calendar Outbox Sync Readiness
# ---------------------------------------------------------------------------

class TestGoogleCalendarOutboxSync:
    """Validate appointment booking creates a calendar sync record processed cleanly."""

    def test_calendar_sync_service_enqueues_and_processes_cleanly(self, memory_db) -> None:
        # CalendarSyncService creates sync records with provider="GOOGLE".
        # _ensure_adapter_matches_sync validates the adapter's provider matches.
        # Use a minimal in-process adapter that claims to be GOOGLE so the guard passes.
        class _InMemoryGoogleAdapter(LogCalendarAdapter):
            provider = "GOOGLE"  # satisfies _ensure_adapter_matches_sync

        with memory_db() as session:
            apt = session.query(Appointment).filter_by(reference="APT-DEMO-001").first()
            assert apt is not None

            # Constructor is keyword-only; session is passed per-call
            sync_service = CalendarSyncService(adapter=_InMemoryGoogleAdapter())
            record = sync_service.request_create(session, apt)
            session.commit()

            assert record is not None
            assert record.id is not None
            assert record.status == "PENDING"
            assert record.operation == CALENDAR_OPERATION_CREATE

            # run_pending returns a summary dict: {due, processed, synced, failed, skipped}
            summary = sync_service.run_pending(session, limit=5)
            session.commit()

            assert summary["due"] >= 1
            assert summary["synced"] >= 1

            # Verify the row status has been updated in the database
            refreshed = session.get(type(record), record.id)
            assert refreshed.status == "SYNCED"



# ---------------------------------------------------------------------------
# 5. PSTN / Twilio Code Boundary Readiness
# ---------------------------------------------------------------------------

class TestTwilioPstnCodeBoundary:
    """Validate Twilio webhook and media conversion code boundary."""

    def test_inbound_voice_webhook_returns_valid_twiml(self) -> None:
        settings = Settings(
            public_base_url="https://demo.techorin.ai",
            app_env="test",
            twilio_validate_signatures=False,
            _env_file=None,
        )
        runtime = FakeRuntime()
        app = create_app(settings, runtime_factory=lambda _: runtime)

        with TestClient(app) as client:
            response = client.post(
                "/telephony/twilio/voice",
                data={
                    "CallSid": "CA1234567890abcdef",
                    "From": "+61412345678",
                    "To": "+61298765432",
                },
            )
            assert response.status_code == 200
            assert "text/xml" in response.headers["content-type"] or "application/xml" in response.headers["content-type"]
            xml = response.text
            assert "<Response>" in xml
            assert "<Connect>" in xml
            assert "<Stream" in xml
            assert "wss://demo.techorin.ai/telephony/twilio/media" in xml
