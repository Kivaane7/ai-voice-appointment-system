"""Focused tests for durable browser voice session observability."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.api.routes.agent import get_conversation_agent_service
from app.api.routes.control import get_outcome_service
from app.db.models import AIConversation, ConversationOutcome, Organisation, VoiceSession
from app.db.session import get_db_session
from app.main import create_app
from app.services.outcomes import ConversationOutcomeService
from app.voice.audio import make_audio_frame, sine_pcm16
from app.voice.contracts import (
    AudioFrame,
    SpeechRecognitionResult,
    SpeechSynthesisResult,
    VoiceEventType,
    VoiceSessionStatus,
)
from app.voice.session import VoiceSessionService
from tests.test_operations_observability import _outcome_session_factory, _seed_test_org


@dataclass
class RecordingAgentService:
    response: str = "Here are the available appointments."

    def respond(self, message: str, *, session: object, thread_id: str | None = None):
        return SimpleNamespace(
            conversation_id=1,
            thread_id=thread_id or "voice-thread",
            response=self.response,
            provider="test",
            model="deterministic",
        )


class SequenceVad:
    def __init__(self, events: list[list[VoiceEventType]]) -> None:
        self._events = list(events)

    def reset(self) -> None:
        self._events = []

    def accept_audio(self, frame: AudioFrame) -> list[VoiceEventType]:
        if self._events:
            return self._events.pop(0)
        return []


class RecordingStt:
    def __init__(self, transcript: str = "What times do you have?") -> None:
        self.transcript = transcript

    def transcribe(self, audio: bytes, *, sample_rate: int) -> SpeechRecognitionResult:
        return SpeechRecognitionResult(
            text=self.transcript,
            duration_seconds=len(audio) / max(1, sample_rate * 2),
            inference_seconds=0.01,
        )

    def close(self) -> None:
        pass


class RecordingTts:
    def synthesize(
        self,
        text: str,
        *,
        voice_session_id: str,
        generation_id: int,
    ) -> SpeechSynthesisResult:
        return SpeechSynthesisResult(
            frames=[make_audio_frame(sine_pcm16(duration_seconds=0.04).payload, sequence=1)],
            sample_rate=16_000,
            channels=1,
            duration_seconds=0.04,
            first_audio_seconds=0.01,
            total_seconds=0.02,
        )

    def cancel(self, *, voice_session_id: str, generation_id: int) -> None:
        return None


def _voice_runtime(
    Session,
    *,
    organisation_slug: str = "techorin-demo",
    vad_events: list[list[VoiceEventType]] | None = None,
) -> tuple[VoiceSessionService, ConversationOutcomeService]:
    outcome_service = ConversationOutcomeService(
        organisation_slug=organisation_slug,
        session_factory=Session,
    )
    voice_service = VoiceSessionService(
        RecordingAgentService(),
        vad_factory=lambda: SequenceVad(vad_events or []),
        speech_to_text=RecordingStt(),
        text_to_speech=RecordingTts(),
        observability=outcome_service,
    )
    return voice_service, outcome_service


def test_browser_voice_session_creation_is_persisted() -> None:
    Session = _outcome_session_factory()
    db = Session()
    _seed_test_org(db)
    voice_service, _ = _voice_runtime(Session)

    state = voice_service.create_session(thread_id="thread-voice-1", channel="WEBRTC")

    row = db.scalar(
        select(VoiceSession).where(VoiceSession.voice_session_id == state.voice_session_id)
    )
    assert row is not None
    assert row.thread_id == "thread-voice-1"
    assert row.channel == "WEBRTC"
    assert row.status == "IDLE"
    assert row.interruption_count == 0


def test_normal_voice_session_completion_records_duration_and_info_outcome() -> None:
    Session = _outcome_session_factory()
    db = Session()
    org = _seed_test_org(db)
    conversation = AIConversation(id=1, thread_id="thread-normal", status="completed")
    db.add(conversation)
    db.commit()
    voice_service, _ = _voice_runtime(Session)

    state = voice_service.create_session(thread_id=conversation.thread_id)
    state.started_at = datetime.now(timezone.utc) - timedelta(seconds=4)
    events = voice_service.accept_final_transcript(
        state.voice_session_id,
        "What times do you have?",
        session="db-session",
    )
    response_done = next(
        event for event in events if event.type == VoiceEventType.RESPONSE_TEXT_DONE
    )
    voice_service.synthesize_response_audio(
        state.voice_session_id,
        "Here are the available appointments.",
        generation_id=response_done.generation_id or 1,
    )
    voice_service.close_session(state.voice_session_id)

    row = db.scalar(
        select(VoiceSession).where(VoiceSession.voice_session_id == state.voice_session_id)
    )
    assert row is not None
    assert row.organisation_id == org.id
    assert row.conversation_id == conversation.id
    assert row.ended_at is not None
    assert row.duration_seconds is not None and row.duration_seconds >= 4.0
    outcome = db.scalar(
        select(ConversationOutcome).where(ConversationOutcome.id == row.final_outcome_id)
    )
    assert outcome is not None
    assert outcome.outcome_type == "INFORMATION_PROVIDED"
    assert outcome.channel == "WEBRTC"


def test_disconnect_and_error_finalization_are_idempotent() -> None:
    Session = _outcome_session_factory()
    db = Session()
    _seed_test_org(db)
    db.add(AIConversation(id=1, thread_id="thread-error", status="active"))
    db.commit()
    voice_service, _ = _voice_runtime(Session)

    state = voice_service.create_session(thread_id="thread-error")
    failed = voice_service.fail_session(
        state.voice_session_id,
        failure_category="WEBRTC_AUDIO",
        failure_message="WebRTC audio failed: RuntimeError.",
    )
    again = voice_service.close_session(state.voice_session_id)

    count = db.scalar(select(func.count(VoiceSession.id))) or 0
    row = db.scalar(
        select(VoiceSession).where(VoiceSession.voice_session_id == state.voice_session_id)
    )
    assert failed.status == VoiceSessionStatus.ERROR
    assert again.voice_session_id == state.voice_session_id
    assert count == 1
    assert row is not None
    assert row.status == "ERROR"
    assert row.failure_category == "WEBRTC_AUDIO"
    outcomes = db.scalars(
        select(ConversationOutcome).where(
            ConversationOutcome.thread_id == "thread-error"
        )
    ).all()
    assert len(outcomes) == 1
    assert outcomes[0].outcome_type == "FAILED"


def test_interruption_count_is_durable_and_repeated_barge_in_is_safe() -> None:
    Session = _outcome_session_factory()
    db = Session()
    _seed_test_org(db)
    voice_service, _ = _voice_runtime(Session)

    state = voice_service.create_session(thread_id="thread-barge")
    state.status = VoiceSessionStatus.SPEAKING
    state.generation_id = 3
    state.active_generation_id = 3
    voice_service.interrupt_for_barge_in(state.voice_session_id)
    voice_service.interrupt_for_barge_in(state.voice_session_id)
    voice_service.close_session(state.voice_session_id)

    row = db.scalar(
        select(VoiceSession).where(VoiceSession.voice_session_id == state.voice_session_id)
    )
    assert row is not None
    assert row.interruption_count == 1


def test_voice_session_reuses_existing_success_outcome() -> None:
    Session = _outcome_session_factory()
    db = Session()
    _seed_test_org(db)
    db.add(AIConversation(id=1, thread_id="thread-booked", status="completed"))
    db.commit()
    outcome_service = ConversationOutcomeService(
        organisation_slug="techorin-demo",
        session_factory=Session,
    )
    existing = outcome_service.record_outcome(
        db,
        thread_id="thread-booked",
        outcome_type="BOOKED",
        status="SUCCESS",
        summary="Booked appointment APT-VOICE123.",
        idempotency_key="existing-booked-outcome",
    )
    db.commit()

    voice_service = VoiceSessionService(
        RecordingAgentService(),
        text_to_speech=RecordingTts(),
        observability=outcome_service,
    )
    state = voice_service.create_session(thread_id="thread-booked")
    voice_service.close_session(state.voice_session_id)

    row = db.scalar(
        select(VoiceSession).where(VoiceSession.voice_session_id == state.voice_session_id)
    )
    outcomes = db.scalars(
        select(ConversationOutcome).where(ConversationOutcome.thread_id == "thread-booked")
    ).all()
    assert row is not None
    assert row.final_outcome_id == existing.id
    assert len(outcomes) == 1


def test_voice_session_tenant_isolation_is_preserved() -> None:
    Session = _outcome_session_factory()
    db = Session()
    _seed_test_org(db, slug="techorin-demo", id_=1)
    _seed_test_org(db, slug="other-clinic", id_=2)
    voice_service_a, service_a = _voice_runtime(Session, organisation_slug="techorin-demo")
    voice_service_b, service_b = _voice_runtime(Session, organisation_slug="other-clinic")

    first = voice_service_a.create_session(thread_id="thread-a")
    second = voice_service_b.create_session(thread_id="thread-b")
    voice_service_a.close_session(first.voice_session_id)
    voice_service_b.close_session(second.voice_session_id)

    items_a = service_a.list_recent_voice_sessions(db, limit=10)
    items_b = service_b.list_recent_voice_sessions(db, limit=10)
    assert [item.thread_id for item in items_a] == ["thread-a"]
    assert [item.thread_id for item in items_b] == ["thread-b"]


def test_observability_failure_does_not_break_successful_voice_turn() -> None:
    class FailingObservability:
        def record_voice_session_started(self, **kwargs) -> None:
            raise RuntimeError("down")

        def update_voice_session(self, **kwargs) -> None:
            raise RuntimeError("down")

        def finalize_voice_session(self, **kwargs) -> None:
            raise RuntimeError("down")

    service = VoiceSessionService(
        RecordingAgentService(),
        text_to_speech=RecordingTts(),
        observability=FailingObservability(),
    )

    state = service.create_session(thread_id="thread-safe")
    events = service.accept_final_transcript(
        state.voice_session_id,
        "Do you have consultations?",
        session="db-session",
    )
    assert any(event.type == VoiceEventType.RESPONSE_TEXT_DONE for event in events)
    closed = service.close_session(state.voice_session_id)
    assert closed.closed is True


def test_control_voice_sessions_api_exposes_safe_recent_and_detail_data() -> None:
    Session = _outcome_session_factory()
    db = Session()
    _seed_test_org(db)
    now = datetime.now(timezone.utc)
    conversation = AIConversation(
        id=1,
        thread_id="thread-control-voice",
        status="completed",
        started_at=now - timedelta(minutes=3),
        updated_at=now,
    )
    db.add(conversation)
    outcome = ConversationOutcome(
        id=1,
        organisation_id=1,
        conversation_id=conversation.id,
        thread_id=conversation.thread_id,
        channel="WEBRTC",
        outcome_type="HANDOFF_REQUESTED",
        status="SUCCESS",
        summary="Customer requested an operator.",
        idempotency_key="voice-outcome-control",
    )
    db.add(outcome)
    db.add(
        VoiceSession(
            id=1,
            organisation_id=1,
            conversation_id=conversation.id,
            final_outcome_id=outcome.id,
            voice_session_id="voice-session-control-1",
            thread_id=conversation.thread_id,
            channel="WEBRTC",
            status="ENDED",
            interruption_count=2,
            duration_seconds=12.5,
            failure_category=None,
            failure_message=None,
            speech_end_to_transcript_ms=120.0,
            transcript_to_agent_response_ms=240.0,
            agent_response_to_first_audio_ms=180.0,
            speech_end_to_first_audio_ms=540.0,
            started_at=now - timedelta(seconds=20),
            ended_at=now - timedelta(seconds=7),
        )
    )
    db.commit()

    outcome_service = ConversationOutcomeService(organisation_slug="techorin-demo")
    app = create_app(runtime_factory=lambda _: SimpleNamespace(close=lambda: None))
    app.dependency_overrides[get_db_session] = lambda: db
    app.dependency_overrides[get_outcome_service] = lambda: outcome_service
    app.dependency_overrides[get_conversation_agent_service] = lambda: object()

    with TestClient(app) as client:
        recent = client.get("/control/api/voice-sessions/recent")
        detail = client.get("/control/api/voice-sessions/voice-session-control-1")

    assert recent.status_code == 200
    assert detail.status_code == 200
    recent_item = recent.json()["sessions"][0]
    detail_body = detail.json()
    assert recent_item["voice_session_id"] == "voice-session-control-1"
    assert recent_item["outcome_type"] == "HANDOFF_REQUESTED"
    assert recent_item["interruption_count"] == 2
    assert detail_body["outcome"]["summary"] == "Customer requested an operator."
    assert '"audio": "' not in recent.text
    assert '"audio": "' not in detail.text
    assert '"audio":' not in recent.text.replace('agent_response_to_first_audio_ms', '')
    assert '"audio":' not in detail.text.replace('agent_response_to_first_audio_ms', '')
    assert "payload" not in detail.text
    assert "SGVsbG8" not in detail.text

