"""Realtime Web Call speech pipeline tests without loading heavyweight models."""

from dataclasses import dataclass
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.agent.checkpoint import CheckpointResource
from app.core.config import Settings
from app.main import create_app
from app.voice.audio import (
    VOICE_SAMPLE_RATE,
    make_audio_frame,
    silence_pcm16,
    sine_pcm16,
)
from app.voice.contracts import (
    AudioFrame,
    SpeechRecognitionResult,
    SpeechSynthesisResult,
    VoiceEventType,
    VoiceSessionStatus,
)
from app.voice.providers import (
    EnergyVoiceActivityDetector,
    FasterWhisperConfig,
    FasterWhisperSpeechToText,
    PocketTextToSpeech,
    SileroVoiceActivityDetector,
)
from app.voice.session import VoiceSessionService


@dataclass
class RecordingAgentService:
    response: str = "Sure, I can help you book that appointment."

    def __post_init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def respond(self, message: str, *, session: object, thread_id: str | None = None):
        self.calls.append({"message": message, "session": session, "thread_id": thread_id})
        return SimpleNamespace(
            conversation_id=1,
            thread_id=thread_id or "thread-from-agent",
            response=self.response,
            provider="test",
            model="deterministic",
        )


class ScriptedVad:
    def __init__(self) -> None:
        self.calls = 0

    def reset(self) -> None:
        self.calls = 0

    def accept_audio(self, frame: AudioFrame) -> list[VoiceEventType]:
        self.calls += 1
        if self.calls == 1:
            return [VoiceEventType.SPEECH_STARTED]
        if self.calls == 2:
            return [VoiceEventType.SPEECH_STOPPED]
        return []


class RecordingStt:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def transcribe(self, audio: bytes, *, sample_rate: int) -> SpeechRecognitionResult:
        self.calls.append({"audio": audio, "sample_rate": sample_rate})
        return SpeechRecognitionResult(
            text="I want to book an appointment",
            duration_seconds=len(audio) / 2 / sample_rate,
            inference_seconds=0.01,
        )

    def close(self) -> None:
        pass


class RecordingTts:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.cancelled: list[tuple[str, int]] = []

    def synthesize(
        self,
        text: str,
        *,
        voice_session_id: str,
        generation_id: int,
    ) -> SpeechSynthesisResult:
        self.calls.append({
            "text": text,
            "voice_session_id": voice_session_id,
            "generation_id": generation_id,
        })
        return SpeechSynthesisResult(
            frames=[
                make_audio_frame(
                    sine_pcm16(duration_seconds=0.08).payload,
                    sequence=1,
                )
            ],
            sample_rate=VOICE_SAMPLE_RATE,
            channels=1,
            duration_seconds=0.08,
            first_audio_seconds=0.001,
            total_seconds=0.002,
        )

    def cancel(self, *, voice_session_id: str, generation_id: int) -> None:
        self.cancelled.append((voice_session_id, generation_id))


class WarmableStt(RecordingStt):
    def __init__(self) -> None:
        super().__init__()
        self.model_loads = 0

    def _model(self):
        self.model_loads += 1
        return object()


class WarmableTts(RecordingTts):
    def __init__(self) -> None:
        super().__init__()
        self.loads = 0

    def _load(self):
        self.loads += 1
        return object(), {}


class DummyCheckpointer:
    pass


class Runtime:
    def __init__(self) -> None:
        self.agent = RecordingAgentService()
        self.stt = RecordingStt()
        self.tts = RecordingTts()
        self.service = self.agent
        self.voice_session_service = VoiceSessionService(
            self.agent,
            vad_factory=ScriptedVad,
            speech_to_text=self.stt,
            text_to_speech=self.tts,
        )
        self.checkpoint_resource = CheckpointResource(DummyCheckpointer(), lambda: None)

    def close(self) -> None:
        pass


def voice_app(runtime: Runtime):
    return create_app(Settings(_env_file=None), runtime_factory=lambda _: runtime)


def test_energy_vad_detects_speech_and_rejects_silence() -> None:
    vad = EnergyVoiceActivityDetector(min_speech_frames=1, min_silence_frames=1)

    speech = vad.accept_audio(make_audio_frame(sine_pcm16().payload, sequence=1))
    silence = vad.accept_audio(make_audio_frame(silence_pcm16().payload, sequence=2))

    assert VoiceEventType.SPEECH_STARTED in speech
    assert VoiceEventType.SPEECH_STOPPED in silence
    vad.reset()
    assert vad.accept_audio(make_audio_frame(silence_pcm16().payload, sequence=3)) == []


def test_silero_adapter_initializes_and_can_be_reset_without_model_load() -> None:
    vad = SileroVoiceActivityDetector()

    vad.reset()

    assert vad.config.threshold == 0.5


def test_faster_whisper_configuration_uses_small_en_cpu_int8() -> None:
    stt = FasterWhisperSpeechToText()

    assert isinstance(stt.config, FasterWhisperConfig)
    assert stt.config.model == "small.en"
    assert stt.config.device == "cpu"
    assert stt.config.compute_type == "int8"


def test_pocket_tts_adapter_is_lazy_and_has_default_voice() -> None:
    tts = PocketTextToSpeech()

    assert tts.config.voice == "alba"
    assert tts.config.chunk_ms > 0


def test_audio_turn_lifecycle_uses_same_conversation_agent_and_tts() -> None:
    runtime = Runtime()
    state = runtime.voice_session_service.create_session(thread_id="shared-thread")

    # 1.0s per frame: long enough that the captured utterance duration stays
    # plausible for the canned "I want to book an appointment" transcript
    # under the turn-quality gate's speaking-rate sanity check - this fake
    # VAD/STT pair models session-lifecycle wiring, not real audio timing.
    first = make_audio_frame(sine_pcm16(duration_seconds=1.0).payload, sequence=1)
    second = make_audio_frame(sine_pcm16(duration_seconds=1.0).payload, sequence=2)

    events = runtime.voice_session_service.accept_audio_frame(
        state.voice_session_id,
        first,
        session="db-session",
    )
    events.extend(
        runtime.voice_session_service.accept_audio_frame(
            state.voice_session_id,
            second,
            session="db-session",
        )
    )

    event_types = [event.type for event in events]
    assert VoiceEventType.SPEECH_STARTED in event_types
    assert VoiceEventType.SPEECH_STOPPED in event_types
    assert VoiceEventType.TRANSCRIPT_FINAL in event_types
    assert VoiceEventType.RESPONSE_TEXT_DONE in event_types
    assert VoiceEventType.RESPONSE_AUDIO_DELTA in event_types
    assert VoiceEventType.RESPONSE_AUDIO_DONE in event_types
    assert runtime.agent.calls[0]["message"] == "I want to book an appointment"
    assert runtime.agent.calls[0]["thread_id"] == "shared-thread"
    assert runtime.tts.calls[0]["text"] == runtime.agent.response


def test_generation_cancellation_calls_tts_and_discards_stale_audio() -> None:
    runtime = Runtime()
    state = runtime.voice_session_service.create_session()
    state.status = VoiceSessionStatus.SPEAKING
    state.generation_id = 1
    state.active_generation_id = 1

    cancelled = runtime.voice_session_service.cancel_active_response(state.voice_session_id)
    stale = runtime.voice_session_service.accept_response_audio_frame(
        state.voice_session_id,
        generation_id=1,
        frame=make_audio_frame(sine_pcm16(duration_seconds=0.08).payload, sequence=1),
    )

    assert cancelled.type == VoiceEventType.RESPONSE_CANCELLED
    assert runtime.tts.cancelled == [(state.voice_session_id, 1)]
    assert stale is None


def test_websocket_accepts_binary_pcm_and_emits_transcript_text_and_audio() -> None:
    runtime = Runtime()

    with TestClient(voice_app(runtime)) as client:
        with client.websocket_connect("/voice/realtime") as websocket:
            websocket.send_json({"type": "session.create", "thread_id": str(uuid4())})
            created = websocket.receive_json()
            websocket.send_bytes(sine_pcm16(duration_seconds=1.0).payload)
            first = websocket.receive_json()
            websocket.send_bytes(sine_pcm16(duration_seconds=1.0).payload)
            received = [websocket.receive_json() for _ in range(6)]

    assert created["type"] == "session.created"
    assert first["type"] == "speech_started"
    assert [event["type"] for event in received] == [
        "speech_stopped",
        "transcript.final",
        "response.created",
        "response.text.done",
        "response.audio.delta",
        "response.audio.done",
    ]
    assert received[1]["text"] == "I want to book an appointment"
    assert "audio" in received[4]
    assert runtime.agent.calls[0]["message"] == "I want to book an appointment"


def test_websocket_rejects_malformed_binary_frame() -> None:
    runtime = Runtime()

    with TestClient(voice_app(runtime)) as client:
        with client.websocket_connect("/voice/realtime") as websocket:
            websocket.send_json({"type": "session.create"})
            websocket.receive_json()
            websocket.send_bytes(b"\x00")
            response = websocket.receive_json()

    assert response["type"] == "session.error"
    assert "PCM16" in response["error"]


def test_thread_continuity_across_chat_and_web_call() -> None:
    runtime = Runtime()
    thread_id = "existing-chat-thread"
    state = runtime.voice_session_service.create_session(thread_id=thread_id)

    runtime.voice_session_service.accept_audio_frame(
        state.voice_session_id,
        make_audio_frame(sine_pcm16(duration_seconds=1.0).payload, sequence=1),
        session="db-session",
    )
    runtime.voice_session_service.accept_audio_frame(
        state.voice_session_id,
        make_audio_frame(sine_pcm16(duration_seconds=1.0).payload, sequence=2),
        session="db-session",
    )

    assert state.thread_id == thread_id
    assert runtime.agent.calls[0]["thread_id"] == thread_id


def test_speech_stack_prepare_loads_models_without_audio_turn_state() -> None:
    agent = RecordingAgentService()
    stt = WarmableStt()
    tts = WarmableTts()
    service = VoiceSessionService(
        agent,
        vad_factory=ScriptedVad,
        speech_to_text=stt,
        text_to_speech=tts,
    )
    state = service.create_session(thread_id="thread-a")

    timings = service.prepare_speech_stack()

    assert stt.model_loads == 1
    assert tts.loads == 1
    assert "stt_prepare_seconds" in timings
    assert "tts_prepare_seconds" in timings
    assert state.thread_id == "thread-a"
    assert state.status == VoiceSessionStatus.IDLE


def test_websocket_route_uses_worker_thread_boundary_for_speech() -> None:
    source = open("app/api/routes/voice.py", encoding="utf-8").read()

    assert "asyncio.to_thread" in source
    assert "_process_audio_frame_sync" in source
    assert "_process_final_transcript_sync" in source


def test_pocket_tts_adapter_uses_streaming_generation_api() -> None:
    source = open("app/voice/providers.py", encoding="utf-8").read()

    assert "generate_audio_stream" in source
    assert "first_audio_seconds" in source
