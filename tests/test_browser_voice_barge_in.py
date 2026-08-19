"""Focused tests for browser voice barge-in and generation cancellation."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from aiortc.mediastreams import MediaStreamError

from app.voice.audio import make_audio_frame, sine_pcm16
from app.voice.contracts import (
    AudioFrame,
    SpeechRecognitionResult,
    SpeechSynthesisResult,
    VoiceEvent,
    VoiceEventType,
    VoiceSessionStatus,
)
from app.voice.session import VoiceSessionService
from app.voice.webrtc import WebRTCDataChannelTransport, WebRTCOutputAudioTrack


@dataclass
class RecordingAgentService:
    response: str = "Assistant reply."

    def __post_init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def respond(self, message: str, *, session: object, thread_id: str | None = None):
        self.calls.append(
            {"message": message, "session": session, "thread_id": thread_id}
        )
        return SimpleNamespace(
            conversation_id=1,
            thread_id=thread_id or "thread-from-agent",
            response=self.response,
            provider="test",
            model="deterministic",
        )


class SequenceVad:
    def __init__(self, sequence: list[list[VoiceEventType]]) -> None:
        self.sequence = list(sequence)

    def reset(self) -> None:
        self.sequence = []

    def accept_audio(self, frame: AudioFrame) -> list[VoiceEventType]:
        if self.sequence:
            return self.sequence.pop(0)
        return []


class RecordingStt:
    def __init__(self, transcript: str = "new customer speech") -> None:
        self.transcript = transcript
        self.calls: list[bytes] = []

    def transcribe(self, audio: bytes, *, sample_rate: int) -> SpeechRecognitionResult:
        self.calls.append(audio)
        return SpeechRecognitionResult(
            text=self.transcript,
            duration_seconds=len(audio) / 2 / sample_rate,
            inference_seconds=0.01,
        )

    def close(self) -> None:
        pass


class GenerationAwareTts:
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
        self.calls.append({"text": text, "generation_id": generation_id, "voice_session_id": voice_session_id})
        if (voice_session_id, generation_id) in self.cancelled:
            return SpeechSynthesisResult([], 16_000, 1, 0.0)
        return SpeechSynthesisResult(
            frames=[
                make_audio_frame(sine_pcm16(duration_seconds=0.04).payload, sequence=1),
                make_audio_frame(sine_pcm16(duration_seconds=0.04).payload, sequence=2),
            ],
            sample_rate=16_000,
            channels=1,
            duration_seconds=0.08,
            first_audio_seconds=0.001,
            total_seconds=0.002,
        )

    def cancel(self, *, voice_session_id: str, generation_id: int) -> None:
        if (voice_session_id, generation_id) not in self.cancelled:
            self.cancelled.append((voice_session_id, generation_id))


class WarmableStt(RecordingStt):
    def __init__(self) -> None:
        super().__init__()
        self.model_loads = 0

    def _model(self):
        self.model_loads += 1
        return object()


class WarmableTts(GenerationAwareTts):
    def __init__(self) -> None:
        super().__init__()
        self.loads = 0

    def _load(self):
        self.loads += 1
        return object(), {}


def make_pcm_frame(sequence: int) -> AudioFrame:
    return make_audio_frame(sine_pcm16(duration_seconds=0.04).payload, sequence=sequence)


def speaking_service(
    *,
    vad_sequence: list[list[VoiceEventType]] | None = None,
    transcript: str = "new customer speech",
) -> tuple[VoiceSessionService, RecordingAgentService, GenerationAwareTts]:
    agent = RecordingAgentService()
    tts = GenerationAwareTts()
    service = VoiceSessionService(
        agent,
        vad_factory=lambda: SequenceVad(
            vad_sequence or [[VoiceEventType.SPEECH_STARTED]]
        ),
        speech_to_text=RecordingStt(transcript),
        text_to_speech=tts,
    )
    return service, agent, tts


def begin_speaking_turn(
    service: VoiceSessionService,
    *,
    message: str = "book me for Monday",
) -> tuple[object, int]:
    state = service.create_session(thread_id="shared-thread")
    events = service.accept_final_transcript(
        state.voice_session_id,
        message,
        session="db-session",
    )
    generation_id = next(
        event.generation_id
        for event in events
        if event.type == VoiceEventType.RESPONSE_CREATED
    )
    assert generation_id is not None
    assert state.status == VoiceSessionStatus.SPEAKING
    assert state.active_generation_id == generation_id
    return state, generation_id


def test_barge_in_during_active_tts_stops_playback_and_keeps_listening() -> None:
    service, agent, tts = speaking_service()
    state, generation_id = begin_speaking_turn(service)

    events = service.accept_audio_frame(
        state.voice_session_id,
        make_pcm_frame(1),
        session="db-session",
    )
    event_types = [event.type for event in events]

    assert VoiceEventType.BARGE_IN_DETECTED in event_types
    assert VoiceEventType.RESPONSE_CANCELLED in event_types
    assert VoiceEventType.SPEECH_STARTED in event_types
    assert state.status == VoiceSessionStatus.LISTENING
    assert state.closed is False
    assert tts.cancelled == [(state.voice_session_id, generation_id)]
    assert not service.is_generation_active(state.voice_session_id, generation_id)
    assert agent.calls == [
        {
            "message": "book me for Monday",
            "session": "db-session",
            "thread_id": "shared-thread",
        }
    ]
    barge_in = next(event for event in events if event.type == VoiceEventType.BARGE_IN_DETECTED)
    cancelled = next(event for event in events if event.type == VoiceEventType.RESPONSE_CANCELLED)
    assert barge_in.generation_id == generation_id
    assert cancelled.generation_id == generation_id
    assert (barge_in.payload or {}).get("status") == VoiceSessionStatus.INTERRUPTED.value
    assert (cancelled.payload or {}).get("status") == VoiceSessionStatus.INTERRUPTED.value


def test_stale_audio_is_discarded_after_interruption() -> None:
    service, _, tts = speaking_service()
    state, generation_id = begin_speaking_turn(service)

    service.interrupt_for_barge_in(state.voice_session_id)
    stale_frame = service.accept_response_audio_frame(
        state.voice_session_id,
        generation_id=generation_id,
        frame=make_pcm_frame(9),
    )
    stale_synthesis = service.synthesize_response_audio(
        state.voice_session_id,
        "late assistant audio",
        generation_id=generation_id,
    )

    assert stale_frame is None
    assert stale_synthesis == []
    assert tts.calls == []
    assert tts.cancelled == [(state.voice_session_id, generation_id)]


def test_webrtc_track_discards_stale_generation_audio() -> None:
    async def run() -> None:
        track = WebRTCOutputAudioTrack()
        stale = make_pcm_frame(1)
        fresh = make_pcm_frame(2)
        await track.enqueue(generation_id=3, frame=stale)
        track.cancel_generation(3)
        await track.enqueue(generation_id=3, frame=stale)
        await track.enqueue(generation_id=4, frame=fresh)

        played = await track.recv()
        await track.close_queue()
        with pytest.raises(MediaStreamError):
            await track.recv()

        assert played.sample_rate == 16_000
        assert played.samples == len(fresh.payload) // 2

    asyncio.run(run())


def test_repeated_barge_in_is_idempotent() -> None:
    service, agent, tts = speaking_service(
        vad_sequence=[
            [VoiceEventType.SPEECH_STARTED],
            [VoiceEventType.SPEECH_STARTED],
            [VoiceEventType.SPEECH_STARTED],
        ]
    )
    state, generation_id = begin_speaking_turn(service)

    first = service.interrupt_for_barge_in(state.voice_session_id)
    second = service.interrupt_for_barge_in(state.voice_session_id)
    third_cancel = service.cancel_active_response(state.voice_session_id)
    later = service.accept_audio_frame(
        state.voice_session_id,
        make_pcm_frame(2),
        session="db-session",
    )
    later.extend(
        service.accept_audio_frame(
            state.voice_session_id,
            make_pcm_frame(3),
            session="db-session",
        )
    )

    assert [event.type for event in first] == [
        VoiceEventType.BARGE_IN_DETECTED,
        VoiceEventType.RESPONSE_CANCELLED,
    ]
    assert second == []
    assert third_cancel.type == VoiceEventType.RESPONSE_CANCELLED
    assert third_cancel.generation_id == generation_id
    assert tts.cancelled == [(state.voice_session_id, generation_id)]
    assert [event.type for event in later].count(VoiceEventType.BARGE_IN_DETECTED) == 0
    assert [event.type for event in later].count(VoiceEventType.RESPONSE_CANCELLED) == 0
    assert len(agent.calls) == 1
    assert state.status == VoiceSessionStatus.LISTENING
    assert state.closed is False


def test_microphone_and_session_remain_active_after_barge_in() -> None:
    service, _, _ = speaking_service()
    state, _generation_id = begin_speaking_turn(service)

    service.accept_audio_frame(
        state.voice_session_id,
        make_pcm_frame(1),
        session="db-session",
    )

    live = service.get_session(state.voice_session_id)
    assert live is state
    assert live.closed is False
    assert live.status == VoiceSessionStatus.LISTENING
    assert live.thread_id == "shared-thread"


def test_barge_in_does_not_create_duplicate_agent_turn() -> None:
    service, agent, _tts = speaking_service(
        vad_sequence=[
            [VoiceEventType.SPEECH_STARTED],
            [VoiceEventType.SPEECH_STOPPED],
        ],
        transcript="actually Tuesday morning",
    )
    state, _generation_id = begin_speaking_turn(service, message="book me for Monday")

    service.accept_audio_frame(
        state.voice_session_id,
        make_pcm_frame(1),
        session="db-session",
    )
    assert agent.calls == [
        {
            "message": "book me for Monday",
            "session": "db-session",
            "thread_id": "shared-thread",
        }
    ]

    events = service.accept_audio_frame(
        state.voice_session_id,
        make_pcm_frame(2),
        session="db-session",
    )

    assert [call["message"] for call in agent.calls] == [
        "book me for Monday",
        "actually Tuesday morning",
    ]
    assert len(agent.calls) == 2
    assert VoiceEventType.TRANSCRIPT_FINAL in [event.type for event in events]
    assert VoiceEventType.RESPONSE_CREATED in [event.type for event in events]


def test_completed_turn_does_not_false_barge_in_on_next_speech(monkeypatch: pytest.MonkeyPatch) -> None:
    service, agent, _tts = speaking_service(
        vad_sequence=[
            [VoiceEventType.SPEECH_STARTED],
            [VoiceEventType.SPEECH_STOPPED],
            [VoiceEventType.SPEECH_STARTED],
        ]
    )
    state = service.create_session(thread_id="shared-thread")
    service.start_listening(state.voice_session_id)
    service.accept_audio_frame(
        state.voice_session_id,
        make_pcm_frame(1),
        session="db-session",
    )
    complete = service.accept_audio_frame(
        state.voice_session_id,
        make_pcm_frame(2),
        session="db-session",
    )

    assert VoiceEventType.RESPONSE_AUDIO_DONE in [event.type for event in complete]
    # Synthesis completing does not mean playback has finished on the
    # browser: the generation intentionally stays "active" (barge-in
    # eligible) for its estimated real-world playback duration rather than
    # clearing instantly - see VoiceSessionService._expire_generation_if_due.
    assert state.status == VoiceSessionStatus.SPEAKING
    assert state.active_generation_id is not None

    # Simulate the turn genuinely finishing (audio fully played out) by
    # advancing past the barge-in-eligible window before the next speech
    # arrives, so this test targets a truly completed turn rather than one
    # still mid-playback.
    future_time = time.monotonic() + 10.0
    monkeypatch.setattr(time, "monotonic", lambda: future_time)

    next_speech = service.accept_audio_frame(
        state.voice_session_id,
        make_pcm_frame(3),
        session="db-session",
    )
    assert VoiceEventType.BARGE_IN_DETECTED not in [event.type for event in next_speech]
    assert VoiceEventType.SPEECH_STARTED in [event.type for event in next_speech]
    assert len(agent.calls) == 1
    assert state.status == VoiceSessionStatus.LISTENING


def test_readiness_prepare_and_diagnostics_remain_available() -> None:
    agent = RecordingAgentService()
    stt = WarmableStt()
    tts = WarmableTts()
    service = VoiceSessionService(
        agent,
        vad_factory=lambda: SequenceVad([]),
        speech_to_text=stt,
        text_to_speech=tts,
    )
    state = service.create_session(thread_id="thread-a")

    timings = service.prepare_speech_stack()
    source = open("static/demo/app.js", encoding="utf-8").read()

    assert stt.model_loads == 1
    assert tts.loads == 1
    assert "stt_prepare_seconds" in timings
    assert "tts_prepare_seconds" in timings
    assert state.status == VoiceSessionStatus.IDLE
    assert 'setDiagnostic("mic", "LIVE", "diag-ready")' in source
    assert 'setDiagnostic("webrtc", "CONNECTED", "diag-connected")' in source
    assert 'setDiagnostic("server_audio", "TRACK RECEIVED", "diag-ready")' in source
    assert 'setDiagnostic("vad", "BARGE_IN_DETECTED", "diag-detected")' in source
    assert 'setDiagnostic("audio_out", "INTERRUPTED", "diag-waiting")' in source
    assert 'event.type === "barge_in.detected"' in source
    assert "function invalidateRealtimeGeneration(generationId)" in source
    assert "cancelledAudioGenerationIds[event.generation_id]" in source
    assert "realtimeRemoteAudio.muted = true" in source
    assert "stopRealtimeWebCall();" not in source.split(
        "function handleRealtimeVoiceEvent(event)"
    )[1].split("async function startRealtimeWebSocketCall()")[0]


def test_webrtc_cancel_event_flushes_queued_audio() -> None:
    class FakeChannel:
        readyState = "open"

        def __init__(self) -> None:
            self.sent: list[str] = []

        def send(self, payload: str) -> None:
            self.sent.append(payload)

    async def run() -> None:
        import base64

        channel = FakeChannel()
        track = WebRTCOutputAudioTrack()
        transport = WebRTCDataChannelTransport(
            data_channel=channel,
            audio_track=track,
        )
        audio = base64.b64encode(sine_pcm16(duration_seconds=0.04).payload).decode("ascii")
        await transport.send_event(
            VoiceEvent(
                type=VoiceEventType.RESPONSE_AUDIO_DELTA,
                voice_session_id="voice-1",
                generation_id=8,
                payload={
                    "audio": audio,
                    "sequence": 1,
                    "sample_rate": 16_000,
                    "channels": 1,
                    "encoding": "pcm16",
                },
            )
        )
        await transport.send_event(
            VoiceEvent(
                type=VoiceEventType.BARGE_IN_DETECTED,
                voice_session_id="voice-1",
                generation_id=8,
                payload={"status": VoiceSessionStatus.INTERRUPTED.value},
            )
        )
        await transport.send_event(
            VoiceEvent(
                type=VoiceEventType.RESPONSE_CANCELLED,
                voice_session_id="voice-1",
                generation_id=8,
                payload={"status": VoiceSessionStatus.INTERRUPTED.value},
            )
        )
        await track.enqueue(generation_id=8, frame=make_pcm_frame(2))
        await track.close_queue()
        with pytest.raises(MediaStreamError):
            await track.recv()
        assert any("barge_in.detected" in item for item in channel.sent)
        assert any("response.cancelled" in item for item in channel.sent)

    asyncio.run(run())
