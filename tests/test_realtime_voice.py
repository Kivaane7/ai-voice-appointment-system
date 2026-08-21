"""Realtime voice session architecture tests."""

from dataclasses import dataclass
from types import SimpleNamespace
from uuid import uuid4

import asyncio
import base64
import json

import av
import numpy as np
import pytest
from aiortc import MediaStreamTrack, RTCPeerConnection
from fastapi.testclient import TestClient

from app.agent.checkpoint import CheckpointResource
from app.agent.runtime import AgentRuntime
from app.core.config import Settings
from app.main import create_app
from app.voice.contracts import (
    AudioEncoding,
    AudioFormat,
    AudioFrame,
    SpeechToTextAdapter,
    TextToSpeechAdapter,
    TurnDetectionAdapter,
    VoiceEvent,
    VoiceActivityDetector,
    VoiceEventType,
    VoiceSessionStatus,
)
from app.voice.audio import sine_pcm16
from app.voice.session import VoiceSessionError, VoiceSessionService
from app.voice.webrtc import (
    WEBRTC_TRANSPORT,
    WebRTCAudioNormalizer,
    WebRTCDataChannelTransport,
    WebRTCOutputAudioTrack,
    create_connection_metadata,
)


@dataclass
class RecordingAgentService:
    response: str = "Same backend appointment response."

    def __post_init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def respond(self, message: str, *, session: object, thread_id: str | None = None):
        self.calls.append(
            {
                "message": message,
                "session": session,
                "thread_id": thread_id,
            }
        )
        return SimpleNamespace(
            conversation_id=1,
            thread_id=thread_id or "thread-from-agent",
            response=self.response,
            provider="test",
            model="deterministic",
        )


class DummyCheckpointer:
    pass


def make_service() -> tuple[VoiceSessionService, RecordingAgentService]:
    agent = RecordingAgentService()
    return VoiceSessionService(agent), agent


def test_voice_session_creation_unique_id_and_thread_mapping() -> None:
    service, _ = make_service()

    first = service.create_session(thread_id="thread-a")
    second = service.create_session(thread_id="thread-a")

    assert first.voice_session_id != second.voice_session_id
    assert first.thread_id == "thread-a"
    assert first.status == VoiceSessionStatus.IDLE
    assert first.events[-1].type == VoiceEventType.SESSION_CREATED


def test_voice_state_transition_sequence_is_explicit() -> None:
    service, _ = make_service()
    state = service.create_session()

    service.start_listening(state.voice_session_id)
    assert state.status == VoiceSessionStatus.LISTENING

    service.stop_listening(state.voice_session_id)
    assert state.status == VoiceSessionStatus.TRANSCRIBING

    events = service.accept_final_transcript(
        state.voice_session_id,
        "I want to book an appointment",
        session=object(),
    )

    assert [event.type for event in events] == [
        VoiceEventType.TRANSCRIPT_FINAL,
        VoiceEventType.RESPONSE_CREATED,
        VoiceEventType.RESPONSE_TEXT_DONE,
    ]
    assert state.status == VoiceSessionStatus.IDLE
    assert state.thread_id == "thread-from-agent"


def test_voice_originated_text_uses_same_conversation_agent_service() -> None:
    service, agent = make_service()
    state = service.create_session(thread_id="shared-thread")

    service.stop_listening(state.voice_session_id)
    service.accept_final_transcript(
        state.voice_session_id,
        "What services do you have?",
        session="db-session",
    )

    assert agent.calls == [
        {
            "message": "What services do you have?",
            "session": "db-session",
            "thread_id": "shared-thread",
        }
    ]


def test_interruption_changes_generation_and_rejects_stale_output() -> None:
    service, _ = make_service()
    state = service.create_session()
    state.status = VoiceSessionStatus.SPEAKING
    state.generation_id = 1
    state.active_generation_id = 1
    old_generation = state.active_generation_id

    cancelled = service.cancel_active_response(state.voice_session_id)

    assert state.status == VoiceSessionStatus.INTERRUPTED
    assert cancelled.type == VoiceEventType.RESPONSE_CANCELLED
    assert state.generation_id != old_generation
    assert service.accept_response_text_delta(
        state.voice_session_id,
        generation_id=old_generation or 1,
        text="late text",
    ) is None


def test_stale_generation_audio_is_ignored() -> None:
    service, _ = make_service()
    state = service.create_session()
    state.status = VoiceSessionStatus.SPEAKING
    state.generation_id = 1
    state.active_generation_id = 1
    old_generation = state.active_generation_id
    service.cancel_active_response(state.voice_session_id)

    frame = AudioFrame(
        payload=b"\x00\x00",
        format=AudioFormat(sample_rate=16_000, channels=1),
        sequence=1,
    )

    assert service.accept_response_audio_frame(
        state.voice_session_id,
        generation_id=old_generation,
        frame=frame,
    ) is None


def test_session_close_removes_session() -> None:
    service, _ = make_service()
    state = service.create_session()

    closed = service.close_session(state.voice_session_id)

    assert closed.closed is True
    assert closed.status == VoiceSessionStatus.ENDED
    with pytest.raises(VoiceSessionError):
        service.get_session(state.voice_session_id)


def test_malformed_transition_is_safe() -> None:
    service, _ = make_service()
    state = service.create_session()
    service.close_session(state.voice_session_id)
    service._sessions[state.voice_session_id] = state

    with pytest.raises(VoiceSessionError):
        service.start_listening(state.voice_session_id)

    assert state.events[-1].type == VoiceEventType.SESSION_ERROR


def test_voice_adapter_boundaries_are_protocols() -> None:
    assert VoiceActivityDetector is not None
    assert SpeechToTextAdapter is not None
    assert TextToSpeechAdapter is not None
    assert TurnDetectionAdapter is not None
    assert AudioEncoding.PCM16.value == "pcm16"


class CloseRecordingRuntime:
    def __init__(self) -> None:
        self.agent = RecordingAgentService()
        self.service = self.agent
        self.voice_session_service = VoiceSessionService(self.agent)
        self.checkpoint_resource = CheckpointResource(DummyCheckpointer(), lambda: None)
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1


def voice_test_app(runtime: CloseRecordingRuntime):
    return create_app(
        Settings(_env_file=None),
        runtime_factory=lambda _: runtime,
    )


def test_websocket_session_creation_and_thread_continuity() -> None:
    runtime = CloseRecordingRuntime()

    with TestClient(voice_test_app(runtime)) as client:
        with client.websocket_connect("/voice/realtime") as websocket:
            thread_id = str(uuid4())
            websocket.send_json({"type": "session.create", "thread_id": thread_id})
            created = websocket.receive_json()
            assert created["type"] == "session.created"
            assert created["thread_id"] == thread_id

            websocket.send_json(
                {
                    "type": "transcript.final",
                    "voice_session_id": created["voice_session_id"],
                    "text": "What services do you have?",
                }
            )
            received = [websocket.receive_json() for _ in range(3)]

    assert [item["type"] for item in received] == [
        "transcript.final",
        "response.created",
        "response.text.done",
    ]
    assert runtime.agent.calls[0]["thread_id"] == thread_id


def test_websocket_malformed_event_is_handled_safely() -> None:
    runtime = CloseRecordingRuntime()

    with TestClient(voice_test_app(runtime)) as client:
        with client.websocket_connect("/voice/realtime") as websocket:
            websocket.send_json({"type": ""})
            response = websocket.receive_json()

    assert response["type"] == "session.error"
    assert response["error"] == "Malformed voice event."


def test_websocket_disconnect_cleans_session() -> None:
    runtime = CloseRecordingRuntime()

    with TestClient(voice_test_app(runtime)) as client:
        with client.websocket_connect("/voice/realtime") as websocket:
            websocket.send_json({"type": "session.create"})
            created = websocket.receive_json()
            voice_session_id = created["voice_session_id"]
            assert runtime.voice_session_service.get_session(voice_session_id)

    with pytest.raises(VoiceSessionError):
        runtime.voice_session_service.get_session(voice_session_id)


def test_webrtc_rejects_malformed_sdp() -> None:
    runtime = CloseRecordingRuntime()

    with TestClient(voice_test_app(runtime)) as client:
        response = client.post(
            "/voice/webrtc/offer",
            json={"type": "offer", "sdp": "not real sdp", "thread_id": str(uuid4())},
        )

    assert response.status_code == 400
    assert "WebRTC" in response.json()["detail"] or "Invalid" in response.json()["detail"]


def test_webrtc_offer_creates_voice_session_and_answer() -> None:
    class SilentAudioTrack(MediaStreamTrack):
        kind = "audio"

        async def recv(self):
            frame = av.AudioFrame(format="s16", layout="mono", samples=160)
            frame.sample_rate = 16_000
            return frame

    async def make_offer() -> dict[str, str]:
        peer = RTCPeerConnection()
        peer.createDataChannel("client-control")
        peer.addTrack(SilentAudioTrack())
        offer = await peer.createOffer()
        await peer.setLocalDescription(offer)
        payload = {
            "type": peer.localDescription.type,
            "sdp": peer.localDescription.sdp,
        }
        await peer.close()
        return payload

    runtime = CloseRecordingRuntime()
    thread_id = str(uuid4())
    offer = asyncio.run(make_offer())
    offer["thread_id"] = thread_id

    with TestClient(voice_test_app(runtime)) as client:
        response = client.post("/voice/webrtc/offer", json=offer)
        body = response.json()
        assert runtime.voice_session_service.get_session(body["voice_session_id"]).thread_id == thread_id

    assert response.status_code == 200
    assert body["type"] == "answer"
    assert body["voice_session_id"]
    assert body["thread_id"] == thread_id
    assert body["transport_connection_id"]


def test_webrtc_audio_normalizer_outputs_internal_pcm16_mono_16khz() -> None:
    samples = np.ones((1, 480), dtype=np.float32) * 0.2
    frame = av.AudioFrame.from_ndarray(samples, format="flt", layout="mono")
    frame.sample_rate = 48_000

    normalized = WebRTCAudioNormalizer.to_internal_frame(frame, sequence=7)

    assert normalized.sequence == 7
    assert normalized.format.sample_rate == 16_000
    assert normalized.format.channels == 1
    assert normalized.format.encoding == AudioEncoding.PCM16
    assert len(normalized.payload) % 2 == 0


def test_webrtc_audio_normalizer_resamples_live_browser_stereo_48khz() -> None:
    """Live browser-style WebRTC frames are resampled to non-silent PCM16 mono 16 kHz."""

    left = np.ones(960, dtype=np.float32) * 0.2
    right = np.ones(960, dtype=np.float32) * -0.1
    samples = np.stack([left, right])
    frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout="stereo")
    frame.sample_rate = 48_000

    normalized_frames = WebRTCAudioNormalizer().to_internal_frames(frame, sequence=3)

    assert normalized_frames
    assert [item.sequence for item in normalized_frames] == list(
        range(3, 3 + len(normalized_frames))
    )
    payload = b"".join(item.payload for item in normalized_frames)
    normalized = np.frombuffer(payload, dtype=np.int16)
    assert all(item.format.sample_rate == 16_000 for item in normalized_frames)
    assert all(item.format.channels == 1 for item in normalized_frames)
    assert all(item.format.encoding == AudioEncoding.PCM16 for item in normalized_frames)
    assert normalized.size > 0
    assert int(np.max(np.abs(normalized))) > 0


def test_webrtc_transport_enqueues_audio_and_cancels_stale_generation() -> None:
    class FakeChannel:
        readyState = "open"

        def __init__(self) -> None:
            self.sent: list[str] = []

        def send(self, payload: str) -> None:
            self.sent.append(payload)

    async def run() -> None:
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
                generation_id=3,
                payload={
                    "audio": audio,
                    "sequence": 1,
                    "sample_rate": 16_000,
                    "channels": 1,
                    "encoding": "pcm16",
                },
            )
        )
        # RESPONSE_AUDIO_DELTA must go ONLY through the native RTP audio
        # track, never also over the data channel - the browser's shared
        # event handler would otherwise decode and play the same audio a
        # second time through an independent, unsynchronized path,
        # overlapping with the native track and producing broken/crackling
        # playback.
        assert channel.sent == []
        assert not track._queue.empty()

        await transport.send_event(
            VoiceEvent(
                type=VoiceEventType.RESPONSE_CANCELLED,
                voice_session_id="voice-1",
                generation_id=3,
            )
        )
        await transport.close()
        assert len(channel.sent) == 1
        sent_types = [json.loads(item)["type"] for item in channel.sent]
        assert sent_types == ["response.cancelled"]

    asyncio.run(run())


def test_webrtc_connection_metadata_is_telephony_ready_without_database_table() -> None:
    metadata = create_connection_metadata(
        voice_session_id="voice-1",
        thread_id="thread-1",
    )

    assert metadata.transport == WEBRTC_TRANSPORT
    assert metadata.voice_session_id == "voice-1"
    assert metadata.thread_id == "thread-1"
    assert metadata.provider_call_id is None
    assert metadata.caller_number is None
    assert metadata.called_number is None


def test_webrtc_route_emits_microphone_audio_path_diagnostics() -> None:
    """Server WebRTC route must expose audio-track/frame proof for manual smoke tests."""

    source = open("app/api/routes/voice.py", encoding="utf-8").read()

    assert "webrtc_audio_track_received" in source
    assert "webrtc_first_audio_frame_received" in source
    assert "webrtc_audio_track_ended" in source
    assert "normalizer.to_internal_frames" in source
    assert "normalized_audio_signal" in source
    assert 'send_webrtc_audio_status("audio_track_received")' in source
    assert '"first_audio_frame_received"' in source
    assert '"audio_frames_received"' in source
    assert '"audio_track_ended"' in source


def test_no_booking_logic_is_duplicated_in_voice_session_service() -> None:
    import app.voice.session as voice_session_module

    source = voice_session_module.__dict__
    assert "BookingConversationService" not in source
    assert "CancellationConversationService" not in source
    assert "RescheduleConversationService" not in source


def test_browser_voice_fallback_static_script_is_unchanged_contract() -> None:
    script = open("static/demo/app.js", encoding="utf-8").read()

    assert "SpeechRecognition" in script
    assert "webkitSpeechRecognition" in script
    assert "speechSynthesis" in script
    assert "/agent/message" in script
    assert "sessionStorage" in script
