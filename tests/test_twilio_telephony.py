"""Twilio telephony adapter tests using synthetic media-stream events."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from twilio.request_validator import RequestValidator

from app.agent.checkpoint import CheckpointResource
from app.core.config import Settings
from app.main import create_app
from app.voice.audio import VOICE_SAMPLE_RATE, make_audio_frame, sine_pcm16
from app.voice.contracts import VoiceEvent, VoiceEventType
from app.voice.session import VoiceSessionService
from app.voice.twilio import (
    TWILIO_SAMPLE_RATE,
    internal_frame_to_twilio_payload,
    twilio_media_payload_to_internal_frame,
)


@dataclass
class RecordingAgentService:
    response: str = "Sure, I can help with that appointment."

    def respond(self, message: str, *, session: object, thread_id: str | None = None):
        return SimpleNamespace(
            conversation_id=1,
            thread_id=thread_id or "thread-from-agent",
            response=self.response,
            provider="test",
            model="deterministic",
        )


class DummyCheckpointer:
    pass


class Runtime:
    def __init__(self) -> None:
        self.service = RecordingAgentService()
        self.voice_session_service = VoiceSessionService(self.service)
        self.checkpoint_resource = CheckpointResource(DummyCheckpointer(), lambda: None)

    def close(self) -> None:
        pass


def telephony_app(settings: Settings | None = None, runtime: Runtime | None = None):
    return create_app(
        settings or Settings(_env_file=None),
        runtime_factory=lambda _: runtime or Runtime(),
    )


def test_twilio_voice_webhook_returns_bidirectional_stream_twiml() -> None:
    settings = Settings(
        _env_file=None,
        app_env="test",
        public_base_url="https://demo.example.com",
        twilio_auth_token="secret",
    )
    client = TestClient(telephony_app(settings))
    url = "https://demo.example.com/telephony/twilio/voice"
    form = {"CallSid": "CA123", "From": "+94770000000", "To": "+15551234567"}
    signature = RequestValidator("secret").compute_signature(url, form)

    response = client.post(
        "/telephony/twilio/voice",
        data=form,
        headers={"X-Twilio-Signature": signature},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/xml")
    assert "<Connect>" in response.text
    assert '<Stream url="wss://demo.example.com/telephony/twilio/media">' in response.text
    assert 'name="callSid" value="CA123"' in response.text
    assert 'name="from" value="+94770000000"' in response.text
    assert "secret" not in response.text


def test_twilio_voice_webhook_rejects_invalid_signature() -> None:
    settings = Settings(
        _env_file=None,
        app_env="test",
        public_base_url="https://demo.example.com",
        twilio_auth_token="secret",
    )
    client = TestClient(telephony_app(settings))

    response = client.post(
        "/telephony/twilio/voice",
        data={"CallSid": "CA123"},
        headers={"X-Twilio-Signature": "bad"},
    )

    assert response.status_code == 403


def test_twilio_voice_webhook_requires_auth_token_when_validation_enabled() -> None:
    settings = Settings(
        _env_file=None,
        app_env="test",
        public_base_url="https://demo.example.com",
        twilio_auth_token=None,
    )
    client = TestClient(telephony_app(settings))

    response = client.post("/telephony/twilio/voice", data={"CallSid": "CA123"})

    assert response.status_code == 503
    assert "TWILIO_AUTH_TOKEN" in response.text


def test_dev_signature_bypass_is_explicit_and_returns_twiml_without_token() -> None:
    settings = Settings(
        _env_file=None,
        app_env="development",
        public_base_url="https://demo.example.com",
        twilio_auth_token=None,
        twilio_validate_signatures=False,
    )
    client = TestClient(telephony_app(settings))

    response = client.post("/telephony/twilio/voice", data={"CallSid": "CA123"})

    assert response.status_code == 200
    assert "<Stream" in response.text


def test_twilio_mulaw_media_round_trip_normalizes_to_internal_audio() -> None:
    internal = sine_pcm16(duration_seconds=0.1)
    twilio_payload = internal_frame_to_twilio_payload(
        make_audio_frame(internal.payload, sequence=1)
    )

    decoded = twilio_media_payload_to_internal_frame(twilio_payload, sequence=2)

    assert decoded.format.sample_rate == VOICE_SAMPLE_RATE
    assert decoded.format.channels == 1
    assert decoded.sequence == 2
    assert len(base64.b64decode(twilio_payload)) == int(0.1 * TWILIO_SAMPLE_RATE)
    assert len(decoded.payload) == len(internal.payload)


def test_twilio_media_start_maps_call_metadata_and_creates_voice_session() -> None:
    settings = Settings(
        _env_file=None,
        app_env="test",
        public_base_url="https://demo.example.com",
        twilio_validate_signatures=False,
    )
    runtime = Runtime()
    with TestClient(telephony_app(settings, runtime)) as client:
        with client.websocket_connect("/telephony/twilio/media") as websocket:
            websocket.send_text(json.dumps({"event": "connected"}))
            assert websocket.receive_json()["event"] == "connected"
            websocket.send_json(_start_event())
            started = websocket.receive_json()

    assert started["event"] == "session"
    assert started["status"] == "started"
    assert started["callSid"] == "CA123"
    assert started["streamSid"] == "MZ123"
    assert started["thread_id"] is None


def test_twilio_media_event_uses_shared_voice_service_and_sends_audio_mark(monkeypatch) -> None:
    settings = Settings(
        _env_file=None,
        app_env="test",
        public_base_url="https://demo.example.com",
        twilio_validate_signatures=False,
    )
    runtime = Runtime()
    audio = sine_pcm16(duration_seconds=0.04)
    audio_event = VoiceEvent(
        type=VoiceEventType.RESPONSE_AUDIO_DELTA,
        voice_session_id="voice-1",
        generation_id=7,
        payload={
            "audio": base64.b64encode(audio.payload).decode("ascii"),
            "sequence": 1,
            "sample_rate": VOICE_SAMPLE_RATE,
            "channels": 1,
            "encoding": "pcm16",
        },
    )

    def fake_process(voice_service, voice_session_id, frame):
        assert voice_service is runtime.voice_session_service
        assert voice_session_id
        assert frame.format.sample_rate == VOICE_SAMPLE_RATE
        return [audio_event]

    monkeypatch.setattr("app.api.routes.telephony._process_audio_frame_sync", fake_process)

    with TestClient(telephony_app(settings, runtime)) as client:
        with client.websocket_connect("/telephony/twilio/media") as websocket:
            websocket.send_json(_start_event())
            websocket.receive_json()
            websocket.send_json(
                {
                    "event": "media",
                    "media": {
                        "payload": internal_frame_to_twilio_payload(
                            make_audio_frame(audio.payload, sequence=1)
                        )
                    },
                }
            )
            outbound = websocket.receive_json()
            mark = websocket.receive_json()

    assert outbound["event"] == "media"
    assert outbound["streamSid"] == "MZ123"
    assert base64.b64decode(outbound["media"]["payload"])
    assert mark == {
        "event": "mark",
        "streamSid": "MZ123",
        "mark": {"name": "generation-7-chunk-1"},
    }


def test_twilio_cancelled_response_sends_clear(monkeypatch) -> None:
    settings = Settings(
        _env_file=None,
        app_env="test",
        public_base_url="https://demo.example.com",
        twilio_validate_signatures=False,
    )
    runtime = Runtime()

    def fake_process(voice_service, voice_session_id, frame):
        return [
            VoiceEvent(
                type=VoiceEventType.RESPONSE_CANCELLED,
                voice_session_id=voice_session_id,
                generation_id=3,
            )
        ]

    monkeypatch.setattr("app.api.routes.telephony._process_audio_frame_sync", fake_process)

    with TestClient(telephony_app(settings, runtime)) as client:
        with client.websocket_connect("/telephony/twilio/media") as websocket:
            websocket.send_json(_start_event())
            websocket.receive_json()
            websocket.send_json(
                {
                    "event": "media",
                    "media": {
                        "payload": internal_frame_to_twilio_payload(
                            make_audio_frame(
                                sine_pcm16(duration_seconds=0.02).payload,
                                sequence=1,
                            )
                        )
                    },
                }
            )
            clear = websocket.receive_json()

    assert clear == {"event": "clear", "streamSid": "MZ123"}


def test_twilio_media_route_reports_malformed_event_without_crashing() -> None:
    settings = Settings(
        _env_file=None,
        app_env="test",
        public_base_url="https://demo.example.com",
        twilio_validate_signatures=False,
    )
    with TestClient(telephony_app(settings)) as client:
        with client.websocket_connect("/telephony/twilio/media") as websocket:
            websocket.send_text("not-json")
            response = websocket.receive_json()

    assert response["event"] == "error"
    assert "Malformed Twilio media JSON" in response["message"]


def test_twilio_media_stop_closes_voice_session() -> None:
    settings = Settings(
        _env_file=None,
        app_env="test",
        public_base_url="https://demo.example.com",
        twilio_validate_signatures=False,
    )
    runtime = Runtime()
    with TestClient(telephony_app(settings, runtime)) as client:
        with pytest.raises(Exception):
            with client.websocket_connect("/telephony/twilio/media") as websocket:
                websocket.send_json(_start_event())
                started = websocket.receive_json()
                voice_session_id = started["voice_session_id"]
                websocket.send_json({"event": "stop"})
                websocket.receive_json()

    with pytest.raises(Exception):
        runtime.voice_session_service.get_session(voice_session_id)


def _start_event() -> dict[str, object]:
    return {
        "event": "start",
        "start": {
            "streamSid": "MZ123",
            "callSid": "CA123",
            "accountSid": "AC123",
            "mediaFormat": {
                "encoding": "audio/x-mulaw",
                "sampleRate": 8000,
                "channels": 1,
            },
            "customParameters": {
                "from": "+94770000000",
                "to": "+15551234567",
            },
        },
    }
