"""Shared realtime transport helpers for WebSocket, WebRTC and telephony."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.voice.contracts import VoiceEvent, VoiceEventType


@dataclass(frozen=True)
class VoiceConnectionMetadata:
    """In-memory connection identity kept separate from the conversation thread."""

    transport_connection_id: str
    transport: str
    voice_session_id: str | None = None
    thread_id: str | None = None
    provider_call_id: str | None = None
    caller_number: str | None = None
    called_number: str | None = None


def event_payload(event: VoiceEvent) -> dict[str, Any]:
    """Return the wire-safe event payload shared by realtime transports."""

    payload: dict[str, Any] = {
        "type": event.type.value,
        "voice_session_id": event.voice_session_id,
    }
    if event.thread_id is not None:
        payload["thread_id"] = event.thread_id
    if event.generation_id is not None:
        payload["generation_id"] = event.generation_id
    if event.payload:
        payload.update(event.payload)
    return payload


def error_payload(
    message: str,
    *,
    voice_session_id: str | None = None,
) -> dict[str, object]:
    """Return the shared controlled realtime error payload."""

    payload: dict[str, object] = {
        "type": VoiceEventType.SESSION_ERROR.value,
        "error": message,
    }
    if voice_session_id is not None:
        payload["voice_session_id"] = voice_session_id
    return payload
