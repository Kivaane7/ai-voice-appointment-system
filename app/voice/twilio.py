"""Twilio PSTN media adapter for the shared realtime voice engine."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from xml.sax.saxutils import escape

import numpy as np
from starlette.websockets import WebSocket
from twilio.request_validator import RequestValidator

from app.core.config import Settings
from app.voice.audio import (
    VOICE_SAMPLE_RATE,
    float32_to_pcm16_bytes,
    make_audio_frame,
    pcm16_bytes_to_float32,
)
from app.voice.contracts import AudioFrame, VoiceEvent, VoiceEventType

TWILIO_SAMPLE_RATE = 8_000
TWILIO_CHANNELS = 1
TWILIO_ENCODING = "audio/x-mulaw"
TWILIO_TRANSPORT = "twilio"
_MU_LAW_BIAS = 0x84
_MU_LAW_CLIP = 32635


class TwilioTelephonyError(RuntimeError):
    """Raised for controlled Twilio transport failures."""


@dataclass(frozen=True)
class TwilioCallMetadata:
    """Twilio call/session identifiers mapped to one voice session."""

    call_sid: str
    stream_sid: str
    account_sid: str | None = None
    caller_number: str | None = None
    called_number: str | None = None
    thread_id: str | None = None


def public_twilio_media_url(settings: Settings) -> str:
    """Return the public WSS URL Twilio should connect for bidirectional media."""

    if not settings.public_base_url:
        raise TwilioTelephonyError("PUBLIC_BASE_URL is required for Twilio media streams.")
    parts = urlsplit(settings.public_base_url.strip())
    if parts.scheme not in {"http", "https", "ws", "wss"} or not parts.netloc:
        raise TwilioTelephonyError("PUBLIC_BASE_URL must be an absolute public URL.")
    scheme = "wss" if parts.scheme in {"https", "wss"} else "ws"
    return urlunsplit((scheme, parts.netloc, "/telephony/twilio/media", "", ""))


def public_webhook_url(settings: Settings, fallback_url: str) -> str:
    """Return the URL used for Twilio webhook signature validation."""

    if not settings.public_base_url:
        return fallback_url
    fallback = urlsplit(fallback_url)
    base = urlsplit(settings.public_base_url.strip())
    return urlunsplit((base.scheme, base.netloc, fallback.path, fallback.query, ""))


def build_inbound_voice_twiml(
    settings: Settings,
    *,
    call_sid: str | None,
    caller_number: str | None,
    called_number: str | None,
) -> str:
    """Build safe TwiML that connects an inbound call to a bidirectional stream."""

    stream_url = public_twilio_media_url(settings)
    parameters = {
        "callSid": call_sid,
        "from": caller_number,
        "to": called_number,
        "tenant": settings.demo_organisation_slug,
    }
    parameter_xml = "".join(
        f'<Parameter name="{escape(key)}" value="{escape(value)}" />'
        for key, value in parameters.items()
        if value
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Response>"
        "<Connect>"
        f'<Stream url="{escape(stream_url)}">{parameter_xml}</Stream>'
        "</Connect>"
        "</Response>"
    )


def validate_twilio_signature(
    *,
    url: str,
    params: dict[str, str],
    signature: str | None,
    auth_token: str | None,
) -> bool:
    """Validate a Twilio webhook or WebSocket request signature."""

    if not signature or not auth_token:
        return False
    return RequestValidator(auth_token).validate(url, params, signature)


def settings_allow_signature_bypass(settings: Settings) -> bool:
    """Allow explicit signature bypass only in development/test."""

    return settings.app_env.lower() in {"development", "test"} and (
        not settings.twilio_validate_signatures
    )


def twilio_media_payload_to_internal_frame(
    payload: str,
    *,
    sequence: int,
    timestamp_ms: int | None = None,
) -> AudioFrame:
    """Decode Twilio base64 μ-law/8k mono audio into internal PCM16/16k."""

    try:
        mulaw_payload = base64.b64decode(payload, validate=True)
    except ValueError as exc:
        raise TwilioTelephonyError("Malformed Twilio media payload.") from exc
    pcm8 = np.fromiter(
        (_ulaw_to_linear_sample(sample) for sample in mulaw_payload),
        dtype=np.int16,
        count=len(mulaw_payload),
    )
    samples8 = pcm8.astype(np.float32) / 32768.0
    samples16 = _resample(samples8, TWILIO_SAMPLE_RATE, VOICE_SAMPLE_RATE)
    frame = make_audio_frame(
        float32_to_pcm16_bytes(samples16),
        sequence=sequence,
    )
    return AudioFrame(
        payload=frame.payload,
        format=frame.format,
        sequence=frame.sequence,
        timestamp_ms=timestamp_ms,
    )


def internal_frame_to_twilio_payload(frame: AudioFrame) -> str:
    """Encode internal PCM16/16k mono audio into Twilio base64 μ-law/8k."""

    if frame.format.sample_rate != VOICE_SAMPLE_RATE or frame.format.channels != 1:
        raise TwilioTelephonyError("Twilio outbound audio requires PCM16 mono 16 kHz input.")
    samples16 = pcm16_bytes_to_float32(frame.payload)
    samples8 = _resample(samples16, VOICE_SAMPLE_RATE, TWILIO_SAMPLE_RATE)
    pcm8 = np.clip(samples8 * 32767.0, -32768, 32767).astype(np.int16)
    mulaw = bytes(_linear_to_ulaw_sample(int(sample)) for sample in pcm8)
    return base64.b64encode(mulaw).decode("ascii")


class TwilioTelephonyAdapter:
    """Translate Twilio media-stream events to/from VoiceSessionService events."""

    def __init__(self, websocket: WebSocket) -> None:
        self._websocket = websocket
        self.metadata: TwilioCallMetadata | None = None
        self.voice_session_id: str | None = None
        self._audio_sequence = 0
        self._outbound_sequence = 0

    async def acknowledge_connected(self) -> None:
        """Emit a local diagnostic acknowledgement for non-Twilio test clients."""

        await self._websocket.send_json({"event": "connected", "protocol": "Call"})

    async def configure_start(
        self,
        *,
        start: dict[str, Any],
        voice_session_id: str,
        thread_id: str | None,
    ) -> TwilioCallMetadata:
        """Store stream metadata after Twilio's start event."""

        media_format = start.get("mediaFormat") or {}
        if media_format.get("encoding") != TWILIO_ENCODING:
            raise TwilioTelephonyError("Twilio stream must use audio/x-mulaw.")
        if int(media_format.get("sampleRate", 0)) != TWILIO_SAMPLE_RATE:
            raise TwilioTelephonyError("Twilio stream must use 8000 Hz audio.")
        if int(media_format.get("channels", 0)) != TWILIO_CHANNELS:
            raise TwilioTelephonyError("Twilio stream must be mono.")

        custom = start.get("customParameters") or {}
        metadata = TwilioCallMetadata(
            call_sid=str(start.get("callSid") or custom.get("callSid") or ""),
            stream_sid=str(start.get("streamSid") or ""),
            account_sid=start.get("accountSid"),
            caller_number=custom.get("from"),
            called_number=custom.get("to"),
            thread_id=thread_id,
        )
        if not metadata.stream_sid:
            raise TwilioTelephonyError("Twilio start event is missing streamSid.")
        if not metadata.call_sid:
            raise TwilioTelephonyError("Twilio start event is missing callSid.")
        self.metadata = metadata
        self.voice_session_id = voice_session_id
        await self._websocket.send_json(
            {
                "event": "session",
                "status": "started",
                "voice_session_id": voice_session_id,
                "thread_id": thread_id,
                "callSid": metadata.call_sid,
                "streamSid": metadata.stream_sid,
            }
        )
        return metadata

    def decode_media(self, media: dict[str, Any]) -> AudioFrame:
        """Decode one inbound Twilio media message to an internal audio frame."""

        self._audio_sequence += 1
        timestamp_ms = None
        if media.get("timestamp") is not None:
            try:
                timestamp_ms = int(media["timestamp"])
            except (TypeError, ValueError):
                timestamp_ms = None
        return twilio_media_payload_to_internal_frame(
            str(media.get("payload") or ""),
            sequence=self._audio_sequence,
            timestamp_ms=timestamp_ms,
        )

    async def send_event(self, event: VoiceEvent) -> None:
        """Send relevant voice events to Twilio's bidirectional stream."""

        if event.type == VoiceEventType.RESPONSE_AUDIO_DELTA:
            await self.send_audio(event)
        elif event.type == VoiceEventType.RESPONSE_CANCELLED:
            await self.send_clear()

    async def send_audio(self, event: VoiceEvent) -> None:
        """Send one assistant-audio chunk to Twilio followed by a mark."""

        if self.metadata is None:
            raise TwilioTelephonyError("Twilio stream has not started.")
        payload = event.payload or {}
        audio_payload = payload.get("audio")
        if not isinstance(audio_payload, str):
            return
        pcm16_payload = base64.b64decode(audio_payload)
        frame = make_audio_frame(
            pcm16_payload,
            sequence=int(payload.get("sequence") or 1),
        )
        self._outbound_sequence += 1
        await self._websocket.send_json(
            {
                "event": "media",
                "streamSid": self.metadata.stream_sid,
                "media": {"payload": internal_frame_to_twilio_payload(frame)},
            }
        )
        await self._websocket.send_json(
            {
                "event": "mark",
                "streamSid": self.metadata.stream_sid,
                "mark": {
                    "name": (
                        f"generation-{event.generation_id or 0}-"
                        f"chunk-{self._outbound_sequence}"
                    )
                },
            }
        )

    async def send_clear(self) -> None:
        """Tell Twilio to drop queued outbound audio after a barge-in."""

        if self.metadata is None:
            return
        await self._websocket.send_json(
            {"event": "clear", "streamSid": self.metadata.stream_sid}
        )

    async def close(self) -> None:
        """Close the WebSocket if it is still open."""

        await self._websocket.close()


def parse_twilio_json(raw_text: str) -> dict[str, Any]:
    """Parse one Twilio media-stream JSON message."""

    try:
        message = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise TwilioTelephonyError("Malformed Twilio media JSON.") from exc
    if not isinstance(message, dict):
        raise TwilioTelephonyError("Twilio media message must be an object.")
    return message


def _resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate or samples.size == 0:
        return samples.astype(np.float32)
    duration = samples.shape[0] / float(source_rate)
    target_count = max(1, int(round(duration * target_rate)))
    old_positions = np.linspace(0.0, duration, num=samples.shape[0], endpoint=False)
    new_positions = np.linspace(0.0, duration, num=target_count, endpoint=False)
    return np.interp(new_positions, old_positions, samples).astype(np.float32)


def _linear_to_ulaw_sample(sample: int) -> int:
    sign = 0x80 if sample < 0 else 0
    magnitude = min(abs(sample), _MU_LAW_CLIP) + _MU_LAW_BIAS
    exponent = 7
    mask = 0x4000
    while exponent > 0 and not (magnitude & mask):
        mask >>= 1
        exponent -= 1
    mantissa = (magnitude >> (exponent + 3)) & 0x0F
    return (~(sign | (exponent << 4) | mantissa)) & 0xFF


def _ulaw_to_linear_sample(sample: int) -> int:
    value = (~sample) & 0xFF
    sign = value & 0x80
    exponent = (value >> 4) & 0x07
    mantissa = value & 0x0F
    linear = ((mantissa << 3) + _MU_LAW_BIAS) << exponent
    linear -= _MU_LAW_BIAS
    return -linear if sign else linear
