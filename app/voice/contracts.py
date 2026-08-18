"""Provider-neutral realtime voice contracts."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class VoiceSessionStatus(StrEnum):
    """Explicit voice lifecycle states."""

    IDLE = "IDLE"
    LISTENING = "LISTENING"
    TRANSCRIBING = "TRANSCRIBING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    INTERRUPTED = "INTERRUPTED"
    ENDED = "ENDED"
    ERROR = "ERROR"


class VoiceEventType(StrEnum):
    """Small realtime event vocabulary for WebSocket and future transports."""

    SESSION_CREATED = "session.created"
    SESSION_UPDATED = "session.updated"
    INPUT_AUDIO_STARTED = "input_audio.started"
    INPUT_AUDIO_STOPPED = "input_audio.stopped"
    SPEECH_STARTED = "speech_started"
    SPEECH_STOPPED = "speech_stopped"
    TRANSCRIPT_PARTIAL = "transcript.partial"
    TRANSCRIPT_FINAL = "transcript.final"
    RESPONSE_CREATED = "response.created"
    RESPONSE_TEXT_DELTA = "response.text.delta"
    RESPONSE_TEXT_DONE = "response.text.done"
    RESPONSE_AUDIO_DELTA = "response.audio.delta"
    RESPONSE_AUDIO_DONE = "response.audio.done"
    RESPONSE_CANCELLED = "response.cancelled"
    BARGE_IN_DETECTED = "barge_in.detected"
    TELEMETRY = "telemetry"
    SESSION_ERROR = "session.error"
    SESSION_ENDED = "session.ended"


@dataclass(frozen=True)
class TurnLatencyMetrics:
    """Measured per-turn latency telemetry in milliseconds."""

    speech_end_to_transcript_ms: float | None = None
    transcript_to_agent_response_ms: float | None = None
    agent_response_to_first_audio_ms: float | None = None
    speech_end_to_first_audio_ms: float | None = None

    def as_dict(self) -> dict[str, float | None]:
        return {
            "speech_end_to_transcript_ms": self.speech_end_to_transcript_ms,
            "transcript_to_agent_response_ms": self.transcript_to_agent_response_ms,
            "agent_response_to_first_audio_ms": self.agent_response_to_first_audio_ms,
            "speech_end_to_first_audio_ms": self.speech_end_to_first_audio_ms,
        }


class AudioEncoding(StrEnum):
    """Minimal encoding vocabulary; adapters normalize provider-specific formats."""

    PCM16 = "pcm16"


@dataclass(frozen=True)
class AudioFormat:
    """Provider-neutral audio format metadata."""

    sample_rate: int
    channels: int
    encoding: AudioEncoding = AudioEncoding.PCM16


@dataclass(frozen=True)
class AudioFrame:
    """Provider-neutral audio frame payload."""

    payload: bytes
    format: AudioFormat
    sequence: int
    timestamp_ms: int | None = None


@dataclass(frozen=True)
class SpeechRecognitionResult:
    """Final STT output for one completed utterance."""

    text: str
    duration_seconds: float
    inference_seconds: float | None = None


@dataclass(frozen=True)
class SpeechSynthesisResult:
    """TTS output plus simple measurable metadata."""

    frames: list[AudioFrame]
    sample_rate: int
    channels: int
    duration_seconds: float
    first_audio_seconds: float | None = None
    total_seconds: float | None = None


@dataclass(frozen=True)
class VoiceEvent:
    """One safe realtime event emitted by the voice session layer."""

    type: VoiceEventType
    voice_session_id: str
    generation_id: int | None = None
    thread_id: str | None = None
    payload: dict[str, object] | None = None


class VoiceActivityDetector(Protocol):
    """Provider-swappable speech activity detector boundary."""

    def reset(self) -> None:
        """Reset per-session speech state."""

    def accept_audio(self, frame: AudioFrame) -> list[VoiceEventType]:
        """Return detected speech lifecycle events for one frame."""


class SpeechToTextAdapter(Protocol):
    """Provider-swappable STT boundary."""

    def transcribe(self, audio: bytes, *, sample_rate: int) -> SpeechRecognitionResult:
        """Transcribe one finalized PCM16 mono utterance."""

    def close(self) -> None:
        """Release STT resources."""


class TextToSpeechAdapter(Protocol):
    """Provider-swappable TTS boundary."""

    def synthesize(
        self,
        text: str,
        *,
        voice_session_id: str,
        generation_id: int,
    ) -> SpeechSynthesisResult:
        """Return audio frames for assistant text."""

    def cancel(self, *, voice_session_id: str, generation_id: int) -> None:
        """Cancel any pending generation if the provider supports it."""


class TurnDetectionAdapter(Protocol):
    """Provider-swappable turn boundary for future smart turn support."""

    def accept_event(self, event: VoiceEvent) -> bool:
        """Return True when a user turn should be finalized."""


class RealtimeTransportAdapter(Protocol):
    """Transport boundary for WebSocket now and WebRTC/telephony later."""

    async def send_event(self, event: VoiceEvent) -> None:
        """Send one realtime event to the transport."""

    async def send_audio(self, event: VoiceEvent) -> None:
        """Send one current-generation audio event to the transport."""

    async def close(self) -> None:
        """Close the transport and release connection resources."""
