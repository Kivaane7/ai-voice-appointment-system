"""Authoritative realtime voice session layer."""

import base64
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Protocol
from uuid import uuid4

from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

from app.services.agent import ConversationAgentService
from app.voice.audio import VOICE_SAMPLE_RATE, validate_pcm16_mono_16khz
from app.voice.contracts import (
    AudioFrame,
    SpeechToTextAdapter,
    TextToSpeechAdapter,
    TurnLatencyMetrics,
    VoiceEvent,
    VoiceEventType,
    VoiceActivityDetector,
    VoiceSessionStatus,
)
from app.voice.turn_taking import TurnPolicy, resolve_turn_policy

_PARTIAL_TRANSCRIPT_MIN_NEW_BYTES = int(VOICE_SAMPLE_RATE * 0.6) * 2  # ~600ms of new audio
_PARTIAL_TRANSCRIPT_MAX_BUFFER_SECONDS = 20.0
# Real, measurable latency between "synthesis finished" and "the response
# event batch has actually reached the transport and mic frame processing
# resumed" - see the comment at active_generation_expires_at below.
_RESPONSE_DELIVERY_MARGIN_SECONDS = 1.5


class VoiceSessionError(RuntimeError):
    """Raised for controlled voice-session misuse."""


class VoiceSessionObservability(Protocol):
    """Durable, best-effort voice session observability boundary."""

    def record_voice_session_started(
        self,
        *,
        voice_session_id: str,
        thread_id: str | None,
        channel: str = "WEBRTC",
        status: str = "IDLE",
    ) -> None: ...

    def update_voice_session(
        self,
        *,
        voice_session_id: str,
        thread_id: str | None = None,
        status: str | None = None,
        interruption_delta: int = 0,
        latency: TurnLatencyMetrics | None = None,
        failure_category: str | None = None,
        failure_message: str | None = None,
    ) -> None: ...

    def finalize_voice_session(
        self,
        *,
        voice_session_id: str,
        thread_id: str | None,
        status: str,
        started_at: datetime | None,
        ended_at: datetime | None = None,
        interruption_count: int = 0,
        latency: TurnLatencyMetrics | None = None,
        failure_category: str | None = None,
        failure_message: str | None = None,
        had_user_text: bool = False,
        had_assistant_text: bool = False,
    ) -> None: ...


@dataclass
class VoiceSessionState:
    """Per-transport state mapped onto one appointment conversation thread."""

    voice_session_id: str
    thread_id: str | None = None
    status: VoiceSessionStatus = VoiceSessionStatus.IDLE
    generation_id: int = 0
    active_generation_id: int | None = None
    transcript_buffer: str = ""
    utterance_buffer: bytearray = field(default_factory=bytearray)
    vad: VoiceActivityDetector | None = None
    closed: bool = False
    channel: str = "WEBRTC"
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    ended_at: datetime | None = None
    events: list[VoiceEvent] = field(default_factory=list)
    speech_stopped_perf: float | None = None
    transcript_ready_perf: float | None = None
    agent_ready_perf: float | None = None
    latest_latency: TurnLatencyMetrics | None = None
    invalidated_generation_ids: set[int] = field(default_factory=set)
    interruption_count: int = 0
    failure_category: str | None = None
    failure_message: str | None = None
    had_user_text: bool = False
    had_assistant_text: bool = False
    turn_policy: TurnPolicy = TurnPolicy.EAGER
    last_assistant_text: str | None = None
    partial_transcript_bytes_at_last_run: int = 0
    last_partial_text: str = ""
    partial_transcript_count: int = 0
    active_generation_expires_at: float | None = None


class VoiceSessionService:
    """Coordinate voice transport/speech infrastructure around the same agent."""

    _ALLOWED_TRANSITIONS: dict[VoiceSessionStatus, set[VoiceSessionStatus]] = {
        VoiceSessionStatus.IDLE: {
            VoiceSessionStatus.LISTENING,
            VoiceSessionStatus.TRANSCRIBING,
            VoiceSessionStatus.INTERRUPTED,
            VoiceSessionStatus.ENDED,
            VoiceSessionStatus.ERROR,
        },
        VoiceSessionStatus.LISTENING: {
            VoiceSessionStatus.TRANSCRIBING,
            VoiceSessionStatus.INTERRUPTED,
            VoiceSessionStatus.ENDED,
            VoiceSessionStatus.ERROR,
        },
        VoiceSessionStatus.TRANSCRIBING: {
            VoiceSessionStatus.THINKING,
            VoiceSessionStatus.LISTENING,
            VoiceSessionStatus.INTERRUPTED,
            VoiceSessionStatus.ENDED,
            VoiceSessionStatus.ERROR,
        },
        VoiceSessionStatus.THINKING: {
            VoiceSessionStatus.SPEAKING,
            VoiceSessionStatus.INTERRUPTED,
            VoiceSessionStatus.ENDED,
            VoiceSessionStatus.ERROR,
        },
        VoiceSessionStatus.SPEAKING: {
            VoiceSessionStatus.IDLE,
            VoiceSessionStatus.INTERRUPTED,
            VoiceSessionStatus.ENDED,
            VoiceSessionStatus.ERROR,
        },
        VoiceSessionStatus.INTERRUPTED: {
            VoiceSessionStatus.LISTENING,
            VoiceSessionStatus.IDLE,
            VoiceSessionStatus.TRANSCRIBING,
            VoiceSessionStatus.THINKING,
            VoiceSessionStatus.ENDED,
            VoiceSessionStatus.ERROR,
        },
        VoiceSessionStatus.ENDED: set(),
        VoiceSessionStatus.ERROR: {VoiceSessionStatus.ENDED},
    }

    def __init__(
        self,
        agent_service: ConversationAgentService,
        *,
        vad_factory: Callable[[], VoiceActivityDetector] | None = None,
        speech_to_text: SpeechToTextAdapter | None = None,
        text_to_speech: TextToSpeechAdapter | None = None,
        observability: VoiceSessionObservability | None = None,
    ) -> None:
        self._agent_service = agent_service
        self._vad_factory = vad_factory
        self._speech_to_text = speech_to_text
        self._text_to_speech = text_to_speech
        self._sessions: dict[str, VoiceSessionState] = {}
        self._closed_sessions: dict[str, VoiceSessionState] = {}
        self._observability = observability

    def create_session(
        self,
        *,
        thread_id: str | None = None,
        channel: str = "WEBRTC",
    ) -> VoiceSessionState:
        """Create a transport voice session attached to an optional thread."""

        voice_session_id = str(uuid4())
        state = VoiceSessionState(
            voice_session_id=voice_session_id,
            thread_id=thread_id,
            channel=channel,
            vad=self._vad_factory() if self._vad_factory else None,
        )
        self._sessions[voice_session_id] = state
        self._record(
            state,
            VoiceEventType.SESSION_CREATED,
            payload={"status": state.status.value},
        )
        if self._observability is not None:
            try:
                self._observability.record_voice_session_started(
                    voice_session_id=voice_session_id,
                    thread_id=thread_id,
                    channel=channel,
                    status=state.status.value,
                )
            except Exception:
                pass
        return state

    def get_session(self, voice_session_id: str) -> VoiceSessionState:
        """Return an active voice session or fail clearly."""

        try:
            return self._sessions[voice_session_id]
        except KeyError as exc:
            raise VoiceSessionError("Voice session was not found.") from exc

    def start_listening(self, voice_session_id: str) -> VoiceSessionState:
        """Mark the session as listening for user audio."""

        state = self.get_session(voice_session_id)
        self._transition(state, VoiceSessionStatus.LISTENING)
        self._record(state, VoiceEventType.INPUT_AUDIO_STARTED)
        return state

    def stop_listening(self, voice_session_id: str) -> VoiceSessionState:
        """Mark the end of input audio and begin transcription."""

        state = self.get_session(voice_session_id)
        self._transition(state, VoiceSessionStatus.TRANSCRIBING)
        self._record(state, VoiceEventType.INPUT_AUDIO_STOPPED)
        return state

    def accept_partial_transcript(
        self,
        voice_session_id: str,
        transcript: str,
    ) -> VoiceEvent:
        """Record a safe partial transcript event."""

        state = self.get_session(voice_session_id)
        return self._record(
            state,
            VoiceEventType.TRANSCRIPT_PARTIAL,
            payload={"text": transcript},
        )

    def accept_final_transcript(
        self,
        voice_session_id: str,
        transcript: str,
        *,
        session: Session,
        transcript_metadata: dict[str, object] | None = None,
    ) -> list[VoiceEvent]:
        """Send final user text through the existing appointment agent."""

        state = self.get_session(voice_session_id)
        if state.status == VoiceSessionStatus.IDLE:
            self._transition(state, VoiceSessionStatus.TRANSCRIBING)
        self._transition(state, VoiceSessionStatus.THINKING)
        final_event = self._record(
            state,
            VoiceEventType.TRANSCRIPT_FINAL,
            payload={"text": transcript, **(transcript_metadata or {})},
        )
        state.had_user_text = True

        generation_id = self._new_generation(state)
        created = self._record(
            state,
            VoiceEventType.RESPONSE_CREATED,
            generation_id=generation_id,
            payload={"status": VoiceSessionStatus.THINKING.value},
        )
        agent_started = time.perf_counter()
        result = self._agent_service.respond(
            transcript,
            session=session,
            thread_id=state.thread_id,
        )
        agent_done = time.perf_counter()
        agent_seconds = agent_done - agent_started
        state.agent_ready_perf = agent_done
        state.thread_id = result.thread_id
        state.last_assistant_text = result.response
        state.turn_policy = resolve_turn_policy(result.response)
        self._sync_observability(state)
        if not self.is_generation_active(voice_session_id, generation_id):
            return [final_event, created]

        agent_ms = (
            round((agent_done - state.transcript_ready_perf) * 1000, 1)
            if state.transcript_ready_perf is not None
            else round(agent_seconds * 1000, 1)
        )

        self._transition(state, VoiceSessionStatus.SPEAKING)
        done = self._record(
            state,
            VoiceEventType.RESPONSE_TEXT_DONE,
            generation_id=generation_id,
            payload={
                "text": result.response,
                "agent_seconds": agent_seconds,
                "transcript_to_agent_response_ms": agent_ms,
            },
        )
        state.had_assistant_text = True
        if self._text_to_speech is None:
            self._complete_assistant_generation(state)
            self._transition(state, VoiceSessionStatus.IDLE)
        return [final_event, created, done]

    def accept_audio_frame(
        self,
        voice_session_id: str,
        frame: AudioFrame,
        *,
        session: Session,
    ) -> list[VoiceEvent]:
        """Accept one real browser PCM frame and complete a turn when VAD stops."""

        validate_pcm16_mono_16khz(frame)
        state = self.get_session(voice_session_id)
        if state.vad is None or self._speech_to_text is None:
            raise VoiceSessionError("Realtime speech adapters are not configured.")

        self._expire_generation_if_due(state)

        if hasattr(state.vad, "set_turn_policy"):
            try:
                state.vad.set_turn_policy(state.turn_policy)
            except Exception:
                pass

        emitted: list[VoiceEvent] = []
        vad_events = state.vad.accept_audio(frame)

        if VoiceEventType.SPEECH_STARTED in vad_events:
            emitted.extend(self.interrupt_for_barge_in(voice_session_id))
            state.utterance_buffer.clear()
            state.partial_transcript_bytes_at_last_run = 0
            state.last_partial_text = ""
            state.partial_transcript_count = 0
            if state.status in {VoiceSessionStatus.IDLE, VoiceSessionStatus.INTERRUPTED}:
                self.start_listening(voice_session_id)
            emitted.append(self._record(state, VoiceEventType.SPEECH_STARTED))

        if state.status == VoiceSessionStatus.LISTENING:
            state.utterance_buffer.extend(frame.payload)
            partial_event = self._maybe_emit_partial_transcript(state)
            if partial_event is not None:
                emitted.append(partial_event)

        if VoiceEventType.SPEECH_STOPPED in vad_events:
            state.speech_stopped_perf = time.perf_counter()
            emitted.append(self._record(state, VoiceEventType.SPEECH_STOPPED))
            self.stop_listening(voice_session_id)
            # Prefer the VAD's own onset-inclusive buffer when available: the
            # detector needs a lead-in window before it can confirm speech
            # has started, so our own utterance_buffer (which only starts
            # accumulating once SPEECH_STARTED fires) is missing that
            # leading audio - often the most informative part of a short
            # word. Fall back to utterance_buffer for VAD implementations
            # that don't expose this (e.g. the deterministic test/dev VAD).
            vad_audio = getattr(state.vad, "last_utterance_audio", None)
            speech = bytes(vad_audio) if vad_audio else bytes(state.utterance_buffer)
            state.utterance_buffer.clear()
            state.partial_transcript_bytes_at_last_run = 0
            state.last_partial_text = ""
            try:
                result = self._speech_to_text.transcribe(speech, sample_rate=VOICE_SAMPLE_RATE)
            except Exception as stt_err:
                state.speech_stopped_perf = None
                emitted.append(
                    self._record(
                        state,
                        VoiceEventType.SESSION_ERROR,
                        payload={"message": f"Speech transcription error: {str(stt_err)}"},
                    )
                )
                state.failure_category = "STT_ERROR"
                state.failure_message = f"Speech transcription error: {str(stt_err)}"
                self._sync_observability(
                    state,
                    failure_category=state.failure_category,
                    failure_message=state.failure_message,
                )
                self.start_listening(voice_session_id)
                return emitted

            state.transcript_ready_perf = time.perf_counter()
            stt_ms = (
                round((state.transcript_ready_perf - state.speech_stopped_perf) * 1000, 1)
                if state.speech_stopped_perf is not None
                else None
            )

            if result.text.strip():
                stt_provider = getattr(
                    self._speech_to_text, "active_provider_name", type(self._speech_to_text).__name__
                )
                logger.info(
                    "voice_transcript_committed voice_session_id=%s thread_id=%s stt_provider=%s "
                    "partial_count=%s final_transcript=%r",
                    voice_session_id,
                    state.thread_id,
                    stt_provider,
                    state.partial_transcript_count,
                    result.text.strip(),
                )
                emitted.extend(
                    self.accept_final_transcript(
                        voice_session_id,
                        result.text.strip(),
                        session=session,
                        transcript_metadata={
                            "audio_duration_seconds": result.duration_seconds,
                            "stt_inference_seconds": result.inference_seconds,
                            "speech_end_to_transcript_ms": stt_ms,
                        },
                    )
                )
                response_done = next(
                    (
                        event
                        for event in reversed(emitted)
                        if event.type == VoiceEventType.RESPONSE_TEXT_DONE
                    ),
                    None,
                )
                if response_done is not None and response_done.generation_id is not None:
                    text = str((response_done.payload or {}).get("text", ""))
                    try:
                        emitted.extend(
                            self.synthesize_response_audio(
                                voice_session_id,
                                text,
                                generation_id=response_done.generation_id,
                            )
                        )
                    except Exception as tts_err:
                        emitted.append(
                            self._record(
                                state,
                                VoiceEventType.SESSION_ERROR,
                                payload={"message": f"Audio synthesis error: {str(tts_err)}"},
                            )
                        )
                        state.failure_category = "TTS_ERROR"
                        state.failure_message = f"Audio synthesis error: {str(tts_err)}"
                        self._sync_observability(
                            state,
                            failure_category=state.failure_category,
                            failure_message=state.failure_message,
                        )
                        if self.is_generation_active(
                            voice_session_id,
                            response_done.generation_id,
                        ):
                            self._complete_assistant_generation(state)
                            if state.status == VoiceSessionStatus.SPEAKING:
                                self._transition(state, VoiceSessionStatus.IDLE)
            else:
                stt_provider = getattr(
                    self._speech_to_text, "active_provider_name", type(self._speech_to_text).__name__
                )
                logger.info(
                    "voice_transcript_empty_ignored voice_session_id=%s thread_id=%s stt_provider=%s "
                    "partial_count=%s audio_seconds=%.2f",
                    voice_session_id,
                    state.thread_id,
                    stt_provider,
                    state.partial_transcript_count,
                    result.duration_seconds,
                )
                state.speech_stopped_perf = None
                self.start_listening(voice_session_id)
        return emitted

    def _maybe_emit_partial_transcript(self, state: VoiceSessionState) -> VoiceEvent | None:
        """Emit a throttled, non-committing partial transcript preview while listening.

        Never invokes the conversation agent; the committed transcript remains
        exclusively sourced from the VAD SPEECH_STOPPED -> transcribe() path.
        """

        stt = self._speech_to_text
        if stt is None or not hasattr(stt, "transcribe_partial"):
            return None
        buffer_len = len(state.utterance_buffer)
        if buffer_len - state.partial_transcript_bytes_at_last_run < _PARTIAL_TRANSCRIPT_MIN_NEW_BYTES:
            return None
        if buffer_len > int(_PARTIAL_TRANSCRIPT_MAX_BUFFER_SECONDS * VOICE_SAMPLE_RATE) * 2:
            return None
        state.partial_transcript_bytes_at_last_run = buffer_len
        try:
            text = stt.transcribe_partial(bytes(state.utterance_buffer), sample_rate=VOICE_SAMPLE_RATE)
        except Exception:
            return None
        text = (text or "").strip()
        if not text or text == state.last_partial_text:
            return None
        state.last_partial_text = text
        state.partial_transcript_count += 1
        return self.accept_partial_transcript(state.voice_session_id, text)

    def provider_status(self) -> dict[str, dict[str, object]]:
        """Return safe (no filesystem paths) active-provider diagnostics."""

        def _status(provider: object | None) -> dict[str, object]:
            if provider is None:
                return {"active": None}
            getter = getattr(provider, "status", None)
            if callable(getter):
                try:
                    return dict(getter())
                except Exception:
                    return {"active": type(provider).__name__}
            return {"active": type(provider).__name__}

        return {
            "stt": _status(self._speech_to_text),
            "tts": _status(self._text_to_speech),
        }

    def prepare_speech_stack(self) -> dict[str, float]:
        """Warm lazy speech providers once when the first real Web Call starts."""

        timings: dict[str, float] = {}
        if self._speech_to_text is not None and hasattr(self._speech_to_text, "_model"):
            started = time.perf_counter()
            self._speech_to_text._model()
            timings["stt_prepare_seconds"] = time.perf_counter() - started
        if self._text_to_speech is not None and hasattr(self._text_to_speech, "_load"):
            started = time.perf_counter()
            self._text_to_speech._load()
            timings["tts_prepare_seconds"] = time.perf_counter() - started
        return timings

    def synthesize_response_audio(
        self,
        voice_session_id: str,
        text: str,
        *,
        generation_id: int,
    ) -> list[VoiceEvent]:
        """Generate assistant audio for the current response generation."""

        if self._text_to_speech is None:
            return []
        state = self.get_session(voice_session_id)
        if not self.is_generation_active(voice_session_id, generation_id):
            return []
        tts_started = time.perf_counter()
        synthesis = self._text_to_speech.synthesize(
            text,
            voice_session_id=voice_session_id,
            generation_id=generation_id,
        )
        if not self.is_generation_active(voice_session_id, generation_id):
            return []
        tts_done = time.perf_counter()
        first_audio_sec = (
            synthesis.first_audio_seconds
            if synthesis.first_audio_seconds is not None
            else (tts_done - tts_started)
        )
        tts_ms = round(first_audio_sec * 1000, 1)

        stt_ms = (
            round((state.transcript_ready_perf - state.speech_stopped_perf) * 1000, 1)
            if (state.transcript_ready_perf is not None and state.speech_stopped_perf is not None)
            else None
        )
        agent_ms = (
            round((state.agent_ready_perf - state.transcript_ready_perf) * 1000, 1)
            if (state.agent_ready_perf is not None and state.transcript_ready_perf is not None)
            else None
        )
        total_ms = (
            round(((state.agent_ready_perf + first_audio_sec) - state.speech_stopped_perf) * 1000, 1)
            if (state.speech_stopped_perf is not None and state.agent_ready_perf is not None)
            else None
        )

        state.latest_latency = TurnLatencyMetrics(
            speech_end_to_transcript_ms=stt_ms,
            transcript_to_agent_response_ms=agent_ms,
            agent_response_to_first_audio_ms=tts_ms,
            speech_end_to_first_audio_ms=total_ms,
        )
        self._sync_observability(state, latency=state.latest_latency)

        emitted: list[VoiceEvent] = []
        for frame in synthesis.frames:
            event = self.accept_response_audio_frame(
                voice_session_id,
                generation_id=generation_id,
                frame=frame,
            )
            if event is not None:
                emitted.append(event)
        if self.is_generation_active(voice_session_id, generation_id):
            emitted.append(
                self._record(
                    state,
                    VoiceEventType.RESPONSE_AUDIO_DONE,
                    generation_id=generation_id,
                    payload={
                        "sample_rate": synthesis.sample_rate,
                        "channels": synthesis.channels,
                        "duration_seconds": synthesis.duration_seconds,
                        "first_audio_seconds": synthesis.first_audio_seconds,
                        "total_seconds": synthesis.total_seconds,
                        "agent_response_to_first_audio_ms": tts_ms,
                        "speech_end_to_first_audio_ms": total_ms,
                        "latency": state.latest_latency.as_dict(),
                    },
                )
            )
            emitted.append(
                self._record(
                    state,
                    VoiceEventType.TELEMETRY,
                    generation_id=generation_id,
                    payload=state.latest_latency.as_dict(),
                )
            )
            # Synthesis finishing does NOT mean playback has finished on the
            # browser - WebRTCOutputAudioTrack paces frames out in real time
            # separately, well after this method returns. Clearing the
            # generation here immediately would make barge-in stop working
            # for the whole window while audio is still audibly playing.
            # Keep it "active" for the estimated playback duration instead;
            # _expire_generation_if_due() lazily completes it once that
            # window elapses, checked on the next mic frame (no blocking).
            #
            # This timestamp is captured before the (still-pending) response
            # event batch - including every audio delta - has actually been
            # sent to the transport, and mic frame processing only resumes
            # once that whole batch finishes (accept_audio_frame runs one
            # mic frame fully at a time). _RESPONSE_DELIVERY_MARGIN_SECONDS
            # accounts for that real, measurable delivery latency so a
            # genuine interruption arriving right as playback starts isn't
            # missed simply because the window was measured from the wrong
            # starting point.
            state.active_generation_expires_at = time.monotonic() + max(
                (synthesis.duration_seconds or 0.0) + _RESPONSE_DELIVERY_MARGIN_SECONDS, 0.0
            )
        return emitted

    def _expire_generation_if_due(self, state: VoiceSessionState) -> None:
        """Lazily complete a generation once its estimated playback window elapses."""

        if state.active_generation_expires_at is None:
            return
        if time.monotonic() < state.active_generation_expires_at:
            return
        state.active_generation_expires_at = None
        if state.active_generation_id is not None:
            self._complete_assistant_generation(state)
        if state.status == VoiceSessionStatus.SPEAKING:
            self._transition(state, VoiceSessionStatus.IDLE)

    def interrupt_for_barge_in(self, voice_session_id: str) -> list[VoiceEvent]:
        """Stop assistant output when the customer starts speaking."""

        state = self.get_session(voice_session_id)
        self._expire_generation_if_due(state)
        if not self._is_assistant_output_active(state):
            return []
        state.interruption_count += 1
        barge_in = self._record(
            state,
            VoiceEventType.BARGE_IN_DETECTED,
            generation_id=state.active_generation_id,
            payload={"status": VoiceSessionStatus.INTERRUPTED.value},
        )
        self._sync_observability(state, interruption_delta=1)
        cancelled = self.cancel_active_response(voice_session_id)
        return [barge_in, cancelled]

    def cancel_active_response(self, voice_session_id: str) -> VoiceEvent:
        """Cancel active response generation and reject stale late output."""

        state = self.get_session(voice_session_id)
        cancelled_generation = state.active_generation_id
        if cancelled_generation is None:
            for event in reversed(state.events):
                if event.type == VoiceEventType.RESPONSE_CANCELLED:
                    if state.status != VoiceSessionStatus.INTERRUPTED:
                        self._transition(state, VoiceSessionStatus.INTERRUPTED)
                    return event
            self._transition(state, VoiceSessionStatus.INTERRUPTED)
            return self._record(
                state,
                VoiceEventType.RESPONSE_CANCELLED,
                payload={"status": VoiceSessionStatus.INTERRUPTED.value},
            )

        if self._text_to_speech is not None:
            self._text_to_speech.cancel(
                voice_session_id=voice_session_id,
                generation_id=cancelled_generation,
            )
        state.invalidated_generation_ids.add(cancelled_generation)
        if state.generation_id == cancelled_generation:
            state.generation_id += 1
        state.active_generation_id = None
        self._transition(state, VoiceSessionStatus.INTERRUPTED)
        return self._record(
            state,
            VoiceEventType.RESPONSE_CANCELLED,
            generation_id=cancelled_generation,
            payload={"status": VoiceSessionStatus.INTERRUPTED.value},
        )

    def accept_response_text_delta(
        self,
        voice_session_id: str,
        *,
        generation_id: int,
        text: str,
    ) -> VoiceEvent | None:
        """Accept current-generation text; ignore stale text."""

        if not self.is_generation_active(voice_session_id, generation_id):
            return None
        state = self.get_session(voice_session_id)
        return self._record(
            state,
            VoiceEventType.RESPONSE_TEXT_DELTA,
            generation_id=generation_id,
            payload={"text": text},
        )

    def accept_response_audio_frame(
        self,
        voice_session_id: str,
        *,
        generation_id: int,
        frame: AudioFrame,
    ) -> VoiceEvent | None:
        """Accept current-generation audio; ignore stale audio."""

        if not self.is_generation_active(voice_session_id, generation_id):
            return None
        state = self.get_session(voice_session_id)
        return self._record(
            state,
            VoiceEventType.RESPONSE_AUDIO_DELTA,
            generation_id=generation_id,
            payload={
                "audio": base64.b64encode(frame.payload).decode("ascii"),
                "sequence": frame.sequence,
                "sample_rate": frame.format.sample_rate,
                "channels": frame.format.channels,
                "encoding": frame.format.encoding.value,
            },
        )

    def close_session(
        self,
        voice_session_id: str,
        *,
        reason: str | None = None,
    ) -> VoiceSessionState:
        """End and remove a voice session."""

        state = self._sessions.get(voice_session_id)
        if state is None:
            closed = self._closed_sessions.get(voice_session_id)
            if closed is None:
                raise VoiceSessionError("Voice session was not found.")
            return closed
        if state.status not in {VoiceSessionStatus.ENDED, VoiceSessionStatus.ERROR}:
            self._transition(state, VoiceSessionStatus.ENDED)
        state.closed = True
        state.ended_at = datetime.now(timezone.utc)
        self._record(state, VoiceEventType.SESSION_ENDED)
        self._finalize_observability(state)
        self._sessions.pop(voice_session_id, None)
        self._closed_sessions[voice_session_id] = state
        return state

    def fail_session(
        self,
        voice_session_id: str,
        *,
        failure_category: str,
        failure_message: str,
    ) -> VoiceSessionState:
        """Finalize a session as failed without throwing observability errors."""

        state = self._sessions.get(voice_session_id)
        if state is None:
            closed = self._closed_sessions.get(voice_session_id)
            if closed is None:
                raise VoiceSessionError("Voice session was not found.")
            return closed
        state.failure_category = failure_category
        state.failure_message = failure_message
        if state.status != VoiceSessionStatus.ERROR:
            self._transition(state, VoiceSessionStatus.ERROR)
        self._record(
            state,
            VoiceEventType.SESSION_ERROR,
            payload={"message": failure_message},
        )
        state.closed = True
        state.ended_at = datetime.now(timezone.utc)
        self._finalize_observability(state)
        self._sessions.pop(voice_session_id, None)
        self._closed_sessions[voice_session_id] = state
        return state

    def is_generation_active(
        self,
        voice_session_id: str,
        generation_id: int,
    ) -> bool:
        """Return whether a generation is still current."""

        state = self.get_session(voice_session_id)
        return (
            state.active_generation_id == generation_id
            and generation_id not in state.invalidated_generation_ids
        )

    def _is_assistant_output_active(self, state: VoiceSessionState) -> bool:
        return (
            state.active_generation_id is not None
            and state.active_generation_id not in state.invalidated_generation_ids
        )

    def _complete_assistant_generation(self, state: VoiceSessionState) -> None:
        state.active_generation_id = None

    def _sync_observability(
        self,
        state: VoiceSessionState,
        *,
        interruption_delta: int = 0,
        latency: TurnLatencyMetrics | None = None,
        failure_category: str | None = None,
        failure_message: str | None = None,
    ) -> None:
        if self._observability is None:
            return
        try:
            self._observability.update_voice_session(
                voice_session_id=state.voice_session_id,
                thread_id=state.thread_id,
                status=state.status.value,
                interruption_delta=interruption_delta,
                latency=latency,
                failure_category=failure_category,
                failure_message=failure_message,
            )
        except Exception:
            pass

    def _finalize_observability(self, state: VoiceSessionState) -> None:
        if self._observability is None:
            return
        try:
            self._observability.finalize_voice_session(
                voice_session_id=state.voice_session_id,
                thread_id=state.thread_id,
                status=state.status.value,
                started_at=state.started_at,
                ended_at=state.ended_at,
                interruption_count=state.interruption_count,
                latency=state.latest_latency,
                failure_category=state.failure_category,
                failure_message=state.failure_message,
                had_user_text=state.had_user_text,
                had_assistant_text=state.had_assistant_text,
            )
        except Exception:
            pass

    def _new_generation(self, state: VoiceSessionState) -> int:
        state.generation_id += 1
        state.active_generation_id = state.generation_id
        return state.generation_id

    def _transition(
        self,
        state: VoiceSessionState,
        target: VoiceSessionStatus,
    ) -> None:
        allowed = self._ALLOWED_TRANSITIONS[state.status]
        if target not in allowed and target != state.status:
            self._record(
                state,
                VoiceEventType.SESSION_ERROR,
                payload={
                    "error": (
                        f"Invalid voice transition {state.status.value} "
                        f"to {target.value}."
                    )
                },
            )
            raise VoiceSessionError(
                f"Invalid voice transition {state.status.value} to {target.value}."
            )
        state.status = target
        self._record(
            state,
            VoiceEventType.SESSION_UPDATED,
            payload={"status": target.value},
        )
        self._sync_observability(state)

    def _record(
        self,
        state: VoiceSessionState,
        event_type: VoiceEventType,
        *,
        generation_id: int | None = None,
        payload: dict[str, object] | None = None,
    ) -> VoiceEvent:
        event = VoiceEvent(
            type=event_type,
            voice_session_id=state.voice_session_id,
            generation_id=generation_id,
            thread_id=state.thread_id,
            payload=payload,
        )
        state.events.append(event)
        return event
