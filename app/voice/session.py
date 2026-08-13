"""Authoritative realtime voice session layer."""

from dataclasses import dataclass, field
from uuid import uuid4

from sqlalchemy.orm import Session

from app.services.agent import ConversationAgentService
from app.voice.contracts import (
    AudioFrame,
    VoiceEvent,
    VoiceEventType,
    VoiceSessionStatus,
)


class VoiceSessionError(RuntimeError):
    """Raised for controlled voice-session misuse."""


@dataclass
class VoiceSessionState:
    """Per-transport state mapped onto one appointment conversation thread."""

    voice_session_id: str
    thread_id: str | None = None
    status: VoiceSessionStatus = VoiceSessionStatus.IDLE
    generation_id: int = 0
    active_generation_id: int | None = None
    transcript_buffer: str = ""
    closed: bool = False
    events: list[VoiceEvent] = field(default_factory=list)


class VoiceSessionService:
    """Coordinate voice transport/speech infrastructure around the same agent."""

    _ALLOWED_TRANSITIONS: dict[VoiceSessionStatus, set[VoiceSessionStatus]] = {
        VoiceSessionStatus.IDLE: {
            VoiceSessionStatus.LISTENING,
            VoiceSessionStatus.TRANSCRIBING,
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
            VoiceSessionStatus.ENDED,
            VoiceSessionStatus.ERROR,
        },
        VoiceSessionStatus.ENDED: set(),
        VoiceSessionStatus.ERROR: {VoiceSessionStatus.ENDED},
    }

    def __init__(self, agent_service: ConversationAgentService) -> None:
        self._agent_service = agent_service
        self._sessions: dict[str, VoiceSessionState] = {}

    def create_session(self, *, thread_id: str | None = None) -> VoiceSessionState:
        """Create a transport voice session attached to an optional thread."""

        voice_session_id = str(uuid4())
        state = VoiceSessionState(
            voice_session_id=voice_session_id,
            thread_id=thread_id,
        )
        self._sessions[voice_session_id] = state
        self._record(
            state,
            VoiceEventType.SESSION_CREATED,
            payload={"status": state.status.value},
        )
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
    ) -> list[VoiceEvent]:
        """Send final user text through the existing appointment agent."""

        state = self.get_session(voice_session_id)
        if state.status == VoiceSessionStatus.IDLE:
            self._transition(state, VoiceSessionStatus.TRANSCRIBING)
        self._transition(state, VoiceSessionStatus.THINKING)
        final_event = self._record(
            state,
            VoiceEventType.TRANSCRIPT_FINAL,
            payload={"text": transcript},
        )

        generation_id = self._new_generation(state)
        created = self._record(
            state,
            VoiceEventType.RESPONSE_CREATED,
            generation_id=generation_id,
            payload={"status": VoiceSessionStatus.THINKING.value},
        )
        result = self._agent_service.respond(
            transcript,
            session=session,
            thread_id=state.thread_id,
        )
        state.thread_id = result.thread_id
        if not self.is_generation_active(voice_session_id, generation_id):
            return [final_event, created]

        self._transition(state, VoiceSessionStatus.SPEAKING)
        done = self._record(
            state,
            VoiceEventType.RESPONSE_TEXT_DONE,
            generation_id=generation_id,
            payload={"text": result.response},
        )
        self._transition(state, VoiceSessionStatus.IDLE)
        return [final_event, created, done]

    def cancel_active_response(self, voice_session_id: str) -> VoiceEvent:
        """Cancel active response generation and reject stale late output."""

        state = self.get_session(voice_session_id)
        state.generation_id += 1
        cancelled_generation = state.active_generation_id
        state.active_generation_id = None
        self._transition(state, VoiceSessionStatus.INTERRUPTED)
        return self._record(
            state,
            VoiceEventType.RESPONSE_CANCELLED,
            generation_id=cancelled_generation,
        )

    def accept_response_text_delta(
        self,
        voice_session_id: str,
        *,
        generation_id: int,
        text: str,
    ) -> VoiceEvent | None:
        """Accept current-generation text; ignore stale text."""

        state = self.get_session(voice_session_id)
        if state.active_generation_id != generation_id:
            return None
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

        state = self.get_session(voice_session_id)
        if state.active_generation_id != generation_id:
            return None
        return self._record(
            state,
            VoiceEventType.RESPONSE_AUDIO_DELTA,
            generation_id=generation_id,
            payload={
                "sequence": frame.sequence,
                "sample_rate": frame.format.sample_rate,
                "channels": frame.format.channels,
                "encoding": frame.format.encoding.value,
            },
        )

    def close_session(self, voice_session_id: str) -> VoiceSessionState:
        """End and remove a voice session."""

        state = self.get_session(voice_session_id)
        if state.status not in {VoiceSessionStatus.ENDED, VoiceSessionStatus.ERROR}:
            self._transition(state, VoiceSessionStatus.ENDED)
        state.closed = True
        self._record(state, VoiceEventType.SESSION_ENDED)
        self._sessions.pop(voice_session_id, None)
        return state

    def is_generation_active(
        self,
        voice_session_id: str,
        generation_id: int,
    ) -> bool:
        """Return whether a generation is still current."""

        state = self.get_session(voice_session_id)
        return state.active_generation_id == generation_id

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
