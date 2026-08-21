"""Authoritative realtime voice session layer."""

import base64
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Protocol
from uuid import uuid4

from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

from app.services.agent import ConversationAgentService
from app.services.speech_text import render_speech_text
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
_SELF_ECHO_MIN_WORDS = 3
_SELF_ECHO_WORD_OVERLAP_RATIO = 0.7
_SELF_ECHO_WORD_OVERLAP_RATIO_DURING_WARMUP = 0.5
# Mirrors the same problem LiveKit's aec_warmup_duration addresses: the
# first moments of assistant playback are when acoustic echo cancellation
# has had the least time to converge, so echo bleed-through is most likely
# right after synthesis begins. We stay conservative for a local browser
# demo (LiveKit's own default is 3s, which would make barge-in feel
# unusably slow here) - this only slightly tightens the echo-similarity
# threshold during this window; it never blocks or delays genuine
# barge-in, which is still decided by content, not by a hard mute.
_AEC_WARMUP_SECONDS = 0.85

# TURN QUALITY GATE - rejects a committed transcript that could not
# plausibly have come from the captured audio, without any hardcoded
# word/phrase blacklist (generic by construction: it only ever looks at
# text length vs. audio duration and a repeated-token ratio).
_MIN_UTTERANCE_SECONDS_FOR_COMMIT = 0.05
# A fast human speaker rarely exceeds ~200 wpm (~17 chars/sec including
# spaces); this leaves generous headroom above that before treating a
# transcript as implausible for its audio duration.
_MAX_PLAUSIBLE_CHARS_PER_SECOND = 22.0
_MIN_CHARS_FOR_RATE_CHECK = 16
# Catches runaway token repetition ("800-800-800-800-...") independent of
# the rate check above (a long repeated pattern can sometimes still stay
# under the chars/sec ceiling for a longer captured utterance).
_MAX_PLAUSIBLE_TOKEN_REPEAT_COUNT = 5


def _looks_like_pathological_hallucination(text: str, duration_seconds: float) -> bool:
    """Detect STT output that could not plausibly represent the captured
    audio - a signature of decoder hallucination/runaway repetition, not
    genuine speech. Deliberately generic: judges only apparent speaking
    rate and token repetition, never any specific word, phrase, or digit
    sequence."""

    stripped = text.strip()
    if not stripped:
        return False
    if len(stripped) >= _MIN_CHARS_FOR_RATE_CHECK and duration_seconds > 0:
        chars_per_second = len(stripped) / duration_seconds
        if chars_per_second > _MAX_PLAUSIBLE_CHARS_PER_SECOND:
            return True
    tokens = re.findall(r"[a-z0-9]+", stripped.casefold())
    if len(tokens) >= _MAX_PLAUSIBLE_TOKEN_REPEAT_COUNT:
        longest_run = 1
        current_run = 1
        for previous, current in zip(tokens, tokens[1:]):
            if current == previous:
                current_run += 1
                longest_run = max(longest_run, current_run)
            else:
                current_run = 1
        if longest_run >= _MAX_PLAUSIBLE_TOKEN_REPEAT_COUNT:
            return True
    return False


def _normalize_for_echo_compare(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", text.casefold()).split())


def _looks_like_self_echo(
    candidate: str,
    assistant_text: str | None,
    *,
    overlap_ratio: float = _SELF_ECHO_WORD_OVERLAP_RATIO,
) -> bool:
    """Detect the assistant's own last spoken text leaking back through the
    microphone and being transcribed as if it were the customer speaking.

    Deliberately conservative: short genuine replies ("yes", "slot one")
    are never flagged (too few words to judge safely), and only text that
    is a near-verbatim echo - a substring of the assistant's own sentence,
    or heavily overlapping words with it - counts as self-echo. A real
    barge-in with different content ("wait, I want to reschedule instead")
    shares no meaningful overlap and is never affected.
    """

    if not assistant_text:
        return False
    normalized_candidate = _normalize_for_echo_compare(candidate)
    normalized_assistant = _normalize_for_echo_compare(assistant_text)
    if not normalized_candidate or not normalized_assistant:
        return False
    if normalized_candidate in normalized_assistant:
        return True
    candidate_words = normalized_candidate.split()
    if len(candidate_words) < _SELF_ECHO_MIN_WORDS:
        return False
    assistant_words = set(normalized_assistant.split())
    overlap = sum(1 for word in candidate_words if word in assistant_words)
    return (overlap / len(candidate_words)) >= overlap_ratio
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
    # True only when THIS utterance's SPEECH_STARTED coincided with active
    # assistant playback. The barge-in for it is now PROVISIONAL: the
    # assistant's generation is not cancelled at SPEECH_STARTED anymore -
    # only once SPEECH_STOPPED + STT confirm the utterance is genuine
    # (non-empty, not a self-echo of the assistant's own last text) does
    # interrupt_for_barge_in() actually run, at which point this is used to
    # scope the self-echo guard narrowly to only that utterance.
    utterance_followed_active_playback: bool = False
    # perf_counter() when the current active_generation_id was minted -
    # used only for the AEC warm-up window (see _AEC_WARMUP_SECONDS).
    active_generation_started_at: float | None = None
    # Optional synchronous hook fired the moment each event is recorded
    # (still within accept_audio_frame()'s single call/thread) - lets the
    # transport layer flush an event to the client immediately instead of
    # waiting for the whole STT->agent->TTS pipeline to finish before any
    # of it is visible. Never touched by domain/VAD/STT/TTS logic itself;
    # purely a delivery-timing hook the API layer can register.
    on_event: Callable[["VoiceEvent"], None] | None = None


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
            # A provisional interruption (SPEECH_STARTED while the
            # assistant is actively playing) now runs STT for confirmation
            # BEFORE cancelling the generation, so the session must reach
            # TRANSCRIBING without first stepping through INTERRUPTED.
            VoiceSessionStatus.TRANSCRIBING,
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
        barge_in_enabled: bool = True,
    ) -> None:
        self._agent_service = agent_service
        self._vad_factory = vad_factory
        self._speech_to_text = speech_to_text
        self._text_to_speech = text_to_speech
        self._sessions: dict[str, VoiceSessionState] = {}
        self._closed_sessions: dict[str, VoiceSessionState] = {}
        self._observability = observability
        # Demo-safety escape hatch (VOICE_BARGE_IN_ENABLED): when False, the
        # assistant still listens while speaking (mic stays connected) but
        # playback-phase input is never used to interrupt or commit a turn -
        # the utterance is simply discarded and normal listening resumes
        # once the assistant finishes. Full-duplex guarded barge-in (the
        # existing provisional/confirmed lifecycle) stays intact and is the
        # default; this only adds a fallback, it does not replace it.
        self._barge_in_enabled = barge_in_enabled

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
        logger.info(
            "agent_turn_started voice_session_id=%s thread_id=%s generation_id=%s",
            voice_session_id,
            state.thread_id,
            generation_id,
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

        # Half-duplex demo-safety (VOICE_BARGE_IN_ENABLED=false): once one
        # accepted utterance has started TRANSCRIBING/THINKING, no new
        # semantic turn may be committed until that one finishes and the
        # session returns to LISTENING - "one accepted utterance -> one
        # agent turn". The mic stays technically connected (VAD still runs
        # so the transcript-in-progress can be discarded cleanly on the
        # next real frame) but audio is not fed into a new STT/agent cycle
        # while a turn is already in flight. Guarded full-duplex barge-in
        # (VOICE_BARGE_IN_ENABLED=true) is completely unaffected by this -
        # it has its own provisional/confirmed interruption lifecycle.
        if not self._barge_in_enabled and state.status in {
            VoiceSessionStatus.TRANSCRIBING,
            VoiceSessionStatus.THINKING,
        }:
            return []

        self._expire_generation_if_due(state)

        if hasattr(state.vad, "set_turn_policy"):
            try:
                state.vad.set_turn_policy(state.turn_policy)
            except Exception:
                pass

        emitted: list[VoiceEvent] = []
        vad_events = state.vad.accept_audio(frame)

        if VoiceEventType.SPEECH_STARTED in vad_events:
            # PROVISIONAL barge-in: when the assistant is actively playing,
            # SPEECH_STARTED alone no longer cancels its generation - VAD
            # cannot distinguish acoustic self-echo from genuine speech, and
            # cancelling immediately (the previous behaviour) is exactly
            # what produced false barge-ins on the assistant's own voice
            # bleeding into the mic (interruption_count=14 in the real
            # human session). The generation is only actually cancelled
            # once SPEECH_STOPPED + STT confirm real content below. The mic
            # stays live and this utterance is still buffered either way.
            assistant_active_at_onset = self._is_assistant_output_active(state)
            state.utterance_followed_active_playback = assistant_active_at_onset
            if not assistant_active_at_onset:
                emitted.extend(self.interrupt_for_barge_in(voice_session_id))
            state.utterance_buffer.clear()
            state.partial_transcript_bytes_at_last_run = 0
            state.last_partial_text = ""
            state.partial_transcript_count = 0
            if state.status in {VoiceSessionStatus.IDLE, VoiceSessionStatus.INTERRUPTED}:
                self.start_listening(voice_session_id)
            emitted.append(self._record(state, VoiceEventType.SPEECH_STARTED))
            logger.info(
                "speech_started voice_session_id=%s thread_id=%s assistant_active=%s",
                voice_session_id,
                state.thread_id,
                assistant_active_at_onset,
            )

        if state.status == VoiceSessionStatus.LISTENING or state.utterance_followed_active_playback:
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
            utterance_sample_count = len(speech) // 2
            utterance_buffer_ms = round((utterance_sample_count / float(VOICE_SAMPLE_RATE)) * 1000, 1)
            stt_provider_name = getattr(
                self._speech_to_text, "active_provider_name", type(self._speech_to_text).__name__
            )
            logger.info(
                "speech_stopped voice_session_id=%s thread_id=%s utterance_buffer_ms=%s samples=%s",
                voice_session_id,
                state.thread_id,
                utterance_buffer_ms,
                utterance_sample_count,
            )
            logger.info(
                "stt_started voice_session_id=%s thread_id=%s provider=%s",
                voice_session_id,
                state.thread_id,
                stt_provider_name,
            )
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
            logger.info(
                "stt_result voice_session_id=%s thread_id=%s text_length=%s stt_ms=%s",
                voice_session_id,
                state.thread_id,
                len(result.text.strip()),
                stt_ms,
            )

            transcript_text = result.text.strip()
            utterance_duration_seconds = utterance_sample_count / float(VOICE_SAMPLE_RATE)

            if transcript_text and _looks_like_pathological_hallucination(
                transcript_text, utterance_duration_seconds
            ):
                logger.info(
                    "voice_turn_rejected voice_session_id=%s thread_id=%s "
                    "reason=pathological_hallucination text_length=%s utterance_ms=%s",
                    voice_session_id,
                    state.thread_id,
                    len(transcript_text),
                    utterance_buffer_ms,
                )
                state.utterance_followed_active_playback = False
                self.start_listening(voice_session_id)
                return emitted

            if transcript_text and utterance_duration_seconds < _MIN_UTTERANCE_SECONDS_FOR_COMMIT:
                logger.info(
                    "voice_turn_rejected voice_session_id=%s thread_id=%s "
                    "reason=insufficient_speech_evidence text_length=%s utterance_ms=%s",
                    voice_session_id,
                    state.thread_id,
                    len(transcript_text),
                    utterance_buffer_ms,
                )
                state.utterance_followed_active_playback = False
                self.start_listening(voice_session_id)
                return emitted

            followed_active_playback = state.utterance_followed_active_playback
            state.utterance_followed_active_playback = False
            within_aec_warmup = (
                followed_active_playback
                and state.active_generation_started_at is not None
                and (time.monotonic() - state.active_generation_started_at) < _AEC_WARMUP_SECONDS
            )
            is_self_echo = (
                transcript_text
                and followed_active_playback
                and _looks_like_self_echo(
                    transcript_text,
                    state.last_assistant_text,
                    overlap_ratio=(
                        _SELF_ECHO_WORD_OVERLAP_RATIO_DURING_WARMUP
                        if within_aec_warmup
                        else _SELF_ECHO_WORD_OVERLAP_RATIO
                    ),
                )
            )
            if is_self_echo:
                logger.info(
                    "voice_transcript_self_echo_ignored voice_session_id=%s thread_id=%s "
                    "text_length=%s within_aec_warmup=%s",
                    voice_session_id,
                    state.thread_id,
                    len(transcript_text),
                    within_aec_warmup,
                )
                self.start_listening(voice_session_id)
                return emitted

            if followed_active_playback and not transcript_text:
                # No usable transcript materialized while the assistant was
                # playing - nothing was ever confirmed as genuine speech,
                # so the generation was never cancelled. Resume cleanly.
                logger.info(
                    "voice_provisional_interruption_not_confirmed voice_session_id=%s "
                    "thread_id=%s",
                    voice_session_id,
                    state.thread_id,
                )
                self.start_listening(voice_session_id)
                return emitted

            if followed_active_playback and not self._barge_in_enabled:
                # Demo-safety half-duplex mode: a genuine interruption was
                # detected, but VOICE_BARGE_IN_ENABLED is off - discard this
                # playback-phase utterance without cancelling the assistant
                # or committing a turn, and simply resume listening once it
                # finishes speaking on its own.
                logger.info(
                    "voice_barge_in_disabled_ignoring_utterance voice_session_id=%s "
                    "thread_id=%s",
                    voice_session_id,
                    state.thread_id,
                )
                self.start_listening(voice_session_id)
                return emitted

            if followed_active_playback:
                # Confirmed genuine interruption: non-empty, not a self-echo.
                # Only now does the assistant's generation actually get
                # cancelled - exactly once, immediately before the human's
                # transcript is committed below.
                logger.info(
                    "voice_barge_in_confirmed voice_session_id=%s thread_id=%s",
                    voice_session_id,
                    state.thread_id,
                )
                emitted.extend(self.interrupt_for_barge_in(voice_session_id))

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
                                render_speech_text(text),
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
            now = time.monotonic()
            state.active_generation_expires_at = now + max(
                (synthesis.duration_seconds or 0.0) + _RESPONSE_DELIVERY_MARGIN_SECONDS, 0.0
            )
            state.active_generation_started_at = now
        return emitted

    def _expire_generation_if_due(self, state: VoiceSessionState) -> None:
        """Lazily complete a generation once its estimated playback window elapses."""

        if state.active_generation_expires_at is None:
            return
        if time.monotonic() < state.active_generation_expires_at:
            return
        state.active_generation_expires_at = None
        state.active_generation_started_at = None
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
        state.active_generation_started_at = None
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
        state.active_generation_started_at = None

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
        if state.on_event is not None:
            try:
                state.on_event(event)
            except Exception:
                logger.warning(
                    "voice_on_event_hook_failed voice_session_id=%s event_type=%s",
                    state.voice_session_id,
                    event_type.value,
                    exc_info=True,
                )
        return event
