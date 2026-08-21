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
    # 1.5s per frame: long enough that the captured utterance_buffer duration
    # stays plausible for the longer canned transcripts used in these tests
    # (these fixtures use a fake SequenceVad/RecordingStt pair to isolate
    # session-lifecycle logic, not real audio timing, so the frame duration
    # only needs to satisfy the turn-quality gate's speaking-rate sanity
    # check - it does not model real speech pacing).
    return make_audio_frame(sine_pcm16(duration_seconds=1.5).payload, sequence=sequence)


def speaking_service(
    *,
    vad_sequence: list[list[VoiceEventType]] | None = None,
    transcript: str = "new customer speech",
    barge_in_enabled: bool = True,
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
        barge_in_enabled=barge_in_enabled,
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


def test_speech_started_during_playback_does_not_immediately_barge_in() -> None:
    """TEST A: SPEECH_STARTED alone while the assistant is playing must
    NOT cancel the generation - VAD cannot tell acoustic self-echo from
    genuine speech. The interruption is only PROVISIONAL until STT
    confirms real content. The mic keeps buffering and interruption_count
    must not move yet."""

    service, agent, tts = speaking_service()
    state, generation_id = begin_speaking_turn(service)

    events = service.accept_audio_frame(
        state.voice_session_id,
        make_pcm_frame(1),
        session="db-session",
    )
    event_types = [event.type for event in events]

    assert VoiceEventType.BARGE_IN_DETECTED not in event_types
    assert VoiceEventType.RESPONSE_CANCELLED not in event_types
    assert VoiceEventType.SPEECH_STARTED in event_types
    assert state.status == VoiceSessionStatus.SPEAKING
    assert state.interruption_count == 0
    assert service.is_generation_active(state.voice_session_id, generation_id)
    assert tts.cancelled == []
    # No second agent call yet - only the original turn from begin_speaking_turn.
    assert agent.calls == [
        {
            "message": "book me for Monday",
            "session": "db-session",
            "thread_id": "shared-thread",
        }
    ]


def test_confirmed_genuine_barge_in_cancels_exactly_once_and_commits_once() -> None:
    """TEST C: genuine different human speech during playback ("Wait, I
    want to reschedule instead.") must be confirmed as a real barge-in
    only once STT proves it isn't an echo - then the old generation is
    cancelled exactly once, the human transcript commits exactly once,
    and the agent is invoked exactly once."""

    service, agent, tts = speaking_service(
        vad_sequence=[
            [VoiceEventType.SPEECH_STARTED],
            [VoiceEventType.SPEECH_STOPPED],
        ],
        transcript="Wait, I want to reschedule instead.",
    )
    state, generation_id = begin_speaking_turn(service, message="book me for Monday")

    first_events = service.accept_audio_frame(
        state.voice_session_id, make_pcm_frame(1), session="db-session"
    )
    assert VoiceEventType.BARGE_IN_DETECTED not in [e.type for e in first_events]
    assert state.interruption_count == 0

    second_events = service.accept_audio_frame(
        state.voice_session_id, make_pcm_frame(2), session="db-session"
    )
    second_event_types = [event.type for event in second_events]

    assert second_event_types.count(VoiceEventType.BARGE_IN_DETECTED) == 1
    assert second_event_types.count(VoiceEventType.RESPONSE_CANCELLED) == 1
    assert VoiceEventType.TRANSCRIPT_FINAL in second_event_types
    assert VoiceEventType.RESPONSE_CREATED in second_event_types
    assert state.interruption_count == 1
    assert tts.cancelled == [(state.voice_session_id, generation_id)]
    assert not service.is_generation_active(state.voice_session_id, generation_id)
    assert [call["message"] for call in agent.calls] == [
        "book me for Monday",
        "Wait, I want to reschedule instead.",
    ]
    assert len(agent.calls) == 2
    barge_in = next(e for e in second_events if e.type == VoiceEventType.BARGE_IN_DETECTED)
    cancelled = next(e for e in second_events if e.type == VoiceEventType.RESPONSE_CANCELLED)
    assert barge_in.generation_id == generation_id
    assert cancelled.generation_id == generation_id


def test_short_genuine_interruption_word_still_confirms_barge_in() -> None:
    """TEST D: a short genuine interruption ("wait") must still be
    accepted as a real barge-in once confirmed - short replies are only
    exempt from the self-echo *content* check, never from being
    confirmed as genuine when they clearly aren't an echo."""

    service, agent, tts = speaking_service(
        vad_sequence=[
            [VoiceEventType.SPEECH_STARTED],
            [VoiceEventType.SPEECH_STOPPED],
        ],
        transcript="wait",
    )
    state, generation_id = begin_speaking_turn(service, message="book me for Monday")

    service.accept_audio_frame(state.voice_session_id, make_pcm_frame(1), session="db-session")
    events = service.accept_audio_frame(
        state.voice_session_id, make_pcm_frame(2), session="db-session"
    )
    event_types = [event.type for event in events]

    assert VoiceEventType.BARGE_IN_DETECTED in event_types
    assert VoiceEventType.RESPONSE_CANCELLED in event_types
    assert VoiceEventType.TRANSCRIPT_FINAL in event_types
    assert state.interruption_count == 1
    assert not service.is_generation_active(state.voice_session_id, generation_id)
    assert [call["message"] for call in agent.calls] == ["book me for Monday", "wait"]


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
    # A single SPEECH_STARTED during active playback is only provisional -
    # the assistant keeps speaking (status stays SPEAKING) until STT
    # confirms genuine content; the mic/session remain fully active either
    # way (not closed, not errored).
    assert live.status == VoiceSessionStatus.SPEAKING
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


def test_assistant_self_echo_is_not_committed_as_user_turn() -> None:
    """Regression for the human-tested self-echo bug: the assistant's own
    TTS leaking back through the microphone must never become a committed
    customer turn, invoke the agent again, or duplicate assistant text into
    the conversation as if the customer had said it."""

    echo_text = (
        "I couldn't verify an active appointment using those details. "
        "Please provide the appointment reference or phone number again."
    )
    service, agent, _tts = speaking_service(
        vad_sequence=[
            [VoiceEventType.SPEECH_STARTED],
            [VoiceEventType.SPEECH_STOPPED],
        ],
        # Fragment of the assistant's own sentence, exactly like the real
        # acoustic echo captured in the human test transcript.
        transcript="I couldn't verify an active appointment using those details",
    )
    agent.response = echo_text
    state, generation_id = begin_speaking_turn(service, message="ask about appointment")
    assert state.last_assistant_text == echo_text

    first_events = service.accept_audio_frame(
        state.voice_session_id, make_pcm_frame(1), session="db-session"
    )
    # TEST A behavior folded in here too: SPEECH_STARTED during playback is
    # still only provisional - no immediate barge-in just because VAD
    # detected sound, echo or not.
    assert VoiceEventType.BARGE_IN_DETECTED not in [event.type for event in first_events]

    second_events = service.accept_audio_frame(
        state.voice_session_id, make_pcm_frame(2), session="db-session"
    )
    second_event_types = [event.type for event in second_events]

    # TEST B: the echo is discarded without ever confirming a real
    # barge-in - the assistant's generation was never cancelled.
    assert VoiceEventType.BARGE_IN_DETECTED not in second_event_types
    assert VoiceEventType.RESPONSE_CANCELLED not in second_event_types
    assert VoiceEventType.TRANSCRIPT_FINAL not in second_event_types
    assert VoiceEventType.RESPONSE_CREATED not in second_event_types
    assert state.interruption_count == 0
    assert service.is_generation_active(state.voice_session_id, generation_id)
    # Only the original booking turn ever reached the agent - the echo adds
    # no second call and no duplicated assistant text posing as the user.
    assert agent.calls == [
        {
            "message": "ask about appointment",
            "session": "db-session",
            "thread_id": "shared-thread",
        }
    ]
    assert state.status == VoiceSessionStatus.LISTENING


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
    )[1].split("async function startRealtimeWebSocketCall")[0]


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


def test_half_duplex_mode_ignores_genuine_interruption_without_cancelling_or_committing() -> None:
    """VOICE_BARGE_IN_ENABLED=False: a genuine, non-echo interruption
    during playback must still be discarded (demo-safety half-duplex) -
    the assistant's generation is never cancelled and the utterance is
    never committed to the agent. Existing guarded barge-in stays intact
    (this is opt-out, not a replacement) - see the True-default tests
    above proving the confirmed-interruption path still works normally."""

    service, agent, tts = speaking_service(
        vad_sequence=[
            [VoiceEventType.SPEECH_STARTED],
            [VoiceEventType.SPEECH_STOPPED],
        ],
        transcript="Wait, I want to reschedule instead.",
        barge_in_enabled=False,
    )
    state, generation_id = begin_speaking_turn(service, message="book me for Monday")

    service.accept_audio_frame(state.voice_session_id, make_pcm_frame(1), session="db-session")
    events = service.accept_audio_frame(
        state.voice_session_id, make_pcm_frame(2), session="db-session"
    )
    event_types = [event.type for event in events]

    assert VoiceEventType.BARGE_IN_DETECTED not in event_types
    assert VoiceEventType.RESPONSE_CANCELLED not in event_types
    assert VoiceEventType.TRANSCRIPT_FINAL not in event_types
    assert tts.cancelled == []
    assert service.is_generation_active(state.voice_session_id, generation_id)
    assert agent.calls == [
        {
            "message": "book me for Monday",
            "session": "db-session",
            "thread_id": "shared-thread",
        }
    ]


def test_pathological_hallucination_transcript_is_rejected_without_invoking_agent() -> None:
    """TURN QUALITY GATE: a normal (non-barge-in) listening turn whose STT
    output is far too dense to plausibly correspond to the captured audio
    duration - the generic signature of decoder hallucination/runaway
    repetition seen in the human recording ("The content number is
    1-800-800-800-800-800...") - must be rejected before ever reaching the
    agent. This check is deliberately generic (speaking-rate + repeated
    token ratio only), not a hardcoded phrase blacklist."""

    service, agent, _tts = speaking_service(
        vad_sequence=[
            [VoiceEventType.SPEECH_STARTED],
            [VoiceEventType.SPEECH_STOPPED],
        ],
        transcript=(
            "eight zero zero eight zero zero eight zero zero eight zero zero "
            "eight zero zero eight zero zero eight zero zero"
        ),
    )
    state = service.create_session(thread_id="shared-thread")
    service.start_listening(state.voice_session_id)

    service.accept_audio_frame(state.voice_session_id, make_pcm_frame(1), session="db-session")
    events = service.accept_audio_frame(state.voice_session_id, make_pcm_frame(2), session="db-session")
    event_types = [event.type for event in events]

    assert VoiceEventType.TRANSCRIPT_FINAL not in event_types
    assert VoiceEventType.RESPONSE_CREATED not in event_types
    assert agent.calls == []
    assert state.status == VoiceSessionStatus.LISTENING


def test_half_duplex_ignores_new_audio_while_a_turn_is_already_in_flight() -> None:
    """VOICE_BARGE_IN_ENABLED=false: while the session is TRANSCRIBING or
    THINKING (a turn already accepted and being processed), a new audio
    frame must never trigger a second agent turn - "one accepted
    utterance -> one agent turn". Guarded full-duplex (barge_in_enabled=
    True) must be completely unaffected by this guard."""

    service, agent, tts = speaking_service(barge_in_enabled=False)
    state = service.create_session(thread_id="shared-thread")
    service.start_listening(state.voice_session_id)

    for status in (VoiceSessionStatus.TRANSCRIBING, VoiceSessionStatus.THINKING):
        state.status = status
        events = service.accept_audio_frame(
            state.voice_session_id, make_pcm_frame(1), session="db-session"
        )
        assert events == []
        assert agent.calls == []

    # Same scenario with barge-in enabled must NOT be affected by this
    # guard - only half-duplex mode gates in-flight audio this way.
    full_duplex_service, full_duplex_agent, _tts = speaking_service(barge_in_enabled=True)
    full_duplex_state = full_duplex_service.create_session(thread_id="shared-thread")
    full_duplex_service.start_listening(full_duplex_state.voice_session_id)
    full_duplex_state.status = VoiceSessionStatus.TRANSCRIBING
    full_duplex_events = full_duplex_service.accept_audio_frame(
        full_duplex_state.voice_session_id, make_pcm_frame(1), session="db-session"
    )
    assert full_duplex_events != []


def test_on_event_hook_delivers_every_event_immediately_and_in_order() -> None:
    """VoiceSessionState.on_event is the mechanism that lets the API layer
    push SPEECH_STOPPED/TRANSCRIPT_FINAL/RESPONSE_TEXT_DONE/audio deltas to
    the client the instant each stage completes, instead of batching the
    whole STT->agent->TTS turn and only sending it all after the entire
    (slow) call returns. This proves the hook fires for every recorded
    event, in the exact order they occur, matching the return value
    one-for-one - the contract the API layer's immediate-dispatch code
    relies on."""

    service, agent, tts = speaking_service(
        vad_sequence=[
            [VoiceEventType.SPEECH_STARTED],
            [VoiceEventType.SPEECH_STOPPED],
        ],
        transcript="I would like to book an appointment please today",
    )
    state = service.create_session(thread_id="shared-thread")
    service.start_listening(state.voice_session_id)

    delivered: list[VoiceEventType] = []
    state.on_event = lambda event: delivered.append(event.type)

    events = service.accept_audio_frame(state.voice_session_id, make_pcm_frame(1), session="db-session")
    events.extend(
        service.accept_audio_frame(state.voice_session_id, make_pcm_frame(2), session="db-session")
    )

    # `delivered` is a superset of the returned events (it additionally
    # captures internal bookkeeping events like session.updated/
    # input_audio.stopped that accept_audio_frame's return value doesn't
    # surface) - the property that matters is that on_event never DROPS
    # anything the caller would otherwise see in the return value, and
    # preserves their relative order.
    returned_types = [event.type for event in events]
    delivered_returned_only = [etype for etype in delivered if etype in set(returned_types)]
    assert delivered_returned_only == returned_types
    assert VoiceEventType.SPEECH_STARTED in delivered
    assert VoiceEventType.SPEECH_STOPPED in delivered
    assert VoiceEventType.TRANSCRIPT_FINAL in delivered
    # SPEECH_STOPPED (the earliest possible acknowledgement point) must be
    # delivered strictly before the transcript is committed, which in turn
    # must be delivered strictly before the (slow) agent-generated response
    # text is ready - proving the ordering the "immediate acknowledgement"
    # UX depends on, not just that all events eventually show up.
    stopped_index = delivered.index(VoiceEventType.SPEECH_STOPPED)
    transcript_index = delivered.index(VoiceEventType.TRANSCRIPT_FINAL)
    response_index = delivered.index(VoiceEventType.RESPONSE_TEXT_DONE)
    assert stopped_index < transcript_index < response_index


def test_on_event_hook_survives_a_raising_callback_without_dropping_the_turn() -> None:
    """A broken client-side dispatcher must never take down the voice
    pipeline itself - the turn still completes and commits normally."""

    service, agent, tts = speaking_service(
        vad_sequence=[
            [VoiceEventType.SPEECH_STARTED],
            [VoiceEventType.SPEECH_STOPPED],
        ],
        transcript="I would like to book an appointment please today",
    )
    state = service.create_session(thread_id="shared-thread")
    service.start_listening(state.voice_session_id)

    def _raise(event: VoiceEvent) -> None:
        raise RuntimeError("simulated transport failure")

    state.on_event = _raise

    events = service.accept_audio_frame(state.voice_session_id, make_pcm_frame(1), session="db-session")
    events.extend(
        service.accept_audio_frame(state.voice_session_id, make_pcm_frame(2), session="db-session")
    )

    assert VoiceEventType.TRANSCRIPT_FINAL in [event.type for event in events]
    assert len(agent.calls) == 1
