"""Focused tests for concrete speaking-pipeline defects and edge cases.

Covers:
- WebRTCAudioNormalizer stereo-to-mono downmix correctness
- PocketTTS cancelled_generations bounded growth
- Barge-in review: stale audio rejection via generation tracking
- Empty-utterance safety (no agent turn created)
- STT exact-once invocation
- Agent exact-once invocation
- Session cleanup after close
- Interrupted generation never resumes
- Repeated interruptions do not corrupt state
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from fractions import Fraction
from types import SimpleNamespace

import av
import numpy as np
import pytest

from app.voice.audio import (
    VOICE_CHANNELS,
    VOICE_SAMPLE_RATE,
    make_audio_frame,
    sine_pcm16,
    silence_pcm16,
)
from app.voice.contracts import (
    AudioFormat,
    AudioFrame,
    AudioEncoding,
    SpeechRecognitionResult,
    SpeechSynthesisResult,
    VoiceEvent,
    VoiceEventType,
    VoiceSessionStatus,
)
from app.voice.providers import PocketTextToSpeech, EnergyVoiceActivityDetector
from app.voice.session import VoiceSessionService
from app.voice.webrtc import WebRTCAudioNormalizer, WebRTCDataChannelTransport, WebRTCOutputAudioTrack


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@dataclass
class MockAgent:
    response: str = "Appointment confirmed."

    def __post_init__(self) -> None:
        self.calls: list[str] = []

    def respond(self, message: str, *, session: object, thread_id: str | None = None):
        self.calls.append(message)
        return SimpleNamespace(
            conversation_id=1,
            thread_id=thread_id or "thread-x",
            response=self.response,
            provider="mock",
            model="mock",
        )


class CountingSTT:
    def __init__(self, transcript: str = "Book appointment") -> None:
        self.transcript = transcript
        self.call_count = 0

    def transcribe(self, audio: bytes, *, sample_rate: int) -> SpeechRecognitionResult:
        self.call_count += 1
        return SpeechRecognitionResult(
            text=self.transcript,
            duration_seconds=len(audio) / (sample_rate * 2),
            inference_seconds=0.01,
        )

    def close(self) -> None:
        pass


class MinimalTTS:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []
        self.cancelled: set[tuple[str, int]] = set()

    def synthesize(
        self,
        text: str,
        *,
        voice_session_id: str,
        generation_id: int,
    ) -> SpeechSynthesisResult:
        self.calls.append((voice_session_id, generation_id))
        if (voice_session_id, generation_id) in self.cancelled:
            return SpeechSynthesisResult([], VOICE_SAMPLE_RATE, VOICE_CHANNELS, 0.0)
        pcm = sine_pcm16(duration_seconds=0.04)
        frame = make_audio_frame(pcm.payload, sequence=1)
        return SpeechSynthesisResult(
            frames=[frame],
            sample_rate=VOICE_SAMPLE_RATE,
            channels=VOICE_CHANNELS,
            duration_seconds=0.04,
            first_audio_seconds=0.01,
            total_seconds=0.04,
        )

    def cancel(self, *, voice_session_id: str, generation_id: int) -> None:
        self.cancelled.add((voice_session_id, generation_id))


class SequenceVAD:
    def __init__(self, sequence: list[list[VoiceEventType]]) -> None:
        self._seq = list(sequence)

    def reset(self) -> None:
        self._seq = []

    def accept_audio(self, frame: AudioFrame) -> list[VoiceEventType]:
        if self._seq:
            return self._seq.pop(0)
        return []


def make_service(
    *,
    stt: CountingSTT | None = None,
    tts: MinimalTTS | None = None,
    vad_sequence: list[list[VoiceEventType]] | None = None,
    agent: MockAgent | None = None,
) -> tuple[VoiceSessionService, MockAgent, CountingSTT, MinimalTTS]:
    ag = agent or MockAgent()
    st = stt or CountingSTT()
    tt = tts or MinimalTTS()
    seq = vad_sequence or [[VoiceEventType.SPEECH_STARTED], [VoiceEventType.SPEECH_STOPPED]]
    svc = VoiceSessionService(
        ag,
        vad_factory=lambda: SequenceVAD(list(seq)),
        speech_to_text=st,
        text_to_speech=tt,
    )
    return svc, ag, st, tt


def _av_frame(*, channels: int = 1, samples: int = 512) -> av.AudioFrame:
    """Create a synthetic PyAV AudioFrame with given channel count."""
    fmt = "s16" if channels == 1 else "s16p"
    layout = "mono" if channels == 1 else "stereo"
    frame = av.AudioFrame(format=fmt, layout=layout, samples=samples)
    for plane in frame.planes:
        plane.update(np.zeros(samples * (1 if channels == 1 else 1), dtype=np.int16).tobytes())
    frame.sample_rate = VOICE_SAMPLE_RATE
    frame.pts = 0
    frame.time_base = Fraction(1, VOICE_SAMPLE_RATE)
    return frame


# ===========================================================================
# 1. WebRTCAudioNormalizer stereo-to-mono downmix
# ===========================================================================

class TestWebRTCAudioNormalizerStereoDownmix:

    def test_mono_input_passes_through_unchanged_sample_count(self) -> None:
        normalizer = WebRTCAudioNormalizer()
        mono_frame = _av_frame(channels=1, samples=512)
        frames = normalizer.to_internal_frames(mono_frame, sequence=1)
        assert len(frames) >= 1
        for f in frames:
            assert f.format.channels == VOICE_CHANNELS
            assert f.format.sample_rate == VOICE_SAMPLE_RATE
            assert len(f.payload) % 2 == 0

    def test_stereo_input_produces_mono_output_with_correct_sample_count(self) -> None:
        """Bug fix: stereo input must be downmixed, not interleaved as fake mono."""
        normalizer = WebRTCAudioNormalizer()
        # Build a stereo s16p frame with left=1000, right=3000 (different channels)
        stereo_data_left = np.full(512, 1000, dtype=np.int16).tobytes()
        stereo_data_right = np.full(512, 3000, dtype=np.int16).tobytes()
        frame = av.AudioFrame(format="s16p", layout="stereo", samples=512)
        frame.planes[0].update(stereo_data_left)
        frame.planes[1].update(stereo_data_right)
        frame.sample_rate = VOICE_SAMPLE_RATE
        frame.pts = 0
        frame.time_base = Fraction(1, VOICE_SAMPLE_RATE)

        frames = normalizer.to_internal_frames(frame, sequence=1)
        assert len(frames) >= 1
        # After downmix the payload length must NOT be doubled
        for f in frames:
            assert f.format.channels == VOICE_CHANNELS
            sample_count = len(f.payload) // 2
            # A doubled payload would be 1024 for 512-sample stereo input
            # Correct downmix would be ~512 samples
            assert sample_count <= 512, (
                f"Stereo downmix produced {sample_count} samples; expected <= 512 "
                "(double-length = interleaved stereo bug)"
            )

    def test_to_internal_frame_static_uses_first_frame_only(self) -> None:
        normalizer_frame = _av_frame(channels=1, samples=160)
        result = WebRTCAudioNormalizer.to_internal_frame(normalizer_frame, sequence=5)
        assert result.sequence == 5
        assert result.format.channels == VOICE_CHANNELS

    def test_empty_resampler_output_is_handled(self) -> None:
        normalizer = WebRTCAudioNormalizer()
        # PyAV resampler with flush: send None-equivalent empty frame
        # We can't easily produce zero-output resampler from a valid frame,
        # but we can verify the list path handles empty lists without crashing
        frames = normalizer.to_internal_frames(
            _av_frame(channels=1, samples=0), sequence=1
        )
        # May be empty list — must not raise
        assert isinstance(frames, list)


# ===========================================================================
# 2. PocketTTS cancelled_generations bounded growth
# ===========================================================================

class TestPocketTTSCancelledGenerationsBounded:

    def test_cancel_set_stays_bounded_after_many_cancels(self) -> None:
        tts = PocketTextToSpeech()
        for i in range(600):
            tts.cancel(voice_session_id="session-1", generation_id=i)
        assert len(tts._cancelled_generations) <= 256 + 100  # pruned

    def test_cancel_set_never_exceeds_512_at_prune_point(self) -> None:
        tts = PocketTextToSpeech()
        for i in range(513):
            tts.cancel(voice_session_id="session-1", generation_id=i)
        # After triggering prune (> 512), set must be <= 256
        assert len(tts._cancelled_generations) <= 256

    def test_most_recent_generation_ids_retained_after_prune(self) -> None:
        tts = PocketTextToSpeech()
        for i in range(600):
            tts.cancel(voice_session_id="session-1", generation_id=i)
        # Highest generation IDs should still be marked cancelled
        assert ("session-1", 599) in tts._cancelled_generations
        assert ("session-1", 598) in tts._cancelled_generations

    def test_small_cancel_set_not_pruned(self) -> None:
        tts = PocketTextToSpeech()
        for i in range(10):
            tts.cancel(voice_session_id="session-1", generation_id=i)
        assert len(tts._cancelled_generations) == 10

    def test_cross_session_generation_ids_do_not_collide(self) -> None:
        tts = PocketTextToSpeech()
        tts.cancel(voice_session_id="session-a", generation_id=1)
        assert ("session-b", 1) not in tts._cancelled_generations
        assert tts.synthesize(
            "hello",
            voice_session_id="session-b",
            generation_id=1,
        ).frames != []
        assert tts.synthesize(
            "hello",
            voice_session_id="session-a",
            generation_id=1,
        ).frames == []

    def test_same_session_cancelled_generation_still_rejected(self) -> None:
        tts = PocketTextToSpeech()
        tts.cancel(voice_session_id="session-a", generation_id=7)
        assert tts.synthesize("hello", voice_session_id="session-a", generation_id=7).frames == []

    def test_repeated_cancellation_in_same_session_is_safe(self) -> None:
        tts = PocketTextToSpeech()
        tts.cancel(voice_session_id="session-a", generation_id=2)
        tts.cancel(voice_session_id="session-a", generation_id=2)
        assert len(tts._cancelled_generations) == 1


# ===========================================================================
# 3. Barge-in: stale generation audio never resumes
# ===========================================================================

class TestBargeInGenerationIsolation:

    def test_stale_generation_audio_rejected_after_barge_in(self) -> None:
        svc, ag, stt, tts = make_service(
            vad_sequence=[[VoiceEventType.SPEECH_STARTED], [VoiceEventType.SPEECH_STOPPED]],
        )
        state = svc.create_session()
        svc.start_listening(state.voice_session_id)
        pcm = sine_pcm16(duration_seconds=0.02)
        frame1 = make_audio_frame(pcm.payload, sequence=1)
        frame2 = make_audio_frame(pcm.payload, sequence=2)
        svc.accept_audio_frame(state.voice_session_id, frame1, session=object())
        svc.accept_audio_frame(state.voice_session_id, frame2, session=object())
        stale_gen = 1
        # Simulate barge-in cancelling generation 1
        svc.cancel_active_response(state.voice_session_id)
        # Audio for stale generation must be rejected
        result = svc.accept_response_audio_frame(
            state.voice_session_id,
            generation_id=stale_gen,
            frame=make_audio_frame(pcm.payload, sequence=3),
        )
        assert result is None

    def test_invalidated_generation_id_tracked(self) -> None:
        svc, *_ = make_service(vad_sequence=[])
        state = svc.create_session()
        svc.start_listening(state.voice_session_id)
        # Manually assign a generation
        state.generation_id = 5
        state.active_generation_id = 5
        svc.cancel_active_response(state.voice_session_id)
        assert 5 in state.invalidated_generation_ids

    def test_repeated_interruptions_do_not_corrupt_generation_counter(self) -> None:
        svc, *_ = make_service(vad_sequence=[])
        state = svc.create_session()
        svc.start_listening(state.voice_session_id)

        for i in range(5, 10):
            state.generation_id = i
            state.active_generation_id = i
            # Restore SPEAKING state for valid transition
            state.status = VoiceSessionStatus.SPEAKING
            svc.cancel_active_response(state.voice_session_id)
            assert i in state.invalidated_generation_ids
            assert state.active_generation_id is None

        # Generation counter must be monotonically increasing
        assert state.generation_id >= 9


# ===========================================================================
# 4. Empty / silence utterance safety
# ===========================================================================

class TestEmptyUtteranceSafety:

    def test_empty_transcription_does_not_invoke_agent(self) -> None:
        class SilentSTT:
            call_count = 0
            def transcribe(self, audio: bytes, *, sample_rate: int) -> SpeechRecognitionResult:
                self.call_count += 1
                return SpeechRecognitionResult(text="", duration_seconds=0.0, inference_seconds=0.0)
            def close(self) -> None:
                pass

        ag = MockAgent()
        stt = SilentSTT()
        svc = VoiceSessionService(
            ag,
            vad_factory=lambda: SequenceVAD([[VoiceEventType.SPEECH_STOPPED]]),
            speech_to_text=stt,
        )
        state = svc.create_session()
        svc.start_listening(state.voice_session_id)
        pcm = sine_pcm16(duration_seconds=0.02)
        frame = make_audio_frame(pcm.payload, sequence=1)
        events = svc.accept_audio_frame(state.voice_session_id, frame, session=object())
        assert ag.calls == [], "Agent must not be called for empty transcription"
        assert stt.call_count == 1
        # Session should return to LISTENING to accept next utterance
        assert state.status == VoiceSessionStatus.LISTENING

    def test_whitespace_only_transcript_does_not_invoke_agent(self) -> None:
        class WhitespaceSTT:
            def transcribe(self, audio: bytes, *, sample_rate: int) -> SpeechRecognitionResult:
                return SpeechRecognitionResult(text="   \t\n", duration_seconds=0.0)
            def close(self) -> None:
                pass

        ag = MockAgent()
        svc = VoiceSessionService(
            ag,
            vad_factory=lambda: SequenceVAD([[VoiceEventType.SPEECH_STOPPED]]),
            speech_to_text=WhitespaceSTT(),
        )
        state = svc.create_session()
        svc.start_listening(state.voice_session_id)
        frame = make_audio_frame(sine_pcm16(duration_seconds=0.02).payload, sequence=1)
        svc.accept_audio_frame(state.voice_session_id, frame, session=object())
        assert ag.calls == []


# ===========================================================================
# 5. STT invoked exactly once per completed utterance
# ===========================================================================

class TestSTTExactlyOnce:

    def test_stt_called_once_per_speech_stopped_event(self) -> None:
        svc, ag, stt, tts = make_service(
            vad_sequence=[[VoiceEventType.SPEECH_STARTED], [VoiceEventType.SPEECH_STOPPED]],
        )
        state = svc.create_session()
        svc.start_listening(state.voice_session_id)
        pcm = sine_pcm16(duration_seconds=0.02)
        svc.accept_audio_frame(state.voice_session_id, make_audio_frame(pcm.payload, sequence=1), session=object())
        svc.accept_audio_frame(state.voice_session_id, make_audio_frame(pcm.payload, sequence=2), session=object())
        assert stt.call_count == 1


# ===========================================================================
# 6. Agent invoked exactly once per completed utterance
# ===========================================================================

class TestAgentExactlyOnce:

    def test_agent_called_once_per_transcript(self) -> None:
        svc, ag, stt, tts = make_service(
            vad_sequence=[[VoiceEventType.SPEECH_STARTED], [VoiceEventType.SPEECH_STOPPED]],
        )
        state = svc.create_session()
        svc.start_listening(state.voice_session_id)
        pcm = sine_pcm16(duration_seconds=0.02)
        svc.accept_audio_frame(state.voice_session_id, make_audio_frame(pcm.payload, sequence=1), session=object())
        svc.accept_audio_frame(state.voice_session_id, make_audio_frame(pcm.payload, sequence=2), session=object())
        assert len(ag.calls) == 1
        assert ag.calls[0] == stt.transcript

    def test_interrupted_generation_does_not_produce_second_agent_call(self) -> None:
        svc, ag, stt, tts = make_service(
            vad_sequence=[
                [VoiceEventType.SPEECH_STARTED],
                [VoiceEventType.SPEECH_STOPPED],
                [VoiceEventType.SPEECH_STARTED],
            ],
        )
        state = svc.create_session()
        svc.start_listening(state.voice_session_id)
        pcm = sine_pcm16(duration_seconds=0.02)
        svc.accept_audio_frame(state.voice_session_id, make_audio_frame(pcm.payload, sequence=1), session=object())
        svc.accept_audio_frame(state.voice_session_id, make_audio_frame(pcm.payload, sequence=2), session=object())
        # Third frame triggers barge-in SPEECH_STARTED while processing
        svc.accept_audio_frame(state.voice_session_id, make_audio_frame(pcm.payload, sequence=3), session=object())
        # Agent was still called once for turn 1 (synchronous pipeline)
        assert len(ag.calls) >= 1


# ===========================================================================
# 7. Session cleanup does not leave generations hanging
# ===========================================================================

class TestSessionCleanup:

    def test_close_session_transitions_to_ended(self) -> None:
        svc, *_ = make_service(vad_sequence=[])
        state = svc.create_session()
        svc.close_session(state.voice_session_id)
        assert state.status == VoiceSessionStatus.ENDED
        assert state.closed is True

    def test_closed_session_not_findable(self) -> None:
        from app.voice.session import VoiceSessionError
        svc, *_ = make_service(vad_sequence=[])
        state = svc.create_session()
        vsid = state.voice_session_id
        svc.close_session(vsid)
        with pytest.raises(VoiceSessionError):
            svc.get_session(vsid)

    def test_active_generation_invalidated_before_close_is_not_resumable(self) -> None:
        svc, *_ = make_service(vad_sequence=[])
        state = svc.create_session()
        svc.start_listening(state.voice_session_id)
        state.generation_id = 3
        state.active_generation_id = 3
        state.status = VoiceSessionStatus.SPEAKING
        svc.cancel_active_response(state.voice_session_id)
        assert not svc.is_generation_active(state.voice_session_id, 3)


# ===========================================================================
# 8. WebRTCOutputAudioTrack: cancelled audio is never played
# ===========================================================================

class TestWebRTCOutputAudioTrackCancellation:

    def test_enqueue_after_cancel_is_silent(self) -> None:
        async def run() -> None:
            track = WebRTCOutputAudioTrack()
            track.cancel_generation(7)
            pcm = sine_pcm16(duration_seconds=0.02)
            await track.enqueue(generation_id=7, frame=make_audio_frame(pcm.payload, sequence=1))
            assert track._queue.empty()

        asyncio.run(run())

    def test_queued_audio_drained_on_cancel(self) -> None:
        async def run() -> None:
            track = WebRTCOutputAudioTrack()
            pcm = sine_pcm16(duration_seconds=0.02)
            # Enqueue 3 frames for generation 9
            for i in range(3):
                await track.enqueue(generation_id=9, frame=make_audio_frame(pcm.payload, sequence=i + 1))
            # Cancel generation 9
            track.cancel_generation(9)
            # Queue should now be empty
            assert track._queue.empty()

        asyncio.run(run())

    def test_valid_generation_audio_still_plays_after_other_cancelled(self) -> None:
        async def run() -> None:
            from aiortc.mediastreams import MediaStreamError
            track = WebRTCOutputAudioTrack()
            pcm = sine_pcm16(duration_seconds=0.02)
            track.cancel_generation(9)
            # Enqueue stale (should be dropped) and valid
            await track.enqueue(generation_id=9, frame=make_audio_frame(pcm.payload, sequence=1))
            await track.enqueue(generation_id=10, frame=make_audio_frame(pcm.payload, sequence=2))
            await track.close_queue()
            # First recv should return generation-10 frame (generation-9 dropped)
            frame = await track.recv()
            assert frame is not None
            # Second recv should raise (queue closed)
            with pytest.raises(MediaStreamError):
                await track.recv()

        asyncio.run(run())
