"""Regression tests for live voice acceptance fixes.

Covers:
1. WebRTCOutputAudioTrack real-time pacing & media timing (normal 1.0x playback speed contract)
2. Frame pts, sample_rate, time_base, and duration consistency
3. Barge-in cancellation during paced playback
4. WebRTC data channel event buffering before readyState='open'
5. Silero VAD trailing silence endpointing & buffer bounding
6. Browser UI transcript input rendering contract (value vs textContent)
"""

from __future__ import annotations

import asyncio
import json
import time
from fractions import Fraction

import numpy as np

from app.voice.audio import (
    VOICE_SAMPLE_RATE,
    float32_to_pcm16_bytes,
    make_audio_frame,
    silence_pcm16,
    sine_pcm16,
)
from app.voice.contracts import AudioFormat, AudioFrame, VoiceEvent, VoiceEventType
from app.voice.providers import KokoroTextToSpeech, SileroVadConfig, SileroVoiceActivityDetector
from app.voice.webrtc import WebRTCDataChannelTransport, WebRTCOutputAudioTrack


def _real_speech_pcm16(text: str) -> bytes:
    """Synthesize real speech via the production Kokoro provider, resampled
    to 16kHz mono - used to exercise the real Silero streaming VAD against
    genuinely speech-shaped audio (a pure sine tone has no speech spectral
    content and Silero correctly never triggers on it)."""

    tts = KokoroTextToSpeech()
    samples, sample_rate = tts._load().create(
        text, voice=tts.config.voice, speed=1.0, lang=tts.config.lang
    )
    duration = samples.shape[0] / float(sample_rate)
    new_count = int(duration * VOICE_SAMPLE_RATE)
    old_positions = np.linspace(0.0, duration, num=samples.shape[0], endpoint=False)
    new_positions = np.linspace(0.0, duration, num=new_count, endpoint=False)
    resampled = np.interp(new_positions, old_positions, samples).astype(np.float32)
    return float32_to_pcm16_bytes(resampled)


def _pcm16_frames(pcm16: bytes, *, frame_ms: int = 20) -> list[bytes]:
    frame_bytes = int(VOICE_SAMPLE_RATE * frame_ms / 1000) * 2
    return [
        pcm16[i : i + frame_bytes]
        for i in range(0, len(pcm16), frame_bytes)
        if pcm16[i : i + frame_bytes]
    ]


class TestWebRTCOutputAudioTrackPacing:
    """Validate 1.0x normal-speed WebRTC audio playback contract."""

    def test_frame_properties_pts_and_time_base_consistency(self) -> None:
        async def run() -> None:
            track = WebRTCOutputAudioTrack()
            sample_rate = 24000
            samples = np.zeros(1920, dtype=np.float32)
            frame1 = AudioFrame(
                payload=float32_to_pcm16_bytes(samples),
                format=AudioFormat(sample_rate=sample_rate, channels=1),
                sequence=1,
            )
            frame2 = AudioFrame(
                payload=float32_to_pcm16_bytes(samples),
                format=AudioFormat(sample_rate=sample_rate, channels=1),
                sequence=2,
            )

            await track.enqueue(generation_id=1, frame=frame1)
            await track.enqueue(generation_id=1, frame=frame2)

            av_frame1 = await track.recv()
            assert av_frame1.sample_rate == 24000
            assert av_frame1.time_base == Fraction(1, 24000)
            assert av_frame1.pts == 0
            assert av_frame1.samples == 1920

            av_frame2 = await track.recv()
            assert av_frame2.sample_rate == 24000
            assert av_frame2.time_base == Fraction(1, 24000)
            assert av_frame2.pts == 1920
            assert av_frame2.samples == 1920

        asyncio.run(run())

    def test_recv_paces_frames_in_real_time(self) -> None:
        async def run() -> None:
            track = WebRTCOutputAudioTrack()
            sample_rate = 24000
            frame_samples = 1200  # 50ms
            samples = np.zeros(frame_samples, dtype=np.float32)
            for seq in range(1, 4):
                frame = AudioFrame(
                    payload=float32_to_pcm16_bytes(samples),
                    format=AudioFormat(sample_rate=sample_rate, channels=1),
                    sequence=seq,
                )
                await track.enqueue(generation_id=1, frame=frame)

            started = time.monotonic()
            f1 = await track.recv()
            t1 = time.monotonic() - started
            assert t1 < 0.03

            f2 = await track.recv()
            t2 = time.monotonic() - started
            assert 0.03 <= t2 <= 0.09

            f3 = await track.recv()
            t3 = time.monotonic() - started
            assert 0.07 <= t3 <= 0.15

        asyncio.run(run())

    def test_barge_in_cancellation_drops_queued_frames_immediately(self) -> None:
        async def run() -> None:
            track = WebRTCOutputAudioTrack()
            sample_rate = 24000
            samples = np.zeros(1200, dtype=np.float32)

            for seq in range(1, 5):
                frame = AudioFrame(
                    payload=float32_to_pcm16_bytes(samples),
                    format=AudioFormat(sample_rate=sample_rate, channels=1),
                    sequence=seq,
                )
                await track.enqueue(generation_id=1, frame=frame)

            f1 = await track.recv()
            assert f1 is not None

            track.cancel_generation(1)

            gen2_frame = AudioFrame(
                payload=float32_to_pcm16_bytes(samples),
                format=AudioFormat(sample_rate=sample_rate, channels=1),
                sequence=1,
            )
            await track.enqueue(generation_id=2, frame=gen2_frame)

            f2 = await track.recv()
            assert f2 is not None

        asyncio.run(run())

    def test_confirmed_barge_in_fully_drains_queued_stale_generation_frames(self) -> None:
        """Prove cancel_generation() actually empties the internal queue of
        the interrupted generation's frames (not just marks them to be
        skipped later) - required so no stale Kokoro audio can ever be
        played after a confirmed interruption, matching Pipecat's explicit
        queued-audio-flush behavior on barge-in."""

        async def run() -> None:
            track = WebRTCOutputAudioTrack()
            sample_rate = 24000
            samples = np.zeros(1200, dtype=np.float32)

            for seq in range(1, 6):
                frame = AudioFrame(
                    payload=float32_to_pcm16_bytes(samples),
                    format=AudioFormat(sample_rate=sample_rate, channels=1),
                    sequence=seq,
                )
                await track.enqueue(generation_id=1, frame=frame)

            assert track._queue.qsize() == 5

            track.cancel_generation(1)

            # The cancelled generation's frames must be gone from the queue
            # immediately - not merely filtered on the way out via recv().
            assert track._queue.qsize() == 0

            gen2_frame = AudioFrame(
                payload=float32_to_pcm16_bytes(samples),
                format=AudioFormat(sample_rate=sample_rate, channels=1),
                sequence=1,
            )
            await track.enqueue(generation_id=2, frame=gen2_frame)

            received = await track.recv()
            assert received is not None
            # Only the fresh generation's single frame was ever queued after
            # cancellation, so recv() must not have any stale gen-1 audio
            # left to return next.
            assert track._queue.qsize() == 0

        asyncio.run(run())


class TestWebRTCDataChannelBuffering:
    """Validate data channel buffers events before readyState is open."""

    def test_events_buffered_when_data_channel_not_open_and_flushed_on_open(self) -> None:
        async def run() -> None:
            messages_sent: list[str] = []
            listeners: dict[str, list] = {}

            class FakeDataChannel:
                readyState = "connecting"

                def on(self, event_name):
                    def decorator(fn):
                        listeners.setdefault(event_name, []).append(fn)
                        return fn
                    return decorator

                def send(self, data: str) -> None:
                    messages_sent.append(data)

            fake_dc = FakeDataChannel()
            track = WebRTCOutputAudioTrack()
            transport = WebRTCDataChannelTransport(data_channel=fake_dc, audio_track=track)

            event1 = VoiceEvent(
                type=VoiceEventType.SESSION_UPDATED,
                voice_session_id="vs-1",
                payload={"status": "first_audio_frame_received"},
            )
            event2 = VoiceEvent(
                type=VoiceEventType.TRANSCRIPT_FINAL,
                voice_session_id="vs-1",
                payload={"text": "Hello receptionist"},
            )

            await transport.send_event(event1)
            await transport.send_event(event2)

            assert len(messages_sent) == 0
            assert len(transport._pending_events) == 2

            fake_dc.readyState = "open"
            transport.flush_pending()

            assert len(messages_sent) == 2
            payload1 = json.loads(messages_sent[0])
            payload2 = json.loads(messages_sent[1])
            assert payload1["type"] == "session.updated"
            assert payload1["status"] == "first_audio_frame_received"
            assert payload2["type"] == "transcript.final"
            assert payload2["text"] == "Hello receptionist"

        asyncio.run(run())


class TestSileroVadEndpointing:
    """Validate the streaming Silero VAD (VADIterator-based) against real
    speech and real silence - not mocked probabilities. This is deliberately
    real-model: the bug being regression-tested (batch re-scanning causing
    noise-bridging/stuck-speaking on live audio) only reproduces against
    genuine model inference, never a scripted stand-in."""

    def _feed(self, vad: SileroVoiceActivityDetector, pcm16: bytes, *, frame_ms: int = 20):
        collected: list[VoiceEventType] = []
        for chunk in _pcm16_frames(pcm16, frame_ms=frame_ms):
            collected.extend(vad.accept_audio(make_audio_frame(chunk, sequence=len(collected) + 1)))
        return collected

    def test_streaming_vad_emits_exactly_one_start_and_one_stop_for_real_speech(self) -> None:
        vad = SileroVoiceActivityDetector()
        lead_silence = silence_pcm16(duration_seconds=0.3).payload
        speech = _real_speech_pcm16("Hello, I would like to book an appointment please.")
        trailing_silence = silence_pcm16(duration_seconds=1.5).payload

        events = self._feed(vad, lead_silence + speech + trailing_silence)

        assert events.count(VoiceEventType.SPEECH_STARTED) == 1
        assert events.count(VoiceEventType.SPEECH_STOPPED) == 1
        assert events.index(VoiceEventType.SPEECH_STARTED) < events.index(VoiceEventType.SPEECH_STOPPED)
        assert len(vad.last_utterance_audio) > 0

    def test_low_level_background_noise_alone_produces_no_semantic_turn(self) -> None:
        """Quiet, non-speech background noise (well below the VAD threshold)
        must never itself be treated as a user turn - no SPEECH_STARTED at
        all, matching the human-tested false-turn-detection report."""

        rng = np.random.default_rng(7)
        quiet_noise = (rng.normal(0.0, 0.01, VOICE_SAMPLE_RATE * 2).astype(np.float32))
        pcm16 = float32_to_pcm16_bytes(quiet_noise)

        vad = SileroVoiceActivityDetector()
        events = self._feed(vad, pcm16)

        assert VoiceEventType.SPEECH_STARTED not in events

    def test_speech_with_realistic_trailing_room_noise_still_stops_within_bounded_time(self) -> None:
        """A short burst of low-level room noise trailing real speech must
        not indefinitely bridge silence detection - the turn must still end
        within a small, bounded number of frames after speech genuinely
        stops, not require the emergency max-utterance cap."""

        rng = np.random.default_rng(11)
        speech = _real_speech_pcm16("Slot one.")
        room_noise = float32_to_pcm16_bytes(
            rng.normal(0.0, 0.01, int(VOICE_SAMPLE_RATE * 1.5)).astype(np.float32)
        )

        vad = SileroVoiceActivityDetector()
        events = self._feed(vad, speech + room_noise)

        assert VoiceEventType.SPEECH_STARTED in events
        assert VoiceEventType.SPEECH_STOPPED in events
        # Must stop well before the 12s emergency cap - proves real
        # endpointing resolved it, not the last-resort safeguard.
        assert len(vad.last_utterance_audio) / (VOICE_SAMPLE_RATE * 2) < 3.0

    def test_short_real_utterance_still_commits(self) -> None:
        """A short, real spoken word ("One.") must still produce a
        SPEECH_STARTED/SPEECH_STOPPED pair with non-empty captured audio -
        short utterances are not silently dropped by the streaming chunking."""

        vad = SileroVoiceActivityDetector()
        speech = _real_speech_pcm16("One.")
        trailing_silence = silence_pcm16(duration_seconds=1.0).payload

        events = self._feed(vad, speech + trailing_silence)

        assert events.count(VoiceEventType.SPEECH_STARTED) == 1
        assert events.count(VoiceEventType.SPEECH_STOPPED) == 1
        assert len(vad.last_utterance_audio) > 0

    def test_silero_vad_prunes_idle_silence_buffer(self) -> None:
        vad = SileroVoiceActivityDetector()

        pcm = silence_pcm16(duration_seconds=3.0).payload
        self._feed(vad, pcm)

        buffer_duration = len(vad._stream_bytes) / (VOICE_SAMPLE_RATE * 2)
        assert buffer_duration <= 2.0

    def test_reset_clears_streaming_state_without_loading_model(self) -> None:
        vad = SileroVoiceActivityDetector()
        vad.reset()
        assert vad.config.threshold == 0.5
        assert vad._iterator is None


class TestBrowserUiContract:
    """Validate static/demo/app.js source code contracts."""

    def test_app_js_sets_input_value_for_transcript_box(self) -> None:
        source = open("static/demo/app.js", encoding="utf-8").read()

        assert 'if ("value" in voiceTranscriptText)' in source
        assert "voiceTranscriptText.value = text;" in source

    def test_app_js_handles_data_channel_events(self) -> None:
        source = open("static/demo/app.js", encoding="utf-8").read()

        assert 'event.type === "transcript.final"' in source
        assert 'event.type === "response.text.done"' in source
        assert 'event.type === "session.updated"' in source
        assert 'setDiagnostic("server_audio", "RECEIVING", "diag-ready");' in source
