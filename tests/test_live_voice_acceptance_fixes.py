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

from app.voice.audio import VOICE_SAMPLE_RATE, float32_to_pcm16_bytes, make_audio_frame, sine_pcm16
from app.voice.contracts import AudioFormat, AudioFrame, VoiceEvent, VoiceEventType
from app.voice.providers import SileroVadConfig, SileroVoiceActivityDetector
from app.voice.webrtc import WebRTCDataChannelTransport, WebRTCOutputAudioTrack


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
    """Validate Silero VAD trailing silence endpointing and buffer bounding."""

    def test_silero_vad_emits_speech_stopped_after_trailing_silence(self) -> None:
        vad = SileroVoiceActivityDetector(
            SileroVadConfig(
                threshold=0.5,
                min_speech_duration_ms=250,
                min_silence_duration_ms=500,
            )
        )

        def mock_detect_speech(samples: np.ndarray):
            duration = float(samples.shape[0]) / float(VOICE_SAMPLE_RATE)
            if duration <= 0.4:
                return [{"start": 0.1, "end": duration}]
            return [{"start": 0.1, "end": 0.4}]

        vad.detect_speech = mock_detect_speech

        pcm_0_3s = sine_pcm16(duration_seconds=0.3, sample_rate=VOICE_SAMPLE_RATE)
        f1 = make_audio_frame(pcm_0_3s.payload, sequence=1)
        events1 = vad.accept_audio(f1)
        assert VoiceEventType.SPEECH_STARTED in events1
        assert vad._speaking is True

        pcm_0_2s = sine_pcm16(duration_seconds=0.2, sample_rate=VOICE_SAMPLE_RATE)
        f2 = make_audio_frame(pcm_0_2s.payload, sequence=2)
        events2 = vad.accept_audio(f2)
        assert VoiceEventType.SPEECH_STOPPED not in events2
        assert vad._speaking is True

        pcm_0_5s = sine_pcm16(duration_seconds=0.5, sample_rate=VOICE_SAMPLE_RATE)
        f3 = make_audio_frame(pcm_0_5s.payload, sequence=3)
        events3 = vad.accept_audio(f3)
        assert VoiceEventType.SPEECH_STOPPED in events3
        assert vad._speaking is False
        assert len(vad._buffer) == 0

    def test_silero_vad_prunes_idle_silence_buffer(self) -> None:
        vad = SileroVoiceActivityDetector()
        vad.detect_speech = lambda samples: []

        for seq in range(1, 7):
            pcm = sine_pcm16(duration_seconds=0.5, sample_rate=VOICE_SAMPLE_RATE)
            frame = make_audio_frame(pcm.payload, sequence=seq)
            vad.accept_audio(frame)

        buffer_duration = len(vad._buffer) / (VOICE_SAMPLE_RATE * 2)
        assert buffer_duration <= 1.5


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
