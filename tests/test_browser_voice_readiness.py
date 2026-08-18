"""Unit tests for browser voice readiness diagnostics, latency telemetry, and session resilience."""

from __future__ import annotations

import time
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from app.voice.audio import make_audio_frame, sine_pcm16
from app.voice.contracts import (
    AudioFrame,
    SpeechRecognitionResult,
    SpeechSynthesisResult,
    TurnLatencyMetrics,
    VoiceEvent,
    VoiceEventType,
    VoiceSessionStatus,
)
from app.voice.session import VoiceSessionError, VoiceSessionService


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------

@dataclass
class MockAgentService:
    response: str = "Appointment receptionist response."
    delay_seconds: float = 0.01

    def respond(self, message: str, *, session: object, thread_id: str | None = None):
        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds)
        return SimpleNamespace(
            conversation_id=1,
            thread_id=thread_id or "test-thread",
            response=self.response,
            provider="mock",
            model="mock",
        )


class MockVAD:
    def __init__(self, sequence: list[list[VoiceEventType]] | None = None) -> None:
        self.sequence = list(sequence or [])
        self.call_count = 0

    def reset(self) -> None:
        self.call_count = 0

    def accept_audio(self, frame: AudioFrame) -> list[VoiceEventType]:
        if self.call_count < len(self.sequence):
            events = self.sequence[self.call_count]
            self.call_count += 1
            return events
        return []


class MockSTT:
    def __init__(self, transcript: str = "Book consultation on Monday", fail: bool = False) -> None:
        self.transcript = transcript
        self.fail = fail
        self.inference_seconds = 0.05

    def transcribe(self, audio: bytes, *, sample_rate: int) -> SpeechRecognitionResult:
        if self.fail:
            raise RuntimeError("STT transcription engine error")
        time.sleep(0.01)
        return SpeechRecognitionResult(
            text=self.transcript,
            duration_seconds=len(audio) / (sample_rate * 2),
            inference_seconds=self.inference_seconds,
        )

    def close(self) -> None:
        pass


class MockTTS:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def synthesize(
        self,
        text: str,
        *,
        voice_session_id: str,
        generation_id: int,
    ) -> SpeechSynthesisResult:
        if self.fail:
            raise RuntimeError("TTS synthesis engine error")
        time.sleep(0.01)
        pcm = sine_pcm16(duration_seconds=0.04)
        frame = make_audio_frame(pcm.payload, sequence=1)
        return SpeechSynthesisResult(
            frames=[frame],
            sample_rate=16000,
            channels=1,
            duration_seconds=0.04,
            first_audio_seconds=0.02,
            total_seconds=0.04,
        )

    def cancel(self, *, voice_session_id: str, generation_id: int) -> None:
        pass

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Tests 1-9: Diagnostics & Pipeline State
# ---------------------------------------------------------------------------

class TestVoiceDiagnosticsState:

    def test_diagnostic_state_begins_neutral(self) -> None:
        agent = MockAgentService()
        service = VoiceSessionService(agent)
        state = service.create_session()
        assert state.status == VoiceSessionStatus.IDLE
        assert state.latest_latency is None
        assert state.speech_stopped_perf is None

    def test_microphone_track_live_and_ended_in_app_js(self) -> None:
        source = open("static/demo/app.js", encoding="utf-8").read()
        assert 'setDiagnostic("mic", "LIVE", "diag-ready")' in source
        assert 'setDiagnostic("mic", "ENDED", "diag-error")' in source
        assert 'setDiagnostic("mic", "BLOCKED", "diag-blocked")' in source
        assert 'setDiagnostic("mic", "NO TRACK", "diag-error")' in source

    def test_webrtc_connected_event_updates_status(self) -> None:
        source = open("static/demo/app.js", encoding="utf-8").read()
        assert 'setDiagnostic("webrtc", "CONNECTED", "diag-connected")' in source
        assert 'setDiagnostic("webrtc", "CONNECTING", "diag-connecting")' in source

    def test_server_audio_frame_event_distinct_from_connection(self) -> None:
        source = open("static/demo/app.js", encoding="utf-8").read()
        assert 'setDiagnostic("server_audio", "TRACK RECEIVED", "diag-ready")' in source
        assert 'setDiagnostic("server_audio", "RECEIVING", "diag-ready")' in source
        assert 'setDiagnostic("server_audio", String(event.audio_frames_received || "") + " FRAMES", "diag-ready")' in source

    def test_normalized_signal_event_represented_safely(self) -> None:
        source = open("static/demo/app.js", encoding="utf-8").read()
        assert 'setDiagnostic("server_audio", "SIGNAL OK", "diag-ready")' in source
        assert "startMicrophoneSignalMonitor" in source
        assert "stopMicrophoneSignalMonitor" in source

    def test_vad_start_end_state_transitions(self) -> None:
        vad = MockVAD([[VoiceEventType.SPEECH_STARTED], [VoiceEventType.SPEECH_STOPPED]])
        stt = MockSTT("Hello")
        tts = MockTTS()
        service = VoiceSessionService(
            MockAgentService(),
            vad_factory=lambda: vad,
            speech_to_text=stt,
            text_to_speech=tts,
        )
        state = service.create_session()
        service.start_listening(state.voice_session_id)

        pcm = sine_pcm16(duration_seconds=0.02)
        frame1 = make_audio_frame(pcm.payload, sequence=1)
        events1 = service.accept_audio_frame(state.voice_session_id, frame1, session=object())
        assert any(e.type == VoiceEventType.SPEECH_STARTED for e in events1)

        frame2 = make_audio_frame(pcm.payload, sequence=2)
        events2 = service.accept_audio_frame(state.voice_session_id, frame2, session=object())
        assert any(e.type == VoiceEventType.SPEECH_STOPPED for e in events2)
        assert any(e.type == VoiceEventType.TRANSCRIPT_FINAL for e in events2)

    def test_stt_ready_only_after_final_transcript(self) -> None:
        source = open("static/demo/app.js", encoding="utf-8").read()
        assert 'setDiagnostic("stt", "TRANSCRIBING", "diag-transcribing")' in source
        assert 'setDiagnostic("stt", "READY", "diag-ready")' in source

    def test_agent_response_ready_event(self) -> None:
        source = open("static/demo/app.js", encoding="utf-8").read()
        assert 'setDiagnostic("agent", "THINKING", "diag-thinking")' in source
        assert 'setDiagnostic("agent", "RESPONDED", "diag-responded")' in source

    def test_tts_first_audio_event(self) -> None:
        source = open("static/demo/app.js", encoding="utf-8").read()
        assert 'setDiagnostic("audio_out", "PLAYING", "diag-playing")' in source
        assert 'setDiagnostic("audio_out", "READY", "diag-ready")' in source


# ---------------------------------------------------------------------------
# Tests 10-14: Per-Turn Latency Telemetry
# ---------------------------------------------------------------------------

class TestLatencyTelemetry:

    def test_full_turn_latency_metrics_calculated(self) -> None:
        vad = MockVAD([[VoiceEventType.SPEECH_STARTED], [VoiceEventType.SPEECH_STOPPED]])
        stt = MockSTT("I would like to book an appointment")
        tts = MockTTS()
        agent = MockAgentService(delay_seconds=0.01)
        service = VoiceSessionService(
            agent,
            vad_factory=lambda: vad,
            speech_to_text=stt,
            text_to_speech=tts,
        )
        state = service.create_session()
        service.start_listening(state.voice_session_id)

        pcm = sine_pcm16(duration_seconds=0.02)
        frame1 = make_audio_frame(pcm.payload, sequence=1)
        service.accept_audio_frame(state.voice_session_id, frame1, session=object())
        frame2 = make_audio_frame(pcm.payload, sequence=2)
        events = service.accept_audio_frame(state.voice_session_id, frame2, session=object())

        audio_done = next(e for e in events if e.type == VoiceEventType.RESPONSE_AUDIO_DONE)
        telemetry = next(e for e in events if e.type == VoiceEventType.TELEMETRY)

        assert state.latest_latency is not None
        metrics = state.latest_latency

        assert metrics.speech_end_to_transcript_ms is not None
        assert metrics.speech_end_to_transcript_ms > 0

        assert metrics.transcript_to_agent_response_ms is not None
        assert metrics.transcript_to_agent_response_ms > 0

        assert metrics.agent_response_to_first_audio_ms is not None
        assert metrics.agent_response_to_first_audio_ms > 0

        assert metrics.speech_end_to_first_audio_ms is not None
        assert metrics.speech_end_to_first_audio_ms >= (
            metrics.speech_end_to_transcript_ms + metrics.transcript_to_agent_response_ms
        )

        assert audio_done.payload is not None
        assert "latency" in audio_done.payload
        assert telemetry.payload == metrics.as_dict()

    def test_missing_stage_does_not_invent_latency(self) -> None:
        agent = MockAgentService()
        service = VoiceSessionService(agent, text_to_speech=MockTTS())
        state = service.create_session()

        events = service.accept_final_transcript(
            state.voice_session_id,
            "Direct text message",
            session=object(),
        )
        audio_events = service.synthesize_response_audio(
            state.voice_session_id,
            "Response text",
            generation_id=1,
        )

        assert state.latest_latency is not None
        assert state.latest_latency.speech_end_to_transcript_ms is None
        assert state.latest_latency.speech_end_to_first_audio_ms is None
        assert state.latest_latency.agent_response_to_first_audio_ms is not None


# ---------------------------------------------------------------------------
# Tests 15-20: Web Call Session Resilience
# ---------------------------------------------------------------------------

class TestWebCallSessionResilience:

    def test_duplicate_start_guard_in_app_js(self) -> None:
        source = open("static/demo/app.js", encoding="utf-8").read()
        assert "if (realtimeStartInProgress || realtimeActive) return true;" in source
        assert "if (realtimeActive || realtimeStartInProgress) {" in source

    def test_stop_performs_cleanup_and_resets_state(self) -> None:
        source = open("static/demo/app.js", encoding="utf-8").read()
        assert "function stopRealtimeWebCall" in source
        assert "realtimeStartInProgress = false;" in source
        assert "realtimeActive = false;" in source
        assert "stopMicrophoneSignalMonitor();" in source
        assert "stopRealtimePlaybackForGeneration();" in source
        assert "resetDiagnostics();" in source

    def test_connection_failure_handling(self) -> None:
        source = open("static/demo/app.js", encoding="utf-8").read()
        assert 'setDiagnostic("webrtc", "ICE FAILED", "diag-error")' in source
        assert 'setDiagnostic("webrtc", "OFFER FAILED", "diag-error")' in source
        assert '["failed", "closed", "disconnected"].includes(realtimePeerConnection.connectionState)' in source

    def test_microphone_permission_and_no_track_failure(self) -> None:
        source = open("static/demo/app.js", encoding="utf-8").read()
        assert 'err.name === "NotAllowedError" || err.name === "PermissionDeniedError"' in source
        assert 'setDiagnostic("mic", "BLOCKED", "diag-blocked")' in source
        assert 'setDiagnostic("mic", "NO TRACK", "diag-error")' in source

    def test_stt_failure_remains_recoverable(self) -> None:
        vad = MockVAD([[VoiceEventType.SPEECH_STOPPED]])
        stt = MockSTT(fail=True)
        service = VoiceSessionService(
            MockAgentService(),
            vad_factory=lambda: vad,
            speech_to_text=stt,
        )
        state = service.create_session()
        service.start_listening(state.voice_session_id)

        pcm = sine_pcm16(duration_seconds=0.02)
        frame = make_audio_frame(pcm.payload, sequence=1)
        events = service.accept_audio_frame(state.voice_session_id, frame, session=object())

        assert any(e.type == VoiceEventType.SESSION_ERROR for e in events)
        assert state.status == VoiceSessionStatus.LISTENING

    def test_tts_failure_remains_recoverable(self) -> None:
        vad = MockVAD([[VoiceEventType.SPEECH_STOPPED]])
        stt = MockSTT("Hello")
        tts = MockTTS(fail=True)
        service = VoiceSessionService(
            MockAgentService(),
            vad_factory=lambda: vad,
            speech_to_text=stt,
            text_to_speech=tts,
        )
        state = service.create_session()
        service.start_listening(state.voice_session_id)

        pcm = sine_pcm16(duration_seconds=0.02)
        frame = make_audio_frame(pcm.payload, sequence=1)
        events = service.accept_audio_frame(state.voice_session_id, frame, session=object())

        assert any(e.type == VoiceEventType.RESPONSE_TEXT_DONE for e in events)
        assert any(e.type == VoiceEventType.SESSION_ERROR for e in events)
