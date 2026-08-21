"""Web Call V2 tests: Moonshine STT, Kokoro TTS, adaptive turn-taking, and provider fallback.

These tests never load real Moonshine/Kokoro model weights or hit the network
(matching this repo's existing convention for faster-whisper/PocketTTS
tests) - they exercise the adapters' pure logic (config, chunking, sample
rate propagation, cancellation) and use small hand-rolled fakes for the
`SpeechToTextAdapter`/`TextToSpeechAdapter` Protocols to drive the shared
`VoiceSessionService` pipeline end-to-end.
"""

from dataclasses import dataclass
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.agent.checkpoint import CheckpointResource
from app.core.config import Settings
from app.main import create_app
from app.voice.audio import (
    VOICE_SAMPLE_RATE,
    float32_to_pcm16_bytes,
    make_audio_frame,
    silence_pcm16,
    sine_pcm16,
)
from app.voice.contracts import (
    AudioFrame,
    SpeechRecognitionResult,
    SpeechSynthesisResult,
    VoiceEventType,
    VoiceSessionStatus,
)
from app.voice.provider_registry import (
    FallbackSpeechToText,
    FallbackTextToSpeech,
    create_legacy_speech_to_text_adapter,
    create_legacy_text_to_speech_adapter,
    create_speech_to_text_adapter,
    create_text_to_speech_adapter,
)
from app.voice.providers import (
    FasterWhisperSpeechToText,
    KokoroConfig,
    KokoroTextToSpeech,
    MoonshineConfig,
    MoonshineSpeechToText,
    PocketTextToSpeech,
    split_into_speech_segments,
)
from app.voice.session import VoiceSessionService
from app.voice.turn_taking import (
    TurnPolicy,
    resolve_turn_policy,
    silence_duration_ms_for_policy,
)
from app.voice.webrtc import WebRTCOutputAudioTrack


# ── Fakes (matching the hand-rolled Protocol-fake convention used across tests/) ──


@dataclass
class RecordingAgentService:
    response: str = "Sure, I can help you book that appointment."

    def __post_init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def respond(self, message: str, *, session: object, thread_id: str | None = None):
        self.calls.append({"message": message, "session": session, "thread_id": thread_id})
        return SimpleNamespace(
            conversation_id=1,
            thread_id=thread_id or "thread-from-agent",
            response=self.response,
            provider="test",
            model="deterministic",
        )


class ScriptedVad:
    """Fires SPEECH_STARTED on the first frame, SPEECH_STOPPED on the second."""

    def __init__(self) -> None:
        self.calls = 0
        self.turn_policy_calls: list[TurnPolicy] = []

    def reset(self) -> None:
        self.calls = 0

    def set_turn_policy(self, policy: TurnPolicy) -> None:
        self.turn_policy_calls.append(policy)

    def accept_audio(self, frame: AudioFrame) -> list[VoiceEventType]:
        self.calls += 1
        if self.calls == 1:
            return [VoiceEventType.SPEECH_STARTED]
        if self.calls == 2:
            return [VoiceEventType.SPEECH_STOPPED]
        return []


class CyclingVad:
    """Alternates SPEECH_STARTED / SPEECH_STOPPED for repeated sequential turns."""

    def __init__(self) -> None:
        self.calls = 0

    def reset(self) -> None:
        self.calls = 0

    def accept_audio(self, frame: AudioFrame) -> list[VoiceEventType]:
        self.calls += 1
        if self.calls % 2 == 1:
            return [VoiceEventType.SPEECH_STARTED]
        return [VoiceEventType.SPEECH_STOPPED]


class RecordingSttWithPartial:
    def __init__(self, final_text: str = "I want to book an appointment") -> None:
        self.final_text = final_text
        self.partial_calls: list[int] = []
        self.final_calls: list[bytes] = []

    def transcribe(self, audio: bytes, *, sample_rate: int) -> SpeechRecognitionResult:
        self.final_calls.append(audio)
        return SpeechRecognitionResult(
            text=self.final_text,
            duration_seconds=len(audio) / 2 / sample_rate,
            inference_seconds=0.001,
        )

    def transcribe_partial(self, audio: bytes, *, sample_rate: int) -> str:
        self.partial_calls.append(len(audio))
        return "I want to" if audio else ""

    def close(self) -> None:
        pass


class RecordingTts:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.cancelled: list[tuple[str, int]] = []

    def synthesize(
        self, text: str, *, voice_session_id: str, generation_id: int
    ) -> SpeechSynthesisResult:
        self.calls.append(text)
        return SpeechSynthesisResult(
            frames=[make_audio_frame(sine_pcm16(duration_seconds=0.05).payload, sequence=1)],
            sample_rate=VOICE_SAMPLE_RATE,
            channels=1,
            duration_seconds=0.05,
        )

    def cancel(self, *, voice_session_id: str, generation_id: int) -> None:
        self.cancelled.append((voice_session_id, generation_id))


class FakeKokoroModel:
    def __init__(self, sample_rate: int = 24000) -> None:
        self.sample_rate = sample_rate
        self.calls: list[str] = []

    def create(self, text: str, *, voice: str, speed: float, lang: str):
        self.calls.append(text)
        sample_count = int(self.sample_rate * 0.05)
        samples = 0.1 * np.ones(sample_count, dtype=np.float32)
        return samples, self.sample_rate


# ── Moonshine STT ──────────────────────────────────────────────────────────


def test_moonshine_config_uses_closest_available_streaming_model() -> None:
    stt = MoonshineSpeechToText()
    assert isinstance(stt.config, MoonshineConfig)
    assert stt.config.model_name == "moonshine/base"


def test_moonshine_transcribe_rejects_non_16khz_audio() -> None:
    stt = MoonshineSpeechToText()
    with pytest.raises(ValueError):
        stt.transcribe(b"\x00\x00", sample_rate=8000)


def test_moonshine_transcribe_empty_audio_short_circuits_without_model_load() -> None:
    stt = MoonshineSpeechToText()
    result = stt.transcribe(b"", sample_rate=VOICE_SAMPLE_RATE)
    assert result.text == ""
    assert result.duration_seconds == 0.0


def test_moonshine_partial_ignores_audio_below_minimum_window() -> None:
    stt = MoonshineSpeechToText()
    too_short = silence_pcm16(duration_seconds=0.05).payload
    assert stt.transcribe_partial(too_short, sample_rate=VOICE_SAMPLE_RATE) == ""


def test_moonshine_partial_rejects_wrong_sample_rate_safely() -> None:
    stt = MoonshineSpeechToText()
    assert stt.transcribe_partial(b"\x00\x00" * 4000, sample_rate=8000) == ""


def test_moonshine_model_cache_is_shared_across_instances() -> None:
    stt1 = MoonshineSpeechToText()
    stt2 = MoonshineSpeechToText()
    assert stt1.model_key == stt2.model_key
    assert MoonshineSpeechToText._model_cache is stt2.__class__._model_cache


# ── Partial + committed transcript flow through VoiceSessionService ────────


def test_partial_transcript_emitted_while_listening_without_invoking_agent() -> None:
    agent = RecordingAgentService()
    stt = RecordingSttWithPartial()
    service = VoiceSessionService(
        agent, vad_factory=ScriptedVad, speech_to_text=stt, text_to_speech=RecordingTts()
    )
    state = service.create_session(thread_id="t1")

    frame = make_audio_frame(sine_pcm16(duration_seconds=1.0).payload, sequence=1)
    events = service.accept_audio_frame(state.voice_session_id, frame, session="s")

    partials = [event for event in events if event.type == VoiceEventType.TRANSCRIPT_PARTIAL]
    assert len(partials) == 1
    assert partials[0].payload["text"] == "I want to"
    assert agent.calls == []


def test_partial_transcript_does_not_repeat_identical_text() -> None:
    agent = RecordingAgentService()
    stt = RecordingSttWithPartial()
    service = VoiceSessionService(
        agent, vad_factory=ScriptedVad, speech_to_text=stt, text_to_speech=RecordingTts()
    )
    state = service.create_session()
    frame = make_audio_frame(sine_pcm16(duration_seconds=1.0).payload, sequence=1)
    events = service.accept_audio_frame(state.voice_session_id, frame, session="s")
    assert len([e for e in events if e.type == VoiceEventType.TRANSCRIPT_PARTIAL]) == 1
    # Same buffer content again (no new frame accepted since status flipped) -> no duplicate partial.
    assert stt.partial_calls == [len(frame.payload)]


def test_committed_transcript_invokes_agent_exactly_once() -> None:
    agent = RecordingAgentService()
    stt = RecordingSttWithPartial()
    service = VoiceSessionService(
        agent, vad_factory=ScriptedVad, speech_to_text=stt, text_to_speech=RecordingTts()
    )
    state = service.create_session()
    frame1 = make_audio_frame(sine_pcm16(duration_seconds=1.0).payload, sequence=1)
    frame2 = make_audio_frame(sine_pcm16(duration_seconds=1.0).payload, sequence=2)

    service.accept_audio_frame(state.voice_session_id, frame1, session="s")
    events = service.accept_audio_frame(state.voice_session_id, frame2, session="s")

    committed = [e for e in events if e.type == VoiceEventType.TRANSCRIPT_FINAL]
    assert len(committed) == 1
    assert len(agent.calls) == 1
    assert agent.calls[0]["message"] == stt.final_text


def test_empty_transcript_is_ignored_and_returns_to_listening() -> None:
    class EmptyStt:
        def transcribe(self, audio: bytes, *, sample_rate: int) -> SpeechRecognitionResult:
            return SpeechRecognitionResult(text="   ", duration_seconds=0.1, inference_seconds=0.001)

        def close(self) -> None:
            pass

    agent = RecordingAgentService()
    service = VoiceSessionService(
        agent, vad_factory=ScriptedVad, speech_to_text=EmptyStt(), text_to_speech=RecordingTts()
    )
    state = service.create_session()
    frame1 = make_audio_frame(sine_pcm16(duration_seconds=0.1).payload, sequence=1)
    frame2 = make_audio_frame(sine_pcm16(duration_seconds=0.1).payload, sequence=2)

    service.accept_audio_frame(state.voice_session_id, frame1, session="s")
    events = service.accept_audio_frame(state.voice_session_id, frame2, session="s")

    assert agent.calls == []
    assert all(event.type != VoiceEventType.TRANSCRIPT_FINAL for event in events)
    assert state.status == VoiceSessionStatus.LISTENING


def test_multiple_sequential_turns_each_invoke_agent_exactly_once() -> None:
    # A response sharing no words with the canned user transcript, so the
    # second turn (which this synchronous test fires immediately after the
    # first, with no real elapsed time) is never mistaken for a self-echo
    # of the assistant's own reply during the AEC warmup window - this test
    # is about CyclingVad turn-counting, not self-echo behavior.
    agent = RecordingAgentService(response="Certainly, one moment please.")
    stt = RecordingSttWithPartial()
    service = VoiceSessionService(
        agent, vad_factory=CyclingVad, speech_to_text=stt, text_to_speech=RecordingTts()
    )
    state = service.create_session()

    for index in range(4):  # two full start/stop turns
        frame = make_audio_frame(sine_pcm16(duration_seconds=1.0).payload, sequence=index)
        service.accept_audio_frame(state.voice_session_id, frame, session="s")

    assert len(agent.calls) == 2


# ── STT/TTS runtime fallback ─────────────────────────────────────────────


def test_stt_fallback_activates_and_stays_sticky_when_primary_fails() -> None:
    class BrokenStt:
        def transcribe(self, audio: bytes, *, sample_rate: int) -> SpeechRecognitionResult:
            raise RuntimeError("model load failed")

        def close(self) -> None:
            pass

    working = RecordingSttWithPartial(final_text="fallback text")
    wrapper = FallbackSpeechToText(
        primary_name="moonshine", primary=BrokenStt(), fallback_name="faster_whisper", fallback=working
    )

    result = wrapper.transcribe(b"\x00\x00", sample_rate=VOICE_SAMPLE_RATE)
    assert result.text == "fallback text"
    assert wrapper.active_provider_name == "faster_whisper"
    status = wrapper.status()
    assert status["degraded"] is True
    assert status["last_failure"]

    # Sticky: a second call must not retry the already-broken primary.
    wrapper.transcribe(b"\x00\x00", sample_rate=VOICE_SAMPLE_RATE)
    assert working.final_calls  # fallback served both calls


def test_stt_raises_truthfully_when_primary_fails_and_no_fallback_configured() -> None:
    class BrokenStt:
        def transcribe(self, audio: bytes, *, sample_rate: int) -> SpeechRecognitionResult:
            raise RuntimeError("boom")

        def close(self) -> None:
            pass

    wrapper = FallbackSpeechToText(primary_name="moonshine", primary=BrokenStt())
    with pytest.raises(RuntimeError):
        wrapper.transcribe(b"\x00\x00", sample_rate=VOICE_SAMPLE_RATE)


def test_tts_fallback_activates_when_primary_fails() -> None:
    class BrokenTts:
        def synthesize(self, text: str, *, voice_session_id: str, generation_id: int):
            raise RuntimeError("kokoro failed")

        def cancel(self, *, voice_session_id: str, generation_id: int) -> None:
            pass

    working = RecordingTts()
    wrapper = FallbackTextToSpeech(
        primary_name="kokoro", primary=BrokenTts(), fallback_name="pocket_tts", fallback=working
    )

    result = wrapper.synthesize("hello", voice_session_id="v1", generation_id=1)
    assert result.frames
    assert wrapper.active_provider_name == "pocket_tts"
    assert wrapper.status()["degraded"] is True


def test_tts_cancel_is_applied_to_both_providers() -> None:
    class Tracker:
        def __init__(self) -> None:
            self.cancelled: list[tuple[str, int]] = []

        def cancel(self, *, voice_session_id: str, generation_id: int) -> None:
            self.cancelled.append((voice_session_id, generation_id))

        def synthesize(self, text: str, *, voice_session_id: str, generation_id: int):
            raise RuntimeError("unused")

    primary, fallback = Tracker(), Tracker()
    wrapper = FallbackTextToSpeech(
        primary_name="kokoro", primary=primary, fallback_name="pocket_tts", fallback=fallback
    )
    wrapper.cancel(voice_session_id="v1", generation_id=2)
    assert primary.cancelled == [("v1", 2)]
    assert fallback.cancelled == [("v1", 2)]


def test_create_speech_to_text_adapter_defaults_to_moonshine_primary() -> None:
    settings = Settings(_env_file=None)
    adapter = create_speech_to_text_adapter(settings)
    assert isinstance(adapter, FallbackSpeechToText)
    assert adapter._primary_name == "moonshine"
    assert adapter._fallback_name == "faster_whisper"


def test_create_speech_to_text_adapter_skips_fallback_when_equal_to_primary() -> None:
    settings = Settings(
        _env_file=None, stt_primary_provider="faster_whisper", stt_fallback_provider="faster_whisper"
    )
    adapter = create_speech_to_text_adapter(settings)
    assert adapter._fallback is None


def test_create_text_to_speech_adapter_defaults_to_kokoro_primary() -> None:
    settings = Settings(_env_file=None)
    adapter = create_text_to_speech_adapter(settings)
    assert isinstance(adapter, FallbackTextToSpeech)
    assert adapter._primary_name == "kokoro"
    assert adapter._fallback_name == "pocket_tts"


def test_legacy_provider_factories_are_unmodified_faster_whisper_and_pocket_tts() -> None:
    assert isinstance(create_legacy_speech_to_text_adapter(), FasterWhisperSpeechToText)
    assert isinstance(create_legacy_text_to_speech_adapter(), PocketTextToSpeech)


# ── Kokoro TTS ─────────────────────────────────────────────────────────────


def test_kokoro_synthesize_returns_nonempty_audio_at_reported_sample_rate() -> None:
    tts = KokoroTextToSpeech()
    fake_model = FakeKokoroModel(sample_rate=24000)
    tts._load = lambda: fake_model  # type: ignore[method-assign]

    result = tts.synthesize(
        "Hello there. How can I help you today?", voice_session_id="v1", generation_id=1
    )

    assert result.frames
    assert result.sample_rate == 24000
    assert all(frame.format.sample_rate == 24000 for frame in result.frames)
    assert result.duration_seconds > 0


def test_kokoro_frame_chunking_respects_configured_frame_ms() -> None:
    tts = KokoroTextToSpeech(config=KokoroConfig(frame_ms=20))
    fake_model = FakeKokoroModel(sample_rate=24000)
    tts._load = lambda: fake_model  # type: ignore[method-assign]

    result = tts.synthesize("Short reply here today.", voice_session_id="v1", generation_id=1)

    expected_chunk_samples = int(24000 * 20 / 1000)
    for frame in result.frames:
        sample_count = len(frame.payload) // 2
        assert sample_count <= expected_chunk_samples


def test_kokoro_pcm16_conversion_is_correct_byte_length() -> None:
    samples = np.array([0.5, -0.5, 0.25], dtype=np.float32)
    pcm = float32_to_pcm16_bytes(samples)
    assert len(pcm) == 6


def test_kokoro_cancelled_generation_returns_empty_and_skips_synthesis() -> None:
    tts = KokoroTextToSpeech()
    fake_model = FakeKokoroModel()
    tts._load = lambda: fake_model  # type: ignore[method-assign]
    tts.cancel(voice_session_id="v1", generation_id=1)

    result = tts.synthesize("Anything at all.", voice_session_id="v1", generation_id=1)

    assert result.frames == []
    assert fake_model.calls == []


def test_kokoro_model_singleton_reused_across_instances(monkeypatch: pytest.MonkeyPatch) -> None:
    KokoroTextToSpeech._model = None
    KokoroTextToSpeech._model_key = None
    fake_model = FakeKokoroModel()
    construction_calls: list[tuple[str, str]] = []

    def fake_kokoro_ctor(model_path: str, voices_path: str):
        construction_calls.append((model_path, voices_path))
        return fake_model

    monkeypatch.setattr("app.voice.providers.KokoroTextToSpeech._ensure_model_files", lambda self: None)
    import kokoro_onnx

    monkeypatch.setattr(kokoro_onnx, "Kokoro", fake_kokoro_ctor)

    tts1 = KokoroTextToSpeech()
    tts2 = KokoroTextToSpeech()
    assert tts1._load() is tts2._load()
    assert len(construction_calls) == 1


def test_kokoro_default_speed_is_realtime_1x() -> None:
    assert KokoroConfig().speed == 1.0


def test_kokoro_model_files_cached_under_project_cache_root() -> None:
    config = KokoroConfig()
    assert config.model_path.name == "kokoro-v1.0.onnx"
    assert config.voices_path.name == "voices-v1.0.bin"


def test_split_into_speech_segments_merges_short_fragments() -> None:
    segments = split_into_speech_segments("Hi. I can help. What is your name?")
    assert segments
    assert all(len(segment) >= 5 for segment in segments)


def test_split_into_speech_segments_empty_text_returns_no_segments() -> None:
    assert split_into_speech_segments("   ") == []


def test_webrtc_output_track_uses_kokoro_sample_rate_for_pts_and_time_base() -> None:
    track = WebRTCOutputAudioTrack()
    samples = np.zeros(480, dtype=np.float32)  # 20ms @ 24kHz

    first = track._to_av_frame_samples(samples, 24000)
    second = track._to_av_frame_samples(samples, 24000)

    assert first.sample_rate == 24000
    assert first.time_base == Fraction(1, 24000)
    assert first.pts == 0
    assert second.pts == 480


# ── Adaptive turn-taking ─────────────────────────────────────────────────


def test_resolve_turn_policy_defaults_to_eager_without_prior_text() -> None:
    assert resolve_turn_policy(None) == TurnPolicy.EAGER


def test_resolve_turn_policy_eager_for_ordinary_question() -> None:
    assert resolve_turn_policy("What service would you like to book today?") == TurnPolicy.EAGER


def test_resolve_turn_policy_patient_for_phone_number_prompt() -> None:
    assert resolve_turn_policy("Could I get your phone number please?") == TurnPolicy.PATIENT


def test_resolve_turn_policy_patient_for_name_prompt() -> None:
    assert resolve_turn_policy("Can you tell me your full name?") == TurnPolicy.PATIENT


def test_resolve_turn_policy_patient_for_date_and_reference_prompts() -> None:
    assert resolve_turn_policy("What date and time works best for you?") == TurnPolicy.PATIENT
    assert resolve_turn_policy("What is your booking reference?") == TurnPolicy.PATIENT


def test_silence_thresholds_never_approach_accidental_multi_second_buffer() -> None:
    # EAGER raised from 500ms to 700ms: real human evidence showed a single
    # sentence with a natural mid-clause pause ("Hello ... I would like to
    # book an appointment") being split into two separate committed turns.
    assert silence_duration_ms_for_policy(TurnPolicy.EAGER) == 700
    assert silence_duration_ms_for_policy(TurnPolicy.PATIENT) == 1100
    assert silence_duration_ms_for_policy(TurnPolicy.PATIENT) < 2000


def test_vad_receives_patient_turn_policy_after_assistant_asks_for_phone_number() -> None:
    agent = RecordingAgentService(response="Could I get your phone number please?")
    stt = RecordingSttWithPartial()
    service = VoiceSessionService(
        agent, vad_factory=ScriptedVad, speech_to_text=stt, text_to_speech=RecordingTts()
    )
    state = service.create_session()
    vad: ScriptedVad = state.vad  # type: ignore[assignment]

    # 1.0s per frame: long enough that the captured utterance duration
    # stays plausible for the canned "I want to book an appointment"
    # transcript under the turn-quality gate's speaking-rate sanity check -
    # this fake VAD/STT pair models turn-policy wiring, not real audio
    # timing.
    frame1 = make_audio_frame(sine_pcm16(duration_seconds=1.0).payload, sequence=1)
    frame2 = make_audio_frame(sine_pcm16(duration_seconds=1.0).payload, sequence=2)
    service.accept_audio_frame(state.voice_session_id, frame1, session="s")
    service.accept_audio_frame(state.voice_session_id, frame2, session="s")

    assert state.turn_policy == TurnPolicy.PATIENT

    frame3 = make_audio_frame(sine_pcm16(duration_seconds=1.0).payload, sequence=3)
    service.accept_audio_frame(state.voice_session_id, frame3, session="s")
    assert TurnPolicy.PATIENT in vad.turn_policy_calls


# ── Shared chat/voice conversation invariant ────────────────────────────


def test_voice_turn_and_typed_chat_share_the_same_thread_id() -> None:
    agent = RecordingAgentService()
    stt = RecordingSttWithPartial()
    service = VoiceSessionService(
        agent, vad_factory=ScriptedVad, speech_to_text=stt, text_to_speech=RecordingTts()
    )
    state = service.create_session(thread_id="shared-thread-1")

    frame1 = make_audio_frame(sine_pcm16(duration_seconds=1.0).payload, sequence=1)
    frame2 = make_audio_frame(sine_pcm16(duration_seconds=1.0).payload, sequence=2)
    service.accept_audio_frame(state.voice_session_id, frame1, session="s")
    service.accept_audio_frame(state.voice_session_id, frame2, session="s")

    # Typed chat re-uses the exact same agent + thread_id.
    agent.respond("What time works for you?", session="s", thread_id=state.thread_id)

    assert agent.calls[0]["thread_id"] == "shared-thread-1"
    assert agent.calls[1]["thread_id"] == "shared-thread-1"


# ── Provider status telemetry ────────────────────────────────────────────


def test_voice_session_service_provider_status_reports_active_names_only() -> None:
    agent = RecordingAgentService()
    stt_wrapper = FallbackSpeechToText(primary_name="moonshine", primary=RecordingSttWithPartial())
    tts_wrapper = FallbackTextToSpeech(primary_name="kokoro", primary=RecordingTts())
    service = VoiceSessionService(
        agent, vad_factory=ScriptedVad, speech_to_text=stt_wrapper, text_to_speech=tts_wrapper
    )

    status = service.provider_status()

    assert status["stt"]["active"] == "moonshine"
    assert status["tts"]["active"] == "kokoro"
    serialized = str(status)
    assert ".onnx" not in serialized
    assert "\\" not in serialized  # no filesystem paths leaked


def test_voice_providers_status_endpoint_returns_active_providers() -> None:
    agent = RecordingAgentService()
    stt_wrapper = FallbackSpeechToText(
        primary_name="moonshine",
        primary=RecordingSttWithPartial(),
        fallback_name="faster_whisper",
        fallback=RecordingSttWithPartial(),
    )
    tts_wrapper = FallbackTextToSpeech(
        primary_name="kokoro", primary=RecordingTts(), fallback_name="pocket_tts", fallback=RecordingTts()
    )
    voice_session_service = VoiceSessionService(
        agent, vad_factory=ScriptedVad, speech_to_text=stt_wrapper, text_to_speech=tts_wrapper
    )

    class DummyCheckpointer:
        pass

    class Runtime:
        def __init__(self) -> None:
            self.service = agent
            self.voice_session_service = voice_session_service
            self.checkpoint_resource = CheckpointResource(DummyCheckpointer(), lambda: None)

        def close(self) -> None:
            pass

    app = create_app(Settings(_env_file=None), runtime_factory=lambda _: Runtime())
    with TestClient(app) as client:
        response = client.get("/voice/providers/status")
        assert response.status_code == 200
        data = response.json()
        assert data["stt"]["active"] == "moonshine"
        assert data["tts"]["active"] == "kokoro"
