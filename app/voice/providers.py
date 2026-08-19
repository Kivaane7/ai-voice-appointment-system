"""Lazy speech provider adapters for the realtime web-call pipeline."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.voice.audio import (
    VOICE_CHANNELS,
    VOICE_SAMPLE_RATE,
    float32_to_pcm16_bytes,
    pcm16_bytes_to_float32,
    validate_pcm16_mono_16khz,
)
from app.voice.contracts import (
    AudioFormat,
    AudioFrame,
    SpeechRecognitionResult,
    SpeechSynthesisResult,
    VoiceEventType,
)
from app.voice.turn_taking import TurnPolicy, silence_duration_ms_for_policy

DEFAULT_CACHE_ROOT = Path(os.environ.get("TECHORIN_AI_CACHE", r"D:\techorin-ai-cache"))
DEFAULT_HF_CACHE = Path(
    os.environ.get("HF_HUB_CACHE")
    or os.environ.get("HF_HOME", str(DEFAULT_CACHE_ROOT / "huggingface"))
)


@dataclass(frozen=True)
class SileroVadConfig:
    threshold: float = 0.5
    min_speech_duration_ms: int = 250
    min_silence_duration_ms: int = 500
    speech_pad_ms: int = 100


class EnergyVoiceActivityDetector:
    """Deterministic fallback VAD used in tests and degraded development mode."""

    def __init__(
        self,
        *,
        threshold: float = 0.01,
        min_speech_frames: int = 2,
        min_silence_frames: int = 5,
        frame_ms: int = 20,
    ) -> None:
        self.threshold = threshold
        self.min_speech_frames = min_speech_frames
        self.min_silence_frames = min_silence_frames
        self.frame_ms = frame_ms
        self.reset()

    def set_turn_policy(self, policy: TurnPolicy) -> None:
        """Adjust the silence-frame endpointing threshold for the given policy."""

        target_ms = silence_duration_ms_for_policy(policy)
        self.min_silence_frames = max(1, round(target_ms / self.frame_ms))

    def reset(self) -> None:
        self._speaking = False
        self._speech_frames = 0
        self._silence_frames = 0

    def accept_audio(self, frame: AudioFrame) -> list[VoiceEventType]:
        validate_pcm16_mono_16khz(frame)
        samples = pcm16_bytes_to_float32(frame.payload)
        rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
        events: list[VoiceEventType] = []
        if rms >= self.threshold:
            self._speech_frames += 1
            self._silence_frames = 0
            if not self._speaking and self._speech_frames >= self.min_speech_frames:
                self._speaking = True
                events.append(VoiceEventType.SPEECH_STARTED)
        else:
            self._silence_frames += 1
            if self._speaking and self._silence_frames >= self.min_silence_frames:
                self._speaking = False
                self._speech_frames = 0
                events.append(VoiceEventType.SPEECH_STOPPED)
        return events


class SileroVoiceActivityDetector:
    """Silero VAD adapter with isolated per-session buffering/state."""

    def __init__(self, config: SileroVadConfig | None = None) -> None:
        self.config = config or SileroVadConfig()
        self._model = None
        self.reset()

    def set_turn_policy(self, policy: TurnPolicy) -> None:
        """Widen/narrow the trailing-silence endpoint threshold for this policy."""

        from dataclasses import replace

        target_ms = silence_duration_ms_for_policy(policy)
        if self.config.min_silence_duration_ms != target_ms:
            self.config = replace(self.config, min_silence_duration_ms=target_ms)

    def reset(self) -> None:
        self._buffer = bytearray()
        self._speaking = False
        # Silero needs >=0.3s of buffered audio before it can even confirm
        # speech has started, so the SPEECH_STARTED event necessarily fires
        # several frames after the true onset. A caller-side buffer that only
        # starts accumulating once it observes SPEECH_STARTED would silently
        # drop that leading ~0.3s - often the most informative part of a
        # short word ("one", "yes", "slot 1"). This detector's own buffer
        # already holds that audio continuously; snapshot it here right
        # before clearing so session.py can use the full, onset-inclusive
        # utterance instead of its own late-starting accumulation.
        self.last_utterance_audio: bytes = b""

    def accept_audio(self, frame: AudioFrame) -> list[VoiceEventType]:
        validate_pcm16_mono_16khz(frame)
        self._buffer.extend(frame.payload)
        min_window_bytes = int(VOICE_SAMPLE_RATE * 0.3) * 2
        if len(self._buffer) < min_window_bytes:
            return []
        samples = pcm16_bytes_to_float32(bytes(self._buffer))
        total_duration = float(samples.shape[0]) / float(VOICE_SAMPLE_RATE)
        timestamps = self.detect_speech(samples)
        events: list[VoiceEventType] = []
        if timestamps:
            last_speech_end = float(timestamps[-1]["end"])
            trailing_silence = total_duration - last_speech_end
            if not self._speaking:
                self._speaking = True
                events.append(VoiceEventType.SPEECH_STARTED)
            elif self._speaking and trailing_silence >= (self.config.min_silence_duration_ms / 1000.0):
                self._speaking = False
                events.append(VoiceEventType.SPEECH_STOPPED)
                self.last_utterance_audio = bytes(self._buffer)
                self._buffer.clear()
        else:
            if self._speaking:
                self._speaking = False
                events.append(VoiceEventType.SPEECH_STOPPED)
                self.last_utterance_audio = bytes(self._buffer)
                self._buffer.clear()
            elif len(self._buffer) > int(VOICE_SAMPLE_RATE * 1.5) * 2:
                retain_bytes = int(VOICE_SAMPLE_RATE * 0.5) * 2
                del self._buffer[:-retain_bytes]
        return events

    def detect_speech(self, samples: "np.ndarray") -> list[dict[str, float]]:
        """Return Silero timestamps for audio samples."""

        from silero_vad import get_speech_timestamps, load_silero_vad

        if self._model is None:
            self._model = load_silero_vad(onnx=True)
        return get_speech_timestamps(
            samples,
            self._model,
            sampling_rate=VOICE_SAMPLE_RATE,
            threshold=self.config.threshold,
            min_speech_duration_ms=self.config.min_speech_duration_ms,
            min_silence_duration_ms=self.config.min_silence_duration_ms,
            speech_pad_ms=self.config.speech_pad_ms,
            return_seconds=True,
        )


@dataclass(frozen=True)
class FasterWhisperConfig:
    model: str = "small.en"
    device: str = "cpu"
    compute_type: str = "int8"
    cpu_threads: int = max(2, min(4, (os.cpu_count() or 4) // 2))
    download_root: Path = DEFAULT_HF_CACHE


class FasterWhisperSpeechToText:
    """faster-whisper STT adapter using CTranslate2 small.en on CPU INT8."""

    _model_cache: dict[tuple[str, str, str, int, str], object] = {}

    def __init__(self, config: FasterWhisperConfig | None = None) -> None:
        self.config = config or FasterWhisperConfig()

    @property
    def model_key(self) -> tuple[str, str, str, int, str]:
        return (
            self.config.model,
            self.config.device,
            self.config.compute_type,
            self.config.cpu_threads,
            str(self.config.download_root),
        )

    def _model(self):
        key = self.model_key
        if key not in self._model_cache:
            from faster_whisper import WhisperModel

            self.config.download_root.mkdir(parents=True, exist_ok=True)
            self._model_cache[key] = WhisperModel(
                self.config.model,
                device=self.config.device,
                compute_type=self.config.compute_type,
                cpu_threads=self.config.cpu_threads,
                download_root=str(self.config.download_root),
            )
        return self._model_cache[key]

    def transcribe(self, audio: bytes, *, sample_rate: int) -> SpeechRecognitionResult:
        if sample_rate != VOICE_SAMPLE_RATE:
            raise ValueError("FasterWhisperSpeechToText expects 16 kHz PCM16.")
        samples = pcm16_bytes_to_float32(audio)
        duration = samples.shape[0] / float(sample_rate)
        started = time.perf_counter()
        segments, _info = self._model().transcribe(
            samples,
            language="en",
            task="transcribe",
            beam_size=1,
            best_of=1,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        return SpeechRecognitionResult(
            text=text,
            duration_seconds=duration,
            inference_seconds=time.perf_counter() - started,
        )

    def close(self) -> None:
        """Model is process-cached intentionally; no per-session cleanup needed."""


@dataclass(frozen=True)
class PocketTtsConfig:
    voice: str = "alba"
    chunk_ms: int = 80


class PocketTextToSpeech:
    """Pocket TTS adapter using one default built-in voice on CPU."""

    _model = None
    _voice_states: dict[str, dict] = {}

    def __init__(self, config: PocketTtsConfig | None = None) -> None:
        self.config = config or PocketTtsConfig()
        self._cancelled_generations: set[tuple[str, int]] = set()

    def _load(self):
        if self._model is None:
            from pocket_tts import TTSModel

            self.__class__._model = TTSModel.load_model()
            self.__class__._model.eval()
        if self.config.voice not in self._voice_states:
            self._voice_states[self.config.voice] = self._model.get_state_for_audio_prompt(
                self.config.voice
            )
        return self._model, self._voice_states[self.config.voice]

    def _cancelled_key(self, *, voice_session_id: str, generation_id: int) -> tuple[str, int]:
        return (voice_session_id, generation_id)

    def synthesize(
        self,
        text: str,
        *,
        voice_session_id: str,
        generation_id: int,
    ) -> SpeechSynthesisResult:
        cancelled_key = self._cancelled_key(voice_session_id=voice_session_id, generation_id=generation_id)
        if cancelled_key in self._cancelled_generations:
            return SpeechSynthesisResult([], VOICE_SAMPLE_RATE, VOICE_CHANNELS, 0.0)
        started = time.perf_counter()
        model, voice_state = self._load()
        frames: list[AudioFrame] = []
        sample_count = 0
        first_audio_seconds: float | None = None
        for index, audio_tensor in enumerate(
            model.generate_audio_stream(voice_state, text),
            start=1,
        ):
            if first_audio_seconds is None:
                first_audio_seconds = time.perf_counter() - started
            if cancelled_key in self._cancelled_generations:
                return SpeechSynthesisResult([], model.sample_rate, VOICE_CHANNELS, 0.0)
            samples = audio_tensor.detach().cpu().numpy().astype(np.float32)
            sample_count += samples.shape[0]
            frames.append(
                AudioFrame(
                    payload=float32_to_pcm16_bytes(samples),
                    format=AudioFormat(sample_rate=model.sample_rate, channels=VOICE_CHANNELS),
                    sequence=index,
                )
            )
        if cancelled_key in self._cancelled_generations:
            return SpeechSynthesisResult([], model.sample_rate, VOICE_CHANNELS, 0.0)
        return SpeechSynthesisResult(
            frames=frames,
            sample_rate=model.sample_rate,
            channels=VOICE_CHANNELS,
            duration_seconds=sample_count / float(model.sample_rate),
            first_audio_seconds=first_audio_seconds,
            total_seconds=time.perf_counter() - started,
        )

    def cancel(self, *, voice_session_id: str, generation_id: int) -> None:
        cancelled_key = self._cancelled_key(voice_session_id=voice_session_id, generation_id=generation_id)
        self._cancelled_generations.add(cancelled_key)
        # Prune the set to prevent unbounded growth in long-running processes.
        if len(self._cancelled_generations) > 512:
            self._cancelled_generations = set(
                sorted(self._cancelled_generations)[-256:]
            )


DEFAULT_MOONSHINE_CACHE = DEFAULT_HF_CACHE

# Moonshine's published model zoo only ships "tiny" and "base" ONNX checkpoints
# (no "small"); "base" is the closest available match to the requested
# "Moonshine Streaming Small" profile and is used as the default here.
DEFAULT_MOONSHINE_MODEL = "moonshine/base"

_MOONSHINE_MIN_AUDIO_SECONDS = 0.1
_MOONSHINE_MAX_AUDIO_SECONDS = 63.0
_MOONSHINE_PARTIAL_MIN_SAMPLES = int(VOICE_SAMPLE_RATE * 0.2)


@dataclass(frozen=True)
class MoonshineConfig:
    model_name: str = DEFAULT_MOONSHINE_MODEL
    download_root: Path = DEFAULT_MOONSHINE_CACHE


class MoonshineSpeechToText:
    """Moonshine ONNX STT adapter with incremental partial-transcript preview.

    The upstream `useful-moonshine-onnx` package only exposes a batch
    `generate()` call, not a native line-started/line-changed/line-completed
    streaming API. `transcribe()` provides the committed, exactly-once result
    for one finalized utterance (the `SpeechToTextAdapter` contract used at
    VAD SPEECH_STOPPED). `transcribe_partial()` is an additional, provider-
    specific hook (duck-typed, not part of the shared Protocol) that the voice
    session layer calls opportunistically on the still-growing utterance
    buffer to synthesize "line changed" style partial preview text while the
    customer is still speaking; it never triggers the conversation agent.
    """

    _model_cache: dict[tuple[str, str], object] = {}
    _tokenizer_cache: object | None = None

    def __init__(self, config: MoonshineConfig | None = None) -> None:
        self.config = config or MoonshineConfig()

    @property
    def model_key(self) -> tuple[str, str]:
        return (self.config.model_name, str(self.config.download_root))

    def _model(self):
        key = self.model_key
        if key not in self._model_cache:
            from moonshine_onnx import MoonshineOnnxModel

            self.config.download_root.mkdir(parents=True, exist_ok=True)
            previous_cache = os.environ.get("HF_HUB_CACHE")
            os.environ["HF_HUB_CACHE"] = str(self.config.download_root)
            try:
                self._model_cache[key] = MoonshineOnnxModel(model_name=self.config.model_name)
            finally:
                if previous_cache is None:
                    os.environ.pop("HF_HUB_CACHE", None)
                else:
                    os.environ["HF_HUB_CACHE"] = previous_cache
        return self._model_cache[key]

    def _tokenizer(self):
        if MoonshineSpeechToText._tokenizer_cache is None:
            from moonshine_onnx.transcribe import load_tokenizer

            MoonshineSpeechToText._tokenizer_cache = load_tokenizer()
        return MoonshineSpeechToText._tokenizer_cache

    def _decode(self, samples: "np.ndarray") -> str:
        duration = samples.shape[0] / float(VOICE_SAMPLE_RATE)
        if duration < _MOONSHINE_MIN_AUDIO_SECONDS:
            return ""
        capped = samples[: int(_MOONSHINE_MAX_AUDIO_SECONDS * VOICE_SAMPLE_RATE)]
        tokens = self._model().generate(capped[None, ...])
        return self._tokenizer().decode_batch(tokens)[0].strip()

    def transcribe(self, audio: bytes, *, sample_rate: int) -> SpeechRecognitionResult:
        if sample_rate != VOICE_SAMPLE_RATE:
            raise ValueError("MoonshineSpeechToText expects 16 kHz PCM16.")
        samples = pcm16_bytes_to_float32(audio)
        duration = samples.shape[0] / float(sample_rate)
        started = time.perf_counter()
        text = self._decode(samples) if samples.size else ""
        return SpeechRecognitionResult(
            text=text,
            duration_seconds=duration,
            inference_seconds=time.perf_counter() - started,
        )

    def transcribe_partial(self, audio: bytes, *, sample_rate: int) -> str:
        """Best-effort incremental preview text for an in-progress utterance."""

        if sample_rate != VOICE_SAMPLE_RATE or not audio:
            return ""
        samples = pcm16_bytes_to_float32(audio)
        if samples.size < _MOONSHINE_PARTIAL_MIN_SAMPLES:
            return ""
        return self._decode(samples)

    def close(self) -> None:
        """Model is process-cached intentionally; no per-session cleanup needed."""


_SENTENCE_BOUNDARY_PATTERN = None


def split_into_speech_segments(text: str, *, min_chars: int = 12) -> list[str]:
    """Split assistant text at sentence/clause boundaries for low-latency TTS.

    Segments are merged forward so no segment is a tiny/incomplete fragment;
    this lets synthesis start on the first complete segment while later
    segments are still being produced, without ever sending nonsense
    fragments to the TTS engine.
    """

    global _SENTENCE_BOUNDARY_PATTERN
    if _SENTENCE_BOUNDARY_PATTERN is None:
        import re

        _SENTENCE_BOUNDARY_PATTERN = re.compile(r"(?<=[.!?])\s+")

    stripped = text.strip()
    if not stripped:
        return []
    raw_parts = [part.strip() for part in _SENTENCE_BOUNDARY_PATTERN.split(stripped) if part.strip()]
    if not raw_parts:
        return [stripped]

    segments: list[str] = []
    buffer = ""
    for part in raw_parts:
        buffer = f"{buffer} {part}".strip() if buffer else part
        if len(buffer) >= min_chars:
            segments.append(buffer)
            buffer = ""
    if buffer:
        if segments:
            segments[-1] = f"{segments[-1]} {buffer}".strip()
        else:
            segments.append(buffer)
    return segments


DEFAULT_KOKORO_CACHE_DIR = DEFAULT_CACHE_ROOT / "kokoro"
KOKORO_MODEL_RELEASE_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.1/kokoro-v1.0.onnx"
)
KOKORO_VOICES_RELEASE_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.1/voices-v1.0.bin"
)


@dataclass(frozen=True)
class KokoroConfig:
    model_path: Path = DEFAULT_KOKORO_CACHE_DIR / "kokoro-v1.0.onnx"
    voices_path: Path = DEFAULT_KOKORO_CACHE_DIR / "voices-v1.0.bin"
    voice: str = "af_heart"
    lang: str = "en-us"
    speed: float = 1.0
    frame_ms: int = 20
    model_url: str = KOKORO_MODEL_RELEASE_URL
    voices_url: str = KOKORO_VOICES_RELEASE_URL


class KokoroTextToSpeech:
    """Kokoro-82M ONNX TTS adapter using the model's own reported sample rate."""

    _model = None
    _model_key: tuple[str, str] | None = None

    def __init__(self, config: KokoroConfig | None = None) -> None:
        self.config = config or KokoroConfig()
        self._cancelled_generations: set[tuple[str, int]] = set()

    def _ensure_model_files(self) -> None:
        import urllib.request

        self.config.model_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.config.model_path.exists():
            urllib.request.urlretrieve(self.config.model_url, str(self.config.model_path))
        if not self.config.voices_path.exists():
            urllib.request.urlretrieve(self.config.voices_url, str(self.config.voices_path))

    def _load(self):
        key = (str(self.config.model_path), str(self.config.voices_path))
        if KokoroTextToSpeech._model is None or KokoroTextToSpeech._model_key != key:
            from kokoro_onnx import Kokoro

            self._ensure_model_files()
            KokoroTextToSpeech._model = Kokoro(
                str(self.config.model_path), str(self.config.voices_path)
            )
            KokoroTextToSpeech._model_key = key
        return KokoroTextToSpeech._model

    def _cancelled_key(self, *, voice_session_id: str, generation_id: int) -> tuple[str, int]:
        return (voice_session_id, generation_id)

    def synthesize(
        self,
        text: str,
        *,
        voice_session_id: str,
        generation_id: int,
    ) -> SpeechSynthesisResult:
        cancelled_key = self._cancelled_key(voice_session_id=voice_session_id, generation_id=generation_id)
        if cancelled_key in self._cancelled_generations:
            return SpeechSynthesisResult([], VOICE_SAMPLE_RATE, VOICE_CHANNELS, 0.0)

        segments = split_into_speech_segments(text)
        if not segments:
            return SpeechSynthesisResult([], VOICE_SAMPLE_RATE, VOICE_CHANNELS, 0.0)

        started = time.perf_counter()
        model = self._load()
        frames: list[AudioFrame] = []
        sample_count = 0
        first_audio_seconds: float | None = None
        sequence = 0
        sample_rate = VOICE_SAMPLE_RATE

        for segment in segments:
            if cancelled_key in self._cancelled_generations:
                return SpeechSynthesisResult([], sample_rate, VOICE_CHANNELS, 0.0)
            samples, sample_rate = model.create(
                segment,
                voice=self.config.voice,
                speed=self.config.speed,
                lang=self.config.lang,
            )
            chunk_samples = max(1, int(sample_rate * self.config.frame_ms / 1000))
            for offset in range(0, samples.shape[0], chunk_samples):
                if cancelled_key in self._cancelled_generations:
                    return SpeechSynthesisResult([], sample_rate, VOICE_CHANNELS, 0.0)
                chunk = samples[offset : offset + chunk_samples]
                if chunk.size == 0:
                    continue
                if first_audio_seconds is None:
                    first_audio_seconds = time.perf_counter() - started
                sequence += 1
                sample_count += chunk.shape[0]
                frames.append(
                    AudioFrame(
                        payload=float32_to_pcm16_bytes(chunk),
                        format=AudioFormat(sample_rate=sample_rate, channels=VOICE_CHANNELS),
                        sequence=sequence,
                    )
                )

        if cancelled_key in self._cancelled_generations:
            return SpeechSynthesisResult([], sample_rate, VOICE_CHANNELS, 0.0)
        return SpeechSynthesisResult(
            frames=frames,
            sample_rate=sample_rate,
            channels=VOICE_CHANNELS,
            duration_seconds=sample_count / float(sample_rate),
            first_audio_seconds=first_audio_seconds,
            total_seconds=time.perf_counter() - started,
        )

    def cancel(self, *, voice_session_id: str, generation_id: int) -> None:
        cancelled_key = self._cancelled_key(voice_session_id=voice_session_id, generation_id=generation_id)
        self._cancelled_generations.add(cancelled_key)
        if len(self._cancelled_generations) > 512:
            self._cancelled_generations = set(
                sorted(self._cancelled_generations)[-256:]
            )
