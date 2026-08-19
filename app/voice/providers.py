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
    ) -> None:
        self.threshold = threshold
        self.min_speech_frames = min_speech_frames
        self.min_silence_frames = min_silence_frames
        self.reset()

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

    def reset(self) -> None:
        self._buffer = bytearray()
        self._speaking = False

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
                self._buffer.clear()
        else:
            if self._speaking:
                self._speaking = False
                events.append(VoiceEventType.SPEECH_STOPPED)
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
