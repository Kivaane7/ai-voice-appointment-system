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


_VAD_MAX_UTTERANCE_SECONDS = 12.0
# A real browser mic (room tone, fan noise, echo-cancellation artifacts) can
# emit low-level sound often enough that Silero's own internal merging (any
# gap under min_silence_duration_ms gets bridged into one continuous speech
# segment) keeps pushing the detected speech end forward indefinitely, so
# trailing_silence below never crosses the endpointing threshold. The
# synthetic Kokoro-generated + digital-silence audio used in
# tests/test_web_call_v2_live_integration.py has no such noise floor, so this
# never reproduces there - only against a real microphone. This ceiling is a
# conservative last-resort forced endpoint so a turn always completes even
# when noise prevents natural silence detection; it does not shorten normal
# trailing-silence endpointing for a real pause.


class SileroVoiceActivityDetector:
    """Stateful STREAMING Silero VAD using the official VADIterator API.

    The previous implementation re-ran batch get_speech_timestamps() over
    an ever-growing buffer on every incoming frame - the wrong abstraction
    for a live microphone: any transient noise anywhere in the buffer could
    push the detected "last speech end" forward indefinitely, so real
    trailing silence never registered (noise-bridging / stuck "speaking").
    VADIterator is Silero's own documented real-time streaming API: it
    consumes fixed 512-sample (32ms @ 16kHz) chunks and carries the model's
    recurrent state across calls, exactly like a live ASR/VAD pipeline is
    meant to run - no batch re-scanning, no manually reimplemented VAD math.
    """

    # Silero's v5 streaming models require EXACTLY this many samples per
    # call at 16kHz (256 at 8kHz) - not a tunable, a hard model contract.
    _CHUNK_SAMPLES = 512
    _CHUNK_BYTES = _CHUNK_SAMPLES * 2
    # Bound the idle (never-triggered) raw-audio buffer so it can't grow
    # unboundedly during long silence - unrelated to endpointing, purely a
    # memory cap mirroring the previous implementation's same safeguard.
    _MAX_IDLE_BUFFER_SECONDS = 2.0

    def __init__(self, config: SileroVadConfig | None = None) -> None:
        self.config = config or SileroVadConfig()
        self._raw_model = None
        self._iterator = None
        self.reset()

    def set_turn_policy(self, policy: TurnPolicy) -> None:
        """Widen/narrow the trailing-silence endpoint threshold for this policy."""

        from dataclasses import replace

        target_ms = silence_duration_ms_for_policy(policy)
        if self.config.min_silence_duration_ms != target_ms:
            self.config = replace(self.config, min_silence_duration_ms=target_ms)
            if self._iterator is not None:
                self._iterator.min_silence_samples = (
                    VOICE_SAMPLE_RATE * target_ms / 1000
                )

    def reset(self) -> None:
        self._pending_bytes = bytearray()  # sub-chunk remainder (<512 samples)
        self._stream_bytes = bytearray()  # raw onset-inclusive audio, offset-tracked
        self._buffer_offset_samples = 0  # absolute sample index of stream_bytes[0]
        self._speaking = False
        self._speech_start_sample: int | None = None
        self._speaking_since: float | None = None
        # Snapshotted here right before the next utterance starts
        # overwriting it, so session.py can use the full, onset-inclusive
        # utterance instead of its own late-starting accumulation.
        self.last_utterance_audio: bytes = b""
        if self._iterator is not None:
            self._iterator.reset_states()

    def _ensure_iterator(self):
        if self._iterator is None:
            from silero_vad import VADIterator, load_silero_vad

            if self._raw_model is None:
                self._raw_model = load_silero_vad(onnx=True)
            self._iterator = VADIterator(
                self._raw_model,
                threshold=self.config.threshold,
                sampling_rate=VOICE_SAMPLE_RATE,
                min_silence_duration_ms=self.config.min_silence_duration_ms,
                speech_pad_ms=self.config.speech_pad_ms,
            )
        return self._iterator

    def accept_audio(self, frame: AudioFrame) -> list[VoiceEventType]:
        validate_pcm16_mono_16khz(frame)
        iterator = self._ensure_iterator()
        events: list[VoiceEventType] = []
        self._pending_bytes.extend(frame.payload)
        self._stream_bytes.extend(frame.payload)

        while len(self._pending_bytes) >= self._CHUNK_BYTES:
            chunk_bytes = bytes(self._pending_bytes[: self._CHUNK_BYTES])
            del self._pending_bytes[: self._CHUNK_BYTES]
            samples = pcm16_bytes_to_float32(chunk_bytes)
            result = iterator(samples, return_seconds=False)
            if result is None:
                continue
            if "start" in result and not self._speaking:
                self._speaking = True
                self._speech_start_sample = int(result["start"])
                self._speaking_since = time.monotonic()
                events.append(VoiceEventType.SPEECH_STARTED)
            elif "end" in result and self._speaking:
                events.append(self._finish_utterance(int(result["end"])))

        if self._speaking:
            # Emergency cap only: never let a single "speaking" segment
            # grow unboundedly if trailing silence never resolves (e.g.
            # sustained background noise repeatedly re-triggering the
            # model). This must never become normal endpointing - normal
            # turns end via the min_silence_duration_ms path above, long
            # before this fires.
            if (
                self._speaking_since is not None
                and (time.monotonic() - self._speaking_since) >= _VAD_MAX_UTTERANCE_SECONDS
            ):
                end_sample = self._buffer_offset_samples + len(self._stream_bytes) // 2
                events.append(self._finish_utterance(end_sample))
                iterator.reset_states()
        else:
            max_bytes = int(VOICE_SAMPLE_RATE * self._MAX_IDLE_BUFFER_SECONDS) * 2
            if len(self._stream_bytes) > max_bytes:
                trim = len(self._stream_bytes) - max_bytes
                del self._stream_bytes[:trim]
                self._buffer_offset_samples += trim // 2

        return events

    def _finish_utterance(self, end_sample: int) -> VoiceEventType:
        start_sample = self._speech_start_sample or self._buffer_offset_samples
        start_idx = max(0, (start_sample - self._buffer_offset_samples) * 2)
        end_idx = max(start_idx, (end_sample - self._buffer_offset_samples) * 2)
        self.last_utterance_audio = bytes(self._stream_bytes[start_idx:end_idx])
        del self._stream_bytes[:end_idx]
        self._buffer_offset_samples = max(self._buffer_offset_samples, end_sample)
        self._speaking = False
        self._speech_start_sample = None
        self._speaking_since = None
        return VoiceEventType.SPEECH_STOPPED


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
