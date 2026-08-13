"""Small audio helpers for realtime voice adapters."""

from __future__ import annotations

import math
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.voice.contracts import AudioEncoding, AudioFormat, AudioFrame

VOICE_SAMPLE_RATE = 16_000
VOICE_CHANNELS = 1
PCM16_BYTES_PER_SAMPLE = 2


@dataclass(frozen=True)
class PcmAudio:
    """Normalized PCM16 mono audio plus duration metadata."""

    payload: bytes
    sample_rate: int = VOICE_SAMPLE_RATE
    channels: int = VOICE_CHANNELS

    @property
    def sample_count(self) -> int:
        return len(self.payload) // PCM16_BYTES_PER_SAMPLE

    @property
    def duration_seconds(self) -> float:
        return self.sample_count / float(self.sample_rate)


def pcm16_bytes_to_float32(payload: bytes) -> "np.ndarray":
    """Convert PCM16 bytes to float32 samples in [-1.0, 1.0]."""

    if len(payload) % PCM16_BYTES_PER_SAMPLE:
        raise ValueError("PCM16 audio payload must contain complete samples.")
    if not payload:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(payload, dtype=np.int16).astype(np.float32) / 32768.0


def float32_to_pcm16_bytes(samples: "np.ndarray") -> bytes:
    """Convert mono float audio to clipped PCM16 bytes."""

    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    clipped = np.clip(mono, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16).tobytes()


def make_audio_frame(
    payload: bytes,
    *,
    sequence: int,
    sample_rate: int = VOICE_SAMPLE_RATE,
    channels: int = VOICE_CHANNELS,
) -> AudioFrame:
    """Create one normalized PCM16 voice frame."""

    return AudioFrame(
        payload=payload,
        format=AudioFormat(
            sample_rate=sample_rate,
            channels=channels,
            encoding=AudioEncoding.PCM16,
        ),
        sequence=sequence,
    )


def validate_pcm16_mono_16khz(frame: AudioFrame) -> None:
    """Validate the browser/server realtime audio contract."""

    if frame.format.encoding != AudioEncoding.PCM16:
        raise ValueError("Realtime voice audio must use PCM16 encoding.")
    if frame.format.sample_rate != VOICE_SAMPLE_RATE:
        raise ValueError("Realtime voice audio must be 16 kHz.")
    if frame.format.channels != VOICE_CHANNELS:
        raise ValueError("Realtime voice audio must be mono.")
    if len(frame.payload) % PCM16_BYTES_PER_SAMPLE:
        raise ValueError("PCM16 audio payload must contain complete samples.")


def chunk_pcm16(
    payload: bytes,
    *,
    chunk_ms: int = 40,
    sample_rate: int = VOICE_SAMPLE_RATE,
) -> list[bytes]:
    """Split PCM16 audio into frame-sized byte chunks."""

    bytes_per_chunk = int(sample_rate * chunk_ms / 1000) * PCM16_BYTES_PER_SAMPLE
    if bytes_per_chunk <= 0:
        raise ValueError("chunk_ms must produce at least one sample.")
    return [
        payload[index : index + bytes_per_chunk]
        for index in range(0, len(payload), bytes_per_chunk)
        if payload[index : index + bytes_per_chunk]
    ]


def sine_pcm16(
    *,
    duration_seconds: float = 1.0,
    frequency: float = 440.0,
    sample_rate: int = VOICE_SAMPLE_RATE,
    amplitude: float = 0.2,
) -> PcmAudio:
    """Create deterministic non-speech tone audio for tests and diagnostics."""

    sample_count = int(duration_seconds * sample_rate)
    indexes = np.arange(sample_count, dtype=np.float32)
    samples = amplitude * np.sin(2.0 * math.pi * frequency * indexes / sample_rate)
    return PcmAudio(float32_to_pcm16_bytes(samples), sample_rate=sample_rate)


def silence_pcm16(
    *,
    duration_seconds: float = 0.5,
    sample_rate: int = VOICE_SAMPLE_RATE,
) -> PcmAudio:
    """Create deterministic silence."""

    sample_count = int(duration_seconds * sample_rate)
    return PcmAudio(bytes(sample_count * PCM16_BYTES_PER_SAMPLE), sample_rate=sample_rate)


def write_wav(path: Path, audio: PcmAudio) -> None:
    """Write PCM16 mono audio to a WAV file outside Git-tracked paths."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(audio.channels)
        wav_file.setsampwidth(PCM16_BYTES_PER_SAMPLE)
        wav_file.setframerate(audio.sample_rate)
        wav_file.writeframes(audio.payload)


def read_wav_pcm16_mono(path: Path) -> PcmAudio:
    """Read WAV and normalize to PCM16 mono 16 kHz without ffmpeg."""

    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        payload = wav_file.readframes(wav_file.getnframes())

    if sample_width != PCM16_BYTES_PER_SAMPLE:
        raise ValueError("Only PCM16 WAV files are supported.")
    if channels != VOICE_CHANNELS:
        samples = np.frombuffer(payload, dtype=np.int16).reshape(-1, channels)
        payload = samples.mean(axis=1).astype(np.int16).tobytes()
    if sample_rate != VOICE_SAMPLE_RATE:
        samples = pcm16_bytes_to_float32(payload)
        duration = samples.shape[0] / float(sample_rate)
        new_count = int(duration * VOICE_SAMPLE_RATE)
        old_positions = np.linspace(0.0, duration, num=samples.shape[0], endpoint=False)
        new_positions = np.linspace(0.0, duration, num=new_count, endpoint=False)
        payload = float32_to_pcm16_bytes(np.interp(new_positions, old_positions, samples))
        sample_rate = VOICE_SAMPLE_RATE
    return PcmAudio(payload=payload, sample_rate=sample_rate)
