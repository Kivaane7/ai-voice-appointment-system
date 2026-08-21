"""WebRTC realtime transport boundary for browser web-call audio."""

from __future__ import annotations

import asyncio
import json
import time
from fractions import Fraction
from uuid import uuid4

import av
import numpy as np
from aiortc import (
    RTCConfiguration,
    RTCIceServer,
    RTCPeerConnection,
    RTCSessionDescription,
    MediaStreamTrack,
)
from aiortc.exceptions import InvalidStateError
from aiortc.mediastreams import MediaStreamError
from av.audio.resampler import AudioResampler
from av.audio.frame import AudioFrame as AvAudioFrame
from pydantic import BaseModel, Field

from app.core.config import Settings
from app.voice.audio import (
    VOICE_CHANNELS,
    VOICE_SAMPLE_RATE,
    float32_to_pcm16_bytes,
    make_audio_frame,
    pcm16_bytes_to_float32,
)
from app.voice.contracts import AudioFrame, VoiceEvent, VoiceEventType
from app.voice.transport import VoiceConnectionMetadata, event_payload


WEBRTC_TRANSPORT = "webrtc"


class WebRTCOfferRequest(BaseModel):
    """Demo signaling request for one browser-created WebRTC offer."""

    sdp: str = Field(min_length=1, max_length=2_000_000)
    type: str = Field(pattern="^offer$")
    thread_id: str | None = Field(default=None, max_length=80)


class WebRTCOfferResponse(BaseModel):
    """Server answer plus transport/session identity for the browser."""

    sdp: str
    type: str = "answer"
    voice_session_id: str
    thread_id: str | None = None
    transport_connection_id: str
    ice_servers: list[dict[str, object]] = Field(default_factory=list)


class WebRTCAudioNormalizer:
    """Normalize provider-specific WebRTC audio frames to PCM16 mono 16 kHz."""

    def __init__(self) -> None:
        self._resampler = AudioResampler(
            format="s16",
            layout="mono",
            rate=VOICE_SAMPLE_RATE,
        )

    def to_internal_frames(
        self,
        frame: AvAudioFrame,
        *,
        sequence: int,
    ) -> list[AudioFrame]:
        """Return every PCM16 mono 16 kHz frame produced by PyAV resampling."""

        normalized: list[AudioFrame] = []
        for offset, resampled in enumerate(self._resampler.resample(frame)):
            if not getattr(resampled, "samples", 0):
                continue
            raw = np.asarray(resampled.to_ndarray())
            if raw.ndim == 2:
                # Resampler returned channels × samples (e.g. stereo).
                # Downmix all channels to mono by averaging, then keep int16.
                samples = raw.mean(axis=0).astype(np.int16).reshape(-1)
            else:
                samples = raw.astype(np.int16, copy=False).reshape(-1)
            normalized.append(
                make_audio_frame(
                    samples.tobytes(),
                    sequence=sequence + offset,
                    sample_rate=VOICE_SAMPLE_RATE,
                    channels=VOICE_CHANNELS,
                )
            )
        return normalized

    @staticmethod
    def to_internal_frame(
        frame: AvAudioFrame,
        *,
        sequence: int,
    ) -> AudioFrame:
        frames = WebRTCAudioNormalizer().to_internal_frames(frame, sequence=sequence)
        if not frames:
            return make_audio_frame(
                b"",
                sequence=sequence,
                sample_rate=VOICE_SAMPLE_RATE,
                channels=VOICE_CHANNELS,
            )
        return frames[0]


class WebRTCOutputAudioTrack(MediaStreamTrack):
    """Paced outgoing assistant-audio track backed by internal PCM frames."""

    kind = "audio"

    def __init__(self) -> None:
        super().__init__()
        self._queue: asyncio.Queue[tuple[int, AudioFrame] | None] = asyncio.Queue()
        self._cancelled_generations: set[int] = set()
        self._timestamp = 0
        self._start_time: float | None = None
        self._media_time: float = 0.0

    async def enqueue(self, *, generation_id: int, frame: AudioFrame) -> None:
        """Queue current-generation audio for browser playback."""

        if generation_id in self._cancelled_generations:
            return
        await self._queue.put((generation_id, frame))

    def cancel_generation(self, generation_id: int | None) -> None:
        """Drop stale queued audio for an interrupted generation."""

        if generation_id is None:
            return
        self._cancelled_generations.add(generation_id)
        retained: list[tuple[int, AudioFrame] | None] = []
        while True:
            try:
                item = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if item is None or item[0] not in self._cancelled_generations:
                retained.append(item)
        for item in retained:
            self._queue.put_nowait(item)

    async def close_queue(self) -> None:
        await self._queue.put(None)

    async def recv(self) -> AvAudioFrame:
        while True:
            item = await self._queue.get()
            if item is None:
                raise MediaStreamError
            generation_id, frame = item
            if generation_id in self._cancelled_generations:
                continue

            samples = pcm16_bytes_to_float32(frame.payload)
            frame_sample_count = samples.shape[0]
            sample_rate = frame.format.sample_rate
            frame_duration = frame_sample_count / float(sample_rate) if sample_rate > 0 else 0.0

            now = time.monotonic()
            if self._start_time is None or now > (self._start_time + self._media_time + 0.5):
                self._start_time = now
                self._media_time = 0.0

            target_time = self._start_time + self._media_time
            wait_time = target_time - now
            if wait_time > 0:
                await asyncio.sleep(wait_time)

            if generation_id in self._cancelled_generations:
                continue

            self._media_time += frame_duration
            return self._to_av_frame_samples(samples, sample_rate)

    def _to_av_frame_samples(self, samples: np.ndarray, sample_rate: int) -> AvAudioFrame:
        pcm = np.frombuffer(float32_to_pcm16_bytes(samples), dtype=np.int16)
        av_frame = AvAudioFrame(format="s16", layout="mono", samples=pcm.shape[0])
        av_frame.planes[0].update(pcm.tobytes())
        av_frame.sample_rate = sample_rate
        av_frame.pts = self._timestamp
        av_frame.time_base = Fraction(1, sample_rate)
        self._timestamp += pcm.shape[0]
        return av_frame

    def _to_av_frame(self, frame: AudioFrame) -> AvAudioFrame:
        samples = pcm16_bytes_to_float32(frame.payload)
        return self._to_av_frame_samples(samples, frame.format.sample_rate)


class WebRTCDataChannelTransport:
    """Control/event transport over WebRTC data channel plus audio track."""

    def __init__(
        self,
        *,
        data_channel,
        audio_track: WebRTCOutputAudioTrack,
    ) -> None:
        self._data_channel = data_channel
        self._audio_track = audio_track
        self._pending_events: list[VoiceEvent] = []
        if hasattr(self._data_channel, "on"):
            @self._data_channel.on("open")
            def _on_channel_open() -> None:
                self.flush_pending()

    def flush_pending(self) -> None:
        if getattr(self._data_channel, "readyState", None) != "open":
            return
        while self._pending_events:
            event = self._pending_events.pop(0)
            payload = event_payload(event)
            try:
                self._data_channel.send(json.dumps(payload))
            except Exception:
                pass

    async def send_event(self, event: VoiceEvent) -> None:
        if event.type == VoiceEventType.RESPONSE_AUDIO_DELTA:
            # WebRTC has a real native RTP audio track (fed via send_audio
            # below) - unlike the WebSocket transport, which has no such
            # track and must ship raw PCM as data-channel messages for
            # static/demo/app.js's playRealtimeAudioDelta() to decode and
            # play through the Web Audio API. handleRealtimeVoiceEvent() is
            # shared by both transports, so sending this payload over the
            # WebRTC data channel too made the browser play the SAME audio
            # a second time through that independent, unsynchronized path
            # simultaneously with the native track - the exact cause of the
            # reported broken/crackling playback. Audio bytes must only
            # ever travel over the native track for WebRTC.
            await self.send_audio(event)
            return
        payload = event_payload(event)
        if event.type == VoiceEventType.RESPONSE_CANCELLED:
            self._audio_track.cancel_generation(event.generation_id)
        if getattr(self._data_channel, "readyState", None) == "open":
            try:
                self._data_channel.send(json.dumps(payload))
            except Exception:
                pass
        else:
            self._pending_events.append(event)

    async def send_audio(self, event: VoiceEvent) -> None:
        payload = event.payload or {}
        audio = payload.get("audio")
        if not isinstance(audio, str) or event.generation_id is None:
            return
        import base64

        frame = make_audio_frame(
            base64.b64decode(audio),
            sequence=int(payload.get("sequence", 0) or 0),
            sample_rate=int(payload.get("sample_rate", VOICE_SAMPLE_RATE) or VOICE_SAMPLE_RATE),
            channels=int(payload.get("channels", VOICE_CHANNELS) or VOICE_CHANNELS),
        )
        await self._audio_track.enqueue(generation_id=event.generation_id, frame=frame)

    async def close(self) -> None:
        await self._audio_track.close_queue()


def build_rtc_configuration(settings: Settings) -> RTCConfiguration | None:
    """Build localhost-friendly ICE config with optional future STUN/TURN support."""

    urls = [item.strip() for item in settings.webrtc_ice_urls.split(",") if item.strip()]
    if not urls:
        return None
    username = settings.webrtc_turn_username
    password = (
        settings.webrtc_turn_password.get_secret_value()
        if settings.webrtc_turn_password is not None
        else None
    )
    return RTCConfiguration(
        iceServers=[
            RTCIceServer(
                urls=urls,
                username=username,
                credential=password,
            )
        ]
    )


def public_ice_servers(settings: Settings) -> list[dict[str, object]]:
    """Return browser ICE config without exposing TURN credentials in logs/docs."""

    urls = [item.strip() for item in settings.webrtc_ice_urls.split(",") if item.strip()]
    if not urls:
        return []
    server: dict[str, object] = {"urls": urls}
    if settings.webrtc_turn_username:
        server["username"] = settings.webrtc_turn_username
    if settings.webrtc_turn_password is not None:
        server["credential"] = settings.webrtc_turn_password.get_secret_value()
    return [server]


def create_connection_metadata(
    *,
    voice_session_id: str | None = None,
    thread_id: str | None = None,
) -> VoiceConnectionMetadata:
    """Create transport identity now and telephony-ready identity later."""

    return VoiceConnectionMetadata(
        transport_connection_id=str(uuid4()),
        transport=WEBRTC_TRANSPORT,
        voice_session_id=voice_session_id,
        thread_id=thread_id,
    )


def is_invalid_sdp_error(exc: Exception) -> bool:
    """Return whether aiortc rejected malformed signaling."""

    return isinstance(exc, (ValueError, InvalidStateError))
