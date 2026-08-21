"""Realtime voice WebSocket and WebRTC transports."""

import asyncio
import json
import logging
from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field, ValidationError

from app.api.routes.agent import get_conversation_agent_service
from app.core.config import Settings
from app.db.session import get_session_factory
from app.voice.audio import make_audio_frame, pcm16_bytes_to_float32
from app.voice.contracts import VoiceEvent, VoiceEventType
from app.voice.session import VoiceSessionError, VoiceSessionService
from app.voice.transport import error_payload, event_payload
from app.voice.webrtc import (
    WebRTCAudioNormalizer,
    WebRTCDataChannelTransport,
    WebRTCOfferRequest,
    WebRTCOfferResponse,
    WebRTCOutputAudioTrack,
    build_rtc_configuration,
    create_connection_metadata,
    is_invalid_sdp_error,
    public_ice_servers,
)

from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError

router = APIRouter(prefix="/voice", tags=["voice"])
logger = logging.getLogger(__name__)


class VoiceRealtimeClientEvent(BaseModel):
    """Typed control event accepted by the realtime voice endpoint."""

    type: str = Field(min_length=1, max_length=80)
    voice_session_id: str | None = Field(default=None, max_length=80)
    thread_id: UUID | None = None
    text: str | None = Field(default=None, max_length=4_000)


def get_voice_session_service(request: Request) -> VoiceSessionService:
    """Return app-owned voice service or build a controlled fallback."""

    runtime = getattr(request.app.state, "agent_runtime", None)
    if runtime is None:
        # Reuse the existing dependency's 503 semantics when called by HTTP tests.
        service = get_conversation_agent_service(request)
        return VoiceSessionService(service)
    voice_service = getattr(runtime, "voice_session_service", None)
    if voice_service is None:
        voice_service = VoiceSessionService(runtime.service)
        runtime.voice_session_service = voice_service
    return voice_service


def _event_payload(event: VoiceEvent) -> dict[str, Any]:
    return event_payload(event)


def _process_audio_frame_sync(
    voice_service: VoiceSessionService,
    voice_session_id: str,
    frame,
) -> list[VoiceEvent]:
    with get_session_factory()() as session:
        return voice_service.accept_audio_frame(
            voice_session_id,
            frame,
            session=session,
        )


def _process_final_transcript_sync(
    voice_service: VoiceSessionService,
    voice_session_id: str,
    text: str,
) -> list[VoiceEvent]:
    with get_session_factory()() as session:
        events = voice_service.accept_final_transcript(
            voice_session_id,
            text,
            session=session,
        )
    response_done = next(
        (
            emitted
            for emitted in reversed(events)
            if emitted.type == VoiceEventType.RESPONSE_TEXT_DONE
        ),
        None,
    )
    if response_done is not None and response_done.generation_id is not None:
        response_text = str((response_done.payload or {}).get("text", ""))
        events.extend(
            voice_service.synthesize_response_audio(
                voice_session_id,
                response_text,
                generation_id=response_done.generation_id,
            )
        )
    return events


async def _send_event(websocket: WebSocket, event: VoiceEvent) -> None:
    await websocket.send_json(_event_payload(event))


async def _send_error(
    websocket: WebSocket,
    *,
    message: str,
    voice_session_id: str | None = None,
) -> None:
    await websocket.send_json(error_payload(message, voice_session_id=voice_session_id))


async def _emit_transport_events(
    transport: WebRTCDataChannelTransport,
    events: list[VoiceEvent],
) -> None:
    for emitted in events:
        await transport.send_event(emitted)


@router.websocket("/realtime")
async def realtime_voice(websocket: WebSocket) -> None:
    """Create/attach a dev realtime voice session and bridge final text turns."""

    await websocket.accept()
    application = getattr(websocket, "app", None) or websocket.scope.get("app")
    if application is None:
        await _send_error(websocket, message="Application runtime is unavailable.")
        await websocket.close(code=1011)
        return

    runtime = getattr(application.state, "agent_runtime", None)
    if runtime is None:
        await _send_error(websocket, message="Agent runtime is unavailable.")
        await websocket.close(code=1011)
        return
    voice_service: VoiceSessionService = runtime.voice_session_service
    active_voice_session_id: str | None = None
    audio_sequence = 0

    try:
        while True:
            try:
                raw_message = await websocket.receive()
            except RuntimeError as exc:
                if "disconnect" in str(exc).lower():
                    raise WebSocketDisconnect from exc
                raise
            if raw_message.get("type") == "websocket.disconnect":
                raise WebSocketDisconnect
            if "bytes" in raw_message and raw_message["bytes"] is not None:
                if active_voice_session_id is None:
                    await _send_error(websocket, message="Create a voice session before sending audio.")
                    continue
                payload = raw_message["bytes"]
                if not payload or len(payload) % 2:
                    await _send_error(
                        websocket,
                        message="Malformed binary audio frame. Expected PCM16 bytes.",
                        voice_session_id=active_voice_session_id,
                    )
                    continue
                audio_sequence += 1
                try:
                    frame = make_audio_frame(payload, sequence=audio_sequence)
                    events = await asyncio.to_thread(
                        _process_audio_frame_sync,
                        voice_service,
                        active_voice_session_id,
                        frame,
                    )
                    for emitted in events:
                        await _send_event(websocket, emitted)
                except (ValueError, VoiceSessionError) as exc:
                    await _send_error(
                        websocket,
                        message=str(exc),
                        voice_session_id=active_voice_session_id,
                    )
                continue

            if "text" not in raw_message or raw_message["text"] is None:
                await _send_error(websocket, message="Unsupported WebSocket frame.")
                continue

            try:
                raw = VoiceRealtimeClientEvent.model_validate_json(raw_message["text"])
            except (ValidationError, ValueError):
                await _send_error(websocket, message="Malformed voice event.")
                continue

            try:
                event = raw

                if event.type == "session.create":
                    state = voice_service.create_session(
                        thread_id=str(event.thread_id) if event.thread_id else None,
                        channel="WEBRTC",
                    )
                    active_voice_session_id = state.voice_session_id
                    await _send_event(websocket, state.events[-1])
                    try:
                        timings = await asyncio.to_thread(voice_service.prepare_speech_stack)
                        if timings:
                            await websocket.send_json(
                                {
                                    "type": VoiceEventType.SESSION_UPDATED.value,
                                    "voice_session_id": state.voice_session_id,
                                    "status": "prepared",
                                    **timings,
                                }
                            )
                    except VoiceSessionError as exc:
                        await _send_error(
                            websocket,
                            message=str(exc),
                            voice_session_id=state.voice_session_id,
                        )
                elif event.type == "input_audio.start":
                    state = voice_service.start_listening(
                        _required_session_id(event, active_voice_session_id)
                    )
                    await _send_event(websocket, state.events[-1])
                elif event.type == "input_audio.stop":
                    state = voice_service.stop_listening(
                        _required_session_id(event, active_voice_session_id)
                    )
                    await _send_event(websocket, state.events[-1])
                elif event.type == "transcript.final":
                    if not event.text:
                        await _send_error(
                            websocket,
                            message="Final transcript text is required.",
                            voice_session_id=event.voice_session_id,
                        )
                        continue
                    events = await asyncio.to_thread(
                        _process_final_transcript_sync,
                        voice_service,
                        _required_session_id(event, active_voice_session_id),
                        event.text,
                    )
                    for emitted in events:
                        await _send_event(websocket, emitted)
                elif event.type == "response.cancel":
                    emitted = voice_service.cancel_active_response(
                        _required_session_id(event, active_voice_session_id)
                    )
                    await _send_event(websocket, emitted)
                elif event.type == "session.close":
                    state = voice_service.close_session(
                        _required_session_id(event, active_voice_session_id),
                        reason="client_stop",
                    )
                    await _send_event(websocket, state.events[-1])
                    active_voice_session_id = None
                else:
                    await _send_error(
                        websocket,
                        message=f"Unsupported voice event '{event.type}'.",
                        voice_session_id=event.voice_session_id,
                    )
            except VoiceSessionError as exc:
                await _send_error(
                    websocket,
                    message=str(exc),
                    voice_session_id=event.voice_session_id,
                )
    except WebSocketDisconnect:
        if active_voice_session_id is not None:
            try:
                voice_service.close_session(
                    active_voice_session_id,
                    reason="browser_disconnect",
                )
            except VoiceSessionError:
                pass


@router.get("/providers/status")
async def voice_providers_status(request: Request) -> dict[str, Any]:
    """Return safe (no filesystem paths) active STT/TTS provider diagnostics."""

    runtime = getattr(request.app.state, "agent_runtime", None)
    if runtime is None or runtime.voice_session_service is None:
        raise HTTPException(status_code=503, detail="Agent runtime is unavailable.")
    return runtime.voice_session_service.provider_status()


@router.post("/webrtc/offer", response_model=WebRTCOfferResponse)
async def webrtc_offer(request: Request, offer: WebRTCOfferRequest) -> WebRTCOfferResponse:
    """Accept a browser WebRTC offer and attach it to the shared voice session."""

    runtime = getattr(request.app.state, "agent_runtime", None)
    if runtime is None:
        raise HTTPException(status_code=503, detail="Agent runtime is unavailable.")

    voice_service: VoiceSessionService = runtime.voice_session_service
    settings: Settings = request.app.state.settings
    audio_track = WebRTCOutputAudioTrack()
    peer = RTCPeerConnection(configuration=build_rtc_configuration(settings))
    peer.addTrack(audio_track)
    transport = WebRTCDataChannelTransport(
        data_channel=peer.createDataChannel("voice-events"),
        audio_track=audio_track,
    )
    voice_state = voice_service.create_session(
        thread_id=offer.thread_id,
        channel="WEBRTC",
    )
    # Deliver every voice event to the client the instant it's recorded,
    # rather than batching the whole STT->agent->TTS pipeline's events and
    # sending them only after the entire (blocking, worker-thread) turn
    # finishes. This is what makes SPEECH_STOPPED/TRANSCRIPT_FINAL/
    # RESPONSE_TEXT_DONE arrive as soon as each stage actually completes -
    # no VAD/STT/TTS/WebRTC logic is touched, only delivery timing.
    # _record() may fire this from a worker thread (accept_audio_frame runs
    # under asyncio.to_thread), so scheduling must be thread-safe. A
    # handful of call sites below still need a *guaranteed*, synchronous
    # send (e.g. right before tearing down the transport) - both paths
    # dedupe by object identity so an event is never delivered twice.
    _webrtc_offer_loop = asyncio.get_running_loop()
    _sent_event_ids: set[int] = set()

    async def _send_voice_event_once(event: VoiceEvent) -> None:
        if id(event) in _sent_event_ids:
            return
        _sent_event_ids.add(id(event))
        await transport.send_event(event)

    def _dispatch_voice_event_immediately(event: VoiceEvent) -> None:
        asyncio.run_coroutine_threadsafe(_send_voice_event_once(event), _webrtc_offer_loop)

    voice_state.on_event = _dispatch_voice_event_immediately
    metadata = create_connection_metadata(
        voice_session_id=voice_state.voice_session_id,
        thread_id=voice_state.thread_id,
    )
    audio_sequence = 0
    reader_tasks: set[asyncio.Task[None]] = set()

    connections = getattr(request.app.state, "webrtc_peer_connections", None)
    if connections is None:
        connections = set()
        request.app.state.webrtc_peer_connections = connections
    connections.add(peer)

    async def close_peer() -> None:
        for task in list(reader_tasks):
            task.cancel()
        try:
            voice_service.close_session(
                voice_state.voice_session_id,
                reason="webrtc_closed",
            )
        except VoiceSessionError:
            pass
        await transport.close()
        await peer.close()
        connections.discard(peer)

    async def send_initial_events() -> None:
        await transport.send_event(voice_state.events[-1])
        try:
            timings = await asyncio.to_thread(voice_service.prepare_speech_stack)
        except VoiceSessionError as exc:
            transport._data_channel.send(
                json.dumps(
                    error_payload(
                        str(exc),
                        voice_session_id=voice_state.voice_session_id,
                    )
                )
            )
            return
        if timings and transport._data_channel.readyState == "open":
            transport._data_channel.send(
                json.dumps(
                    {
                        "type": VoiceEventType.SESSION_UPDATED.value,
                        "voice_session_id": voice_state.voice_session_id,
                        "status": "prepared",
                        **timings,
                    }
                )
            )

    async def send_webrtc_audio_status(
        status: str,
        *,
        audio_frames_received: int | None = None,
    ) -> None:
        payload: dict[str, object] = {"status": status}
        if audio_frames_received is not None:
            payload["audio_frames_received"] = audio_frames_received
        await transport.send_event(
            VoiceEvent(
                type=VoiceEventType.SESSION_UPDATED,
                voice_session_id=voice_state.voice_session_id,
                thread_id=voice_state.thread_id,
                payload=payload,
            )
        )

    @transport._data_channel.on("open")
    def on_data_channel_open() -> None:
        asyncio.create_task(send_initial_events())

    @transport._data_channel.on("message")
    def on_data_channel_message(message: str) -> None:
        async def handle_message() -> None:
            try:
                event = VoiceRealtimeClientEvent.model_validate_json(message)
                if event.type == "transcript.final":
                    if not event.text:
                        transport._data_channel.send(
                            json.dumps(
                                error_payload(
                                    "Final transcript text is required.",
                                    voice_session_id=voice_state.voice_session_id,
                                )
                            )
                        )
                        return
                    # No explicit send here: voice_state.on_event already
                    # delivered every event produced during this call the
                    # instant each one was recorded (see registration above).
                    await asyncio.to_thread(
                        _process_final_transcript_sync,
                        voice_service,
                        voice_state.voice_session_id,
                        event.text,
                    )
                elif event.type == "response.cancel":
                    voice_service.cancel_active_response(voice_state.voice_session_id)
                elif event.type == "session.close":
                    # Unlike the other branches, this event's delivery must
                    # be guaranteed to complete BEFORE close_peer() tears
                    # down the transport - on_event only *schedules* the
                    # send (thread-safe fire-and-forget), which races with
                    # an immediate teardown. Send it directly and skip the
                    # scheduled duplicate via the sent-ids guard below.
                    closed_state = voice_service.close_session(
                        voice_state.voice_session_id,
                        reason="client_stop",
                    )
                    await _send_voice_event_once(closed_state.events[-1])
                    await close_peer()
                else:
                    transport._data_channel.send(
                        json.dumps(
                            error_payload(
                                f"Unsupported voice event '{event.type}'.",
                                voice_session_id=voice_state.voice_session_id,
                            )
                        )
                    )
            except (ValidationError, ValueError):
                transport._data_channel.send(
                    json.dumps(
                        error_payload(
                            "Malformed voice event.",
                            voice_session_id=voice_state.voice_session_id,
                        )
                    )
                )
            except VoiceSessionError as exc:
                transport._data_channel.send(
                    json.dumps(
                        error_payload(str(exc), voice_session_id=voice_state.voice_session_id)
                    )
                )

        asyncio.create_task(handle_message())

    @peer.on("track")
    def on_track(track) -> None:
        if track.kind != "audio":
            return
        logger.info(
            "webrtc_audio_track_received",
            extra={
                "voice_session_id": voice_state.voice_session_id,
                "transport_connection_id": metadata.transport_connection_id,
            },
        )
        asyncio.create_task(send_webrtc_audio_status("audio_track_received"))

        async def read_audio() -> None:
            nonlocal audio_sequence
            normalizer = WebRTCAudioNormalizer()
            first_frame_seen = False
            signal_reported = False
            try:
                while True:
                    frame = await track.recv()
                    if not first_frame_seen:
                        first_frame_seen = True
                        logger.info(
                            "webrtc_first_audio_frame_received",
                            extra={
                                "voice_session_id": voice_state.voice_session_id,
                                "transport_connection_id": metadata.transport_connection_id,
                            },
                        )
                    for internal in normalizer.to_internal_frames(
                        frame,
                        sequence=audio_sequence + 1,
                    ):
                        audio_sequence = internal.sequence
                        if first_frame_seen and audio_sequence == 1:
                            await send_webrtc_audio_status(
                                "first_audio_frame_received",
                                audio_frames_received=audio_sequence,
                            )
                        elif audio_sequence % 50 == 0:
                            await send_webrtc_audio_status(
                                "audio_frames_received",
                                audio_frames_received=audio_sequence,
                            )
                        if not signal_reported and internal.payload:
                            samples = pcm16_bytes_to_float32(internal.payload)
                            if samples.size:
                                rms = float((samples * samples).mean() ** 0.5)
                                peak = float(abs(samples).max())
                                if peak >= 0.001:
                                    signal_reported = True
                                    logger.info(
                                        "normalized_audio_signal",
                                        extra={
                                            "voice_session_id": voice_state.voice_session_id,
                                            "transport_connection_id": metadata.transport_connection_id,
                                            "audio_frames_received": audio_sequence,
                                            "rms": round(rms, 6),
                                            "peak": round(peak, 6),
                                        },
                                    )
                                    await send_webrtc_audio_status("normalized_audio_signal")
                        # No explicit send here: voice_state.on_event
                        # already delivered every event produced during
                        # this call (SPEECH_STOPPED, TRANSCRIPT_FINAL,
                        # RESPONSE_TEXT_DONE, RESPONSE_AUDIO_DELTA, ...) the
                        # instant each one was recorded, well before this
                        # synchronous call returns.
                        await asyncio.to_thread(
                            _process_audio_frame_sync,
                            voice_service,
                            voice_state.voice_session_id,
                            internal,
                        )
            except (MediaStreamError, asyncio.CancelledError):
                logger.info(
                    "webrtc_audio_track_ended",
                    extra={
                        "voice_session_id": voice_state.voice_session_id,
                        "transport_connection_id": metadata.transport_connection_id,
                        "audio_frames_received": audio_sequence,
                    },
                )
                await send_webrtc_audio_status(
                    "audio_track_ended",
                    audio_frames_received=audio_sequence,
                )
                return
            except Exception as exc:
                try:
                    voice_service.fail_session(
                        voice_state.voice_session_id,
                        failure_category="WEBRTC_AUDIO",
                        failure_message=f"WebRTC audio failed: {type(exc).__name__}.",
                    )
                except VoiceSessionError:
                    pass
                if transport._data_channel.readyState == "open":
                    transport._data_channel.send(
                        json.dumps(
                            error_payload(
                                f"WebRTC audio failed: {type(exc).__name__}.",
                                voice_session_id=voice_state.voice_session_id,
                            )
                        )
                    )

        task = asyncio.create_task(read_audio())
        reader_tasks.add(task)
        task.add_done_callback(reader_tasks.discard)

    @peer.on("connectionstatechange")
    async def on_connection_state_change() -> None:
        if peer.connectionState in {"failed", "closed", "disconnected"}:
            await close_peer()

    try:
        await peer.setRemoteDescription(
            RTCSessionDescription(sdp=offer.sdp, type=offer.type)
        )
        answer = await peer.createAnswer()
        await peer.setLocalDescription(answer)
    except Exception as exc:
        await close_peer()
        if is_invalid_sdp_error(exc):
            raise HTTPException(status_code=400, detail="Invalid WebRTC offer.") from exc
        raise HTTPException(status_code=400, detail="WebRTC offer failed.") from exc

    return WebRTCOfferResponse(
        sdp=peer.localDescription.sdp,
        type=peer.localDescription.type,
        voice_session_id=voice_state.voice_session_id,
        thread_id=voice_state.thread_id,
        transport_connection_id=metadata.transport_connection_id,
        ice_servers=public_ice_servers(settings),
    )


def _required_session_id(
    event: VoiceRealtimeClientEvent,
    fallback: str | None,
) -> str:
    voice_session_id = event.voice_session_id or fallback
    if not voice_session_id:
        raise VoiceSessionError("voice_session_id is required.")
    return voice_session_id
