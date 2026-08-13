"""Realtime voice WebSocket foundation."""

from typing import Any
from uuid import UUID

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field, ValidationError

from app.api.routes.agent import get_conversation_agent_service
from app.db.session import get_session_factory
from app.voice.contracts import VoiceEvent, VoiceEventType
from app.voice.session import VoiceSessionError, VoiceSessionService

router = APIRouter(prefix="/voice", tags=["voice"])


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
    payload: dict[str, Any] = {
        "type": event.type.value,
        "voice_session_id": event.voice_session_id,
    }
    if event.thread_id is not None:
        payload["thread_id"] = event.thread_id
    if event.generation_id is not None:
        payload["generation_id"] = event.generation_id
    if event.payload:
        payload.update(event.payload)
    return payload


async def _send_event(websocket: WebSocket, event: VoiceEvent) -> None:
    await websocket.send_json(_event_payload(event))


async def _send_error(
    websocket: WebSocket,
    *,
    message: str,
    voice_session_id: str | None = None,
) -> None:
    payload: dict[str, object] = {
        "type": VoiceEventType.SESSION_ERROR.value,
        "error": message,
    }
    if voice_session_id is not None:
        payload["voice_session_id"] = voice_session_id
    await websocket.send_json(payload)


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

    try:
        while True:
            raw = await websocket.receive_json()
            try:
                event = VoiceRealtimeClientEvent.model_validate(raw)
            except ValidationError:
                await _send_error(websocket, message="Malformed voice event.")
                continue

            try:
                if event.type == "session.create":
                    state = voice_service.create_session(
                        thread_id=str(event.thread_id) if event.thread_id else None
                    )
                    active_voice_session_id = state.voice_session_id
                    await _send_event(websocket, state.events[-1])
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
                    with get_session_factory()() as session:
                        events = voice_service.accept_final_transcript(
                            _required_session_id(event, active_voice_session_id),
                            event.text,
                            session=session,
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
                        _required_session_id(event, active_voice_session_id)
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
                voice_service.close_session(active_voice_session_id)
            except VoiceSessionError:
                pass


def _required_session_id(
    event: VoiceRealtimeClientEvent,
    fallback: str | None,
) -> str:
    voice_session_id = event.voice_session_id or fallback
    if not voice_session_id:
        raise VoiceSessionError("voice_session_id is required.")
    return voice_session_id
