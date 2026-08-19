"""Twilio PSTN webhook and bidirectional media-stream routes."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response, WebSocket, WebSocketDisconnect

from app.api.routes.voice import _process_audio_frame_sync, _emit_transport_events
from app.core.config import Settings
from app.voice.session import VoiceSessionError, VoiceSessionService
from app.voice.twilio import (
    TwilioTelephonyAdapter,
    TwilioTelephonyError,
    build_inbound_voice_twiml,
    parse_twilio_json,
    public_webhook_url,
    settings_allow_signature_bypass,
    validate_twilio_signature,
)

router = APIRouter(prefix="/telephony/twilio", tags=["telephony"])


@router.post("/voice")
async def twilio_voice_webhook(request: Request) -> Response:
    """Return TwiML that connects inbound PSTN calls to the media stream."""

    settings: Settings = request.app.state.settings
    form = await request.form()
    params = {key: str(value) for key, value in form.items()}
    _require_valid_signature(
        settings=settings,
        url=public_webhook_url(settings, str(request.url)),
        params=params,
        signature=request.headers.get("X-Twilio-Signature"),
    )

    try:
        twiml = build_inbound_voice_twiml(
            settings,
            call_sid=params.get("CallSid"),
            caller_number=params.get("From"),
            called_number=params.get("To"),
        )
    except TwilioTelephonyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return Response(content=twiml, media_type="application/xml")


@router.websocket("/media")
async def twilio_media_stream(websocket: WebSocket) -> None:
    """Bridge Twilio bidirectional media streams to the shared voice engine."""

    application = getattr(websocket, "app", None) or websocket.scope.get("app")
    if application is None:
        await websocket.close(code=1011)
        return
    settings: Settings = application.state.settings
    if not _websocket_signature_allowed(websocket, settings):
        await websocket.close(code=1008)
        return

    runtime = getattr(application.state, "agent_runtime", None)
    if runtime is None:
        await websocket.close(code=1011)
        return
    # Twilio/PSTN deliberately uses the dedicated legacy-provider voice session
    # service so the browser Web Call V2 provider upgrade cannot change phone
    # call audio behaviour; falls back to the shared instance only if the
    # dedicated telephony service was not constructed (e.g. in older runtimes).
    voice_service: VoiceSessionService = (
        getattr(runtime, "voice_session_service_telephony", None) or runtime.voice_session_service
    )
    adapter = TwilioTelephonyAdapter(websocket)
    await websocket.accept()

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                message = parse_twilio_json(raw)
                event_name = str(message.get("event") or "")
                if event_name == "connected":
                    await adapter.acknowledge_connected()
                elif event_name == "start":
                    start = _require_dict(message.get("start"))
                    custom = _require_dict(start.get("customParameters"), default={})
                    voice_state = voice_service.create_session(
                        thread_id=custom.get("thread_id")
                    )
                    await adapter.configure_start(
                        start=start,
                        voice_session_id=voice_state.voice_session_id,
                        thread_id=voice_state.thread_id,
                    )
                elif event_name == "media":
                    if adapter.voice_session_id is None:
                        await websocket.send_json(
                            {"event": "error", "message": "Start event is required first."}
                        )
                        continue
                    frame = adapter.decode_media(_require_dict(message.get("media")))
                    events = await asyncio.to_thread(
                        _process_audio_frame_sync,
                        voice_service,
                        adapter.voice_session_id,
                        frame,
                    )
                    await _emit_transport_events(adapter, events)
                elif event_name == "mark":
                    await websocket.send_json({"event": "mark", "status": "acknowledged"})
                elif event_name == "stop":
                    if adapter.voice_session_id is not None:
                        voice_service.close_session(adapter.voice_session_id)
                    await websocket.close()
                    return
                else:
                    await websocket.send_json(
                        {
                            "event": "error",
                            "message": f"Unsupported Twilio event '{event_name}'.",
                        }
                    )
            except (TwilioTelephonyError, VoiceSessionError, ValueError) as exc:
                await websocket.send_json({"event": "error", "message": str(exc)})
    except WebSocketDisconnect:
        if adapter.voice_session_id is not None:
            try:
                voice_service.close_session(adapter.voice_session_id)
            except VoiceSessionError:
                pass


def _require_valid_signature(
    *,
    settings: Settings,
    url: str,
    params: dict[str, str],
    signature: str | None,
) -> None:
    if settings_allow_signature_bypass(settings):
        return
    auth_token = (
        settings.twilio_auth_token.get_secret_value()
        if settings.twilio_auth_token is not None
        else None
    )
    if auth_token is None:
        raise HTTPException(
            status_code=503,
            detail="TWILIO_AUTH_TOKEN is required for signature validation.",
        )
    if not validate_twilio_signature(
        url=url,
        params=params,
        signature=signature,
        auth_token=auth_token,
    ):
        raise HTTPException(status_code=403, detail="Invalid Twilio signature.")


def _websocket_signature_allowed(websocket: WebSocket, settings: Settings) -> bool:
    if settings_allow_signature_bypass(settings):
        return True
    auth_token = (
        settings.twilio_auth_token.get_secret_value()
        if settings.twilio_auth_token is not None
        else None
    )
    if auth_token is None:
        return False
    url = public_webhook_url(settings, str(websocket.url))
    return validate_twilio_signature(
        url=url,
        params={},
        signature=websocket.headers.get("x-twilio-signature"),
        auth_token=auth_token,
    )


def _require_dict(value: Any, *, default: dict[str, Any] | None = None) -> dict[str, Any]:
    if value is None and default is not None:
        return default
    if not isinstance(value, dict):
        raise TwilioTelephonyError("Twilio event payload is malformed.")
    return value
