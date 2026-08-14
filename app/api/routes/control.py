"""Small operator/control APIs for receptionist operations."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db.models.handoff import HumanHandoff
from app.db.session import get_db_session
from app.services.handoff import HumanHandoffError, HumanHandoffService

router = APIRouter(prefix="/control/api", tags=["control"])


class HandoffSummary(BaseModel):
    id: int
    thread_id: str
    channel: str
    reason: str
    status: str
    requested_at: str
    acknowledged_at: str | None
    resolved_at: str | None
    customer_reference: str | None
    callback_requested: bool
    context_summary: str | None


class HandoffListResponse(BaseModel):
    handoffs: list[HandoffSummary]


def get_handoff_service(request: Request) -> HumanHandoffService:
    settings = request.app.state.settings
    return HumanHandoffService(organisation_slug=settings.demo_organisation_slug)


@router.get("/handoffs", response_model=HandoffListResponse)
def list_handoffs(
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[HumanHandoffService, Depends(get_handoff_service)],
) -> HandoffListResponse:
    return HandoffListResponse(
        handoffs=[_handoff_summary(item) for item in service.list_handoffs(session=session)]
    )


@router.get("/handoffs/{handoff_id}", response_model=HandoffSummary)
def get_handoff(
    handoff_id: int,
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[HumanHandoffService, Depends(get_handoff_service)],
) -> HandoffSummary:
    try:
        return _handoff_summary(service.get_handoff(session=session, handoff_id=handoff_id))
    except HumanHandoffError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/handoffs/{handoff_id}/acknowledge", response_model=HandoffSummary)
def acknowledge_handoff(
    handoff_id: int,
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[HumanHandoffService, Depends(get_handoff_service)],
) -> HandoffSummary:
    try:
        handoff = service.acknowledge(session=session, handoff_id=handoff_id)
        session.commit()
        return _handoff_summary(handoff)
    except HumanHandoffError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/handoffs/{handoff_id}/resolve", response_model=HandoffSummary)
def resolve_handoff(
    handoff_id: int,
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[HumanHandoffService, Depends(get_handoff_service)],
) -> HandoffSummary:
    try:
        handoff = service.resolve(session=session, handoff_id=handoff_id)
        session.commit()
        return _handoff_summary(handoff)
    except HumanHandoffError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


def _handoff_summary(handoff: HumanHandoff) -> HandoffSummary:
    return HandoffSummary(
        id=handoff.id,
        thread_id=handoff.thread_id,
        channel=handoff.channel,
        reason=handoff.reason,
        status=handoff.status,
        requested_at=handoff.requested_at.isoformat(),
        acknowledged_at=(
            handoff.acknowledged_at.isoformat() if handoff.acknowledged_at else None
        ),
        resolved_at=handoff.resolved_at.isoformat() if handoff.resolved_at else None,
        customer_reference=handoff.customer_reference,
        callback_requested=handoff.callback_requested,
        context_summary=handoff.context_summary,
    )
