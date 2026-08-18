"""Small operator/control APIs for receptionist operations."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models.appointment import Appointment, AppointmentReminder, CalendarSync
from app.db.models.handoff import HumanHandoff
from app.db.models.tenancy import Organisation
from app.db.session import get_db_session
from app.services.calendar_sync import CalendarSyncService
from app.services.handoff import HumanHandoffError, HumanHandoffService
from app.services.knowledge import KnowledgeAnswer, KnowledgeService
from app.services.outcomes import (
    ConversationOutcomeService,
    IntegrationStatusItem,
    OperationalFailureItem,
    OperationsSummary,
    SafeConversationDetail,
    SafeConversationItem,
    SafeVoiceSessionDetail,
    SafeVoiceSessionItem,
)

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


class KnowledgeStatusResponse(BaseModel):
    enabled: bool
    document_count: int
    chunk_count: int
    categories: list[str]
    latest_update: str | None
    organisation_slug: str | None = None


class KnowledgeSearchRequest(BaseModel):
    question: str


class KnowledgeSourceSummary(BaseModel):
    document_id: int
    title: str
    category: str
    source_label: str | None
    score: float


class KnowledgeSearchResponse(BaseModel):
    answer: str
    fallback: bool
    top_score: float
    sources: list[KnowledgeSourceSummary]


class ReminderStatusCount(BaseModel):
    status: str
    count: int


class ReminderSummaryResponse(BaseModel):
    organisation_slug: str | None
    scheduler_integration: str
    trigger_command: str
    counts: list[ReminderStatusCount]


class ReminderItem(BaseModel):
    id: int
    appointment_reference: str | None
    reminder_type: str
    channel: str
    provider: str | None
    provider_message_id: str | None
    status: str
    scheduled_for: str
    processed_at: str | None
    sent_at: str | None
    attempt_count: int
    failure_reason: str | None


class ReminderListResponse(BaseModel):
    reminders: list[ReminderItem]


class CalendarSyncCount(BaseModel):
    status: str
    count: int


class CalendarSyncSummaryResponse(BaseModel):
    organisation_slug: str | None
    provider: str
    provider_status: str
    trigger_command: str
    counts: list[CalendarSyncCount]


class CalendarSyncItem(BaseModel):
    id: int
    appointment_reference: str | None
    provider: str
    operation: str
    status: str
    external_event_id: str | None
    requested_at: str
    processed_at: str | None
    synced_at: str | None
    attempt_count: int
    last_error: str | None


class CalendarSyncListResponse(BaseModel):
    syncs: list[CalendarSyncItem]


class ConversationListResponse(BaseModel):
    conversations: list[SafeConversationItem]


class VoiceLatencyResponse(BaseModel):
    speech_end_to_transcript_ms: float | None
    transcript_to_agent_response_ms: float | None
    agent_response_to_first_audio_ms: float | None
    speech_end_to_first_audio_ms: float | None


class VoiceSessionSummary(BaseModel):
    id: int
    voice_session_id: str
    thread_id: str | None
    channel: str
    status: str
    outcome_type: str | None
    outcome_status: str | None
    started_at: str
    ended_at: str | None
    duration_seconds: float | None
    interruption_count: int
    latency: VoiceLatencyResponse
    failure_category: str | None
    failure_message: str | None


class VoiceSessionDetailResponse(BaseModel):
    id: int
    voice_session_id: str
    thread_id: str | None
    channel: str
    status: str
    conversation_id: int | None
    started_at: str
    ended_at: str | None
    duration_seconds: float | None
    interruption_count: int
    latency: VoiceLatencyResponse
    failure_category: str | None
    failure_message: str | None
    outcome: dict | None


class VoiceSessionListResponse(BaseModel):
    sessions: list[VoiceSessionSummary]


class OperationsFailuresResponse(BaseModel):
    failures: list[OperationalFailureItem]


class IntegrationListResponse(BaseModel):
    integrations: list[IntegrationStatusItem]


def get_handoff_service(request: Request) -> HumanHandoffService:
    settings = request.app.state.settings
    return HumanHandoffService(organisation_slug=settings.demo_organisation_slug)


def get_knowledge_service(request: Request) -> KnowledgeService:
    settings = request.app.state.settings
    return KnowledgeService(
        organisation_slug=settings.demo_organisation_slug,
        top_k=settings.catalog_result_limit,
    )


def get_outcome_service(request: Request) -> ConversationOutcomeService:
    settings = request.app.state.settings
    return ConversationOutcomeService(organisation_slug=settings.demo_organisation_slug)


@router.get("/conversations/recent", response_model=ConversationListResponse)
def list_recent_conversations(
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[ConversationOutcomeService, Depends(get_outcome_service)],
    limit: int = 20,
) -> ConversationListResponse:
    conversations = service.list_recent_conversations(session=session, limit=limit)
    return ConversationListResponse(conversations=conversations)


@router.get("/conversations/{thread_id}", response_model=SafeConversationDetail)
def get_conversation_detail(
    thread_id: str,
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[ConversationOutcomeService, Depends(get_outcome_service)],
) -> SafeConversationDetail:
    detail = service.get_conversation_detail(session=session, thread_id=thread_id)
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation thread was not found.",
        )
    return detail


@router.get("/voice-sessions/recent", response_model=VoiceSessionListResponse)
def list_recent_voice_sessions(
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[ConversationOutcomeService, Depends(get_outcome_service)],
    limit: int = 20,
) -> VoiceSessionListResponse:
    sessions = service.list_recent_voice_sessions(session=session, limit=limit)
    return VoiceSessionListResponse(
        sessions=[_voice_session_summary(item) for item in sessions]
    )


@router.get("/voice-sessions/{voice_session_id}", response_model=VoiceSessionDetailResponse)
def get_voice_session_detail(
    voice_session_id: str,
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[ConversationOutcomeService, Depends(get_outcome_service)],
) -> VoiceSessionDetailResponse:
    detail = service.get_voice_session_detail(
        session=session,
        voice_session_id=voice_session_id,
    )
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Voice session was not found.",
        )
    return _voice_session_detail(detail)


@router.get("/operations/summary", response_model=OperationsSummary)
def get_operations_summary(
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[ConversationOutcomeService, Depends(get_outcome_service)],
) -> OperationsSummary:
    return service.get_operations_summary(session=session)


@router.get("/operations/failures", response_model=OperationsFailuresResponse)
def list_recent_failures(
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[ConversationOutcomeService, Depends(get_outcome_service)],
    limit: int = 10,
) -> OperationsFailuresResponse:
    failures = service.get_recent_failures(session=session, limit=limit)
    return OperationsFailuresResponse(failures=failures)


@router.get("/operations/integrations", response_model=IntegrationListResponse)
def list_integrations(
    request: Request,
) -> IntegrationListResponse:
    integrations = ConversationOutcomeService.get_integration_statuses(
        request.app.state.settings
    )
    return IntegrationListResponse(integrations=integrations)



@router.get("/knowledge/status", response_model=KnowledgeStatusResponse)
def knowledge_status(
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[KnowledgeService, Depends(get_knowledge_service)],
) -> KnowledgeStatusResponse:
    return KnowledgeStatusResponse(**service.stats(session=session))


@router.post("/knowledge/search", response_model=KnowledgeSearchResponse)
def search_knowledge(
    payload: KnowledgeSearchRequest,
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[KnowledgeService, Depends(get_knowledge_service)],
) -> KnowledgeSearchResponse:
    question = payload.question.strip()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Question is required.",
        )
    answer = service.answer(session=session, question=question)
    return _knowledge_search_response(answer)


@router.get("/handoffs", response_model=HandoffListResponse)
def list_handoffs(
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[HumanHandoffService, Depends(get_handoff_service)],
) -> HandoffListResponse:
    return HandoffListResponse(
        handoffs=[_handoff_summary(item) for item in service.list_handoffs(session=session)]
    )


@router.get("/reminders/summary", response_model=ReminderSummaryResponse)
def reminder_summary(
    request: Request,
    session: Annotated[Session, Depends(get_db_session)],
) -> ReminderSummaryResponse:
    organisation = _control_organisation(request, session)
    rows = session.execute(
        select(AppointmentReminder.status, func.count(AppointmentReminder.id))
        .where(AppointmentReminder.organisation_id == organisation.id)
        .group_by(AppointmentReminder.status)
        .order_by(AppointmentReminder.status)
    ).all()
    return ReminderSummaryResponse(
        organisation_slug=organisation.slug,
        scheduler_integration="cron-compatible",
        trigger_command="python -m scripts.scheduled_reminder_trigger",
        counts=[ReminderStatusCount(status=status, count=count) for status, count in rows],
    )


@router.get("/reminders/recent", response_model=ReminderListResponse)
def recent_reminders(
    request: Request,
    session: Annotated[Session, Depends(get_db_session)],
    limit: int = 20,
) -> ReminderListResponse:
    organisation = _control_organisation(request, session)
    safe_limit = max(1, min(limit, 50))
    rows = session.execute(
        select(AppointmentReminder, Appointment.reference)
        .outerjoin(Appointment, Appointment.id == AppointmentReminder.appointment_id)
        .where(AppointmentReminder.organisation_id == organisation.id)
        .order_by(AppointmentReminder.updated_at.desc(), AppointmentReminder.id.desc())
        .limit(safe_limit)
    ).all()
    return ReminderListResponse(
        reminders=[
            _reminder_item(reminder, appointment_reference)
            for reminder, appointment_reference in rows
        ]
    )


@router.get("/calendar/summary", response_model=CalendarSyncSummaryResponse)
def calendar_sync_summary(
    request: Request,
    session: Annotated[Session, Depends(get_db_session)],
) -> CalendarSyncSummaryResponse:
    organisation = _control_organisation(request, session)
    rows = session.execute(
        select(CalendarSync.status, func.count(CalendarSync.id))
        .where(CalendarSync.organisation_id == organisation.id)
        .group_by(CalendarSync.status)
        .order_by(CalendarSync.status)
    ).all()
    return CalendarSyncSummaryResponse(
        organisation_slug=organisation.slug,
        provider="Google Calendar",
        provider_status=(
            "CONFIGURED"
            if CalendarSyncService.provider_configured(request.app.state.settings)
            else "MANUAL SETUP REQUIRED"
        ),
        trigger_command="python -m scripts.run_calendar_sync",
        counts=[CalendarSyncCount(status=status, count=count) for status, count in rows],
    )


@router.get("/calendar/recent", response_model=CalendarSyncListResponse)
def recent_calendar_syncs(
    request: Request,
    session: Annotated[Session, Depends(get_db_session)],
    limit: int = 20,
) -> CalendarSyncListResponse:
    organisation = _control_organisation(request, session)
    safe_limit = max(1, min(limit, 50))
    rows = session.execute(
        select(CalendarSync, Appointment.reference)
        .outerjoin(Appointment, Appointment.id == CalendarSync.appointment_id)
        .where(CalendarSync.organisation_id == organisation.id)
        .order_by(CalendarSync.updated_at.desc(), CalendarSync.id.desc())
        .limit(safe_limit)
    ).all()
    return CalendarSyncListResponse(
        syncs=[_calendar_sync_item(sync, reference) for sync, reference in rows]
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


def _voice_session_summary(item: SafeVoiceSessionItem) -> VoiceSessionSummary:
    return VoiceSessionSummary(
        id=item.id,
        voice_session_id=item.voice_session_id,
        thread_id=item.thread_id,
        channel=item.channel,
        status=item.status,
        outcome_type=item.outcome_type,
        outcome_status=item.outcome_status,
        started_at=item.started_at,
        ended_at=item.ended_at,
        duration_seconds=item.duration_seconds,
        interruption_count=item.interruption_count,
        latency=VoiceLatencyResponse(**item.latency),
        failure_category=item.failure_category,
        failure_message=item.failure_message,
    )


def _voice_session_detail(item: SafeVoiceSessionDetail) -> VoiceSessionDetailResponse:
    return VoiceSessionDetailResponse(
        id=item.id,
        voice_session_id=item.voice_session_id,
        thread_id=item.thread_id,
        channel=item.channel,
        status=item.status,
        conversation_id=item.conversation_id,
        started_at=item.started_at,
        ended_at=item.ended_at,
        duration_seconds=item.duration_seconds,
        interruption_count=item.interruption_count,
        latency=VoiceLatencyResponse(**item.latency),
        failure_category=item.failure_category,
        failure_message=item.failure_message,
        outcome=item.outcome,
    )


def _knowledge_search_response(answer: KnowledgeAnswer) -> KnowledgeSearchResponse:
    return KnowledgeSearchResponse(
        answer=answer.answer,
        fallback=answer.fallback,
        top_score=answer.top_score,
        sources=[
            KnowledgeSourceSummary(
                document_id=hit.source.document_id,
                title=hit.source.title,
                category=hit.source.category,
                source_label=hit.source.source_label,
                score=hit.score,
            )
            for hit in answer.hits
        ],
    )


def _control_organisation(request: Request, session: Session) -> Organisation:
    slug = request.app.state.settings.demo_organisation_slug
    organisation = session.scalar(select(Organisation).where(Organisation.slug == slug))
    if organisation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Demo organisation is not configured.",
        )
    return organisation


def _reminder_item(
    reminder: AppointmentReminder,
    appointment_reference: str | None,
) -> ReminderItem:
    return ReminderItem(
        id=reminder.id,
        appointment_reference=appointment_reference,
        reminder_type=reminder.reminder_type,
        channel=reminder.channel,
        provider=reminder.provider,
        provider_message_id=reminder.provider_message_id,
        status=reminder.status,
        scheduled_for=reminder.scheduled_for.isoformat(),
        processed_at=reminder.processed_at.isoformat() if reminder.processed_at else None,
        sent_at=reminder.sent_at.isoformat() if reminder.sent_at else None,
        attempt_count=reminder.attempt_count,
        failure_reason=reminder.failure_reason,
    )


def _calendar_sync_item(sync: CalendarSync, appointment_reference: str | None) -> CalendarSyncItem:
    return CalendarSyncItem(
        id=sync.id,
        appointment_reference=appointment_reference,
        provider=sync.provider,
        operation=sync.operation,
        status=sync.status,
        external_event_id=sync.external_event_id,
        requested_at=sync.requested_at.isoformat(),
        processed_at=sync.processed_at.isoformat() if sync.processed_at else None,
        synced_at=sync.synced_at.isoformat() if sync.synced_at else None,
        attempt_count=sync.attempt_count,
        last_error=sync.last_error,
    )
