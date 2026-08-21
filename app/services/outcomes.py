"""Durable conversation outcomes and operational observability service."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, sessionmaker

from app.agent.model_registry import resolve_model_profile
from app.core.config import Settings
from app.db.models.ai import AIConversation, AIMessage, ConversationOutcome, VoiceSession
from app.db.models.appointment import (
    Appointment,
    AppointmentReminder,
    CalendarSync,
    Location,
    Service,
    Staff,
)
from app.db.models.handoff import HumanHandoff
from app.db.models.tenancy import Organisation
from app.services.calendar_sync import CalendarSyncService
from app.voice.contracts import TurnLatencyMetrics

logger = logging.getLogger(__name__)

# Mask phone numbers in text (e.g. +94770000003 or 0770000003 -> ******0003)
PHONE_REGEX = re.compile(r"(?:\+?\d{1,4}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?)?\d{3}[\s-]?\d{4}")


def mask_phone_number(phone: str | None) -> str | None:
    """Mask phone number keeping only the last 4 digits."""
    if not phone:
        return None
    digits = re.sub(r"\D", "", phone)
    if len(digits) < 4:
        return "****"
    masked = "*" * (len(phone) - 4) + phone[-4:]
    # Ensure at least 4 asterisks
    if not masked.startswith("*"):
        masked = "****" + phone[-4:]
    return masked


def mask_pii_in_text(text: str | None) -> str | None:
    """Mask phone numbers found inside arbitrary message text."""
    if not text:
        return text

    def _replace_match(match: re.Match) -> str:
        val = match.group(0)
        digits = re.sub(r"\D", "", val)
        if len(digits) >= 7:
            return mask_phone_number(val) or val
        return val

    return PHONE_REGEX.sub(_replace_match, text)


@dataclass(frozen=True)
class SafeConversationItem:
    id: int
    thread_id: str
    channel: str
    status: str
    outcome_type: str
    summary: str | None
    appointment_reference: str | None
    handoff_id: int | None
    customer_phone_masked: str | None
    started_at: str
    last_activity_at: str
    message_count: int


@dataclass(frozen=True)
class SafeConversationDetail:
    id: int
    thread_id: str
    channel: str
    status: str
    outcome_type: str
    summary: str | None
    appointment_reference: str | None
    handoff_id: int | None
    customer_phone_masked: str | None
    started_at: str
    last_activity_at: str
    messages: list[dict[str, str]]
    outcomes: list[dict[str, Any]]


@dataclass(frozen=True)
class SafeVoiceSessionItem:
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
    latency: dict[str, float | None]
    failure_category: str | None
    failure_message: str | None


@dataclass(frozen=True)
class SafeVoiceSessionDetail:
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
    latency: dict[str, float | None]
    failure_category: str | None
    failure_message: str | None
    outcome: dict[str, Any] | None


class OperationCount(BaseModel):
    category: str
    count: int


class OperationsSummary(BaseModel):
    organisation_slug: str
    total_conversations: int
    active_handoffs: int
    booked_count: int
    rescheduled_count: int
    cancelled_count: int
    failed_interactions: int
    integration_issues: int


class OperationalFailureItem(BaseModel):
    id: str
    component: str
    failure_type: str
    status: str
    safe_error_message: str
    occurred_at: str
    reference: str | None = None


class IntegrationStatusItem(BaseModel):
    name: str
    category: str
    status: str  # "CONFIGURED", "MANUAL_SETUP_REQUIRED", "ACTIVE", "READY"
    details: str


@dataclass(frozen=True)
class ThreadAppointmentRecall:
    """Trusted, DB-grounded appointment facts for a same-thread recall answer."""

    reference: str
    status: str
    service_name: str
    staff_name: str
    location_name: str | None
    start_time: datetime
    end_time: datetime


class ConversationOutcomeService:
    """Tenant-scoped service for recording interaction outcomes and querying operational data."""

    def __init__(
        self,
        *,
        organisation_slug: str,
        session_factory: sessionmaker[Session] | None = None,
        now_factory: Callable[[], datetime] | None = None,
    ) -> None:
        self._organisation_slug = organisation_slug
        self._session_factory = session_factory
        self._now_factory = now_factory or (lambda: datetime.now(timezone.utc))

    def _organisation_id(self, session: Session) -> int:
        org_id = session.scalar(
            select(Organisation.id).where(Organisation.slug == self._organisation_slug)
        )
        if org_id is None:
            raise RuntimeError(f"Organisation '{self._organisation_slug}' does not exist.")
        return org_id

    @staticmethod
    def _sqlite_next_id(session: Session, model: type) -> int | None:
        bind = session.get_bind()
        if bind is not None and bind.dialect.name == "sqlite":
            current_max = session.scalar(select(func.max(model.id)))
            return (current_max or 0) + 1
        return None

    @staticmethod
    def _latency_dict(metrics: TurnLatencyMetrics | None) -> dict[str, float | None]:
        if metrics is None:
            return {
                "speech_end_to_transcript_ms": None,
                "transcript_to_agent_response_ms": None,
                "agent_response_to_first_audio_ms": None,
                "speech_end_to_first_audio_ms": None,
            }
        return metrics.as_dict()

    @staticmethod
    def _utc(value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    @staticmethod
    def _isoformat_utc(value: datetime | None) -> str:
        if value is None:
            return ""
        normalized = ConversationOutcomeService._utc(value)
        if normalized is None:
            return ""
        return normalized.isoformat(timespec="seconds").replace("+00:00", "Z")

    def _voice_outcome_payload(
        self,
        outcome: ConversationOutcome | None,
    ) -> dict[str, Any] | None:
        if outcome is None:
            return None
        return {
            "id": outcome.id,
            "thread_id": outcome.thread_id,
            "outcome_type": outcome.outcome_type,
            "status": outcome.status,
            "summary": outcome.summary,
            "failure_code": outcome.failure_code,
            "failure_reason": outcome.failure_reason,
            "created_at": self._isoformat_utc(outcome.created_at),
        }

    def get_current_appointment_for_thread(
        self,
        session: Session,
        *,
        thread_id: str,
    ) -> ThreadAppointmentRecall | None:
        """Return the trusted, persisted appointment this SAME thread most
        recently booked or rescheduled - never any other thread's booking.

        This is the sole grounding source for retrospective in-conversation
        questions like "What appointment did I just book?": it is scoped
        strictly to `thread_id` (the caller's own conversation/workflow
        state), so it cannot be used to retrieve an unrelated customer's
        appointment - a customer can only recall what their own thread
        actually did, never look anyone else's booking up this way.
        """

        organisation_id = self._organisation_id(session)
        outcome = session.scalar(
            select(ConversationOutcome)
            .where(
                ConversationOutcome.organisation_id == organisation_id,
                ConversationOutcome.thread_id == thread_id,
                ConversationOutcome.outcome_type.in_(("BOOKED", "RESCHEDULED")),
                ConversationOutcome.appointment_id.is_not(None),
            )
            .order_by(ConversationOutcome.id.desc())
        )
        if outcome is None or outcome.appointment_id is None:
            return None
        row = session.execute(
            select(Appointment, Service.name, Staff.name, Location.name)
            .join(Service, Service.id == Appointment.service_id)
            .join(Staff, Staff.id == Appointment.staff_id)
            .outerjoin(Location, Location.id == Appointment.location_id)
            .where(Appointment.id == outcome.appointment_id)
        ).first()
        if row is None:
            return None
        appointment, service_name, staff_name, location_name = row
        return ThreadAppointmentRecall(
            reference=appointment.reference,
            status=appointment.status,
            service_name=service_name,
            staff_name=staff_name,
            location_name=location_name,
            start_time=appointment.start_time,
            end_time=appointment.end_time,
        )

    def _resolve_voice_session_outcome(
        self,
        session: Session,
        voice_session: VoiceSession,
    ) -> ConversationOutcome | None:
        if voice_session.final_outcome_id is not None:
            linked = session.scalar(
                select(ConversationOutcome).where(
                    ConversationOutcome.id == voice_session.final_outcome_id
                )
            )
            if linked is not None:
                return linked
        if voice_session.thread_id is None:
            return None
        return session.scalar(
            select(ConversationOutcome)
            .where(
                ConversationOutcome.organisation_id == voice_session.organisation_id,
                ConversationOutcome.thread_id == voice_session.thread_id,
            )
            .order_by(ConversationOutcome.id.desc())
        )

    def record_outcome(
        self,
        session: Session,
        *,
        thread_id: str,
        outcome_type: str,
        status: str = "SUCCESS",
        channel: str = "CHAT",
        summary: str | None = None,
        appointment_id: int | None = None,
        handoff_id: int | None = None,
        failure_code: str | None = None,
        failure_reason: str | None = None,
        idempotency_key: str,
    ) -> ConversationOutcome | None:
        """Safely record a durable outcome. Never throws or rolls back business operations."""
        try:
            organisation_id = self._organisation_id(session)
            existing = session.scalar(
                select(ConversationOutcome).where(
                    ConversationOutcome.idempotency_key == idempotency_key
                )
            )
            if existing is not None:
                return existing

            conversation = session.scalar(
                select(AIConversation).where(AIConversation.thread_id == thread_id)
            )
            outcome = ConversationOutcome(
                id=self._sqlite_next_id(session, ConversationOutcome),
                organisation_id=organisation_id,
                conversation_id=conversation.id if conversation is not None else None,
                thread_id=thread_id,
                channel=channel,
                outcome_type=outcome_type,
                status=status,
                summary=summary,
                appointment_id=appointment_id,
                handoff_id=handoff_id,
                failure_code=failure_code,
                failure_reason=failure_reason[:1000] if failure_reason else None,
                idempotency_key=idempotency_key,
            )
            session.add(outcome)
            session.flush()
            return outcome
        except Exception as exc:
            logger.warning(
                "conversation_outcome_record_failed thread_id=%s outcome_type=%s error=%s",
                thread_id,
                outcome_type,
                exc,
            )
            return None

    def record_voice_session_started(
        self,
        *,
        voice_session_id: str,
        thread_id: str | None,
        channel: str = "WEBRTC",
        status: str = "IDLE",
    ) -> None:
        """Create one durable browser voice session row if missing."""

        if self._session_factory is None:
            return
        try:
            with self._session_factory() as session:
                organisation_id = self._organisation_id(session)
                existing = session.scalar(
                    select(VoiceSession).where(
                        VoiceSession.voice_session_id == voice_session_id
                    )
                )
                if existing is None:
                    conversation = None
                    if thread_id:
                        conversation = session.scalar(
                            select(AIConversation).where(AIConversation.thread_id == thread_id)
                        )
                    existing = VoiceSession(
                        id=self._sqlite_next_id(session, VoiceSession),
                        organisation_id=organisation_id,
                        conversation_id=conversation.id if conversation is not None else None,
                        voice_session_id=voice_session_id,
                        thread_id=thread_id,
                        channel=channel,
                        status=status,
                    )
                    session.add(existing)
                else:
                    if thread_id and not existing.thread_id:
                        existing.thread_id = thread_id
                    existing.channel = channel
                    existing.status = status
                session.commit()
        except Exception as exc:
            logger.warning(
                "voice_session_start_record_failed voice_session_id=%s error=%s",
                voice_session_id,
                exc,
            )

    def update_voice_session(
        self,
        *,
        voice_session_id: str,
        thread_id: str | None = None,
        status: str | None = None,
        interruption_delta: int = 0,
        latency: TurnLatencyMetrics | None = None,
        failure_category: str | None = None,
        failure_message: str | None = None,
    ) -> None:
        """Update non-terminal browser voice observability safely."""

        if self._session_factory is None:
            return
        try:
            with self._session_factory() as session:
                row = session.scalar(
                    select(VoiceSession).where(
                        VoiceSession.voice_session_id == voice_session_id
                    )
                )
                if row is None:
                    organisation_id = self._organisation_id(session)
                    conversation = None
                    if thread_id:
                        conversation = session.scalar(
                            select(AIConversation).where(AIConversation.thread_id == thread_id)
                        )
                    row = VoiceSession(
                        id=self._sqlite_next_id(session, VoiceSession),
                        organisation_id=organisation_id,
                        conversation_id=conversation.id if conversation is not None else None,
                        voice_session_id=voice_session_id,
                        thread_id=thread_id,
                        status=status or "IDLE",
                    )
                    session.add(row)
                    session.flush()
                if thread_id:
                    row.thread_id = thread_id
                    conversation = session.scalar(
                        select(AIConversation).where(AIConversation.thread_id == thread_id)
                    )
                    if conversation is not None:
                        row.conversation_id = conversation.id
                if status is not None:
                    row.status = status
                if interruption_delta:
                    row.interruption_count = max(
                        0, int(row.interruption_count) + int(interruption_delta)
                    )
                if latency is not None:
                    metrics = latency.as_dict()
                    row.speech_end_to_transcript_ms = metrics[
                        "speech_end_to_transcript_ms"
                    ]
                    row.transcript_to_agent_response_ms = metrics[
                        "transcript_to_agent_response_ms"
                    ]
                    row.agent_response_to_first_audio_ms = metrics[
                        "agent_response_to_first_audio_ms"
                    ]
                    row.speech_end_to_first_audio_ms = metrics[
                        "speech_end_to_first_audio_ms"
                    ]
                if failure_category is not None:
                    row.failure_category = failure_category[:64]
                if failure_message is not None:
                    row.failure_message = failure_message[:1000]
                session.commit()
        except Exception as exc:
            logger.warning(
                "voice_session_update_failed voice_session_id=%s error=%s",
                voice_session_id,
                exc,
            )

    def finalize_voice_session(
        self,
        *,
        voice_session_id: str,
        thread_id: str | None,
        status: str,
        started_at: datetime | None,
        ended_at: datetime | None = None,
        interruption_count: int = 0,
        latency: TurnLatencyMetrics | None = None,
        failure_category: str | None = None,
        failure_message: str | None = None,
        had_user_text: bool = False,
        had_assistant_text: bool = False,
    ) -> None:
        """Finalize one session idempotently and link or create a safe outcome."""

        if self._session_factory is None:
            return
        try:
            with self._session_factory() as session:
                organisation_id = self._organisation_id(session)
                row = session.scalar(
                    select(VoiceSession).where(
                        VoiceSession.voice_session_id == voice_session_id
                    )
                )
                if row is None:
                    row = VoiceSession(
                        id=self._sqlite_next_id(session, VoiceSession),
                        organisation_id=organisation_id,
                        voice_session_id=voice_session_id,
                        thread_id=thread_id,
                        channel="WEBRTC",
                        status=status,
                        interruption_count=interruption_count,
                    )
                    session.add(row)
                    session.flush()
                if row.ended_at is not None:
                    return

                if thread_id:
                    row.thread_id = thread_id
                    conversation = session.scalar(
                        select(AIConversation).where(AIConversation.thread_id == thread_id)
                    )
                    if conversation is not None:
                        row.conversation_id = conversation.id

                finished_at = self._utc(ended_at or self._now_factory())
                started = self._utc(started_at) or self._utc(row.started_at)
                if started_at is not None:
                    row.started_at = started or row.started_at
                row.status = status
                row.ended_at = finished_at
                row.interruption_count = max(interruption_count, row.interruption_count)
                if started and finished_at:
                    row.duration_seconds = max(
                        0.0,
                        round((finished_at - started).total_seconds(), 3),
                    )
                if latency is not None:
                    metrics = latency.as_dict()
                    row.speech_end_to_transcript_ms = metrics[
                        "speech_end_to_transcript_ms"
                    ]
                    row.transcript_to_agent_response_ms = metrics[
                        "transcript_to_agent_response_ms"
                    ]
                    row.agent_response_to_first_audio_ms = metrics[
                        "agent_response_to_first_audio_ms"
                    ]
                    row.speech_end_to_first_audio_ms = metrics[
                        "speech_end_to_first_audio_ms"
                    ]
                if failure_category is not None:
                    row.failure_category = failure_category[:64]
                if failure_message is not None:
                    row.failure_message = failure_message[:1000]

                outcome = self._resolve_voice_session_outcome(session, row)
                if outcome is None and row.thread_id:
                    if row.status == "ERROR":
                        outcome = self.record_outcome(
                            session,
                            thread_id=row.thread_id,
                            outcome_type="FAILED",
                            status="FAILED",
                            channel=row.channel,
                            summary="Browser voice session failed.",
                            failure_code=row.failure_category or "VOICE_SESSION_ERROR",
                            failure_reason=row.failure_message,
                            idempotency_key=f"voice-session-failed-{voice_session_id}",
                        )
                    elif had_assistant_text:
                        outcome = self.record_outcome(
                            session,
                            thread_id=row.thread_id,
                            outcome_type="INFORMATION_PROVIDED",
                            status="SUCCESS",
                            channel=row.channel,
                            summary="Browser voice session completed without a write operation.",
                            idempotency_key=f"voice-session-info-{voice_session_id}",
                        )
                    elif had_user_text:
                        outcome = self.record_outcome(
                            session,
                            thread_id=row.thread_id,
                            outcome_type="NO_ACTION",
                            status="SUCCESS",
                            channel=row.channel,
                            summary="Browser voice session ended without a completed agent response.",
                            idempotency_key=f"voice-session-no-action-{voice_session_id}",
                        )
                if outcome is not None:
                    row.final_outcome_id = outcome.id
                session.commit()
        except Exception as exc:
            logger.warning(
                "voice_session_finalize_failed voice_session_id=%s error=%s",
                voice_session_id,
                exc,
            )

    def list_recent_voice_sessions(
        self,
        session: Session,
        *,
        limit: int = 20,
    ) -> list[SafeVoiceSessionItem]:
        """Return safe recent browser voice sessions for the control UI."""

        organisation_id = self._organisation_id(session)
        safe_limit = max(1, min(limit, 50))
        rows = session.scalars(
            select(VoiceSession)
            .where(VoiceSession.organisation_id == organisation_id)
            .order_by(VoiceSession.started_at.desc(), VoiceSession.id.desc())
            .limit(safe_limit)
        ).all()
        items: list[SafeVoiceSessionItem] = []
        for row in rows:
            outcome = self._resolve_voice_session_outcome(session, row)
            items.append(
                SafeVoiceSessionItem(
                    id=row.id,
                    voice_session_id=row.voice_session_id,
                    thread_id=row.thread_id,
                    channel=row.channel,
                    status=row.status,
                    outcome_type=outcome.outcome_type if outcome else None,
                    outcome_status=outcome.status if outcome else None,
                    started_at=self._isoformat_utc(row.started_at),
                    ended_at=self._isoformat_utc(row.ended_at) if row.ended_at else None,
                    duration_seconds=row.duration_seconds,
                    interruption_count=row.interruption_count,
                    latency={
                        "speech_end_to_transcript_ms": row.speech_end_to_transcript_ms,
                        "transcript_to_agent_response_ms": row.transcript_to_agent_response_ms,
                        "agent_response_to_first_audio_ms": row.agent_response_to_first_audio_ms,
                        "speech_end_to_first_audio_ms": row.speech_end_to_first_audio_ms,
                    },
                    failure_category=row.failure_category,
                    failure_message=row.failure_message,
                )
            )
        return items

    def get_voice_session_detail(
        self,
        session: Session,
        *,
        voice_session_id: str,
    ) -> SafeVoiceSessionDetail | None:
        """Return safe control detail for one browser voice session."""

        organisation_id = self._organisation_id(session)
        row = session.scalar(
            select(VoiceSession).where(
                VoiceSession.organisation_id == organisation_id,
                VoiceSession.voice_session_id == voice_session_id,
            )
        )
        if row is None:
            return None
        outcome = self._resolve_voice_session_outcome(session, row)
        return SafeVoiceSessionDetail(
            id=row.id,
            voice_session_id=row.voice_session_id,
            thread_id=row.thread_id,
            channel=row.channel,
            status=row.status,
            conversation_id=row.conversation_id,
            started_at=self._isoformat_utc(row.started_at),
            ended_at=self._isoformat_utc(row.ended_at) if row.ended_at else None,
            duration_seconds=row.duration_seconds,
            interruption_count=row.interruption_count,
            latency={
                "speech_end_to_transcript_ms": row.speech_end_to_transcript_ms,
                "transcript_to_agent_response_ms": row.transcript_to_agent_response_ms,
                "agent_response_to_first_audio_ms": row.agent_response_to_first_audio_ms,
                "speech_end_to_first_audio_ms": row.speech_end_to_first_audio_ms,
            },
            failure_category=row.failure_category,
            failure_message=row.failure_message,
            outcome=self._voice_outcome_payload(outcome),
        )

    def list_recent_conversations(
        self,
        session: Session,
        *,
        limit: int = 20,
    ) -> list[SafeConversationItem]:
        """Return safe recent conversations with their latest outcome and masked details."""
        organisation_id = self._organisation_id(session)
        safe_limit = max(1, min(limit, 50))

        # Query conversations that have messages or outcomes in this organisation
        # If SQLite or Postgres, we join through AIConversation
        conversations = session.scalars(
            select(AIConversation)
            .order_by(AIConversation.updated_at.desc(), AIConversation.id.desc())
            .limit(safe_limit)
        ).all()

        results: list[SafeConversationItem] = []
        for conv in conversations:
            # Load latest outcome for this conversation/thread
            outcome = session.scalar(
                select(ConversationOutcome)
                .where(
                    ConversationOutcome.organisation_id == organisation_id,
                    or_(
                        ConversationOutcome.conversation_id == conv.id,
                        ConversationOutcome.thread_id == conv.thread_id,
                    ),
                )
                .order_by(ConversationOutcome.id.desc())
            )

            # Appointment reference if linked
            appointment_reference = None
            if outcome is not None and outcome.appointment_id:
                appointment = session.scalar(
                    select(Appointment).where(Appointment.id == outcome.appointment_id)
                )
                if appointment is not None:
                    appointment_reference = appointment.reference

            # Count messages
            msg_count = session.scalar(
                select(func.count(AIMessage.id)).where(AIMessage.conversation_id == conv.id)
            ) or 0

            # Find customer phone if present in appointment or handoff
            customer_phone = None
            if outcome is not None and outcome.handoff_id:
                handoff = session.scalar(
                    select(HumanHandoff).where(HumanHandoff.id == outcome.handoff_id)
                )
                if handoff is not None:
                    customer_phone = handoff.customer_reference

            results.append(
                SafeConversationItem(
                    id=conv.id,
                    thread_id=conv.thread_id,
                    channel=outcome.channel if outcome else "CHAT",
                    status=conv.status.upper(),
                    outcome_type=outcome.outcome_type if outcome else "NO_ACTION",
                    summary=outcome.summary if outcome else "General interaction.",
                    appointment_reference=appointment_reference,
                    handoff_id=outcome.handoff_id if outcome else None,
                    customer_phone_masked=mask_phone_number(customer_phone),
                    started_at=self._isoformat_utc(conv.started_at),
                    last_activity_at=self._isoformat_utc(conv.updated_at),
                    message_count=msg_count,
                )
            )

        return results

    def get_conversation_detail(
        self,
        session: Session,
        *,
        thread_id: str,
    ) -> SafeConversationDetail | None:
        """Return safe transcript and outcomes for one conversation thread."""
        organisation_id = self._organisation_id(session)
        conv = session.scalar(
            select(AIConversation).where(AIConversation.thread_id == thread_id)
        )
        if conv is None:
            return None

        # Safe visible messages only (role user and assistant)
        raw_messages = session.scalars(
            select(AIMessage)
            .where(
                AIMessage.conversation_id == conv.id,
                AIMessage.role.in_(("user", "assistant")),
            )
            .order_by(AIMessage.id.asc())
        ).all()

        safe_messages = [
            {
                "id": str(msg.id),
                "role": msg.role,
                "content": mask_pii_in_text(msg.content) or "",
                "created_at": self._isoformat_utc(msg.created_at),
            }
            for msg in raw_messages
        ]

        # Outcomes
        outcomes_rows = session.scalars(
            select(ConversationOutcome)
            .where(
                ConversationOutcome.organisation_id == organisation_id,
                or_(
                    ConversationOutcome.conversation_id == conv.id,
                    ConversationOutcome.thread_id == conv.thread_id,
                ),
            )
            .order_by(ConversationOutcome.id.asc())
        ).all()

        safe_outcomes = [
            {
                "id": out.id,
                "outcome_type": out.outcome_type,
                "status": out.status,
                "summary": out.summary,
                "failure_code": out.failure_code,
                "failure_reason": out.failure_reason,
                "created_at": self._isoformat_utc(out.created_at),
            }
            for out in outcomes_rows
        ]

        latest_outcome = outcomes_rows[-1] if outcomes_rows else None
        appointment_reference = None
        if latest_outcome and latest_outcome.appointment_id:
            appt = session.scalar(
                select(Appointment).where(Appointment.id == latest_outcome.appointment_id)
            )
            if appt:
                appointment_reference = appt.reference

        customer_phone = None
        if latest_outcome and latest_outcome.handoff_id:
            ho = session.scalar(
                select(HumanHandoff).where(HumanHandoff.id == latest_outcome.handoff_id)
            )
            if ho:
                customer_phone = ho.customer_reference

        return SafeConversationDetail(
            id=conv.id,
            thread_id=conv.thread_id,
            channel=latest_outcome.channel if latest_outcome else "CHAT",
            status=conv.status.upper(),
            outcome_type=latest_outcome.outcome_type if latest_outcome else "NO_ACTION",
            summary=latest_outcome.summary if latest_outcome else "General interaction.",
            appointment_reference=appointment_reference,
            handoff_id=latest_outcome.handoff_id if latest_outcome else None,
            customer_phone_masked=mask_phone_number(customer_phone),
            started_at=self._isoformat_utc(conv.started_at),
            last_activity_at=self._isoformat_utc(conv.updated_at),
            messages=safe_messages,
            outcomes=safe_outcomes,
        )

    def get_operations_summary(self, session: Session) -> OperationsSummary:
        """Return aggregated operational counts from real database records."""
        organisation_id = self._organisation_id(session)

        total_conversations = session.scalar(
            select(func.count(AIConversation.id))
        ) or 0

        active_handoffs = session.scalar(
            select(func.count(HumanHandoff.id)).where(
                HumanHandoff.organisation_id == organisation_id,
                HumanHandoff.status.in_(("REQUESTED", "ACKNOWLEDGED")),
            )
        ) or 0

        booked_count = session.scalar(
            select(func.count(ConversationOutcome.id)).where(
                ConversationOutcome.organisation_id == organisation_id,
                ConversationOutcome.outcome_type == "BOOKED",
                ConversationOutcome.status == "SUCCESS",
            )
        ) or 0

        rescheduled_count = session.scalar(
            select(func.count(ConversationOutcome.id)).where(
                ConversationOutcome.organisation_id == organisation_id,
                ConversationOutcome.outcome_type == "RESCHEDULED",
                ConversationOutcome.status == "SUCCESS",
            )
        ) or 0

        cancelled_count = session.scalar(
            select(func.count(ConversationOutcome.id)).where(
                ConversationOutcome.organisation_id == organisation_id,
                ConversationOutcome.outcome_type == "CANCELLED",
                ConversationOutcome.status == "SUCCESS",
            )
        ) or 0

        failed_interactions = session.scalar(
            select(func.count(ConversationOutcome.id)).where(
                ConversationOutcome.organisation_id == organisation_id,
                ConversationOutcome.status == "FAILED",
            )
        ) or 0

        failed_syncs = session.scalar(
            select(func.count(CalendarSync.id)).where(
                CalendarSync.organisation_id == organisation_id,
                CalendarSync.status == "FAILED",
            )
        ) or 0

        failed_reminders = session.scalar(
            select(func.count(AppointmentReminder.id)).where(
                AppointmentReminder.organisation_id == organisation_id,
                AppointmentReminder.status == "FAILED",
            )
        ) or 0

        return OperationsSummary(
            organisation_slug=self._organisation_slug,
            total_conversations=total_conversations,
            active_handoffs=active_handoffs,
            booked_count=booked_count,
            rescheduled_count=rescheduled_count,
            cancelled_count=cancelled_count,
            failed_interactions=failed_interactions,
            integration_issues=failed_syncs + failed_reminders,
        )

    def get_recent_failures(
        self,
        session: Session,
        *,
        limit: int = 10,
    ) -> list[OperationalFailureItem]:
        """Return safe recent failure items across calendar sync, reminders, and conversations."""
        organisation_id = self._organisation_id(session)
        safe_limit = max(1, min(limit, 30))
        failures: list[OperationalFailureItem] = []

        # 1. Failed calendar syncs
        calendar_rows = session.execute(
            select(CalendarSync, Appointment.reference)
            .outerjoin(Appointment, Appointment.id == CalendarSync.appointment_id)
            .where(
                CalendarSync.organisation_id == organisation_id,
                CalendarSync.status == "FAILED",
            )
            .order_by(CalendarSync.updated_at.desc(), CalendarSync.id.desc())
            .limit(safe_limit)
        ).all()
        for sync, ref in calendar_rows:
            failures.append(
                OperationalFailureItem(
                    id=f"cal-{sync.id}",
                    component="Google Calendar Sync",
                    failure_type=sync.operation,
                    status="FAILED",
                    safe_error_message=sync.last_error or "Sync failed.",
                    occurred_at=sync.updated_at.isoformat() if sync.updated_at else "",
                    reference=ref,
                )
            )

        # 2. Failed reminders
        reminder_rows = session.execute(
            select(AppointmentReminder, Appointment.reference)
            .outerjoin(Appointment, Appointment.id == AppointmentReminder.appointment_id)
            .where(
                AppointmentReminder.organisation_id == organisation_id,
                AppointmentReminder.status == "FAILED",
            )
            .order_by(AppointmentReminder.updated_at.desc(), AppointmentReminder.id.desc())
            .limit(safe_limit)
        ).all()
        for rem, ref in reminder_rows:
            failures.append(
                OperationalFailureItem(
                    id=f"rem-{rem.id}",
                    component=f"Reminder Delivery ({rem.channel})",
                    failure_type=rem.reminder_type,
                    status="FAILED",
                    safe_error_message=rem.failure_reason or "Notification delivery failed.",
                    occurred_at=rem.updated_at.isoformat() if rem.updated_at else "",
                    reference=ref,
                )
            )

        # 3. Failed conversation outcomes
        outcome_rows = session.scalars(
            select(ConversationOutcome)
            .where(
                ConversationOutcome.organisation_id == organisation_id,
                ConversationOutcome.status == "FAILED",
            )
            .order_by(ConversationOutcome.id.desc())
            .limit(safe_limit)
        ).all()
        for out in outcome_rows:
            failures.append(
                OperationalFailureItem(
                    id=f"conv-{out.id}",
                    component="Conversation Agent",
                    failure_type=out.outcome_type,
                    status="FAILED",
                    safe_error_message=out.failure_reason or "Interaction failed.",
                    occurred_at=out.updated_at.isoformat() if out.updated_at else "",
                    reference=out.thread_id,
                )
            )

        # Sort combined failures by occurred_at desc
        failures.sort(key=lambda x: x.occurred_at, reverse=True)
        return failures[:safe_limit]

    @staticmethod
    def get_integration_statuses(settings: Settings) -> list[IntegrationStatusItem]:
        """Return integration statuses without making network calls or exposing secrets."""
        cal_configured = CalendarSyncService.provider_configured(settings)
        gemini_configured = bool(settings.google_api_key or getattr(settings, "gemini_api_key", None))
        active_model_id = resolve_model_profile(settings.ai_model_profile).model_id

        return [
            IntegrationStatusItem(
                name="AI Provider",
                category="Intelligence",
                status="CONFIGURED" if gemini_configured else "NOT_CONFIGURED",
                details=(
                    f"Active model: {active_model_id}"
                    if gemini_configured
                    else "Deterministic fallback active."
                ),
            ),
            IntegrationStatusItem(
                name="Google Calendar",
                category="Calendar Sync",
                status="CONFIGURED" if cal_configured else "MANUAL_SETUP_REQUIRED",
                details="Transactional outbox with idempotency.",
            ),
            IntegrationStatusItem(
                name="Reminder Automation",
                category="Scheduled Automation",
                status="READY",
                details="Cron-compatible scheduled reminder trigger.",
            ),
            IntegrationStatusItem(
                name="Human Handoff Queue",
                category="Operator Operations",
                status="READY",
                details="Tenant-scoped operator assistance queue.",
            ),
        ]
