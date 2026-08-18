"""Persistence models for AI conversations, messages, and execution events."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Identity,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


class AIConversation(Base):
    """One logical conversation identified by a stable agent thread ID."""

    __tablename__ = "ai_conversations"
    __table_args__ = (
        UniqueConstraint("thread_id", name="uq_ai_conversations_thread_id"),
        CheckConstraint(
            "status IN ('active', 'completed', 'failed')",
            name="valid_status",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    thread_id: Mapped[str] = mapped_column(String(128), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="active",
        server_default="active",
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    messages: Mapped[list[AIMessage]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    events: Mapped[list[AIEvent]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class AIMessage(Base):
    """One user, assistant, system, or tool message in a conversation."""

    __tablename__ = "ai_messages"
    __table_args__ = (
        CheckConstraint(
            "role IN ('user', 'assistant', 'system', 'tool')",
            name="valid_role",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    conversation_id: Mapped[int] = mapped_column(
        ForeignKey("ai_conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    conversation: Mapped[AIConversation] = relationship(back_populates="messages")


class AIEvent(Base):
    """Structured audit record for an AI or workflow execution step."""

    __tablename__ = "ai_events"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'succeeded', 'failed')",
            name="valid_status",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    conversation_id: Mapped[int] = mapped_column(
        ForeignKey("ai_conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    intent: Mapped[str | None] = mapped_column(String(128))
    node_name: Mapped[str | None] = mapped_column(String(128))
    tool_name: Mapped[str | None] = mapped_column(String(128))
    model_name: Mapped[str | None] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="pending",
        server_default="pending",
    )
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    conversation: Mapped[AIConversation] = relationship(back_populates="events")


class ConversationOutcome(Base):
    """Durable record of a customer interaction result."""

    __tablename__ = "conversation_outcomes"
    __table_args__ = (
        CheckConstraint(
            "channel IN ('CHAT', 'BROWSER_VOICE', 'WEBRTC', 'PHONE', 'SMS', 'WHATSAPP')",
            name="valid_outcome_channel",
        ),
        CheckConstraint(
            "outcome_type IN ('BOOKED', 'VIEWED_APPOINTMENT', 'CANCELLED', 'RESCHEDULED', "
            "'INFORMATION_PROVIDED', 'HANDOFF_REQUESTED', 'ABANDONED', 'FAILED', 'NO_ACTION')",
            name="valid_outcome_type",
        ),
        CheckConstraint(
            "status IN ('SUCCESS', 'FAILED', 'ABANDONED', 'IN_PROGRESS')",
            name="valid_outcome_status",
        ),
        UniqueConstraint("idempotency_key", name="uq_conversation_outcomes_idempotency_key"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    organisation_id: Mapped[int] = mapped_column(
        ForeignKey("organisations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    conversation_id: Mapped[int | None] = mapped_column(
        ForeignKey("ai_conversations.id", ondelete="SET NULL"),
        index=True,
    )
    thread_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    channel: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="CHAT",
        server_default="CHAT",
    )
    outcome_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="SUCCESS",
        server_default="SUCCESS",
        index=True,
    )
    summary: Mapped[str | None] = mapped_column(Text)
    appointment_id: Mapped[int | None] = mapped_column(
        ForeignKey("appointments.id", ondelete="SET NULL"),
        index=True,
    )
    handoff_id: Mapped[int | None] = mapped_column(
        ForeignKey("human_handoffs.id", ondelete="SET NULL"),
        index=True,
    )
    failure_code: Mapped[str | None] = mapped_column(String(64))
    failure_reason: Mapped[str | None] = mapped_column(Text)
    idempotency_key: Mapped[str] = mapped_column(String(180), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )


class VoiceSession(Base):
    """Durable browser voice session lifecycle record."""

    __tablename__ = "voice_sessions"
    __table_args__ = (
        CheckConstraint(
            "channel IN ('WEBRTC', 'BROWSER_VOICE')",
            name="valid_voice_session_channel",
        ),
        CheckConstraint(
            "status IN ('IDLE', 'LISTENING', 'TRANSCRIBING', 'THINKING', "
            "'SPEAKING', 'INTERRUPTED', 'ENDED', 'ERROR')",
            name="valid_voice_session_status",
        ),
        UniqueConstraint("voice_session_id", name="uq_voice_sessions_voice_session_id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    organisation_id: Mapped[int] = mapped_column(
        ForeignKey("organisations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    conversation_id: Mapped[int | None] = mapped_column(
        ForeignKey("ai_conversations.id", ondelete="SET NULL"),
        index=True,
    )
    final_outcome_id: Mapped[int | None] = mapped_column(
        ForeignKey("conversation_outcomes.id", ondelete="SET NULL"),
        index=True,
    )
    voice_session_id: Mapped[str] = mapped_column(String(80), nullable=False)
    thread_id: Mapped[str | None] = mapped_column(String(128), index=True)
    channel: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="WEBRTC",
        server_default="WEBRTC",
    )
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="IDLE",
        server_default="IDLE",
        index=True,
    )
    interruption_count: Mapped[int] = mapped_column(
        nullable=False,
        default=0,
        server_default="0",
    )
    duration_seconds: Mapped[float | None]
    failure_category: Mapped[str | None] = mapped_column(String(64))
    failure_message: Mapped[str | None] = mapped_column(Text)
    speech_end_to_transcript_ms: Mapped[float | None]
    transcript_to_agent_response_ms: Mapped[float | None]
    agent_response_to_first_audio_ms: Mapped[float | None]
    speech_end_to_first_audio_ms: Mapped[float | None]
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )
