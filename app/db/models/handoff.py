"""Durable human handoff queue models."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Identity,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base

HANDOFF_STATUSES = ("REQUESTED", "ACKNOWLEDGED", "RESOLVED", "CANCELLED")


class HumanHandoff(Base):
    """A tenant-scoped request for staff/operator attention."""

    __tablename__ = "human_handoffs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('REQUESTED', 'ACKNOWLEDGED', 'RESOLVED', 'CANCELLED')",
            name="valid_human_handoff_status",
        ),
        UniqueConstraint(
            "organisation_id",
            "thread_id",
            "status",
            name="uq_open_handoff_thread_status",
        ),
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
    thread_id: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    channel: Mapped[str] = mapped_column(String(32), nullable=False)
    reason: Mapped[str] = mapped_column(String(120), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="REQUESTED",
        server_default="REQUESTED",
        index=True,
    )
    customer_reference: Mapped[str | None] = mapped_column(String(80))
    callback_requested: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default="false",
    )
    context_summary: Mapped[str | None] = mapped_column(Text)
    requested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )
