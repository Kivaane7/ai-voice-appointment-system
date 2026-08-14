"""Durable human handoff service."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models.handoff import HumanHandoff
from app.db.models.tenancy import Organisation


class HumanHandoffError(RuntimeError):
    """Raised for controlled handoff errors."""


@dataclass(frozen=True)
class HandoffRequestResult:
    handoff: HumanHandoff
    created: bool


class HumanHandoffService:
    """Tenant-scoped operational queue for staff assistance."""

    def __init__(self, *, organisation_slug: str) -> None:
        self._organisation_slug = organisation_slug

    @staticmethod
    def is_explicit_request(message: str) -> bool:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        return bool(
            re.search(
                r"\b(speak|talk|connect)\s+(?:me\s+)?to\s+(?:a\s+)?"
                r"(?:person|human|someone|staff|receptionist)\b"
                r"|\b(?:need|want)\s+(?:a\s+)?(?:human|person|staff)\b"
                r"|\b(?:real person|front desk|human assistance|human)\b",
                normalized,
            )
        )

    def request_handoff(
        self,
        *,
        session: Session,
        conversation_id: int,
        thread_id: str,
        channel: str,
        reason: str,
        context_summary: str | None = None,
        customer_reference: str | None = None,
        callback_requested: bool = False,
    ) -> HandoffRequestResult:
        organisation_id = self._organisation_id(session)
        existing = session.scalar(
            select(HumanHandoff).where(
                HumanHandoff.organisation_id == organisation_id,
                HumanHandoff.thread_id == thread_id,
                HumanHandoff.status.in_(("REQUESTED", "ACKNOWLEDGED")),
            )
        )
        if existing is not None:
            return HandoffRequestResult(existing, created=False)
        handoff = HumanHandoff(
            id=_sqlite_next_id(session, HumanHandoff),
            organisation_id=organisation_id,
            conversation_id=conversation_id,
            thread_id=thread_id,
            channel=channel,
            reason=reason,
            customer_reference=customer_reference,
            callback_requested=callback_requested,
            context_summary=_safe_summary(context_summary),
        )
        session.add(handoff)
        session.flush()
        return HandoffRequestResult(handoff, created=True)

    def list_handoffs(self, *, session: Session) -> list[HumanHandoff]:
        organisation_id = self._organisation_id(session)
        return list(
            session.scalars(
                select(HumanHandoff)
                .where(HumanHandoff.organisation_id == organisation_id)
                .order_by(HumanHandoff.requested_at.desc(), HumanHandoff.id.desc())
            ).all()
        )

    def get_handoff(self, *, session: Session, handoff_id: int) -> HumanHandoff:
        organisation_id = self._organisation_id(session)
        handoff = session.scalar(
            select(HumanHandoff).where(
                HumanHandoff.id == handoff_id,
                HumanHandoff.organisation_id == organisation_id,
            )
        )
        if handoff is None:
            raise HumanHandoffError("Handoff request was not found.")
        return handoff

    def acknowledge(self, *, session: Session, handoff_id: int) -> HumanHandoff:
        handoff = self.get_handoff(session=session, handoff_id=handoff_id)
        if handoff.status == "ACKNOWLEDGED":
            return handoff
        if handoff.status != "REQUESTED":
            raise HumanHandoffError("Only requested handoffs can be acknowledged.")
        handoff.status = "ACKNOWLEDGED"
        handoff.acknowledged_at = datetime.now(timezone.utc)
        session.flush()
        return handoff

    def resolve(self, *, session: Session, handoff_id: int) -> HumanHandoff:
        handoff = self.get_handoff(session=session, handoff_id=handoff_id)
        if handoff.status == "RESOLVED":
            return handoff
        if handoff.status not in {"REQUESTED", "ACKNOWLEDGED"}:
            raise HumanHandoffError("Only open handoffs can be resolved.")
        handoff.status = "RESOLVED"
        handoff.resolved_at = datetime.now(timezone.utc)
        session.flush()
        return handoff

    def _organisation_id(self, session: Session) -> int:
        organisation = session.scalar(
            select(Organisation).where(Organisation.slug == self._organisation_slug)
        )
        if organisation is None:
            raise HumanHandoffError("Organisation was not found.")
        return organisation.id


def _safe_summary(value: str | None) -> str | None:
    if not value:
        return None
    return " ".join(value.split())[:500]


def _sqlite_next_id(session: Session, model: type) -> int | None:
    bind = session.get_bind()
    if bind.dialect.name != "sqlite":
        return None
    current = session.scalar(select(model.id).order_by(model.id.desc()).limit(1)) or 0
    return int(current) + 1
