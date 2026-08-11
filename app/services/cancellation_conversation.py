"""Deterministic conversational collection for appointment cancellation."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import re

from sqlalchemy.orm import Session

from app.agent.booking import normalize_customer_phone
from app.agent.cancellation import CancellationFlowState, CancellationProposal
from app.core.config import get_settings
from app.services.cancellation import CancellationVerificationService
from app.services.customer_input import (
    CustomerInputError,
    PhonePolicy,
    normalize_configured_phone,
    normalize_public_reference,
    parse_phone_field,
)

_REFERENCE_PATTERN = re.compile(r"\bAPT-[A-Z0-9]{4,28}\b", re.IGNORECASE)
_PHONE_PATTERN = re.compile(
    r"(?<![A-Za-z0-9-])(?:\+|00)?\d[\d\s().-]{5,}\d(?![A-Za-z0-9-])"
)
_NEUTRAL_FAILURE = "I couldn't verify an active appointment using those details."


@dataclass(frozen=True)
class CancellationConversationResult:
    response: str
    cancellation_flow: CancellationFlowState
    pending_proposal: CancellationProposal | None = None


class CancellationConversationService:
    """Collect and verify cancellation facts before requesting approval."""

    def __init__(
        self,
        *,
        organisation_slug: str,
        now_factory: Callable[[], datetime] | None = None,
    ) -> None:
        self._organisation_slug = organisation_slug
        self._now_factory = now_factory or (lambda: datetime.now(timezone.utc))

    @staticmethod
    def _is_cancellation_intent(message: str) -> bool:
        normalized = " ".join(message.casefold().split())
        return bool(
            re.search(r"\b(cancel|cancellation)\b.*\bappointment\b", normalized)
            or re.search(r"\bappointment\b.*\b(cancel|cancellation)\b", normalized)
            or re.search(r"\bcancel\b\s+apt-", normalized)
        )

    @staticmethod
    def _extract_reference(message: str) -> str | None:
        try:
            return normalize_public_reference(message)
        except CustomerInputError:
            return None

    @staticmethod
    def _extract_phone(message: str) -> str | None:
        match = _PHONE_PATTERN.search(message)
        phone_text = match.group(0) if match is not None else message
        try:
            return parse_phone_field(
                phone_text,
                CancellationConversationService._normalize_verification_phone,
            )
        except (CustomerInputError, ValueError):
            return None

    @staticmethod
    def _normalize_verification_phone(value: str) -> str:
        settings = get_settings()
        return normalize_configured_phone(
            value,
            generic_normalize=normalize_customer_phone,
            policy=PhonePolicy(
                demo_phone_region=settings.demo_phone_region,
                demo_organisation_slug=settings.demo_organisation_slug,
                organisation_slug=settings.demo_organisation_slug,
            ),
        )

    def process(
        self,
        *,
        session: Session,
        thread_id: str,
        user_message: str,
        current_state: dict[str, object] | CancellationFlowState | None,
    ) -> CancellationConversationResult | None:
        state = CancellationFlowState.model_validate(current_state or {})
        if not state.active:
            if not self._is_cancellation_intent(user_message):
                return None
            state = state.model_copy(update={"active": True}, deep=True)

        reference = state.appointment_reference or self._extract_reference(user_message)
        phone = state.normalized_phone or self._extract_phone(user_message)
        state = state.model_copy(
            update={
                "appointment_reference": reference,
                "normalized_phone": phone,
            },
            deep=True,
        )
        if reference is None:
            return CancellationConversationResult(
                "What is the appointment reference?",
                state,
            )
        if phone is None:
            return CancellationConversationResult(
                "What phone number was used for the appointment?",
                state,
            )

        verified = CancellationVerificationService(
            session,
            organisation_slug=self._organisation_slug,
            now_factory=self._now_factory,
        ).verify(
            appointment_reference=reference,
            normalized_phone=phone,
        )
        if verified is None:
            return CancellationConversationResult(
                _NEUTRAL_FAILURE
                + " Please provide the appointment reference and phone number again.",
                CancellationFlowState(active=True),
            )

        created_at = self._now_factory()
        proposal = CancellationProposal(
            thread_id=thread_id,
            appointment=verified,
            created_at=created_at,
            expires_at=created_at + timedelta(minutes=15),
        )
        updated = state.model_copy(
            update={
                "verified_appointment": verified,
                "proposal": proposal,
                "confirmation_state": "pending_confirmation",
            },
            deep=True,
        )
        return CancellationConversationResult(
            response="",
            cancellation_flow=updated,
            pending_proposal=proposal,
        )
