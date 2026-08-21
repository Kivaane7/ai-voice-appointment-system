"""Deterministic conversational collection for appointment cancellation."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import re

from sqlalchemy.orm import Session

from app.agent.booking import normalize_customer_phone
from app.agent.cancellation import (
    AppointmentCandidateSelectionError,
    CancellationFlowState,
    CancellationProposal,
    DisplayedAppointmentCandidate,
    VerifiedAppointment,
    resolve_displayed_appointment_candidate,
)
from app.core.config import get_settings
from app.services.cancellation import CancellationVerificationService
from app.services.conversation_boundaries import appointment_scope_boundary_response
from app.services.customer_input import (
    CustomerInputError,
    PhonePolicy,
    accumulate_phone_digits,
    normalize_configured_phone,
    normalize_public_reference,
    parse_phone_field,
)
from app.services.display_formatting import friendly_date, friendly_time_range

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


@dataclass(frozen=True)
class ViewAppointmentsConversationResult:
    response: str
    view_appointments_flow: dict[str, object] | None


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
        normalized = re.sub(r"\b(?:canel|cancell|cancelll)\b", "cancel", normalized)
        return bool(
            re.search(r"\b(cancel|cancellation)\b.*\bappointments?\b", normalized)
            or re.search(r"\bappointments?\b.*\b(cancel|cancellation)\b", normalized)
            or re.search(r"\b(cancel|cancellation)\b.*\bbooking\b", normalized)
            or re.search(
                r"\b(cancel|cancellation)\b\s+(?:option\s+)?\d{1,2}\b",
                normalized,
            )
            or re.search(
                r"\b(cancel|cancellation)\b.*\b(first|second|third|this)\b",
                normalized,
            )
            or re.search(r"\bi\s+need\s+to\s+cancel\b", normalized)
            or re.search(r"\bcancel\b\s+apt-", normalized)
            or normalized == "cancel appointment"
        )

    @staticmethod
    def _is_view_appointments_intent(message: str) -> bool:
        normalized = " ".join(message.casefold().split())
        normalized = re.sub(
            r"\b(appoinments?|appointmnts?|appointents?)\b",
            "appointments",
            normalized,
        )
        return bool(
            re.search(
                r"\b(view|show|see|list|check|find)\b.*\b(my\s+)?appointments?\b",
                normalized,
            )
            or re.search(
                r"\b(my\s+)?appointments?\b.*\b(view|show|see|list|check|find)\b",
                normalized,
            )
            or re.fullmatch(r"(?:all\s+)?my\s+appointments?", normalized)
            or (
                re.search(r"\bapt-[a-z0-9]{4,28}\b", normalized)
                and re.search(
                    r"\b(status|confirmed|confirm|active|scheduled|check|whether)\b",
                    normalized,
                )
            )
        )

    @staticmethod
    def _is_abandon_intent(message: str) -> bool:
        normalized = " ".join(
            message.casefold().replace("don't", "dont").strip(" .!?").split()
        )
        return normalized in {
            "never mind",
            "nevermind",
            "stop",
            "forget it",
            "leave it",
            "dont do that",
            "do not do that",
        }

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
    def _extract_phone_with_accumulation(
        message: str, *, pending_digits: str
    ) -> tuple[str | None, str]:
        """Same shared fragment-accumulation contract booking uses (see
        accumulate_phone_digits) - a spoken phone number given across
        several short utterances ("077" ... "123" ... "1234") must resolve
        the same way here as it does during booking, not require the full
        number in one breath."""

        match = _PHONE_PATTERN.search(message)
        phone_text = match.group(0) if match is not None else message
        return accumulate_phone_digits(
            phone_text,
            pending_digits=pending_digits,
            parse=lambda raw: parse_phone_field(
                raw, CancellationConversationService._normalize_verification_phone
            ),
        )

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

    def _candidate_from_verified(
        self,
        appointment: VerifiedAppointment,
        *,
        ordinal: int,
    ) -> DisplayedAppointmentCandidate:
        return DisplayedAppointmentCandidate(
            ordinal=ordinal,
            organisation_id=appointment.organisation_id,
            appointment_id=appointment.appointment_id,
            public_reference=appointment.appointment_reference,
            service_name=appointment.service_name,
            staff_name=appointment.staff_name,
            start_time=appointment.starts_at,
            end_time=appointment.ends_at,
            status=appointment.status,
            location_name=appointment.location_name,
        )

    @staticmethod
    def _format_appointment(appointment: VerifiedAppointment) -> str:
        return (
            f"Reference: {appointment.appointment_reference}\n"
            f"Service: {appointment.service_name}\n"
            f"Staff: {appointment.staff_name}\n"
            f"Date: {friendly_date(appointment.starts_at)}\n"
            f"Time: {friendly_time_range(appointment.starts_at, appointment.ends_at)}\n"
            f"Status: {appointment.status}"
        )

    @classmethod
    def _format_view_appointment(cls, appointment: VerifiedAppointment) -> str:
        location = (
            f"\nLocation: {appointment.location_name}"
            if appointment.location_name
            else ""
        )
        return f"{cls._format_appointment(appointment)}{location}"

    def process_view_appointments(
        self,
        *,
        session: Session,
        user_message: str,
        current_state: dict[str, object] | None,
    ) -> ViewAppointmentsConversationResult | None:
        """Handle a read-only tenant-safe appointment lookup by phone."""

        state = dict(current_state or {})
        active = bool(state.get("active"))
        if not active and not self._is_view_appointments_intent(user_message):
            return None
        normalized_check = re.sub(
            r"\b(?:reschdeule|reschdule|rescedule|reshedule|resheddule)\b",
            "reschedule",
            re.sub(r"\b(?:canel|cancell|cancelll)\b", "cancel", " ".join(user_message.casefold().split())),
        )
        if active and state.get("displayed_appointment_candidates") and re.search(
            r"\b(cancel|cancellation|reschedule|rescheduling|move)\b|\bchange\b.*\bappointment\b",
            normalized_check,
        ):
            return None

        if self._is_abandon_intent(user_message):
            return ViewAppointmentsConversationResult(
                "Okay, I won't look up appointments right now.",
                None,
            )

        state["active"] = True
        if isinstance(state.get("normalized_phone"), str):
            phone = str(state["normalized_phone"])
        else:
            pending_digits = state.get("pending_phone_digits")
            phone, pending_digits = self._extract_phone_with_accumulation(
                user_message,
                pending_digits=pending_digits if isinstance(pending_digits, str) else "",
            )
            state["pending_phone_digits"] = pending_digits
        if phone is None:
            if state.get("pending_phone_digits"):
                digits_so_far = len(str(state["pending_phone_digits"]))
                return ViewAppointmentsConversationResult(
                    f"Got it, I have {digits_so_far} digits so far. Please "
                    "continue with the rest of your phone number.",
                    state,
                )
            return ViewAppointmentsConversationResult(
                "What phone number was used for the appointment?",
                state,
            )

        verifier = CancellationVerificationService(
            session,
            organisation_slug=self._organisation_slug,
            now_factory=self._now_factory,
        )
        appointments = verifier.find_future_active_by_phone(
            normalized_phone=phone,
            limit=5,
        )
        candidates = [
            self._candidate_from_verified(appointment, ordinal=index)
            for index, appointment in enumerate(appointments, start=1)
        ]
        if not appointments:
            return ViewAppointmentsConversationResult(
                "I couldn't find any future active appointments for that phone number.",
                None,
            )
        if len(appointments) == 1:
            return ViewAppointmentsConversationResult(
                "I found this future active appointment:\n"
                + self._format_view_appointment(appointments[0]),
                {
                    "active": True,
                    "normalized_phone": phone,
                    "displayed_appointment_candidates": [
                        candidate.model_dump(mode="json") for candidate in candidates
                    ],
                },
            )

        lines = ["I found more than one future active appointment:"]
        for index, appointment in enumerate(appointments, start=1):
            lines.append(
                f"{index}. {appointment.appointment_reference} — "
                f"{appointment.service_name}, "
                f"{friendly_date(appointment.starts_at)} "
                f"{friendly_time_range(appointment.starts_at, appointment.ends_at)}, "
                f"{appointment.status}"
            )
        return ViewAppointmentsConversationResult(
            "\n".join(lines),
            {
                "active": True,
                "normalized_phone": phone,
                "displayed_appointment_candidates": [
                    candidate.model_dump(mode="json") for candidate in candidates
                ],
            },
        )

    def _proposal(
        self,
        *,
        thread_id: str,
        state: CancellationFlowState,
        appointment: VerifiedAppointment,
    ) -> CancellationConversationResult:
        created_at = self._now_factory()
        proposal = CancellationProposal(
            thread_id=thread_id,
            appointment=appointment,
            created_at=created_at,
            expires_at=created_at + timedelta(minutes=15),
        )
        updated = state.model_copy(
            update={
                "appointment_reference": appointment.appointment_reference,
                "normalized_phone": appointment.normalized_phone,
                "verified_appointment": appointment,
                "displayed_appointment_candidates": [],
                "proposal": proposal,
                "confirmation_state": "pending_confirmation",
            },
            deep=True,
        )
        return CancellationConversationResult("", updated, proposal)

    def _candidate_response(
        self,
        *,
        thread_id: str,
        appointments: list[VerifiedAppointment],
        state: CancellationFlowState,
    ) -> CancellationConversationResult:
        candidates = [
            self._candidate_from_verified(appointment, ordinal=index)
            for index, appointment in enumerate(appointments, start=1)
        ]
        if len(candidates) == 1:
            return self._proposal(
                thread_id=thread_id,
                state=state,
                appointment=appointments[0],
            )
        lines = ["I found more than one eligible appointment. Which one should I cancel?"]
        for candidate in candidates:
            lines.append(
                f"{candidate.ordinal}. {candidate.public_reference} — "
                f"{candidate.service_name}, "
                f"{friendly_date(candidate.start_time)} "
                f"{friendly_time_range(candidate.start_time, candidate.end_time)}, "
                f"{candidate.status}"
            )
        return CancellationConversationResult(
            "\n".join(lines),
            state.model_copy(
                update={
                    "displayed_appointment_candidates": candidates,
                    "verified_appointment": None,
                },
                deep=True,
            ),
        )

    @staticmethod
    def _out_of_scope_interruption_response(message: str) -> str | None:
        if appointment_scope_boundary_response(message) is None:
            return None
        return (
            "I'm focused on appointment-related help, so I can't help with that. "
            "Your cancellation request is still in progress whenever you're ready to continue."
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
        workflow_owned_reference = state.appointment_reference
        if state.active and self._is_abandon_intent(user_message):
            return CancellationConversationResult(
                "Okay, I won't cancel the appointment.",
                CancellationFlowState.new_conversation(),
            )
        if not state.active:
            if not self._is_cancellation_intent(user_message):
                return None
            state = state.model_copy(update={"active": True}, deep=True)

        verifier = CancellationVerificationService(
            session,
            organisation_slug=self._organisation_slug,
            now_factory=self._now_factory,
        )

        if state.displayed_appointment_candidates and state.normalized_phone:
            try:
                candidate = resolve_displayed_appointment_candidate(
                    user_message,
                    state.displayed_appointment_candidates,
                )
            except AppointmentCandidateSelectionError:
                pass
            else:
                verified = verifier.verify(
                    appointment_reference=candidate.public_reference,
                    normalized_phone=state.normalized_phone,
                )
                if verified is not None:
                    return self._proposal(
                        thread_id=thread_id,
                        state=state,
                        appointment=verified,
                    )

        reference = state.appointment_reference or self._extract_reference(user_message)
        if state.normalized_phone is not None:
            phone, pending_phone_digits = state.normalized_phone, ""
        else:
            phone, pending_phone_digits = self._extract_phone_with_accumulation(
                user_message, pending_digits=state.pending_phone_digits
            )
        state = state.model_copy(
            update={
                "appointment_reference": reference,
                "normalized_phone": phone,
                "pending_phone_digits": pending_phone_digits,
            },
            deep=True,
        )
        if reference is None and phone is None:
            if pending_phone_digits:
                digits_so_far = len(pending_phone_digits)
                return CancellationConversationResult(
                    f"Got it, I have {digits_so_far} digits so far. Please "
                    "continue with the rest of your phone number.",
                    state,
                )
            out_of_scope = self._out_of_scope_interruption_response(user_message)
            if out_of_scope is not None:
                return CancellationConversationResult(out_of_scope, state)
            return CancellationConversationResult(
                "Please provide your appointment reference or the phone number used for the booking.",
                state,
            )
        if reference is None and phone is not None:
            appointments = verifier.find_future_active_by_phone(
                normalized_phone=phone,
                limit=5,
            )
            if not appointments:
                return CancellationConversationResult(
                    _NEUTRAL_FAILURE
                    + " Please provide the appointment reference or phone number again.",
                    CancellationFlowState(active=True),
                )
            return self._candidate_response(
                thread_id=thread_id,
                appointments=appointments,
                state=state,
            )
        if phone is None:
            if pending_phone_digits:
                digits_so_far = len(pending_phone_digits)
                return CancellationConversationResult(
                    f"Got it, I have {digits_so_far} digits so far. Please "
                    "continue with the rest of your phone number.",
                    state,
                )
            out_of_scope = self._out_of_scope_interruption_response(user_message)
            if out_of_scope is not None:
                return CancellationConversationResult(out_of_scope, state)
            return CancellationConversationResult(
                "What phone number was used for the appointment?",
                state,
            )

        verified = verifier.verify(
            appointment_reference=reference,
            normalized_phone=phone,
        )
        if verified is None:
            if workflow_owned_reference == reference:
                return CancellationConversationResult(
                    "I couldn't verify that phone number for this appointment. "
                    "Please enter the phone number used for the booking.",
                    CancellationFlowState(
                        active=True,
                        appointment_reference=reference,
                        normalized_phone=None,
                    ),
                )
            return CancellationConversationResult(
                _NEUTRAL_FAILURE
                + " Please provide the appointment reference and phone number again.",
                CancellationFlowState(active=True),
            )

        return self._proposal(thread_id=thread_id, state=state, appointment=verified)
