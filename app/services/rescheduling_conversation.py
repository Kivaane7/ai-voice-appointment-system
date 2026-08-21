"""Deterministic conversational collection for appointment rescheduling."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import calendar
import re
from zoneinfo import ZoneInfo

from sqlalchemy.orm import Session

from app.agent.booking import (
    DisplayedSlotOption,
    SelectedSlot,
    SlotSelectionError,
    TimePreference,
    normalize_customer_phone,
    resolve_displayed_slot_option,
)
from app.agent.rescheduling import RescheduleFlowState, RescheduleProposal
from app.agent.cancellation import (
    AppointmentCandidateSelectionError,
    DisplayedAppointmentCandidate,
    VerifiedAppointment,
    resolve_displayed_appointment_candidate,
)
from app.core.config import get_settings
from app.services.availability import AvailabilityService
from app.services.cancellation import CancellationVerificationService
from app.services.conversation_boundaries import appointment_scope_boundary_response
from app.services.customer_input import CustomerInputError, parse_natural_date, parse_phone_field
from app.services.customer_input import (
    PhonePolicy,
    accumulate_phone_digits,
    normalize_configured_phone,
    normalize_public_reference,
)
from app.services.display_formatting import friendly_date, friendly_time_range

_REFERENCE_PATTERN = re.compile(r"\bAPT-[A-Z0-9]{4,28}\b", re.IGNORECASE)
_PHONE_PATTERN = re.compile(
    r"(?<![A-Za-z0-9-])(?:\+|00)?\d[\d\s().-]{5,}\d(?![A-Za-z0-9-])"
)
_NEUTRAL_FAILURE = "I couldn't verify an active appointment using those details."


@dataclass(frozen=True)
class RescheduleConversationResult:
    response: str
    reschedule_flow: RescheduleFlowState
    pending_proposal: RescheduleProposal | None = None


class RescheduleConversationService:
    """Collect verified source and real target facts before approval."""

    def __init__(
        self,
        *,
        organisation_slug: str,
        business_timezone: str,
        result_limit: int = 3,
        now_factory: Callable[[], datetime] | None = None,
    ) -> None:
        self._organisation_slug = organisation_slug
        self._timezone = ZoneInfo(business_timezone)
        self._result_limit = max(1, min(result_limit, 3))
        self._now_factory = now_factory or (lambda: datetime.now(timezone.utc))

    @staticmethod
    def _is_reschedule_intent(message: str) -> bool:
        normalized = " ".join(message.casefold().split())
        normalized = re.sub(
            r"\b(?:reschdeule|reschdule|rescedule|reshedule|resheddule)\b",
            "reschedule",
            normalized,
        )
        return bool(
            re.search(r"\b(reschedule|rescheduling)\b", normalized)
            or re.search(r"\bmove\b.*(?:\bappointment\b|\bapt-)", normalized)
            or re.search(r"\bchange\b.*\bappointment\b", normalized)
        )

    @staticmethod
    def _is_explicit_cancel_switch(message: str) -> bool:
        """Return True if the user explicitly requests cancellation (not abandon)."""
        normalized = " ".join(message.casefold().split())
        normalized = re.sub(r"\b(?:canel|cancell|cancelll)\b", "cancel", normalized)
        return bool(
            re.search(r"\b(cancel|cancellation)\b", normalized)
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
                RescheduleConversationService._normalize_verification_phone,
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

    @staticmethod
    def _extract_phone_with_accumulation(
        message: str, *, pending_digits: str
    ) -> tuple[str | None, str]:
        """Same shared fragment-accumulation contract booking/cancellation
        use - see accumulate_phone_digits."""

        match = _PHONE_PATTERN.search(message)
        phone_text = match.group(0) if match is not None else message
        return accumulate_phone_digits(
            phone_text,
            pending_digits=pending_digits,
            parse=lambda raw: parse_phone_field(
                raw, RescheduleConversationService._normalize_verification_phone
            ),
        )

    def _parse_date(self, message: str) -> date | None:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        if re.search(r"\b(?:same|current)\s+date\b", normalized):
            return None
        today = self._now_factory().astimezone(self._timezone).date()
        return parse_natural_date(normalized, today=today)

    def _parse_contextual_date(
        self,
        message: str,
        state: RescheduleFlowState,
    ) -> date | None:
        source = state.verified_appointment
        if source is None:
            return self._parse_date(message)
        normalized = " ".join(message.casefold().strip(" .!?").split())
        source_date = source.starts_at.astimezone(self._timezone).date()
        if re.fullmatch(r"(?:to\s+)?(?:the\s+)?next\s+day", normalized):
            return source_date + timedelta(days=1)
        standalone_day = re.fullmatch(
            r"(?:to\s+|on\s+|the\s+)?(\d{1,2})(?:st|nd|rd|th)?",
            normalized,
        )
        if standalone_day is not None:
            day = int(standalone_day.group(1))
            _, max_day = calendar.monthrange(source_date.year, source_date.month)
            if 1 <= day <= max_day and day >= source_date.day:
                return date(source_date.year, source_date.month, day)
            return None
        return self._parse_date(message)

    @staticmethod
    def _parse_time_preference(message: str) -> TimePreference | None:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        normalized = normalized.replace("doesn't", "does not")
        if normalized in {
            "any",
            "anytime",
            "any time",
            "any available time",
            "anything available",
            "whenever",
            "does not matter",
        } or re.search(r"\bany\s+time\b", normalized):
            return "any"
        for preference in ("morning", "afternoon", "evening"):
            if re.search(rf"\b{preference}\b", normalized):
                return preference  # type: ignore[return-value]
        if normalized == "any":
            return "any"
        return None

    @staticmethod
    def _uses_same_date(message: str) -> bool:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        return bool(re.search(r"\b(?:same|current)\s+date\b", normalized))

    @staticmethod
    def _is_available_times_request(message: str) -> bool:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        return bool(
            re.search(r"\b(?:available|any)\s+times?\b", normalized)
            or re.search(r"\btell me\b.*\bavailable\s+time\b", normalized)
            or re.search(r"\bshow\b.*\btimes?\b", normalized)
            or re.search(r"\banything available\b", normalized)
        )

    @staticmethod
    def _is_other_dates_request(message: str) -> bool:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        return bool(
            re.search(r"\b(?:other|different)\s+dates?\b", normalized)
            or re.search(r"\bshow\b.*\bother\s+dates?\b", normalized)
            or re.search(r"\bnext\s+available\s+date\b", normalized)
            or re.search(r"\bwhat\s+else\s+is\s+available\b", normalized)
        )

    def _current_summary(self, state: RescheduleFlowState) -> str:
        appointment = state.verified_appointment
        if appointment is None:
            return ""
        return (
            "I verified your current appointment:\n"
            f"Reference: {appointment.appointment_reference}\n"
            f"Service: {appointment.service_name}\n"
            f"Staff: {appointment.staff_name}\n"
            f"Date: {friendly_date(appointment.starts_at, timezone_name=str(self._timezone))}\n"
            f"Time: {friendly_time_range(appointment.starts_at, appointment.ends_at, timezone_name=str(self._timezone))}\n"
            f"Location: {appointment.location_name or 'Not specified'}"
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

    def _candidate_response(
        self,
        appointments: list[VerifiedAppointment],
        state: RescheduleFlowState,
    ) -> RescheduleConversationResult:
        if len(appointments) == 1:
            updated = state.model_copy(
                update={
                    "appointment_reference": appointments[0].appointment_reference,
                    "normalized_phone": appointments[0].normalized_phone,
                    "verified_appointment": appointments[0],
                    "displayed_appointment_candidates": [],
                },
                deep=True,
            )
            return RescheduleConversationResult(
                self._current_summary(updated)
                + "\nWhat new date would you prefer? You can say tomorrow, "
                "next Tuesday, or use YYYY-MM-DD.",
                updated,
            )
        candidates = [
            self._candidate_from_verified(appointment, ordinal=index)
            for index, appointment in enumerate(appointments, start=1)
        ]
        lines = ["I found more than one eligible appointment. Which one should I reschedule?"]
        for candidate in candidates:
            lines.append(
                f"{candidate.ordinal}. {candidate.public_reference} — "
                f"{candidate.service_name}, "
                f"{friendly_date(candidate.start_time, timezone_name=str(self._timezone))} "
                f"{friendly_time_range(candidate.start_time, candidate.end_time, timezone_name=str(self._timezone))}, "
                f"{candidate.status}"
            )
        return RescheduleConversationResult(
            "\n".join(lines),
            state.model_copy(
                update={
                    "displayed_appointment_candidates": candidates,
                    "verified_appointment": None,
                },
                deep=True,
            ),
        )

    def _display_availability(
        self,
        session: Session,
        state: RescheduleFlowState,
        *,
        include_current_summary: bool = False,
    ) -> RescheduleConversationResult:
        source = state.verified_appointment
        if (
            source is None
            or state.requested_date is None
            or state.time_preference is None
        ):
            return RescheduleConversationResult(
                "Please provide the missing reschedule details.", state
            )
        slots = AvailabilityService(
            session,
            source.organisation_id,
            now_factory=self._now_factory,
        ).get_available_slots(
            service_id=source.service_id,
            requested_date=state.requested_date,
            exclude_appointment_id=source.appointment_id,
            limit=50,
        )
        if state.time_preference != "any":
            windows = {
                "morning": (0, 12),
                "afternoon": (12, 17),
                "evening": (17, 24),
            }
            start_hour, end_hour = windows[state.time_preference]
            slots = [
                slot
                for slot in slots
                if start_hour
                <= slot.starts_at.astimezone(self._timezone).hour
                < end_hour
            ]
        generated_at = self._now_factory()
        def build_displayed(candidate_slots) -> list[DisplayedSlotOption]:
            return [
                DisplayedSlotOption(
                    ordinal=index,
                    organisation_id=source.organisation_id,
                    service_id=source.service_id,
                    service_name=source.service_name,
                    staff_id=slot.staff_id,
                    staff_name=slot.staff_name,
                    location_id=slot.location_id,
                    location_name=slot.location_name,
                    start_time=slot.starts_at,
                    end_time=slot.ends_at,
                    duration_minutes=int(
                        (slot.ends_at - slot.starts_at).total_seconds() // 60
                    ),
                    generated_at=generated_at,
                )
                for index, slot in enumerate(
                    candidate_slots[: self._result_limit], start=1
                )
            ]

        def format_displayed(
            options: list[DisplayedSlotOption],
            *,
            heading: str,
        ) -> str:
            lines = [heading]
            for option in options:
                location = f" at {option.location_name}" if option.location_name else ""
                local_start = option.start_time.astimezone(self._timezone)
                lines.append(
                    f"{option.ordinal}. {friendly_date(local_start)} at "
                    f"{friendly_time_range(option.start_time, option.end_time, timezone_name=str(self._timezone))} - "
                    f"{option.staff_name}{location}"
                )
            lines.append("Reply with first, second, third, earliest, latest, or the option number.")
            return "\n".join(lines)

        displayed = [
            DisplayedSlotOption(
                ordinal=index,
                organisation_id=source.organisation_id,
                service_id=source.service_id,
                service_name=source.service_name,
                staff_id=slot.staff_id,
                staff_name=slot.staff_name,
                location_id=slot.location_id,
                location_name=slot.location_name,
                start_time=slot.starts_at,
                end_time=slot.ends_at,
                duration_minutes=int(
                    (slot.ends_at - slot.starts_at).total_seconds() // 60
                ),
                generated_at=generated_at,
            )
            for index, slot in enumerate(slots[: self._result_limit], start=1)
        ]
        updated = state.model_copy(
            update={"displayed_options": displayed}, deep=True
        )
        prefix = self._current_summary(updated) + "\n" if include_current_summary else ""
        if not displayed:
            if state.time_preference != "any":
                any_time_displayed = build_displayed(
                    AvailabilityService(
                        session,
                        source.organisation_id,
                        now_factory=self._now_factory,
                    ).get_available_slots(
                        service_id=source.service_id,
                        requested_date=state.requested_date,
                        exclude_appointment_id=source.appointment_id,
                        limit=50,
                    )
                )
                if any_time_displayed:
                    fallback_state = state.model_copy(
                        update={
                            "time_preference": "any",
                            "displayed_options": any_time_displayed,
                        },
                        deep=True,
                    )
                    return RescheduleConversationResult(
                        format_displayed(
                            any_time_displayed,
                            heading=(
                                prefix
                                + f"There are no matching {state.time_preference} slots for "
                                f"{source.service_name} on {friendly_date(state.requested_date)}.\n"
                                "The available replacement times on that date are:"
                            ),
                        ),
                        fallback_state,
                    )

            return RescheduleConversationResult(
                prefix
                + f"There are no matching {state.time_preference} slots for "
                f"{source.service_name} on {friendly_date(state.requested_date)}. "
                "Please choose another date or time preference.",
                updated,
            )
        return RescheduleConversationResult(
            format_displayed(
                displayed,
                heading=prefix + "Here are the available replacement times:",
            ),
            updated,
        )

    def _display_next_available_dates(
        self,
        session: Session,
        state: RescheduleFlowState,
    ) -> RescheduleConversationResult:
        source = state.verified_appointment
        if source is None:
            return RescheduleConversationResult(
                "Please provide your appointment reference or the phone number used for the booking.",
                state,
            )
        today = self._now_factory().astimezone(self._timezone).date()
        source_date = source.starts_at.astimezone(self._timezone).date()
        found = []
        availability = AvailabilityService(
            session,
            source.organisation_id,
            now_factory=self._now_factory,
        )
        for offset in range(0, 21):
            candidate_date = today + timedelta(days=offset)
            if candidate_date == source_date:
                continue
            slots = availability.get_available_slots(
                service_id=source.service_id,
                requested_date=candidate_date,
                exclude_appointment_id=source.appointment_id,
                limit=50,
            )
            if slots:
                found.extend(slots)
            if len(found) >= self._result_limit:
                break

        generated_at = self._now_factory()
        displayed = [
            DisplayedSlotOption(
                ordinal=index,
                organisation_id=source.organisation_id,
                service_id=source.service_id,
                service_name=source.service_name,
                staff_id=slot.staff_id,
                staff_name=slot.staff_name,
                location_id=slot.location_id,
                location_name=slot.location_name,
                start_time=slot.starts_at,
                end_time=slot.ends_at,
                duration_minutes=int(
                    (slot.ends_at - slot.starts_at).total_seconds() // 60
                ),
                generated_at=generated_at,
            )
            for index, slot in enumerate(found[: self._result_limit], start=1)
        ]
        updated = state.model_copy(
            update={
                "requested_date": (
                    displayed[0].start_time.astimezone(self._timezone).date()
                    if displayed
                    else state.requested_date
                ),
                "time_preference": "any" if displayed else state.time_preference,
                "displayed_options": displayed,
                "selected_slot": None,
                "proposal": None,
                "confirmation_state": None,
            },
            deep=True,
        )
        if not displayed:
            return RescheduleConversationResult(
                f"I could not find other upcoming dates with availability for {source.service_name}. "
                "Please choose another date or time preference.",
                updated,
            )
        lines = ["Here are the next available replacement times on other dates:"]
        for option in displayed:
            location = f" at {option.location_name}" if option.location_name else ""
            local_start = option.start_time.astimezone(self._timezone)
            lines.append(
                f"{option.ordinal}. {friendly_date(local_start, timezone_name=str(self._timezone))} "
                f"at {friendly_time_range(option.start_time, option.end_time, timezone_name=str(self._timezone))} - "
                f"{option.staff_name}{location}"
            )
        lines.append("Reply with first, second, third, earliest, latest, or the option number.")
        return RescheduleConversationResult("\n".join(lines), updated)

    @staticmethod
    def _informational_interruption_response(
        message: str,
        state: RescheduleFlowState,
    ) -> str | None:
        """Answer harmless replacement-slot questions without clearing state."""

        normalized = " ".join(message.casefold().strip(" .!?").split())
        if not state.displayed_options:
            return None
        if re.search(r"\b(how long|duration)\b", normalized):
            option = state.displayed_options[0]
            service = (
                state.verified_appointment.service_name
                if state.verified_appointment is not None
                else option.service_name
            )
            return f"{service} is {option.duration_minutes} minutes."
        if re.search(r"\b(where|location|place)\b", normalized):
            locations = {
                option.location_name or "Not specified"
                for option in state.displayed_options
            }
            if len(locations) == 1:
                return f"The displayed replacement options are at {locations.pop()}."
            return (
                "The displayed replacement options have these locations: "
                + ", ".join(sorted(locations))
                + "."
            )
        return None

    @staticmethod
    def _out_of_scope_interruption_response(message: str) -> str | None:
        if appointment_scope_boundary_response(message) is None:
            return None
        return (
            "I'm focused on appointment-related help, so I can't help with that. "
            "Your reschedule request is still in progress whenever you're ready to continue."
        )

    def _proposal(
        self,
        *,
        thread_id: str,
        state: RescheduleFlowState,
    ) -> RescheduleConversationResult:
        source = state.verified_appointment
        target = state.selected_slot
        if (
            source is None
            or target is None
            or state.requested_date is None
            or state.time_preference is None
        ):
            return RescheduleConversationResult(
                "Please provide the missing reschedule details.", state
            )
        if (
            source.staff_id == target.staff_id
            and source.location_id == target.location_id
            and source.starts_at == target.start_time
            and source.ends_at == target.end_time
        ):
            return RescheduleConversationResult(
                "The appointment is already scheduled for that slot. "
                "Please choose another option.",
                state.model_copy(update={"selected_slot": None}, deep=True),
            )
        created_at = self._now_factory()
        proposal = RescheduleProposal(
            thread_id=thread_id,
            source_appointment=source,
            target_slot=target,
            requested_date=state.requested_date,
            time_preference=state.time_preference,
            created_at=created_at,
            expires_at=created_at + timedelta(minutes=15),
        )
        updated = state.model_copy(
            update={
                "proposal": proposal,
                "confirmation_state": "pending_confirmation",
            },
            deep=True,
        )
        return RescheduleConversationResult("", updated, proposal)

    def process(
        self,
        *,
        session: Session,
        thread_id: str,
        user_message: str,
        current_state: dict[str, object] | RescheduleFlowState | None,
    ) -> RescheduleConversationResult | None:
        state = RescheduleFlowState.model_validate(current_state or {})
        if state.active and self._is_abandon_intent(user_message):
            return RescheduleConversationResult(
                "Okay, I won't make that change.",
                RescheduleFlowState.new_conversation(),
            )
        # Explicit cancel switch — release this workflow and let cancellation take over.
        if state.active and self._is_explicit_cancel_switch(user_message):
            return None
        if not state.active:
            if not self._is_reschedule_intent(user_message):
                return None
            state = state.model_copy(update={"active": True}, deep=True)

        if re.search(
            r"\b(change|different|another)\b.*\bservice\b",
            user_message,
            flags=re.IGNORECASE,
        ):
            return RescheduleConversationResult(
                "This reschedule flow keeps the same service. To change the "
                "service, please keep this appointment and start a separate booking.",
                state,
            )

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
                    state = state.model_copy(
                        update={
                            "appointment_reference": verified.appointment_reference,
                            "verified_appointment": verified,
                            "displayed_appointment_candidates": [],
                        },
                        deep=True,
                    )

        reference = state.appointment_reference or self._extract_reference(user_message)
        if state.normalized_phone is not None:
            phone, pending_phone_digits = state.normalized_phone, ""
        else:
            phone, pending_phone_digits = self._extract_phone_with_accumulation(
                user_message, pending_digits=state.pending_phone_digits
            )
        parsed_date = self._parse_contextual_date(user_message, state)
        parsed_time = self._parse_time_preference(user_message)
        if parsed_date is None and self._uses_same_date(user_message):
            source = state.verified_appointment
            if source is not None:
                parsed_date = source.starts_at.astimezone(self._timezone).date()
        requested_date = parsed_date or state.requested_date
        time_preference = parsed_time or state.time_preference
        state = state.model_copy(
            update={
                "appointment_reference": reference,
                "normalized_phone": phone,
                "pending_phone_digits": pending_phone_digits,
                "requested_date": requested_date,
                "time_preference": time_preference,
            },
            deep=True,
        )
        if reference is None:
            out_of_scope = self._out_of_scope_interruption_response(user_message)
            if out_of_scope is not None:
                return RescheduleConversationResult(out_of_scope, state)
            if phone is not None:
                appointments = verifier.find_future_active_by_phone(
                    normalized_phone=phone,
                    limit=5,
                )
                if not appointments:
                    return RescheduleConversationResult(
                        _NEUTRAL_FAILURE
                        + " Please provide the appointment reference or phone number again.",
                        RescheduleFlowState(active=True),
                    )
                return self._candidate_response(appointments, state)
            if pending_phone_digits:
                digits_so_far = len(pending_phone_digits)
                return RescheduleConversationResult(
                    f"Got it, I have {digits_so_far} digits so far. Please "
                    "continue with the rest of your phone number.",
                    state,
                )
            return RescheduleConversationResult(
                "Please provide your appointment reference or the phone number used for the booking.",
                state,
            )
        if phone is None:
            if pending_phone_digits:
                digits_so_far = len(pending_phone_digits)
                return RescheduleConversationResult(
                    f"Got it, I have {digits_so_far} digits so far. Please "
                    "continue with the rest of your phone number.",
                    state,
                )
            out_of_scope = self._out_of_scope_interruption_response(user_message)
            if out_of_scope is not None:
                return RescheduleConversationResult(out_of_scope, state)
            return RescheduleConversationResult(
                "What phone number was used for the appointment?", state
            )

        just_verified = state.verified_appointment is None
        if just_verified:
            verified = verifier.verify(
                appointment_reference=reference,
                normalized_phone=phone,
            )
            if verified is None:
                return RescheduleConversationResult(
                    _NEUTRAL_FAILURE
                    + " Please provide the appointment reference and phone number again.",
                    RescheduleFlowState(active=True),
                )
            state = state.model_copy(
                update={"verified_appointment": verified}, deep=True
            )

        if state.requested_date is None:
            if self._is_other_dates_request(user_message):
                return self._display_next_available_dates(session, state)
            out_of_scope = self._out_of_scope_interruption_response(user_message)
            if out_of_scope is not None:
                return RescheduleConversationResult(out_of_scope, state)
            return RescheduleConversationResult(
                self._current_summary(state)
                + "\nWhat new date would you prefer? You can say tomorrow, "
                "next Tuesday, or use YYYY-MM-DD.",
                state,
            )
        if state.time_preference is None:
            out_of_scope = self._out_of_scope_interruption_response(user_message)
            if out_of_scope is not None:
                return RescheduleConversationResult(out_of_scope, state)
            prefix = self._current_summary(state) + "\n" if just_verified else ""
            return RescheduleConversationResult(
                prefix
                + "Do you prefer morning, afternoon, evening, or any available time?",
                state,
            )
        if (
            self._is_available_times_request(user_message)
            and state.requested_date is not None
        ):
            return self._display_availability(
                session,
                state.model_copy(
                    update={"time_preference": "any", "displayed_options": []},
                    deep=True,
                ),
            )
        if self._is_other_dates_request(user_message):
            return self._display_next_available_dates(session, state)
        if not state.displayed_options:
            return self._display_availability(
                session, state, include_current_summary=just_verified
            )

        if state.selected_slot is None:
            informational = self._informational_interruption_response(
                user_message,
                state,
            )
            if informational is not None:
                return RescheduleConversationResult(informational, state)
            out_of_scope = self._out_of_scope_interruption_response(user_message)
            if out_of_scope is not None:
                return RescheduleConversationResult(out_of_scope, state)
            try:
                option = resolve_displayed_slot_option(
                    user_message.strip().rstrip(".!?"),
                    state.displayed_options,
                )
            except SlotSelectionError:
                # A new date or time preference replaces prior displayed slots.
                parsed_date = self._parse_contextual_date(user_message, state)
                parsed_time = self._parse_time_preference(user_message)
                if parsed_date is not None or parsed_time is not None:
                    updated = state.model_copy(
                        update={
                            "requested_date": parsed_date or state.requested_date,
                            "time_preference": parsed_time or state.time_preference,
                            "displayed_options": [],
                        },
                        deep=True,
                    )
                    return self._display_availability(session, updated)
                return RescheduleConversationResult(
                    "Please choose one of the displayed options by number, "
                    "such as first or second.",
                    state,
                )
            selected = SelectedSlot.from_displayed_option(option)
            updated = state.model_copy(
                update={"selected_slot": selected}, deep=True
            )
            return self._proposal(thread_id=thread_id, state=updated)

        return self._proposal(thread_id=thread_id, state=state)
