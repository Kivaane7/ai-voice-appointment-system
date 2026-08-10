"""Deterministic conversational collection for controlled appointment booking."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import re
from zoneinfo import ZoneInfo

from sqlalchemy.orm import Session

from app.agent.booking import (
    BookingFlowState,
    BookingProposal,
    CustomerDraft,
    DisplayedSlotOption,
    SelectedSlot,
    SlotSelectionError,
    TimePreference,
    normalize_customer_name,
    normalize_customer_phone,
    resolve_displayed_slot_option,
)
from app.agent.confirmation import parse_confirmation_decision
from app.services.availability import AvailabilityService
from app.services.catalog import (
    AmbiguousServiceError,
    CatalogLookupError,
    CatalogService,
    ServiceNotFoundError,
)
from app.services.customer_identity import CustomerIdentityService


@dataclass(frozen=True)
class BookingConversationResult:
    """One application-controlled booking collection turn."""

    response: str
    booking_flow: BookingFlowState
    pending_proposal: BookingProposal | None = None


class BookingConversationService:
    """Collect exact booking data without granting the model write authority."""

    def __init__(
        self,
        *,
        organisation_slug: str,
        business_timezone: str,
        result_limit: int = 5,
        now_factory: Callable[[], datetime] | None = None,
    ) -> None:
        self._organisation_slug = organisation_slug
        self._timezone = ZoneInfo(business_timezone)
        # The approved ordinal contract accepts first/second/third (or 1/2/3),
        # so never display a choice the deterministic resolver cannot select.
        self._result_limit = max(1, min(result_limit, 3))
        self._now_factory = now_factory or (lambda: datetime.now(timezone.utc))

    @staticmethod
    def _is_booking_intent(message: str) -> bool:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        return bool(
            re.search(r"\b(book|schedule|make)\b.*\bappointment\b", normalized)
            or re.search(r"\bappointment\b.*\b(book|schedule)\b", normalized)
        )

    @staticmethod
    def _unsupported_lifecycle_response(message: str) -> str | None:
        normalized = message.casefold()
        if re.search(r"\b(cancel|cancellation)\b", normalized):
            return (
                "Appointment cancellation is not enabled yet. I can help you "
                "with services, staff, availability, or a new booking."
            )
        if re.search(r"\b(reschedule|rescheduling|move my appointment)\b", normalized):
            return (
                "Appointment rescheduling is not enabled yet. I can help you "
                "with services, staff, availability, or a new booking."
            )
        return None

    def _parse_date(self, message: str) -> date | None:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        today = self._now_factory().astimezone(self._timezone).date()
        if normalized in {"today", "for today"}:
            return today
        if normalized in {"tomorrow", "for tomorrow"}:
            return today + timedelta(days=1)
        match = re.fullmatch(r"(?:on\s+)?(\d{4}-\d{2}-\d{2})", normalized)
        if match is None:
            return None
        try:
            parsed = date.fromisoformat(match.group(1))
        except ValueError:
            return None
        return parsed if parsed >= today else None

    @staticmethod
    def _parse_time_preference(message: str) -> TimePreference | None:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        aliases: dict[str, TimePreference] = {
            "morning": "morning",
            "in the morning": "morning",
            "afternoon": "afternoon",
            "in the afternoon": "afternoon",
            "evening": "evening",
            "in the evening": "evening",
            "any": "any",
            "any time": "any",
            "any available time": "any",
        }
        return aliases.get(normalized)

    @staticmethod
    def _customer_name(message: str) -> str:
        normalized = re.sub(
            r"^\s*(?:my name is|i am|i'm)\s+",
            "",
            message,
            flags=re.IGNORECASE,
        )
        return normalize_customer_name(normalized.rstrip(".!"))

    def _display_availability(
        self,
        session: Session,
        state: BookingFlowState,
    ) -> BookingConversationResult:
        if (
            state.organisation_id is None
            or state.service_id is None
            or state.service_name is None
            or state.date_preference is None
            or state.time_preference is None
        ):
            return BookingConversationResult(
                response="Please provide the missing booking details.",
                booking_flow=state,
            )

        slots = AvailabilityService(
            session,
            state.organisation_id,
            now_factory=self._now_factory,
        ).get_available_slots(
            service_id=state.service_id,
            requested_date=state.date_preference,
            staff_id=state.staff_id,
            limit=self._result_limit * 3,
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
                if start_hour <= slot.starts_at.hour < end_hour
            ]
        generated_at = self._now_factory()
        displayed = [
            DisplayedSlotOption(
                ordinal=index,
                organisation_id=state.organisation_id,
                service_id=state.service_id,
                service_name=state.service_name,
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
            update={"displayed_options": displayed},
            deep=True,
        )
        if not displayed:
            return BookingConversationResult(
                response=(
                    "I could not find an available slot for that preference. "
                    "Please choose another date or say morning, afternoon, "
                    "evening, or any available time."
                ),
                booking_flow=updated,
            )

        lines = ["Here are the available appointment times:"]
        for option in displayed:
            location = (
                f" at {option.location_name}" if option.location_name else ""
            )
            lines.append(
                f"{option.ordinal}. {option.start_time.strftime('%H:%M')} - "
                f"{option.staff_name}{location}"
            )
        lines.append("Reply with first, second, third, or the option number.")
        return BookingConversationResult(
            response="\n".join(lines),
            booking_flow=updated,
        )

    def _create_proposal(
        self,
        session: Session,
        thread_id: str,
        state: BookingFlowState,
    ) -> BookingConversationResult:
        if (
            state.organisation_id is None
            or state.selected_slot is None
            or state.customer_name is None
            or state.customer_phone is None
        ):
            return BookingConversationResult(
                response="Please provide the missing customer details.",
                booking_flow=state,
            )

        resolution = CustomerIdentityService(session).resolve_existing_customer(
            organisation_id=state.organisation_id,
            normalized_phone=state.customer_phone,
            provided_name=state.customer_name,
        )
        if (
            resolution.customer is not None
            and resolution.customer.name_matches is False
        ):
            updated = state.model_copy(
                update={"identity_name_conflict": True},
                deep=True,
            )
            return BookingConversationResult(
                response=(
                    "I found an existing customer record for this phone under "
                    "a different name. Could you confirm the name you would "
                    "like me to use for this appointment?"
                ),
                booking_flow=updated,
            )

        created_at = self._now_factory()
        proposal = BookingProposal(
            thread_id=thread_id,
            organisation_id=state.organisation_id,
            selected_slot=state.selected_slot,
            existing_customer=resolution.customer,
            customer_draft=(
                None
                if resolution.customer is not None
                else CustomerDraft(
                    name=state.customer_name,
                    phone=state.customer_phone,
                )
            ),
            created_at=created_at,
            expires_at=created_at + timedelta(minutes=15),
            status="pending_confirmation",
        )
        updated = state.model_copy(
            update={
                "proposal": proposal,
                "confirmation_state": "pending_confirmation",
                "identity_name_conflict": False,
            },
            deep=True,
        )
        return BookingConversationResult(
            response="",
            booking_flow=updated,
            pending_proposal=proposal,
        )

    def process(
        self,
        *,
        session: Session,
        thread_id: str,
        user_message: str,
        current_state: dict[str, object] | BookingFlowState | None,
    ) -> BookingConversationResult | None:
        """Handle one booking collection turn or defer to the receptionist model."""

        state = BookingFlowState.model_validate(current_state or {})
        unsupported = self._unsupported_lifecycle_response(user_message)
        if unsupported is not None and not state.active:
            return BookingConversationResult(unsupported, state)
        if not state.active:
            if parse_confirmation_decision(user_message) == "CONFIRM":
                return BookingConversationResult(
                    "There is no booking awaiting confirmation, so no appointment was created.",
                    state,
                )
            if not self._is_booking_intent(user_message):
                return None
            return BookingConversationResult(
                "Which service would you like to book?",
                state.model_copy(update={"active": True}, deep=True),
            )

        catalog = CatalogService(
            session,
            organisation_slug=self._organisation_slug,
            result_limit=self._result_limit,
        )
        service_change = re.fullmatch(
            r"\s*change\s+(?:the\s+)?service(?:\s+to)?\s+(.+?)\s*[.!]?\s*",
            user_message,
            flags=re.IGNORECASE,
        )
        if service_change is not None:
            try:
                selected_service = catalog.resolve_service_for_booking(
                    service_change.group(1)
                )
            except (AmbiguousServiceError, ServiceNotFoundError, CatalogLookupError):
                return BookingConversationResult(
                    "I could not resolve one exact active service. Which service would you like?",
                    state,
                )
            updated = state.on_service_change(
                service_id=selected_service.service_id,
                service_name=selected_service.service_name,
            ).model_copy(
                update={
                    "active": True,
                    "organisation_id": selected_service.organisation_id,
                },
                deep=True,
            )
            return BookingConversationResult(
                f"What date would you prefer for {selected_service.service_name}?",
                updated,
            )

        date_change = re.fullmatch(
            r"\s*change\s+(?:the\s+)?date(?:\s+to)?\s+(.+?)\s*[.!]?\s*",
            user_message,
            flags=re.IGNORECASE,
        )
        if date_change is not None:
            requested_date = self._parse_date(date_change.group(1))
            if requested_date is None:
                return BookingConversationResult(
                    "What new date would you prefer? You can say tomorrow or use YYYY-MM-DD.",
                    state,
                )
            return BookingConversationResult(
                "Do you prefer morning, afternoon, evening, or any available time?",
                state.on_date_change(requested_date),
            )

        time_change = re.fullmatch(
            r"\s*change\s+(?:the\s+)?(?:time|time preference)(?:\s+to)?\s+(.+?)\s*[.!]?\s*",
            user_message,
            flags=re.IGNORECASE,
        )
        if time_change is not None:
            time_preference = self._parse_time_preference(time_change.group(1))
            if time_preference is None:
                return BookingConversationResult(
                    "Do you prefer morning, afternoon, evening, or any available time?",
                    state,
                )
            return self._display_availability(
                session,
                state.on_time_preference_change(time_preference),
            )

        staff_change = re.fullmatch(
            r"\s*change\s+(?:the\s+)?staff(?:\s+to)?\s+(.+?)\s*[.!]?\s*",
            user_message,
            flags=re.IGNORECASE,
        )
        if staff_change is not None:
            requested_name = staff_change.group(1).strip().casefold()
            matches = {
                (option.staff_id, option.staff_name)
                for option in state.displayed_options
                if option.staff_name.casefold() == requested_name
            }
            if len(matches) != 1:
                return BookingConversationResult(
                    "Please choose one exact staff member from the displayed availability.",
                    state,
                )
            staff_id, staff_name = matches.pop()
            updated = state.on_staff_change(
                staff_id=staff_id,
                staff_name=staff_name,
            )
            return self._display_availability(session, updated)

        if state.service_id is None:
            try:
                selected_service = catalog.resolve_service_for_booking(
                    user_message.strip().rstrip(".!?")
                )
            except AmbiguousServiceError:
                return BookingConversationResult(
                    "More than one service matched that name. Please specify the exact service.",
                    state,
                )
            except (ServiceNotFoundError, CatalogLookupError):
                return BookingConversationResult(
                    "I could not match that to an active service. Which service would you like?",
                    state,
                )
            updated = state.on_service_change(
                service_id=selected_service.service_id,
                service_name=selected_service.service_name,
            ).model_copy(
                update={
                    "active": True,
                    "organisation_id": selected_service.organisation_id,
                },
                deep=True,
            )
            return BookingConversationResult(
                f"What date would you prefer for {selected_service.service_name}?",
                updated,
            )

        if state.date_preference is None:
            requested_date = self._parse_date(user_message)
            if requested_date is None:
                return BookingConversationResult(
                    "What date would you prefer? You can say tomorrow or use YYYY-MM-DD.",
                    state,
                )
            updated = state.on_date_change(requested_date)
            return BookingConversationResult(
                "Do you prefer morning, afternoon, evening, or any available time?",
                updated,
            )

        if state.time_preference is None or not state.displayed_options:
            time_preference = self._parse_time_preference(user_message)
            if time_preference is None:
                return BookingConversationResult(
                    "Do you prefer morning, afternoon, evening, or any available time?",
                    state,
                )
            updated = state.on_time_preference_change(time_preference)
            return self._display_availability(session, updated)

        if state.selected_slot is None:
            try:
                option = resolve_displayed_slot_option(
                    user_message.strip().rstrip(".!?"),
                    state.displayed_options,
                )
            except SlotSelectionError:
                return BookingConversationResult(
                    "Please choose one of the displayed options by number, such as first or second.",
                    state,
                )
            selected = SelectedSlot.from_displayed_option(option)
            updated = state.model_copy(
                update={
                    "selected_slot": selected,
                    "staff_id": selected.staff_id,
                    "staff_name": selected.staff_name,
                },
                deep=True,
            )
            return BookingConversationResult(
                "What name should I use for this appointment?",
                updated,
            )

        if state.identity_name_conflict:
            try:
                customer_name = self._customer_name(user_message)
            except ValueError:
                return BookingConversationResult(
                    "Please confirm the customer name for this appointment.",
                    state,
                )
            updated = state.model_copy(
                update={
                    "customer_name": customer_name,
                    "identity_name_conflict": False,
                },
                deep=True,
            )
            return self._create_proposal(session, thread_id, updated)

        if state.customer_name is None:
            try:
                customer_name = self._customer_name(user_message)
            except ValueError:
                return BookingConversationResult(
                    "What name should I use for this appointment?",
                    state,
                )
            return BookingConversationResult(
                "What phone number should I use for the booking?",
                state.model_copy(
                    update={"customer_name": customer_name},
                    deep=True,
                ),
            )

        if state.customer_phone is None:
            try:
                customer_phone = normalize_customer_phone(user_message)
            except ValueError:
                return BookingConversationResult(
                    "Please provide a valid phone number containing 7 to 15 digits.",
                    state,
                )
            updated = state.model_copy(
                update={"customer_phone": customer_phone},
                deep=True,
            )
            return self._create_proposal(session, thread_id, updated)

        return self._create_proposal(session, thread_id, state)
