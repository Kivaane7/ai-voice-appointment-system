"""Deterministic conversational collection for controlled appointment booking."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Optional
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
from app.services.customer_input import CustomerInputError, parse_customer_name_field, parse_phone_field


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
        self._result_limit = max(1, min(result_limit, 50))
        self._now_factory = now_factory or (lambda: datetime.now(timezone.utc))

    @staticmethod
    def _is_booking_intent(message: str) -> bool:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        return bool(
            re.search(r"\b(book|schedule|make)\b.*\bappointment\b", normalized)
            or re.search(r"\bappointment\b.*\b(book|schedule)\b", normalized)
        )

    @staticmethod
    def _is_service_catalog_request(message: str) -> bool:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        return bool(
            re.search(
                r"\b(?:what|which|list|show)\b.*\bservices?\b",
                normalized,
            )
            or re.search(r"\bservices?\b.*\b(?:offer|available)\b", normalized)
        )

    @staticmethod
    def _is_simple_affirmative(message: str) -> bool:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        return normalized in {"yes", "yeah", "yep", "sure", "okay", "ok"}

    @staticmethod
    def _looks_like_slot_selection(message: str) -> bool:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        return bool(
            re.search(
                r"\b(?:first|second|third|fourth|fifth|sixth|seventh|"
                r"eighth|ninth|tenth|last|final)\b",
                normalized,
            )
            or re.fullmatch(r"(?:option\s+|slot\s+)?\d+", normalized)
            or re.search(r"\b(?:option|slot)\s+\d+\b", normalized)
        )

    @staticmethod
    def _format_service_catalog(catalog: CatalogService) -> str:
        services = catalog.list_services()
        if not services:
            return "No active services are available at the moment."
        lines = ["Here are the services currently available:"]
        lines.extend(f"- {service.name}" for service in services)
        lines.append("Which service would you like to book?")
        return "\n".join(lines)

    @dataclass(frozen=True)
    class BookingTurnFacts:
        """Small structured facts extracted from one customer turn.

        Only include values that can be deterministically validated by the
        application (service resolved via catalog, date parsed, time
        preference recognized). Deliberately exclude phone and confirmation
        authorization.
        """

        service_name: Optional[str] = None
        service_id: Optional[int] = None
        organisation_id: Optional[int] = None
        date: Optional[date] = None
        time_preference: Optional[TimePreference] = None
        staff_text: Optional[str] = None
        ordinal_text: Optional[str] = None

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

    def _extract_turn_facts(self, message: str, catalog: CatalogService) -> BookingTurnFacts:
        """Extract deterministically-validated candidate facts from the message.

        This is intentionally conservative: it attempts to find date and time
        preference tokens and resolves service text against the real catalog.
        """

        normalized = message.strip().rstrip(".!?")
        # find explicit date tokens (today, tomorrow, or YYYY-MM-DD)
        date_candidate = None
        date_match = re.search(r"\b(today|tomorrow|\d{4}-\d{2}-\d{2})\b", normalized, flags=re.IGNORECASE)
        if date_match:
            date_candidate = self._parse_date(date_match.group(1))

        # find time preference anywhere
        time_pref = None
        for token in ("morning", "afternoon", "evening", "any time", "any available time", "any"):
            if re.search(r"\b" + re.escape(token) + r"\b", normalized, flags=re.IGNORECASE):
                time_pref = self._parse_time_preference(token)
                break

        # Try to extract a service phrase following common booking verbs such
        # as "book" or "schedule" (e.g. "book an Initial Consultation").
        service_text = None
        svc_match = re.search(
            r"(?:book|schedule|make)\s+(?:an?\s+)?(?P<svc>[A-Za-z][A-Za-z0-9\s\-&]+?)(?:\s+(?:today|tomorrow|on\s+\d{4}-\d{2}-\d{2}|morning|afternoon|evening|any|any time)|$)",
            normalized,
            flags=re.IGNORECASE,
        )
        if svc_match:
            service_text = svc_match.group("svc").strip().rstrip(".!")
        else:
            # fallback: remove common booking intent phrasing and known date/time
            # tokens to leave service-like text for catalog resolution.
            service_text = re.sub(
                r"^\s*(?:i\s+want\s+to\s+book|can\s+i\s+book|i\s+want\s+to\s+book\s+an|book|schedule)\b",
                "",
                normalized,
                flags=re.IGNORECASE,
            )
            service_text = re.sub(
                r"\b(today|tomorrow|any time|any available time|morning|afternoon|evening)\b",
                "",
                service_text,
                flags=re.IGNORECASE,
            ).strip()

        service_id = None
        service_name = None
        organisation_id = None
        if service_text:
            try:
                svc = catalog.resolve_service_for_booking(service_text)
            except (AmbiguousServiceError, ServiceNotFoundError, CatalogLookupError):
                svc = None
            if svc is not None:
                service_id = svc.service_id
                service_name = svc.service_name
                organisation_id = svc.organisation_id

        return BookingConversationService.BookingTurnFacts(
            service_name=service_name,
            service_id=service_id,
            organisation_id=organisation_id,
            date=date_candidate,
            time_preference=time_pref,
            staff_text=None,
            ordinal_text=None,
        )

    def _validate_and_normalize_phone(self, raw: str, state: BookingFlowState) -> str:
        """Tenant-aware phone validation used at the conversational boundary.

        This does not replace the model-level normalization used elsewhere;
        it's a user-input gate that can apply stricter demo policies.
        """

        text = raw.strip()
        if not text:
            raise ValueError("empty")

        # reuse the generic normalizer to strip separators and convert 00 -> +
        from app.agent.booking import normalize_customer_phone as _generic
        cleaned = None
        try:
            cleaned = _generic(text)
        except ValueError:
            # generic normalizer rejected; still apply demo-specific checks below
            cleaned = text

        # Tenant demo policy: if this booking service is for the configured demo
        # organisation and a demo region is set to 'LK', accept Sri Lanka local
        # mobile numbers like 0771234567 and normalize to +94 canonical form.
        from app.core.config import get_settings

        settings = get_settings()
        if settings.demo_phone_region == "LK" and settings.demo_organisation_slug == self._organisation_slug:
            candidate = cleaned
            # strip separators again conservatively
            for sep in (" ", "\t", "\r", "\n", "-", "(", ")", "."):
                candidate = candidate.replace(sep, "")
            if candidate.startswith("00"):
                candidate = f"+{candidate[2:]}"

            if candidate.startswith("+"):
                digits = candidate[1:]
                if not digits.isdigit():
                    raise ValueError("invalid chars")
                # Sri Lanka international form: +94 followed by 9 national digits
                if digits.startswith("94") and len(digits) == 11:
                    return f"+{digits}"
                # accept other explicit international numbers using generic bounds
                if 7 <= len(digits) <= 15:
                    return f"+{digits}"
                raise ValueError("invalid length")

            # local form: expect 10 digits starting with 0, e.g. 0771234567
            if candidate.isdigit() and len(candidate) == 10 and candidate.startswith("0"):
                # canonicalize to +94...
                return f"+94{candidate[1:]}"
            if candidate.isdigit() and len(candidate) == 11 and candidate.startswith("94"):
                return f"+{candidate}"

            # fall back to raising; do not invent country codes
            raise ValueError("invalid demo local phone")

        # Default: return generic cleaned normalization (may raise earlier)
        if isinstance(cleaned, str):
            # ensure generic normalizer already validated it
            return cleaned
        raise ValueError("invalid phone")

    @staticmethod
    def _customer_name(message: str) -> str:
        normalized = re.sub(
            r"^\s*(?:my name is|i am|i'm)\s+",
            "",
            message,
            flags=re.IGNORECASE,
        )
        return parse_customer_name_field(
            normalized.rstrip(".!"),
            normalize_customer_name,
        )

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

        all_slots = AvailabilityService(
            session,
            state.organisation_id,
            now_factory=self._now_factory,
        ).get_available_slots(
            service_id=state.service_id,
            requested_date=state.date_preference,
            staff_id=state.staff_id,
            # Filter by the requested part of day only after collecting the
            # complete bounded day. Otherwise earlier slots can consume the
            # service limit and hide valid afternoon/evening alternatives.
            limit=50,
        )
        slots = all_slots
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
            available_periods: list[str] = []
            period_windows = (
                ("morning", 0, 12),
                ("afternoon", 12, 17),
                ("evening", 17, 24),
            )
            for period, start_hour, end_hour in period_windows:
                if period == state.time_preference:
                    continue
                if any(
                    start_hour
                    <= slot.starts_at.astimezone(self._timezone).hour
                    < end_hour
                    for slot in all_slots
                ):
                    available_periods.append(period)

            if state.time_preference == "any":
                unavailable = "appointment slots"
            else:
                unavailable = f"{state.time_preference} slots"
            response = (
                f"There are no {unavailable} available for "
                f"{state.service_name} on {state.date_preference.isoformat()}."
            )
            if available_periods:
                if len(available_periods) == 1:
                    alternatives = available_periods[0]
                else:
                    alternatives = (
                        ", ".join(available_periods[:-1])
                        + f" or {available_periods[-1]}"
                    )
                response += (
                    f" I can check {alternatives} availability, any available "
                    "time, another date, or another service."
                )
            else:
                response += " I can check another date or another service."
            return BookingConversationResult(
                response=response,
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
        lines.append("Reply with an option number, its ordinal, or say the last option.")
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
        discovery_state: dict[str, object] | BookingFlowState | None = None,
    ) -> BookingConversationResult | None:
        """Handle one booking collection turn or defer to the receptionist model."""

        state = BookingFlowState.model_validate(current_state or {})
        discovery = BookingFlowState.model_validate(discovery_state or {})
        continued_from_displayed_options = False
        unsupported = self._unsupported_lifecycle_response(user_message)
        if unsupported is not None and not state.active:
            return BookingConversationResult(unsupported, state)
        if not state.active:
            if parse_confirmation_decision(user_message) == "CONFIRM":
                return BookingConversationResult(
                    "There is no booking awaiting confirmation, so no appointment was created.",
                    state,
                )

            if (
                self._is_simple_affirmative(user_message)
                and discovery.service_id is not None
                and discovery.service_name is not None
                and not discovery.displayed_options
            ):
                return BookingConversationResult(
                    f"What date would you like me to check for {discovery.service_name}?",
                    state,
                )

            if self._looks_like_slot_selection(user_message):
                if not discovery.displayed_options:
                    return BookingConversationResult(
                        "I do not have a current displayed availability list to select from. "
                        "Please check availability first.",
                        state,
                    )
                state = discovery.model_copy(update={"active": True}, deep=True)
                continued_from_displayed_options = True

            # If the user message contains booking verbs (e.g. "book") or a
            # full booking intent mentioning "appointment", attempt a
            # conservative deterministic extraction. If neither is present,
            # defer to the generic receptionist model.
            verb_match = re.search(r"\b(book|schedule|make)\b", user_message, flags=re.IGNORECASE)
            if (
                not state.active
                and not self._is_booking_intent(user_message)
                and not verb_match
            ):
                return None

            catalog = CatalogService(
                session,
                organisation_slug=self._organisation_slug,
                result_limit=self._result_limit,
            )
            facts = self._extract_turn_facts(user_message, catalog)
            # If no deterministic facts were found, ask for the service and
            # activate the booking flow so subsequent turns are collected.
            if (
                not continued_from_displayed_options
                and facts.service_id is None
                and facts.date is None
                and facts.time_preference is None
            ):
                return BookingConversationResult(
                    "Which service would you like to book?",
                    state.model_copy(update={"active": True}, deep=True),
                )
            # apply active state and continue processing with extracted facts
            state = state.model_copy(update={"active": True}, deep=True)

        catalog = CatalogService(
            session,
            organisation_slug=self._organisation_slug,
            result_limit=self._result_limit,
        )
        if self._is_service_catalog_request(user_message):
            try:
                response = self._format_service_catalog(catalog)
            except CatalogLookupError:
                response = "The service catalog could not be checked right now."
            return BookingConversationResult(response, state)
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

        # Conservative turn-level extractor: try to find service/date/time
        # in the current message and merge valid facts into state before
        # deciding what to ask next.
        turn_facts = self._extract_turn_facts(user_message, catalog)

        # Merge rules: apply service change first (invalidates deps), then
        # re-apply date/time from the same turn so newly supplied facts are
        # preserved even when service changes.
        merged = state
        if turn_facts.service_id is not None and (
            merged.service_id != turn_facts.service_id
            or (turn_facts.service_name and merged.service_name != turn_facts.service_name)
        ):
            merged = merged.on_service_change(
                service_id=turn_facts.service_id,
                service_name=turn_facts.service_name,
            ).model_copy(
                update={"active": True, "organisation_id": turn_facts.organisation_id},
                deep=True,
            )

        if turn_facts.date is not None and merged.date_preference != turn_facts.date:
            merged = merged.on_date_change(turn_facts.date)

        if (
            turn_facts.time_preference is not None
            and merged.time_preference != turn_facts.time_preference
        ):
            merged = merged.on_time_preference_change(turn_facts.time_preference)

        # Replace state with merged state for subsequent deterministic flow.
        state = merged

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
                if state.service_name:
                    return BookingConversationResult(
                        f"What date would you prefer for {state.service_name}?",
                        state,
                    )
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
                # Also allow matching a time-preference token embedded in a
                # longer sentence (e.g. "tomorrow morning").
                for token in (
                    "morning",
                    "in the morning",
                    "afternoon",
                    "in the afternoon",
                    "evening",
                    "in the evening",
                    "any",
                    "any time",
                    "any available time",
                ):
                    if re.search(r"\b" + re.escape(token) + r"\b", user_message, flags=re.IGNORECASE):
                        time_preference = self._parse_time_preference(token)
                        break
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
                customer_phone = parse_phone_field(
                    user_message,
                    lambda raw: self._validate_and_normalize_phone(raw, state),
                )
            except (CustomerInputError, ValueError):
                # Friendly user-facing message without leaking internals.
                settings = __import__("app.core.config", fromlist=["get_settings"]).get_settings()
                if settings.demo_phone_region == "LK" and settings.demo_organisation_slug == self._organisation_slug:
                    example = "0771234567 or +94771234567"
                else:
                    example = "0771234567 or +94771234567"
                return BookingConversationResult(
                    f"That phone number doesn't look valid. Please enter a valid phone number, for example {example}.",
                    state,
                )
            updated = state.model_copy(
                update={"customer_phone": customer_phone},
                deep=True,
            )
            return self._create_proposal(session, thread_id, updated)

        return self._create_proposal(session, thread_id, state)
