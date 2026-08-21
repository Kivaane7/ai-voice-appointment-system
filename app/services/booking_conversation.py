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
    CandidateSelectionError,
    CustomerDraft,
    DisplayedDateOption,
    DisplayedServiceOption,
    DisplayedSlotOption,
    SelectedSlot,
    SlotSelectionError,
    TimePreference,
    normalize_customer_name,
    normalize_customer_phone,
    resolve_displayed_date_option,
    resolve_displayed_service_option,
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
from app.services.conversation_boundaries import appointment_scope_boundary_response
from app.services.customer_identity import CustomerIdentityService
from app.services.customer_input import (
    CustomerInputError,
    PhonePolicy,
    accumulate_phone_digits,
    apply_relative_phone_digit_correction,
    normalize_configured_phone,
    parse_natural_date,
    parse_customer_name_field,
    parse_phone_field,
)

_PHONE_PATTERN = re.compile(
    r"(?<![A-Za-z0-9-])(?:\+|00)?\d[\d\s().-]{5,}\d(?![A-Za-z0-9-])"
)
_NAME_FILLER_TOKENS = {
    "and",
    "um",
    "uh",
    "hmm",
    "mm",
    "mm-hmm",
    "mhm",
    "okay",
    "ok",
    "yes",
    "no",
    "thanks",
    "thank you",
    "i mean",
    "let me see",
    "let me think",
    "i don't know",
    "i dont know",
    "not sure",
    "hold on",
    "one moment",
    "just a moment",
    "well",
    "so",
}
_PHONE_EDIT_INTENT_PATTERN = re.compile(
    r"\b(wrong|incorrect|mistake|typo|actually|instead|change|correct|update|sorry)\b",
    re.IGNORECASE,
)
_RETROSPECTIVE_BOOKING_QUESTION_PATTERN = re.compile(
    r"\b(?:what|which)\b.{0,25}\b(?:did|have|has)\b.{0,15}\b(?:i|we|you)\b.{0,20}\bbook(?:ed)?\b",
    re.IGNORECASE,
)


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
        demo_phone_region: str | None = None,
        now_factory: Callable[[], datetime] | None = None,
    ) -> None:
        self._organisation_slug = organisation_slug
        self._timezone = ZoneInfo(business_timezone)
        self._result_limit = max(1, min(result_limit, 50))
        self._demo_phone_region = demo_phone_region
        self._now_factory = now_factory or (lambda: datetime.now(timezone.utc))

    @staticmethod
    def _is_booking_intent(message: str) -> bool:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        normalized = re.sub(r"\b(?:bok|boook|boking)\b", "booking", normalized)
        return bool(
            re.search(r"\b(book|schedule|make)\b.*\bappointment\b", normalized)
            or re.search(r"\bbooking\b.*\bappointment\b", normalized)
            or re.search(r"\bappointment\b.*\b(book|schedule|booking)\b", normalized)
            or normalized in {"new booking", "start booking"}
        )

    @staticmethod
    def _is_service_catalog_request(message: str) -> bool:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        return bool(
            re.search(
                r"\b(?:what|which|list|show)\b.*\bservices?\b",
                normalized,
            )
            # Broad enough to catch "tell me about your services", "tell
            # me the services", and "can you tell all the available
            # services" alike - any mention of "tell" alongside "service(s)".
            or re.search(r"\btell\b.*\bservices?\b", normalized)
            or re.search(r"\bservices?\b.*\b(?:offer|offered|available)\b", normalized)
            or re.search(r"\b(?:offer|offered|available)\b.*\bservices?\b", normalized)
            or re.search(r"\bwhat\s+can\s+i\s+book\b", normalized)
        )

    @staticmethod
    def _is_simple_affirmative(message: str) -> bool:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        return normalized in {"yes", "yeah", "yep", "sure", "okay", "ok", "oki"}

    @staticmethod
    def _is_new_booking_restart_intent(message: str) -> bool:
        """True when the customer explicitly asks to start ANOTHER/a NEW
        booking, as opposed to continuing the current one. This matters
        specifically while a flow is still `active` after a REJECT at
        confirmation - reject_booking() intentionally keeps
        service/date/time so the customer can revise one detail of the
        SAME attempt, but "book another appointment" is an unambiguous
        signal that any of that leftover state must not carry into what
        the customer means as a genuinely fresh booking."""

        normalized = " ".join(message.casefold().strip(" .!?").split())
        return bool(
            re.search(r"\b(another|a new|different|second)\b.*\bappointment\b", normalized)
            or re.search(r"\bbook\b.*\b(another|a new|different)\b", normalized)
            or re.search(r"\bstart\b.*\bnew\b.*\bbooking\b", normalized)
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
            "cancel",
            "cancel it",
        }

    @staticmethod
    def _looks_like_slot_selection(message: str) -> bool:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        # Phone numbers (e.g. 6+ continuous digits or formatted phones) are NOT slot selections
        if re.search(r"(?:\+|00)?\d[\d\s().-]{5,}\d", normalized) or re.fullmatch(r"\d{6,}", normalized):
            return False
        return bool(
            re.search(
                r"\b(?:first|second|third|fourth|fifth|sixth|seventh|"
                r"eighth|ninth|tenth|one|two|three|four|five|six|seven|"
                r"eight|nine|ten|last|final)\b",
                normalized,
            )
            or re.fullmatch(r"(?:option\s+|slot\s+)?\d{1,2}", normalized)
            or re.search(r"\b(?:option|slot)\s+\d{1,2}\b", normalized)
            or re.search(
                r"\b(?:choose|select|pick|number|go with|take|i ll take|"
                r"i will take)\s+(?:option\s+|slot\s+|number\s+)?"
                r"(?:one|two|three|four|five|six|seven|eight|nine|ten|\d{1,2})\b",
                normalized.replace("i'll", "i ll"),
            )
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

    def _display_service_catalog(
        self,
        catalog: CatalogService,
        state: BookingFlowState,
    ) -> BookingConversationResult:
        services = catalog.list_booking_service_options()
        if not services:
            return BookingConversationResult(
                "No active services are available at the moment.",
                state.model_copy(update={"displayed_service_options": []}, deep=True),
            )
        displayed = [
            DisplayedServiceOption(
                ordinal=index,
                organisation_id=service.organisation_id,
                service_id=service.service_id,
                service_name=service.service_name,
                duration_minutes=service.duration_minutes,
            )
            for index, service in enumerate(services, start=1)
        ]
        lines = ["Here are the services currently available:"]
        for option in displayed:
            lines.append(
                f"{option.ordinal}. {option.service_name} "
                f"({option.duration_minutes} minutes)"
            )
        lines.append("Which service would you like to book?")
        updated = state.model_copy(
            update={"active": True, "displayed_service_options": displayed},
            deep=True,
        )
        return BookingConversationResult("\n".join(lines), updated)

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
        exact_time_minutes: Optional[int] = None
        staff_text: Optional[str] = None
        ordinal_text: Optional[str] = None

    @staticmethod
    def _parse_exact_time_minutes(message: str) -> int | None:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        match = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", normalized)
        if match is None:
            return None
        hour = int(match.group(1))
        minute = int(match.group(2) or "0")
        meridiem = match.group(3)
        if hour < 1 or hour > 12 or minute > 59:
            return None
        if meridiem == "pm" and hour != 12:
            hour += 12
        if meridiem == "am" and hour == 12:
            hour = 0
        return hour * 60 + minute

    @staticmethod
    def _unsupported_lifecycle_response(message: str) -> str | None:
        del message
        return None

    def _parse_date(
        self,
        message: str,
        *,
        allow_standalone_day: bool = False,
    ) -> date | None:
        today = self._now_factory().astimezone(self._timezone).date()
        return parse_natural_date(
            message,
            today=today,
            allow_standalone_day=allow_standalone_day,
        )

    @staticmethod
    def _looks_like_date_attempt(message: str) -> bool:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        return bool(
            re.search(
                r"\b(today|tomorrow|tonight|next|this|monday|tuesday|wednesday|"
                r"thursday|friday|saturday|sunday|jan(?:uary)?|feb(?:ruary)?|"
                r"mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
                r"sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
                normalized,
            )
            or re.search(r"\b\d{1,2}(?:st|nd|rd|th)?\b", normalized)
            or re.search(r"\b\d{4}-\d{1,2}-\d{1,2}\b", normalized)
        )

    @staticmethod
    def _parse_time_preference(message: str) -> TimePreference | None:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        normalized = normalized.replace("doesn't", "does not")
        aliases: dict[str, TimePreference] = {
            "morning": "morning",
            "in the morning": "morning",
            "afternoon": "afternoon",
            "in the afternoon": "afternoon",
            "evening": "evening",
            "in the evening": "evening",
            "any": "any",
            "anytime": "any",
            "any time": "any",
            "any available time": "any",
            "anything available": "any",
            "whenever": "any",
            "does not matter": "any",
        }
        return aliases.get(normalized)

    @staticmethod
    def _parse_exact_time_preference(message: str) -> TimePreference | None:
        minutes = BookingConversationService._parse_exact_time_minutes(message)
        if minutes is None:
            return None
        hour = minutes // 60
        if hour < 12:
            return "morning"
        if hour < 17:
            return "afternoon"
        return "evening"

    @staticmethod
    def _clarification_response(
        response: str,
        state: BookingFlowState,
        *,
        examples: str,
    ) -> BookingConversationResult:
        updated = state.with_clarification_attempt()
        if updated.clarification_attempts >= 3:
            response = f"{response} For example: {examples}"
        return BookingConversationResult(response, updated)

    @staticmethod
    def _is_available_dates_request(message: str) -> bool:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        return bool(
            re.search(r"\b(?:what|which|show|list|next)\b.*\bdates?\b.*\bavailable\b", normalized)
            or re.search(r"\bavailable\s+dates?\b", normalized)
        )

    @staticmethod
    def _is_available_times_request(message: str) -> bool:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        return bool(
            re.search(r"\b(?:available|any)\s+times?\b", normalized)
            or re.search(r"\bappointments?\b.*\bavailable\b", normalized)
            or re.search(r"\bavailable\b.*\bappointments?\b", normalized)
            or re.search(r"\btell me\b.*\bavailable\s+time\b", normalized)
            or re.search(r"\bshow\b.*\btimes?\b", normalized)
            or re.search(r"\banything available\b", normalized)
        )

    def _format_date(self, selected_date: date) -> str:
        return selected_date.strftime("%A, %d %B %Y").replace(" 0", " ")

    def _display_available_dates(
        self,
        session: Session,
        state: BookingFlowState,
    ) -> BookingConversationResult:
        if state.organisation_id is None or state.service_id is None or state.service_name is None:
            return BookingConversationResult(
                "Which service would you like to check dates for?",
                state,
            )
        today = self._now_factory().astimezone(self._timezone).date()
        found: list[DisplayedDateOption] = []
        for offset in range(0, 21):
            candidate = today + timedelta(days=offset)
            slots = AvailabilityService(
                session,
                state.organisation_id,
                now_factory=self._now_factory,
            ).get_available_slots(
                service_id=state.service_id,
                requested_date=candidate,
                staff_id=state.staff_id,
                limit=1,
            )
            if slots:
                found.append(
                    DisplayedDateOption(
                        ordinal=len(found) + 1,
                        selected_date=candidate,
                    )
                )
            if len(found) >= min(self._result_limit, 5):
                break
        updated = state.model_copy(
            update={"displayed_date_options": found, "displayed_options": []},
            deep=True,
        )
        if not found:
            return BookingConversationResult(
                f"I could not find upcoming dates with availability for {state.service_name}. "
                "Please try another service or date.",
                updated,
            )
        lines = [f"The next dates with availability for {state.service_name} are:"]
        for option in found:
            lines.append(f"{option.ordinal}. {self._format_date(option.selected_date)}")
        lines.append("Which date works for you?")
        return BookingConversationResult("\n".join(lines), updated)

    def _extract_turn_facts(self, message: str, catalog: CatalogService) -> BookingTurnFacts:
        """Extract deterministically-validated candidate facts from the message.

        This is intentionally conservative: it attempts to find date and time
        preference tokens and resolves service text against the real catalog.
        """

        normalized = message.strip().rstrip(".!?")
        # find explicit date tokens (today, tomorrow, or YYYY-MM-DD)
        date_candidate = None
        date_candidate = self._parse_date(normalized)

        # find time preference anywhere
        time_pref = None
        for token in ("morning", "afternoon", "evening", "any time", "any available time", "any"):
            if re.search(r"\b" + re.escape(token) + r"\b", normalized, flags=re.IGNORECASE):
                time_pref = self._parse_time_preference(token)
                break
        exact_time_minutes = self._parse_exact_time_minutes(normalized)
        if time_pref is None:
            time_pref = self._parse_exact_time_preference(normalized)

        # Try to extract a service phrase following common booking verbs such
        # as "book" or "schedule" (e.g. "book an Initial Consultation").
        service_text = None
        svc_match = re.search(
            r"(?:book|schedule|make)\s+(?:an?\s+)?(?P<svc>[A-Za-z][A-Za-z0-9\s\-&]+?)(?:\s+(?:today|tomorrow|(?:on\s+)?\d{4}-\d{2}-\d{2}|morning|afternoon|evening|any|any time)|$)",
            normalized,
            flags=re.IGNORECASE,
        )
        if svc_match:
            service_text = self._strip_non_service_booking_words(
                svc_match.group("svc").strip().rstrip(".!")
            )
        else:
            # fallback: remove common booking intent phrasing and known date/time
            # tokens to leave service-like text for catalog resolution.
            service_text = re.sub(
                r"^\s*(?:i\s+want\s+to\s+book|can\s+i\s+book|i\s+want\s+to\s+book\s+an|i\s+want\s+an?|i\s+need\s+an?|book|schedule)\b",
                "",
                normalized,
                flags=re.IGNORECASE,
            )
            service_text = self._strip_non_service_booking_words(service_text)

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
            exact_time_minutes=exact_time_minutes,
            staff_text=None,
            ordinal_text=None,
        )

    @staticmethod
    def _strip_non_service_booking_words(value: str) -> str:
        """Remove known date/time words while preserving likely service text."""

        cleaned = re.sub(
            r"\b(?:today|tomorrow|day after tomorrow|"
            r"\d{4}-\d{2}-\d{2}|"
            r"(?:on\s+)?(?:the\s+)?\d{1,2}(?:st|nd|rd|th)?"
            r"(?:\s+(?:of\s+)?"
            r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
            r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|"
            r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?))?|"
            r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
            r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|"
            r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
            r"\s+\d{1,2}(?:st|nd|rd|th)?|"
            r"(?:this|next)?\s*"
            r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
            r"morning|afternoon|evening|any time|any available time|any|"
            r"at\s+\d{1,2}(?::\d{2})?\s*(?:am|pm))\b",
            "",
            value,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\b(?:on|in|the)\b", " ", cleaned, flags=re.IGNORECASE)
        return " ".join(cleaned.split())

    def _validate_and_normalize_phone(self, raw: str, state: BookingFlowState) -> str:
        """Tenant-aware phone validation used at the conversational boundary.

        This does not replace the model-level normalization used elsewhere;
        it's a user-input gate that can apply stricter demo policies.
        """

        text = raw.strip()
        if not text:
            raise ValueError("empty")

        from app.core.config import get_settings

        settings = get_settings()
        return normalize_configured_phone(
            text,
            generic_normalize=normalize_customer_phone,
            policy=PhonePolicy(
                demo_phone_region=self._demo_phone_region
                if self._demo_phone_region is not None
                else settings.demo_phone_region,
                demo_organisation_slug=self._organisation_slug
                if self._demo_phone_region is not None
                else settings.demo_organisation_slug,
                organisation_slug=self._organisation_slug,
            ),
        )

    def _resolve_phone_correction(
        self, user_message: str, state: BookingFlowState
    ) -> tuple[str, bool] | None:
        """Return (raw_corrected_value, is_relative) for an explicit phone
        correction to the already-collected customer_phone, or None when the
        message does not express one.

        Relative corrections ("change the last digit to 8") are resolved
        against the current candidate phone. Explicit corrections ("actually
        use 0779876543", "no, that's wrong, my number is 0712345678") are
        recognized by edit-intent language plus an embedded phone number, so
        an unrelated message mentioning a phone-like number is not
        misinterpreted as a correction.
        """

        relative = apply_relative_phone_digit_correction(
            user_message, state.customer_phone
        )
        if relative is not None:
            return relative, True
        if not _PHONE_EDIT_INTENT_PATTERN.search(user_message):
            return None
        match = _PHONE_PATTERN.search(user_message)
        if match is None:
            return None
        return match.group(0), False

    @staticmethod
    def _is_ambiguous_phone_correction_attempt(user_message: str) -> bool:
        """True when the message looks like an attempted phone edit (mentions
        digit(s)/number plus edit-intent language) that could not be resolved
        as a concrete correction - used to ask one concise clarifying
        question instead of letting the message fall through to an unrelated
        branch or a repeated static response.
        """

        if not _PHONE_EDIT_INTENT_PATTERN.search(user_message):
            return False
        return bool(re.search(r"\bdigits?\b|\bnumber\b", user_message, flags=re.IGNORECASE))

    @staticmethod
    def _customer_name(message: str) -> str:
        if re.search(
            r"\?\s*$|^\s*(?:do|does|what|where|when|who|why|how|can)\b",
            message,
            flags=re.IGNORECASE,
        ):
            raise CustomerInputError("Customer name is required.")
        wrapper_match = re.search(
            r"^\s*(?:my name is|i am|i'm|it is|it's|name|use)\s+",
            message,
            flags=re.IGNORECASE,
        )
        normalized = re.sub(
            r"^\s*(?:my name is|i am|i'm|it is|it's|name|use)\s+",
            "",
            message,
            flags=re.IGNORECASE,
        )
        normalized = re.sub(
            r"\s+(?:instead|please)\s*$",
            "",
            normalized,
            flags=re.IGNORECASE,
        )
        # A garbled STT transcript ("The name shall have been respected by
        # that.") reads as a full sentence, not a name - real customer
        # names are essentially never this long. A generous word cap
        # catches obvious sentence-shaped garbage without any risk to
        # legitimate multi-part names.
        if len(normalized.split()) > 6:
            raise CustomerInputError("Customer name looks like a sentence, not a name.")
        # Real speech is full of conversational filler/acknowledgement
        # tokens ("And", "Um", "Okay") that VAD/STT can hand over as their
        # own short utterance while the customer is still thinking - these
        # must never be accepted as the name itself. Only reject when the
        # ENTIRE candidate is one of these tokens (never a substring match),
        # so a genuine short name like "Annie" is completely unaffected.
        if normalized.casefold().strip(" .!?") in _NAME_FILLER_TOKENS:
            raise CustomerInputError("Customer name looks like conversational filler, not a name.")
        parsed = parse_customer_name_field(
            normalized.rstrip(".!"),
            normalize_customer_name,
        )
        if wrapper_match is not None and parsed == parsed.casefold():
            return parsed.title()
        return parsed

    @staticmethod
    def _is_existing_identity_confirmation(message: str, existing_name: str | None) -> bool:
        normalized = " ".join(message.casefold().strip(" .!?").split()).replace("’", "'")
        affirmative_exact = {
            "yes",
            "yeah",
            "yep",
            "sure",
            "ok",
            "okay",
            "correct",
            "right",
            "that's right",
            "thats right",
            "that is right",
            "that's me",
            "thats me",
            "that is me",
            "yes that's me",
            "yes thats me",
            "yes that is me",
            "use that name",
            "use this name",
            "use the existing name",
            "use existing name",
            "use existing",
            "use this profile",
            "use the profile",
            "use existing profile",
            "okay use it",
            "ok use it",
            "use profile name",
            "use the profile name",
            "proceed with that name",
            "proceed with existing name",
            "use that",
            "yes please",
            "yes that's right",
            "yes thats right",
            "yes use that name",
            "yes use this name",
            "yes use existing name",
            "yes use the existing name",
            "yes that's fine",
            "yes thats fine",
            "yes sure",
            "yes correct",
            "yes confirm",
            "confirm",
        }
        if normalized in affirmative_exact:
            return True
        if re.search(
            r"\b(?:use\s+(?:the\s+)?(?:existing|profile|that|this)\s+name|"
            r"use\s+(?:this|the|existing)\s+profile|"
            r"(?:yes\s+)?that'?s\s+me|(?:yes\s+)?that\s+is\s+me|"
            r"(?:ok|okay)\s+use\s+it)\b",
            normalized,
        ):
            return True
        if existing_name:
            norm_existing = existing_name.casefold()
            if normalized == norm_existing:
                return True
            if re.search(rf"\b(?:yes\s+)?(?:its|it's|is|i am|i'm|use)\s+{re.escape(norm_existing)}\b", normalized):
                return True
        return False

    @staticmethod
    def _confirmed_customer_name(message: str) -> str:
        """Extract an explicitly supplied name during identity-conflict confirmation.

        This parser is intentionally narrower than the general customer-name parser.
        It only runs after the workflow has already asked the customer to confirm
        which name to use for an appointment tied to an existing phone record.
        """

        normalized = " ".join(message.strip(" \t\r\n.,!?").split())
        normalized_casefold = normalized.casefold().replace("’", "'")
        if normalized_casefold in {
            "yes",
            "yeah",
            "yep",
            "correct",
            "sure",
            "that's right",
            "thats right",
            "yes that's right",
            "yes thats right",
            "yes correct",
            "yes sure",
        }:
            raise CustomerInputError("Confirmed customer name is required.")

        name_text = re.sub(
            r"^\s*(?:yes\s*,?\s*)?(?:my\s+name\s+is|the\s+name\s+is|"
            r"it\s+is|it's|its|use)\s+",
            "",
            normalized,
            flags=re.IGNORECASE,
        )
        name_text = re.sub(
            r"^\s*yes\s+",
            "",
            name_text,
            flags=re.IGNORECASE,
        )
        name_text = re.sub(
            r"\s+please\s*$",
            "",
            name_text,
            flags=re.IGNORECASE,
        )
        if name_text.casefold().replace("’", "'") in {
            "",
            "right",
            "that's right",
            "thats right",
            "correct",
            "sure",
        }:
            raise CustomerInputError("Confirmed customer name is required.")
        return BookingConversationService._customer_name(name_text)

    def _extract_customer_name_and_phone(
        self,
        message: str,
        state: BookingFlowState,
    ) -> tuple[str | None, str | None]:
        phone: str | None = None
        name_text = message
        phone_match = _PHONE_PATTERN.search(message)
        if phone_match is not None:
            phone_text = phone_match.group(0)
            try:
                phone = parse_phone_field(
                    phone_text,
                    lambda raw: self._validate_and_normalize_phone(raw, state),
                )
                name_text = (
                    message[: phone_match.start()] + " " + message[phone_match.end() :]
                )
                name_text = re.sub(
                    r"\b(?:and\s+)?(?:my\s+)?(?:contact\s+number|phone\s+number|"
                    r"phone|number|contact)\s*(?:is|:)?\s*$",
                    "",
                    name_text,
                    flags=re.IGNORECASE,
                )
            except (CustomerInputError, ValueError):
                phone = None
        name_text = name_text.strip(" ,.-")
        name: str | None = None
        if name_text:
            try:
                name = self._customer_name(name_text)
            except (CustomerInputError, ValueError):
                name = None
        return name, phone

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
        exact_requested = state.exact_time_minutes is not None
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
        if exact_requested:
            exact_slots = [
                slot
                for slot in slots
                if (
                    slot.starts_at.astimezone(self._timezone).hour * 60
                    + slot.starts_at.astimezone(self._timezone).minute
                )
                == state.exact_time_minutes
            ]
            if exact_slots:
                slots = exact_slots
            else:
                slots = sorted(
                    slots,
                    key=lambda slot: abs(
                        (
                            slot.starts_at.astimezone(self._timezone).hour * 60
                            + slot.starts_at.astimezone(self._timezone).minute
                        )
                        - (state.exact_time_minutes or 0)
                    ),
                )
        generated_at = self._now_factory()
        def build_displayed(
            candidate_slots,
            *,
            generated_at: datetime,
        ) -> list[DisplayedSlotOption]:
            return [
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
                for index, slot in enumerate(
                    candidate_slots[: self._result_limit], start=1
                )
            ]

        def format_displayed(
            displayed_options: list[DisplayedSlotOption],
            *,
            heading: str,
        ) -> str:
            lines = [heading]
            for option in displayed_options:
                location = (
                    f" at {option.location_name}" if option.location_name else ""
                )
                local_start = option.start_time.astimezone(self._timezone)
                lines.append(
                    f"{option.ordinal}. {self._format_date(local_start.date())} "
                    f"at {local_start.strftime('%I:%M %p').lstrip('0')} - "
                    f"{option.staff_name}{location}"
                )
            lines.append("Reply with an option number, earliest, latest, or say the last option.")
            return "\n".join(lines)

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
            if all_slots:
                fallback_displayed = build_displayed(
                    all_slots,
                    generated_at=generated_at,
                )
                fallback_state = state.model_copy(
                    update={
                        "time_preference": "any",
                        "displayed_options": fallback_displayed,
                    },
                    deep=True,
                )
                return BookingConversationResult(
                    response=format_displayed(
                        fallback_displayed,
                        heading=(
                            f"There are no {state.time_preference} slots for "
                            f"{state.service_name} on {self._format_date(state.date_preference)}.\n"
                            "The available times on that date are:"
                        ),
                    ),
                    booking_flow=fallback_state,
                )

            next_slots = []
            for offset in range(1, 21):
                candidate_date = state.date_preference + timedelta(days=offset)
                next_slots = AvailabilityService(
                    session,
                    state.organisation_id,
                    now_factory=self._now_factory,
                ).get_available_slots(
                    service_id=state.service_id,
                    requested_date=candidate_date,
                    staff_id=state.staff_id,
                    limit=50,
                )
                if next_slots:
                    break
            if next_slots:
                fallback_displayed = build_displayed(
                    next_slots,
                    generated_at=generated_at,
                )
                fallback_state = state.model_copy(
                    update={
                        "date_preference": fallback_displayed[0].start_time.astimezone(
                            self._timezone
                        ).date(),
                        "time_preference": "any",
                        "displayed_options": fallback_displayed,
                    },
                    deep=True,
                )
                return BookingConversationResult(
                    response=format_displayed(
                        fallback_displayed,
                        heading=(
                            f"There are no appointment slots available for "
                            f"{state.service_name} on {self._format_date(state.date_preference)}.\n"
                            "The next available times are:"
                        ),
                    ),
                    booking_flow=fallback_state,
                )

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

        return BookingConversationResult(
            response=format_displayed(
                displayed,
                heading="Here are the available appointment times:",
            ),
            booking_flow=updated,
        )

    @staticmethod
    def _informational_interruption_response(
        message: str,
        state: BookingFlowState,
    ) -> str | None:
        """Answer harmless slot-stage questions without clearing candidates."""

        normalized = " ".join(message.casefold().strip(" .!?").split())
        if not state.displayed_options:
            return None
        if re.search(r"\b(how long|duration)\b", normalized):
            option = state.displayed_options[0]
            service = state.service_name or option.service_name
            return f"{service} is {option.duration_minutes} minutes."
        if re.search(r"\b(where|location|place)\b", normalized):
            locations = {
                option.location_name or "Not specified"
                for option in state.displayed_options
            }
            if len(locations) == 1:
                return f"The displayed appointment options are at {locations.pop()}."
            return (
                "The displayed appointment options have these locations: "
                + ", ".join(sorted(locations))
                + "."
            )
        if re.search(r"\b(who|staff|person|member)\b", normalized):
            staff_names = sorted({option.staff_name for option in state.displayed_options})
            return "The displayed appointment options are with: " + ", ".join(staff_names) + "."
        return None

    @staticmethod
    def _out_of_scope_interruption_response(
        message: str,
        state: BookingFlowState,
    ) -> str | None:
        if appointment_scope_boundary_response(message) is None:
            return None
        progress = "Your booking is still in progress"
        if state.service_name:
            progress = f"Your {state.service_name} booking is still in progress"
        return (
            "I'm focused on appointment-related help, so I can't help with that. "
            f"{progress} whenever you're ready to continue."
        )

    @staticmethod
    def _booking_resume_prompt(state: BookingFlowState) -> str:
        if state.service_id is None:
            return "Which service would you like to book?"
        if state.date_preference is None:
            service_text = f" for {state.service_name}" if state.service_name else ""
            return f"What date would you prefer{service_text}?"
        if state.time_preference is None or (
            not state.displayed_options and state.selected_slot is None
        ):
            return "Do you prefer morning, afternoon, evening, or any available time?"
        if state.selected_slot is None:
            return "Please choose one of the displayed appointment options."
        if state.customer_name is None:
            return "What name should I use for this appointment?"
        if state.customer_phone is None:
            return "What phone number should I use for the booking?"
        if state.identity_name_conflict:
            return (
                "Should I use the existing customer profile name, or would you "
                "like to provide a different phone number?"
            )
        if state.confirmation_state == "pending_confirmation":
            return (
                "Would you like me to confirm this booking? You can say "
                "'confirm booking' or tell me what you would like to change."
            )
        return "Would you like me to prepare the booking confirmation?"

    def _service_catalog_interruption_response(
        self,
        catalog: CatalogService,
        state: BookingFlowState,
    ) -> BookingConversationResult:
        response = self._format_service_catalog(catalog)
        if state.active and (
            state.selected_slot is not None
            or state.customer_name is not None
            or state.customer_phone is not None
            or state.confirmation_state is not None
            or state.identity_name_conflict
        ):
            lines = response.splitlines()
            if lines and "Which service would you like to book?" in lines[-1]:
                response = "\n".join(lines[:-1]).strip()
            response = f"{response}\n\n{self._booking_resume_prompt(state)}"
            return BookingConversationResult(response, state)
        return self._display_service_catalog(catalog, state)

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
            stored_name = resolution.customer.stored_name
            updated = state.model_copy(
                update={
                    "identity_name_conflict": True,
                    "existing_customer_name": stored_name,
                },
                deep=True,
            )
            return BookingConversationResult(
                response=(
                    f"I found an existing customer record for this phone under a different name ({stored_name}). "
                    "For this booking I can use the existing profile name, or you can provide a different phone number."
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
        if state.active and self._is_abandon_intent(user_message):
            return BookingConversationResult(
                "Okay. I stopped this booking. No appointment was created.",
                BookingFlowState.new_conversation(),
            )
        if (
            state.active
            and state.proposal is None
            and self._is_new_booking_restart_intent(user_message)
        ):
            # Real human evidence: after rejecting a proposal, "I want to
            # book another appointment" was treated as a continuation of
            # the rejected attempt - stale service/date/time silently
            # survived and swallowed the customer's actual new answers,
            # eventually producing a slot-selection prompt with no options
            # ever shown for THIS booking. Route through the exact same
            # cold-start path a truly fresh conversation would take.
            state = BookingFlowState.new_conversation()
        unsupported = self._unsupported_lifecycle_response(user_message)
        if unsupported is not None and not state.active:
            return BookingConversationResult(unsupported, state)
        if not state.active:
            # A retrospective question ("What appointment did I just book?")
            # contains booking-verb/appointment vocabulary that would
            # otherwise misfire the intent checks below and restart a new
            # booking flow. Defer to the receptionist model instead, which
            # has the actual conversation history (including the
            # confirmation reply) to answer from.
            if _RETROSPECTIVE_BOOKING_QUESTION_PATTERN.search(user_message):
                return None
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
                if discovery.displayed_service_options:
                    state = discovery.model_copy(update={"active": True}, deep=True)
                    continued_from_displayed_options = True
                elif not discovery.displayed_options:
                    return BookingConversationResult(
                        "I do not have a current displayed availability list to select from. "
                        "Please check availability first.",
                        state,
                    )
                else:
                    state = discovery.model_copy(update={"active": True}, deep=True)
                    continued_from_displayed_options = True

            catalog = CatalogService(
                session,
                organisation_slug=self._organisation_slug,
                result_limit=self._result_limit,
            )
            facts = self._extract_turn_facts(user_message, catalog)
            # If the user message contains booking verbs (e.g. "book"), a
            # full booking intent mentioning "appointment", or a safely
            # resolved service/date/time request, collect it. Otherwise defer
            # to the generic receptionist model.
            verb_match = re.search(r"\b(book|schedule|make)\b", user_message, flags=re.IGNORECASE)
            if (
                not state.active
                and not self._is_booking_intent(user_message)
                and not self._is_available_times_request(user_message)
                and not self._is_available_dates_request(user_message)
                and not verb_match
                and facts.service_id is None
            ):
                return None
            # Reactivating from a genuinely inactive flow (state.active was
            # False) means there is no in-progress booking to continue -
            # any leftover service/date/time/displayed-options on `state`
            # belong to a PREVIOUS, already-concluded attempt (rejected,
            # completed, or abandoned) and must never leak into what the
            # customer experiences as a brand new booking. Start from a
            # genuinely blank flow here; the turn-fact merge above/below
            # still applies whatever THIS message specifies on top of it.
            # (The discovery-continuation branch above already assigned its
            # own, intentionally-reused `state` and must not be reset here.)
            if not continued_from_displayed_options:
                state = BookingFlowState(active=True)

            # If no deterministic facts were found, ask for the service and
            # activate the booking flow so subsequent turns are collected.
            if (
                not continued_from_displayed_options
                and facts.service_id is None
                and facts.date is None
                and facts.time_preference is None
            ):
                if "booking" in user_message.casefold():
                    return self._display_service_catalog(catalog, state)
                return BookingConversationResult(
                    "Which service would you like to book?",
                    state,
                )

        catalog = CatalogService(
            session,
            organisation_slug=self._organisation_slug,
            result_limit=self._result_limit,
        )
        if self._is_service_catalog_request(user_message):
            try:
                return self._service_catalog_interruption_response(catalog, state)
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

        if state.customer_phone is not None:
            phone_correction = self._resolve_phone_correction(user_message, state)
            if phone_correction is not None:
                corrected_raw, is_relative = phone_correction
                try:
                    corrected_phone = self._validate_and_normalize_phone(
                        corrected_raw, state
                    )
                except (CustomerInputError, ValueError):
                    settings = __import__(
                        "app.core.config", fromlist=["get_settings"]
                    ).get_settings()
                    example = "0771234567 or +94771234567"
                    return BookingConversationResult(
                        f"That corrected phone number doesn't look valid. Please "
                        f"provide a valid phone number, for example {example}.",
                        state,
                    )
                updated = state.model_copy(
                    update={
                        "customer_phone": corrected_phone,
                        "identity_name_conflict": False,
                        "existing_customer_name": None,
                        "proposal": None,
                        "confirmation_state": None,
                    },
                    deep=True,
                )
                if updated.customer_name is not None:
                    return self._create_proposal(session, thread_id, updated)
                return BookingConversationResult(
                    "What name should I use for this appointment?",
                    updated,
                )
            if (
                self._is_ambiguous_phone_correction_attempt(user_message)
                and not state.identity_name_conflict
            ):
                # No full number was embedded in this message (e.g. "I'd
                # like to change the phone number"). Route back into the
                # same fragment-accumulating collection path used for the
                # initial phone capture below, rather than requiring the
                # correction in one breath - clearing the old candidate and
                # any stale accumulator so the new number starts clean and
                # its prefix is never lost across turns.
                return BookingConversationResult(
                    "Sure - please tell me the new phone number, digit by digit is fine.",
                    state.model_copy(
                        update={"customer_phone": None, "pending_phone_digits": ""},
                        deep=True,
                    ),
                )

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

        if turn_facts.exact_time_minutes is not None:
            merged = merged.model_copy(
                update={
                    "exact_time_minutes": turn_facts.exact_time_minutes,
                    "displayed_options": [],
                    "selected_slot": None,
                    "proposal": None,
                    "confirmation_state": None,
                },
                deep=True,
            )

        # Replace state with merged state for subsequent deterministic flow.
        state = merged

        if state.displayed_service_options:
            try:
                selected_service = resolve_displayed_service_option(
                    user_message.strip().rstrip(".!?"),
                    state.displayed_service_options,
                )
            except CandidateSelectionError:
                if self._looks_like_slot_selection(user_message):
                    count = len(state.displayed_service_options)
                    return BookingConversationResult(
                        f"I only showed {count} services. Please choose 1 through {count}, "
                        "or type the service name.",
                        state,
                    )
            else:
                updated = state.on_service_change(
                    service_id=selected_service.service_id,
                    service_name=selected_service.service_name,
                ).model_copy(
                    update={
                        "active": True,
                        "organisation_id": selected_service.organisation_id,
                        "displayed_service_options": [],
                    },
                    deep=True,
                )
                return BookingConversationResult(
                    f"What date would you prefer for {selected_service.service_name}?",
                    updated,
                )

        if state.service_id is None:
            if self._is_available_dates_request(user_message):
                return BookingConversationResult(
                    "Which service would you like to check dates for?",
                    state.model_copy(
                        update={"active": True, "displayed_service_options": []},
                        deep=True,
                    ),
                )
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
            if self._is_available_dates_request(user_message):
                return self._display_available_dates(session, state)
            out_of_scope = self._out_of_scope_interruption_response(user_message, state)
            if out_of_scope is not None:
                return BookingConversationResult(out_of_scope, state)
            if state.displayed_date_options:
                try:
                    selected_date = resolve_displayed_date_option(
                        user_message.strip().rstrip(".!?"),
                        state.displayed_date_options,
                    ).selected_date
                except CandidateSelectionError:
                    if self._looks_like_slot_selection(user_message):
                        count = len(state.displayed_date_options)
                        return BookingConversationResult(
                            f"I only showed {count} dates. Please choose 1 through {count}, "
                            "or type a date like tomorrow.",
                            state,
                        )
                else:
                    updated = state.on_date_change(selected_date)
                    return BookingConversationResult(
                        "Do you prefer morning, afternoon, evening, or any available time?",
                        updated,
                    )
            requested_date = self._parse_date(user_message, allow_standalone_day=True)
            if requested_date is None:
                if self._looks_like_date_attempt(user_message):
                    return self._clarification_response(
                        "I couldn't understand that date. You can say tomorrow, next Monday, or 2026-08-12.",
                        state,
                        examples="tomorrow, next Monday, or 2026-08-12.",
                    )
                if state.service_name:
                    return self._clarification_response(
                        f"What date would you prefer for {state.service_name}?",
                        state,
                        examples="tomorrow, next Monday, or 2026-08-12.",
                    )
                return self._clarification_response(
                    "What date would you prefer? You can say tomorrow or use YYYY-MM-DD.",
                    state,
                    examples="tomorrow, next Monday, or 2026-08-12.",
                )
            updated = state.on_date_change(requested_date)
            return BookingConversationResult(
                "Do you prefer morning, afternoon, evening, or any available time?",
                updated,
            )

        if self._is_available_dates_request(user_message):
            return self._display_available_dates(session, state)

        if (
            self._is_available_times_request(user_message)
            and state.date_preference is not None
        ):
            return self._display_availability(
                session,
                state.on_time_preference_change("any"),
            )

        if (
            (state.time_preference is None or not state.displayed_options)
            and state.selected_slot is None
            and re.search(r"\b(?:earliest|next\s+available|first\s+available)\b", user_message, flags=re.IGNORECASE)
        ):
            # "Book the earliest slot" while still being asked for a time
            # period is a common, unambiguous shortcut: it means "any time
            # of day, and just pick the first available option" - reuse the
            # existing availability lookup and slot-ordinal resolver rather
            # than adding new booking logic.
            availability = self._display_availability(
                session, state.on_time_preference_change("any")
            )
            if availability.booking_flow.displayed_options:
                try:
                    option = resolve_displayed_slot_option(
                        "first", availability.booking_flow.displayed_options
                    )
                except SlotSelectionError:
                    return availability
                selected = SelectedSlot.from_displayed_option(option)
                updated = availability.booking_flow.model_copy(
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
            return availability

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
                time_preference = self._parse_exact_time_preference(user_message)
            if time_preference is None:
                out_of_scope = self._out_of_scope_interruption_response(
                    user_message,
                    state,
                )
                if out_of_scope is not None:
                    return BookingConversationResult(out_of_scope, state)
                return self._clarification_response(
                    "Do you prefer morning, afternoon, evening, or any available time?",
                    state,
                    examples="morning, afternoon, evening, or any available time.",
                )
            updated = state.on_time_preference_change(time_preference)
            exact_time = self._parse_exact_time_minutes(user_message)
            if exact_time is not None:
                updated = updated.model_copy(
                    update={"exact_time_minutes": exact_time},
                    deep=True,
                )
            return self._display_availability(session, updated)

        if state.selected_slot is None:
            informational = self._informational_interruption_response(
                user_message,
                state,
            )
            if informational is not None:
                return BookingConversationResult(informational, state)
            out_of_scope = self._out_of_scope_interruption_response(user_message, state)
            if out_of_scope is not None:
                return BookingConversationResult(out_of_scope, state)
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
            existing_name = state.existing_customer_name

            # 1. Natural affirmative — use the existing authoritative profile
            if self._is_existing_identity_confirmation(user_message, existing_name):
                updated = state.model_copy(
                    update={
                        "customer_name": existing_name,
                        "identity_name_conflict": False,
                    },
                    deep=True,
                )
                return self._create_proposal(session, thread_id, updated)

            # 2. Check if user is supplying a different phone number to continue with a different identity
            try:
                new_phone = parse_phone_field(
                    user_message.strip(),
                    lambda raw: self._validate_and_normalize_phone(raw, state),
                )
                updated = state.model_copy(
                    update={
                        "customer_phone": new_phone,
                        "identity_name_conflict": False,
                        "existing_customer_name": None,
                    },
                    deep=True,
                )
                return self._create_proposal(session, thread_id, updated)
            except (CustomerInputError, ValueError):
                pass

            # 3. User is insisting on a different name — do not loop, explain options
            safe_response = (
                "This phone is already associated with an existing customer profile. "
                "I can use that profile for this booking, or you can provide another phone number."
            )
            return BookingConversationResult(
                response=safe_response,
                booking_flow=state,
            )

        if state.customer_name is None:
            customer_name, customer_phone = self._extract_customer_name_and_phone(
                user_message,
                state,
            )
            if customer_name is None and customer_phone is None:
                out_of_scope = self._out_of_scope_interruption_response(
                    user_message,
                    state,
                )
                if out_of_scope is not None:
                    return BookingConversationResult(out_of_scope, state)
                return BookingConversationResult(
                    "What name should I use for this appointment?",
                    state,
                )
            if customer_name is None:
                return BookingConversationResult(
                    "What name should I use for this appointment?",
                    state.model_copy(
                        update={"customer_phone": customer_phone},
                        deep=True,
                    ),
                )
            updated = state.model_copy(
                update={
                    "customer_name": customer_name,
                    "customer_phone": customer_phone or state.customer_phone,
                },
                deep=True,
            )
            if updated.customer_phone is not None:
                return self._create_proposal(session, thread_id, updated)
            return BookingConversationResult(
                "What phone number should I use for the booking?",
                updated,
            )

        if state.customer_phone is None:
            phone_input = user_message
            phone_match = _PHONE_PATTERN.search(user_message)
            if phone_match is not None:
                phone_input = phone_match.group(0)
            # A human speaking a phone number naturally often pauses partway
            # through ("zero seven seven" ... "one two three four five six
            # seven"), and each pause is its own VAD utterance. This shared
            # helper accumulates recognizable digit fragments across turns
            # rather than rejecting each incomplete piece - see
            # accumulate_phone_digits() for the exact contract, shared with
            # cancellation/rescheduling so all three workflows behave
            # identically instead of duplicating this parsing.
            customer_phone, updated_pending_digits = accumulate_phone_digits(
                phone_input,
                pending_digits=state.pending_phone_digits,
                parse=lambda raw: parse_phone_field(
                    raw, lambda normalized: self._validate_and_normalize_phone(normalized, state)
                ),
            )
            if customer_phone is None:
                if updated_pending_digits != state.pending_phone_digits:
                    digits_so_far = len(updated_pending_digits)
                    return BookingConversationResult(
                        f"Got it, I have {digits_so_far} digits so far. Please "
                        "continue with the rest of your phone number.",
                        state.model_copy(
                            update={"pending_phone_digits": updated_pending_digits},
                            deep=True,
                        ),
                    )
                out_of_scope = self._out_of_scope_interruption_response(
                    user_message,
                    state,
                )
                if out_of_scope is not None:
                    return BookingConversationResult(out_of_scope, state)
                # Friendly user-facing message without leaking internals.
                example = "0771234567 or +94771234567"
                return BookingConversationResult(
                    f"That phone number doesn't look valid. Please enter a valid phone number, for example {example}.",
                    state,
                )
            updated = state.model_copy(
                update={"customer_phone": customer_phone, "pending_phone_digits": ""},
                deep=True,
            )
            return self._create_proposal(session, thread_id, updated)

        return self._create_proposal(session, thread_id, state)
