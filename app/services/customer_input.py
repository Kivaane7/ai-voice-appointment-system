"""Deterministic customer-field parsing for appointment conversations."""

from __future__ import annotations

import re
from datetime import date, timedelta
from collections.abc import Callable
from dataclasses import dataclass


class CustomerInputError(ValueError):
    """Raised when customer-supplied field text is unsafe or invalid."""


_WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}
_MONTHS = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}


_ORDINAL_ONES = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
}
_ORDINAL_TEENS = {
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
    "thirteenth": 13,
    "fourteenth": 14,
    "fifteenth": 15,
    "sixteenth": 16,
    "seventeenth": 17,
    "eighteenth": 18,
    "nineteenth": 19,
}
_ORDINAL_TENS_WHOLE = {"twentieth": 20, "thirtieth": 30}
_CARDINAL_TENS = {"twenty": 20, "thirty": 30}
_ALL_ORDINAL_WORDS = {**_ORDINAL_ONES, **_ORDINAL_TEENS, **_ORDINAL_TENS_WHOLE}
_ORDINAL_WORD_PATTERN = re.compile(
    r"\b(" + "|".join(sorted(_ALL_ORDINAL_WORDS, key=len, reverse=True)) + r")\b"
)
_COMPOUND_ORDINAL_PATTERN = re.compile(
    r"\b(twenty|thirty)[\s-]+(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)\b"
)


def _spell_out_ordinal_days_as_digits(normalized: str) -> str:
    """Convert spelled-out day-of-month ordinals ("twenty-fourth", "twenty
    fourth") to plain digits ("24") so the existing digit-based date regexes
    can recognise them - handles STT output for spoken dates like "the
    twenty-fourth of August", which real-model transcription renders as
    words rather than digits."""

    def _replace_compound(match: re.Match[str]) -> str:
        return str(_CARDINAL_TENS[match.group(1)] + _ORDINAL_ONES[match.group(2)])

    text = _COMPOUND_ORDINAL_PATTERN.sub(_replace_compound, normalized)

    def _replace_single(match: re.Match[str]) -> str:
        return str(_ALL_ORDINAL_WORDS[match.group(1)])

    return _ORDINAL_WORD_PATTERN.sub(_replace_single, text)


def _future_month_day(*, day: int, month: int, today: date) -> date | None:
    """Resolve a month/day expression to the next non-past calendar date."""

    try:
        parsed = date(today.year, month, day)
    except ValueError:
        return None
    if parsed < today:
        try:
            parsed = date(today.year + 1, month, day)
        except ValueError:
            return None
    return parsed


def parse_natural_date(
    value: str,
    *,
    today: date,
    allow_standalone_day: bool = False,
) -> date | None:
    """Parse bounded appointment-date language using the business-local date.

    This intentionally handles common receptionist phrases only. It does not
    guess vague expressions such as "soon" or "later".
    """

    normalized = " ".join(value.casefold().strip(" .!?").split())
    if not normalized:
        return None

    # Strip harmless conversational filler words
    normalized = re.sub(r"\b(?:then|please|for me|instead|ok|okay)\s*$", "", normalized).strip()
    normalized = " ".join(normalized.split())
    normalized = _spell_out_ordinal_days_as_digits(normalized)

    if re.search(r"\bday\s+after\s+tomorrow\b", normalized):
        return today + timedelta(days=2)
    if re.search(r"\btomorrow\b", normalized):
        return today + timedelta(days=1)
    if re.search(r"\btoday\b", normalized):
        return today

    iso_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", normalized)
    if iso_match is not None:
        try:
            parsed = date.fromisoformat(iso_match.group(1))
        except ValueError:
            return None
        return parsed if parsed >= today else None

    weekday_match = re.search(
        r"\b(?:(this|next)\s+)?"
        r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
        normalized,
    )

    day_month_match = re.search(
        r"\b(\d{1,2})(?:st|nd|rd|th)?(?:\s+th)?(?:\s+of)?\s+"
        r"(january|jan|february|feb|march|mar|april|apr|may|june|jun|"
        r"july|jul|august|aug|september|sept|sep|october|oct|november|nov|"
        r"december|dec)\b",
        normalized,
    )
    if day_month_match is not None:
        parsed_date = _future_month_day(
            day=int(day_month_match.group(1)),
            month=_MONTHS[day_month_match.group(2)],
            today=today,
        )
        if weekday_match is not None and parsed_date is not None:
            target_weekday = _WEEKDAYS[weekday_match.group(2)]
            if parsed_date.weekday() != target_weekday:
                return None
        return parsed_date

    month_day_match = re.search(
        r"\b(january|jan|february|feb|march|mar|april|apr|may|june|jun|"
        r"july|jul|august|aug|september|sept|sep|october|oct|november|nov|"
        r"december|dec)\s+(\d{1,2})(?:st|nd|rd|th)?\b",
        normalized,
    )
    if month_day_match is not None:
        parsed_date = _future_month_day(
            day=int(month_day_match.group(2)),
            month=_MONTHS[month_day_match.group(1)],
            today=today,
        )
        if weekday_match is not None and parsed_date is not None:
            target_weekday = _WEEKDAYS[weekday_match.group(2)]
            if parsed_date.weekday() != target_weekday:
                return None
        return parsed_date

    standalone_day_match = re.search(
        r"\b(?:on\s+)?(?:the\s+)?(\d{1,2})(?:\s*(?:st|nd|rd|th))?\b",
        normalized,
    )
    if standalone_day_match is not None:
        day_val = int(standalone_day_match.group(1))
        if 1 <= day_val <= 31:
            parsed_date = _future_month_day(
                day=day_val,
                month=today.month,
                today=today,
            )
            if weekday_match is not None and parsed_date is not None:
                target_weekday = _WEEKDAYS[weekday_match.group(2)]
                if parsed_date.weekday() != target_weekday:
                    return None
                return parsed_date
            if allow_standalone_day:
                return parsed_date

    if weekday_match is not None:
        modifier = weekday_match.group(1)
        target_weekday = _WEEKDAYS[weekday_match.group(2)]
        days_ahead = (target_weekday - today.weekday()) % 7
        if modifier == "next":
            days_ahead = days_ahead or 7
        elif modifier is None and days_ahead == 0:
            days_ahead = 7
        return today + timedelta(days=days_ahead)

    return None


@dataclass(frozen=True)
class PhonePolicy:
    """Configured phone policy for one appointment organisation."""

    demo_phone_region: str | None
    demo_organisation_slug: str
    organisation_slug: str


_DIGIT_WORDS = {
    "zero": "0",
    "oh": "0",
    "o": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}
_MULTIPLIERS = {"double": 2, "triple": 3}
_PHONE_FILLER_WORDS = {
    "contact",
    "my",
    "number",
    "phone",
    "is",
    "it",
    "its",
    "it's",
    "please",
    "use",
    "this",
    "the",
}


def _normalized_words(value: str) -> list[str]:
    return re.findall(r"[a-z']+|\d+", value.casefold())


def spoken_phone_to_digits(value: str) -> str:
    """Convert a simple spoken phone number into digits.

    Only phone-specific digit vocabulary is accepted. Any unrelated word makes
    the parse fail so this cannot quietly reinterpret normal conversation as a
    phone number.
    """

    digits: list[str] = []
    pending_multiplier: int | None = None
    saw_phone_token = False
    for word in _normalized_words(value):
        if word.isdigit():
            digits.append(word)
            saw_phone_token = True
            pending_multiplier = None
            continue
        if word in _PHONE_FILLER_WORDS:
            continue
        if word in _MULTIPLIERS:
            if pending_multiplier is not None:
                raise CustomerInputError("Malformed spoken phone multiplier.")
            pending_multiplier = _MULTIPLIERS[word]
            saw_phone_token = True
            continue
        digit = _DIGIT_WORDS.get(word)
        if digit is None:
            raise CustomerInputError("Unsupported spoken phone word.")
        digits.extend([digit] * (pending_multiplier or 1))
        pending_multiplier = None
        saw_phone_token = True

    if pending_multiplier is not None:
        raise CustomerInputError("Unfinished spoken phone multiplier.")
    result = "".join(digits)
    if not saw_phone_token or not result:
        raise CustomerInputError("No spoken phone digits found.")
    return result


def extract_phone_digit_fragment(message: str) -> str | None:
    """Return recognizable phone digits from one utterance, or None if the
    message does not look like a phone-digit fragment at all.

    Reuses spoken_phone_to_digits's own strict vocabulary (any word outside
    digit words and phone filler words raises) so this only ever matches
    genuinely digit-like utterances - never ordinary sentences.
    """

    try:
        digits = spoken_phone_to_digits(message)
    except CustomerInputError:
        return None
    return digits or None


def parse_phone_field(
    value: str,
    normalize: Callable[[str], str],
) -> str:
    """Parse typed or simple spoken phone text through the configured policy."""

    try:
        return normalize(value)
    except ValueError as typed_error:
        if not re.search(r"[A-Za-z]", value):
            raise CustomerInputError(str(typed_error)) from typed_error
    digits = spoken_phone_to_digits(value)
    try:
        return normalize(digits)
    except ValueError as spoken_error:
        raise CustomerInputError(str(spoken_error)) from spoken_error


def accumulate_phone_digits(
    message: str,
    *,
    pending_digits: str,
    parse: Callable[[str], str],
) -> tuple[str | None, str]:
    """Resolve a phone number from one message, falling back to digit-
    fragment accumulation across turns for spoken numbers that arrive in
    pieces (e.g. "zero seven seven" ... "one two three" ... "four five six
    seven"). This is the ONE shared accumulation contract every workflow
    that collects a customer phone (booking, cancellation, rescheduling)
    should call, so normalization/completion validation never diverges
    between them even though each workflow keeps its own accumulator field.

    Returns (validated_phone, updated_pending_digits): phone is None while
    more digits are still needed, and pending_digits is the accumulator
    value the caller should persist - empty once resolved (or when this
    message plainly isn't a phone fragment at all, leaving prior digits
    untouched only when the caller wants that; see the incomplete branch
    below which explicitly threads pending_digits through unchanged for a
    non-fragment message so no unrelated turn can wipe an in-progress
    accumulation).
    """

    try:
        return parse(message), ""
    except (CustomerInputError, ValueError):
        pass
    fragment_digits = extract_phone_digit_fragment(message)
    # Only treat THIS message as a PARTIAL fragment when either we are
    # already mid-accumulation (a continuation, whatever its own length) or
    # it's clearly too short to be a complete number on its own (below the
    # minimum valid phone length everywhere in this codebase). A single
    # already-complete-length submission with no prior fragment (e.g. a
    # typed but too-long number) is a genuine invalid phone, not a
    # fragment to accumulate.
    if not fragment_digits or not (pending_digits or len(fragment_digits) < 7):
        return None, pending_digits
    accumulated = pending_digits + fragment_digits
    try:
        return parse(accumulated), ""
    except (CustomerInputError, ValueError):
        return None, accumulated


_RELATIVE_PHONE_WORD_COUNTS = {"one": 1, "two": 2, "three": 3, "four": 4}
_RELATIVE_PHONE_CORRECTION_PATTERN = re.compile(
    r"\blast\s+(?:(one|two|three|four|\d+)\s+)?(digit|digits)\b[^\d]*?\bto\s+(\d+)\b",
    re.IGNORECASE,
)


def apply_relative_phone_digit_correction(
    message: str,
    current_phone: str | None,
) -> str | None:
    """Return a phone corrected per "change the last N digit(s) to X" phrasing.

    Returns None when the message does not express this exact shape, or when
    the stated digit count does not unambiguously match the replacement
    digits supplied - an intentionally conservative match so this never
    silently guesses at a genuinely ambiguous correction. "last digit to X"
    (no explicit count, singular) implies exactly one digit; "last digits to
    X" with no explicit count is treated as ambiguous rather than guessed.
    """

    if not current_phone:
        return None
    match = _RELATIVE_PHONE_CORRECTION_PATTERN.search(message)
    if match is None:
        return None
    count_token, digit_word, replacement_digits = (
        match.group(1),
        match.group(2),
        match.group(3),
    )
    if count_token is None:
        if digit_word.casefold() != "digit":
            return None
        count = 1
    else:
        count = _RELATIVE_PHONE_WORD_COUNTS.get(count_token.casefold())
        if count is None:
            try:
                count = int(count_token)
            except ValueError:
                return None
    if count != len(replacement_digits):
        return None
    if count < 1 or count >= len(current_phone):
        return None
    if not current_phone[-count:].isdigit():
        return None
    return current_phone[:-count] + replacement_digits


def normalize_configured_phone(
    value: str,
    *,
    generic_normalize: Callable[[str], str],
    policy: PhonePolicy,
) -> str:
    """Normalize a phone number through the shared configured boundary."""

    try:
        normalized = generic_normalize(value)
    except ValueError:
        normalized = value.strip()
    if (
        policy.demo_phone_region == "LK"
        and policy.demo_organisation_slug == policy.organisation_slug
    ):
        candidate = normalized
        for separator in (" ", "\t", "\r", "\n", "-", "(", ")", "."):
            candidate = candidate.replace(separator, "")
        if candidate.startswith("00"):
            candidate = f"+{candidate[2:]}"
        if candidate.startswith("+"):
            digits = candidate[1:]
            if digits.startswith("94") and len(digits) == 11 and digits.isdigit():
                return f"+{digits}"
            raise CustomerInputError(
                "Sri Lankan mobile phone must be 10 local digits or +94 plus 9 digits."
            )
        if candidate.isdigit() and len(candidate) == 10 and candidate.startswith("0"):
            return f"+94{candidate[1:]}"
        if candidate.isdigit() and len(candidate) == 11 and candidate.startswith("94"):
            return f"+{candidate}"
        raise CustomerInputError(
            "Sri Lankan mobile phone must be 10 local digits or +94 plus 9 digits."
        )
    return generic_normalize(value)


_REFERENCE_PATTERN = re.compile(r"\bAPT-[A-Z0-9]{4,28}\b", re.IGNORECASE)


def normalize_public_reference(value: str) -> str:
    """Extract one exact public appointment reference with harmless punctuation."""

    matches = _REFERENCE_PATTERN.findall(value.strip())
    if len(matches) != 1:
        raise CustomerInputError("Appointment reference is invalid.")
    return matches[0].upper().strip(".,:;!?")


_COMMAND_NAMES = {
    "yes",
    "yes confirm",
    "yes please",
    "yeah",
    "yep",
    "confirm",
    "please confirm",
    "confirm booking",
    "confirm cancellation",
    "confirm reschedule",
    "okay",
    "ok",
    "no",
    "no thanks",
    "cancel",
    "cancel it",
    "dont cancel",
    "do not cancel",
    "book it",
    "reschedule it",
    "first",
    "first one",
    "second",
    "second one",
    "third",
    "third one",
    "last one",
    "earliest",
    "latest",
    "never mind",
    "stop",
    "forget it",
    "leave it",
    "dont do that",
    "do not do that",
    "the available one",
}


def looks_like_customer_name_command(value: str) -> bool:
    normalized = value.strip().casefold().replace("don't", "dont")
    normalized = re.sub(r"[^a-z0-9']+", " ", normalized)
    normalized = " ".join(normalized.split())
    if normalized in _COMMAND_NAMES:
        return True
    return bool(
        re.fullmatch(
            r"(?:the\s+)?(?:first|second|third|fourth|fifth|last)"
            r"(?:\s+(?:one|option|slot|appointment))?",
            normalized,
        )
    )


def parse_customer_name_field(
    value: str,
    normalize: Callable[[str], str],
) -> str:
    """Accept plausible names while rejecting obvious workflow commands."""

    if looks_like_customer_name_command(value):
        raise CustomerInputError("Customer name looks like a workflow command.")
    return normalize(value)
