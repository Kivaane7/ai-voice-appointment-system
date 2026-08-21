"""Assistant SPEECH text normalization - kept strictly separate from the
customer-facing DISPLAY text.

Voice TTS must never mechanically read the same markdown/card text shown on
screen: phone numbers get pronounced as huge cardinal numbers, long
appointment references sound like gibberish, and full confirmation cards
are slow and awkward to listen to. These transforms are applied ONLY to the
text handed to the TTS engine - the display/chat text is never touched.
"""

from __future__ import annotations

import re

_DIGIT_SPEECH_WORDS = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}

# Matches the same phone-shaped substrings used elsewhere in the codebase
# (customer_input/booking_conversation _PHONE_PATTERN): a long run of
# digits with optional separators, requiring at least 7 characters between
# its first and last digit. Deliberately long-run-only so ordinary short
# numbers in dates/times ("24 August", "10:00 AM") never match - those have
# far fewer than 7 digit/separator characters in a row and "10:00" contains
# a colon, which is outside this pattern's allowed character set.
_PHONE_LIKE_PATTERN = re.compile(
    r"(?<![A-Za-z0-9-])(?:\+|00)?\d[\d\s().-]{5,}\d(?![A-Za-z0-9-])"
)
_REFERENCE_PATTERN = re.compile(r"\bAPT-[A-Z0-9]{4,28}\b", re.IGNORECASE)
_CONFIRMATION_FIELD_PATTERN = re.compile(
    r"^(Service|Staff|Date|Time|Duration|Location|Customer|Phone):\s*(.+)$",
    re.MULTILINE,
)


def digits_to_speech(raw: str) -> str:
    """Render a digit sequence (optionally with a leading '+') as spoken
    digit words - "0771234567" -> "zero seven seven one two three four
    five six seven", never as a cardinal number."""

    words: list[str] = []
    for char in raw:
        if char == "+":
            words.append("plus")
        elif char.isdigit():
            words.append(_DIGIT_SPEECH_WORDS[char])
    return " ".join(words)


def last_digits_to_speech(raw: str, *, count: int = 4) -> str:
    """Spoken digit words for just the trailing `count` digits of a value -
    used for the concise "phone number ends in ..." confirmation phrasing."""

    digits = re.sub(r"\D", "", raw)
    return digits_to_speech(digits[-count:]) if digits else ""


def _condense_booking_confirmation_for_speech(display_text: str) -> str | None:
    if "Please confirm these booking details:" not in display_text:
        return None
    fields = dict(_CONFIRMATION_FIELD_PATTERN.findall(display_text))
    service = fields.get("Service") or "your appointment"
    sentence = f"I have a {service}"
    staff = fields.get("Staff")
    if staff and staff != "Not provided":
        sentence += f" with {staff}"
    date_text = fields.get("Date")
    if date_text:
        sentence += f" on {date_text}"
    time_text = fields.get("Time")
    if time_text:
        start_time = time_text.split("-")[0].strip()
        sentence += f" at {start_time}"
    location = fields.get("Location")
    if location and location != "Not specified":
        sentence += f" at {location}"
    sentence += "."
    phone = fields.get("Phone")
    if phone and phone != "Not provided" and re.sub(r"\D", "", phone):
        sentence += f" The phone number ends in {last_digits_to_speech(phone)}."
    sentence += " Would you like me to confirm this booking? Say yes to confirm."
    return sentence


def _condense_availability_list_for_speech(display_text: str) -> str | None:
    if not display_text.startswith("Here are the available appointment times:"):
        return None
    return (
        "I found several available times - they're all shown on screen. "
        "You can say first, second, earliest, or another option number."
    )


def _condense_booking_success_for_speech(display_text: str) -> str | None:
    if not display_text.startswith("Your appointment has been confirmed."):
        return None
    fields = dict(_CONFIRMATION_FIELD_PATTERN.findall(display_text))
    sentence = "Your appointment has been confirmed."
    date_text = fields.get("Date")
    time_text = fields.get("Time")
    if date_text:
        sentence += f" It's on {date_text}"
        if time_text:
            sentence += f" at {time_text.split('-')[0].strip()}"
        sentence += "."
    sentence += " The reference is shown on screen."
    return sentence


def _condense_cancellation_confirmation_for_speech(display_text: str) -> str | None:
    if "Please confirm this appointment cancellation:" not in display_text:
        return None
    fields = dict(_CONFIRMATION_FIELD_PATTERN.findall(display_text))
    service = fields.get("Service") or "your appointment"
    sentence = f"I have your {service}"
    staff = fields.get("Staff")
    if staff and staff != "Not provided":
        sentence += f" with {staff}"
    date_text = fields.get("Date")
    if date_text:
        sentence += f" on {date_text}"
    time_text = fields.get("Time")
    if time_text:
        start_time = time_text.split("-")[0].strip()
        sentence += f" at {start_time}"
    sentence += "."
    sentence += " Would you like me to cancel this appointment? Say yes to cancel, or no to keep it."
    return sentence


def render_speech_text(display_text: str) -> str:
    """Return the TTS-safe rendering of one assistant response.

    Long confirmation cards get condensed to a natural spoken sentence
    (booking and cancellation); any other response only has its phone-like
    digit runs spelled out as digit words and appointment references
    replaced with a safe spoken reference to the screen - dates, times, and
    all other text pass through completely unchanged.
    """

    condensed = (
        _condense_booking_confirmation_for_speech(display_text)
        or _condense_cancellation_confirmation_for_speech(display_text)
        or _condense_availability_list_for_speech(display_text)
        or _condense_booking_success_for_speech(display_text)
    )
    if condensed is not None:
        return condensed

    def _replace_phone(match: re.Match[str]) -> str:
        return digits_to_speech(match.group(0))

    text = _PHONE_LIKE_PATTERN.sub(_replace_phone, display_text)
    text = _REFERENCE_PATTERN.sub(
        "your appointment reference, which is shown on screen,", text
    )
    return text
