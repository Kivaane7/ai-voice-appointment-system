"""Unit tests for the assistant speech-text normalization layer.

Covers: phone numbers are spoken as digit sequences (never cardinal
numbers), appointment references are never read aloud as gibberish,
confirmation cards are condensed to a natural spoken sentence, and
ordinary dates/times pass through completely untouched.
"""

from app.services.speech_text import (
    digits_to_speech,
    last_digits_to_speech,
    render_speech_text,
)


def test_digits_to_speech_renders_local_phone_digit_by_digit() -> None:
    assert digits_to_speech("0771234567") == (
        "zero seven seven one two three four five six seven"
    )


def test_digits_to_speech_renders_plus_prefixed_phone() -> None:
    assert digits_to_speech("+94771234567") == (
        "plus nine four seven seven one two three four five six seven"
    )


def test_last_digits_to_speech_defaults_to_trailing_four() -> None:
    assert last_digits_to_speech("+94771234567") == "four five six seven"


def test_render_speech_text_spells_out_phone_number_in_generic_text() -> None:
    text = "Your contact number on file is 0771234567."
    rendered = render_speech_text(text)
    assert "zero seven seven one two three four five six seven" in rendered
    assert "0771234567" not in rendered


def test_render_speech_text_never_touches_dates_or_times() -> None:
    text = "Your appointment is on 24 August 2026 at 10:00 AM."
    rendered = render_speech_text(text)
    assert rendered == text


def test_render_speech_text_replaces_appointment_reference_safely() -> None:
    text = "Your appointment reference is APT-9EAD8949AB12."
    rendered = render_speech_text(text)
    assert "APT-9EAD8949AB12" not in rendered
    assert "shown on screen" in rendered


def test_render_speech_text_condenses_booking_confirmation_card() -> None:
    display_text = (
        "Please confirm these booking details:\n"
        "Service: Initial Consultation\n"
        "Staff: Nimal Fernando\n"
        "Date: Monday, 24 August 2026\n"
        "Time: 10:00 AM - 10:30 AM\n"
        "Duration: 30 minutes\n"
        "Location: Main Demo Office\n"
        "Customer: Annie\n"
        "Phone: +94771234567\n"
        "Would you like me to confirm this booking? Say yes to confirm, or tell me what you'd like to change."
    )
    speech = render_speech_text(display_text)

    assert "APT-" not in speech
    assert "+94771234567" not in speech
    assert "0771234567" not in speech
    assert "Please confirm these booking details" not in speech
    assert "Initial Consultation" in speech
    assert "Nimal Fernando" in speech
    assert "Monday, 24 August 2026" in speech
    assert "10:00 AM" in speech
    assert "Main Demo Office" in speech
    assert "ends in four five six seven" in speech
    assert "Say yes to confirm" in speech
    # Concise: the condensed speech must be meaningfully shorter than the
    # raw card, proving this is not the same text mechanically read aloud.
    assert len(speech) < len(display_text)


def test_render_speech_text_condenses_cancellation_confirmation_card() -> None:
    display_text = (
        "Please confirm this appointment cancellation:\n"
        "Reference: APT-9EAD8949AB12\n"
        "Service: Initial Consultation\n"
        "Staff: Nimal Fernando\n"
        "Date: Monday, 24 August 2026\n"
        "Time: 10:00 AM - 10:30 AM\n"
        "Location: Main Demo Office\n"
        "Would you like me to cancel this appointment? Say yes to cancel, or no to keep it."
    )
    speech = render_speech_text(display_text)

    assert "APT-" not in speech
    assert "Please confirm this appointment cancellation" not in speech
    assert "Initial Consultation" in speech
    assert "Nimal Fernando" in speech
    assert "Say yes to cancel" in speech
    assert len(speech) < len(display_text)


def test_render_speech_text_shortens_a_ten_slot_availability_card() -> None:
    lines = ["Here are the available appointment times:"]
    for index in range(1, 11):
        lines.append(
            f"{index}. Monday, 24 August 2026 at {9 + index}:00 AM - "
            f"Nimal Fernando at Main Demo Office"
        )
    lines.append("Reply with an option number, earliest, latest, or say the last option.")
    display_text = "\n".join(lines)

    speech = render_speech_text(display_text)

    assert len(speech) < len(display_text)
    assert "shown on screen" in speech
    assert "first" in speech.casefold()
    # None of the ten near-identical slot lines are read verbatim.
    for index in range(1, 11):
        assert f"{index}. Monday" not in speech


def test_render_speech_text_shortens_booking_success_and_hides_reference() -> None:
    display_text = (
        "Your appointment has been confirmed.\n"
        "Reference: APT-9EAD8949AB12CDEF3456\n"
        "Date: Wednesday, 26 August 2026\n"
        "Time: 9:30 AM - 10:00 AM"
    )

    speech = render_speech_text(display_text)

    assert "APT-9EAD8949AB12CDEF3456" not in speech
    assert "confirmed" in speech.casefold()
    assert "shown on screen" in speech
    assert "Wednesday, 26 August 2026" in speech
    assert "9:30 AM" in speech
    assert len(speech) < len(display_text)


def test_render_speech_text_handles_missing_optional_fields_gracefully() -> None:
    display_text = (
        "Please confirm these booking details:\n"
        "Service: Initial Consultation\n"
        "Staff: Not provided\n"
        "Date: Monday, 24 August 2026\n"
        "Time: 10:00 AM - 10:30 AM\n"
        "Duration: 30 minutes\n"
        "Location: Not specified\n"
        "Customer: Not provided\n"
        "Phone: Not provided\n"
        "Would you like me to confirm this booking? Say yes to confirm, or tell me what you'd like to change."
    )
    speech = render_speech_text(display_text)

    assert "Not provided" not in speech
    assert "Not specified" not in speech
    assert "ends in" not in speech
    assert "Initial Consultation" in speech
