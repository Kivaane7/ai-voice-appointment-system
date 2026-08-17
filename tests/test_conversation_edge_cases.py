"""Regression tests for two specific conversation edge cases.

BUG 1: Contextual date parsing — when displayed date candidates include Monday
17 August 2026, phrases like "17th then", "17 th monday", "monday the 17th"
must resolve against the displayed candidates, not re-interpret Monday as
next Monday.

BUG 2: Existing customer name mismatch loop — when a phone matches an existing
customer with a different name, the system must explain once, accept natural
confirmations to use the existing identity, and never repeat the same question
indefinitely.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from app.agent.booking import (
    BookingFlowState,
    CandidateSelectionError,
    DisplayedDateOption,
    DisplayedSlotOption,
    ExistingCustomerReference,
    CustomerResolution,
    SelectedSlot,
    resolve_displayed_date_option,
)
from app.services.booking_conversation import BookingConversationResult, BookingConversationService
from app.services.customer_input import parse_natural_date

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_MONDAY_17_AUG = date(2026, 8, 17)   # Monday
_TUESDAY_18_AUG = date(2026, 8, 18)  # Tuesday
_WEDNESDAY_19_AUG = date(2026, 8, 19)  # Wednesday

DISPLAYED_DATES = [
    DisplayedDateOption(ordinal=1, selected_date=_MONDAY_17_AUG),
    DisplayedDateOption(ordinal=2, selected_date=_TUESDAY_18_AUG),
    DisplayedDateOption(ordinal=3, selected_date=_WEDNESDAY_19_AUG),
]


# ---------------------------------------------------------------------------
# BUG 1 — Date resolution against displayed candidates
# ---------------------------------------------------------------------------

class TestContextualDateResolution:

    def test_17th_then_resolves_to_monday_17_aug(self) -> None:
        result = resolve_displayed_date_option("17th then", DISPLAYED_DATES)
        assert result.selected_date == _MONDAY_17_AUG

    def test_17_th_monday_resolves_to_monday_17_aug(self) -> None:
        result = resolve_displayed_date_option("17 th monday", DISPLAYED_DATES)
        assert result.selected_date == _MONDAY_17_AUG

    def test_monday_the_17th_resolves_to_monday_17_aug(self) -> None:
        result = resolve_displayed_date_option("monday the 17th", DISPLAYED_DATES)
        assert result.selected_date == _MONDAY_17_AUG

    def test_the_17th_resolves_to_monday_17_aug(self) -> None:
        result = resolve_displayed_date_option("the 17th", DISPLAYED_DATES)
        assert result.selected_date == _MONDAY_17_AUG

    def test_plain_17_resolves_to_monday_17_aug(self) -> None:
        result = resolve_displayed_date_option("17", DISPLAYED_DATES)
        assert result.selected_date == _MONDAY_17_AUG

    def test_tuesday_17th_conflicts_raises(self) -> None:
        with pytest.raises(CandidateSelectionError, match="conflict"):
            resolve_displayed_date_option("tuesday 17th", DISPLAYED_DATES)

    def test_thursday_18th_conflicts_raises(self) -> None:
        with pytest.raises(CandidateSelectionError, match="conflict"):
            resolve_displayed_date_option("thursday 18th", DISPLAYED_DATES)

    def test_tomorrow_parses_normally(self) -> None:
        today = date(2026, 8, 16)
        result = parse_natural_date("tomorrow", today=today)
        assert result == date(2026, 8, 17)

    def test_next_monday_parses_normally(self) -> None:
        today = date(2026, 8, 16)
        result = parse_natural_date("next Monday", today=today)
        assert result == date(2026, 8, 17)

    def test_full_date_parses_normally(self) -> None:
        today = date(2026, 8, 1)
        result = parse_natural_date("17 August", today=today)
        assert result == date(2026, 8, 17)

    def test_17th_august_parses_normally(self) -> None:
        today = date(2026, 8, 1)
        result = parse_natural_date("17th August", today=today)
        assert result == date(2026, 8, 17)

    def test_iso_date_parses_normally(self) -> None:
        today = date(2026, 8, 1)
        result = parse_natural_date("2026-08-17", today=today)
        assert result == date(2026, 8, 17)

    def test_ordinal_selection_still_works(self) -> None:
        result = resolve_displayed_date_option("option 1", DISPLAYED_DATES)
        assert result.selected_date == _MONDAY_17_AUG

    def test_first_available_selects_earliest_candidate(self) -> None:
        result = resolve_displayed_date_option("first available", DISPLAYED_DATES)
        assert result.selected_date == _MONDAY_17_AUG


# ---------------------------------------------------------------------------
# BUG 2 — Customer identity conflict
# ---------------------------------------------------------------------------

def _make_conflict_state(existing_name: str = "Kivaane") -> BookingFlowState:
    slot_start = datetime(2026, 8, 17, 9, 0, tzinfo=timezone.utc)
    displayed_slot = DisplayedSlotOption(
        ordinal=1,
        organisation_id=1,
        service_id=10,
        service_name="Initial Consultation",
        staff_id=20,
        staff_name="Asha Perera",
        location_id=30,
        location_name="Main Office",
        start_time=slot_start,
        end_time=slot_start + timedelta(hours=1),
        duration_minutes=60,
        generated_at=datetime(2026, 8, 17, 0, 0, tzinfo=timezone.utc),
    )
    return BookingFlowState(
        active=True,
        organisation_id=1,
        service_id=10,
        service_name="Initial Consultation",
        date_preference=date(2026, 8, 17),
        time_preference="morning",
        displayed_options=[displayed_slot],
        selected_slot=SelectedSlot(
            organisation_id=1,
            service_id=10,
            service_name="Initial Consultation",
            staff_id=20,
            staff_name="Asha Perera",
            location_id=30,
            location_name="Main Office",
            start_time=slot_start,
            end_time=slot_start + timedelta(hours=1),
            duration_minutes=60,
            displayed_option_fingerprint=displayed_slot.fingerprint or "",
        ),
        customer_name="Kivi",
        customer_phone="+94776655443",
        identity_name_conflict=True,
        existing_customer_name=existing_name,
    )


def _make_service(monkeypatch: pytest.MonkeyPatch) -> BookingConversationService:
    service = BookingConversationService(
        organisation_slug="booking-conversation-test",
        business_timezone="Asia/Colombo",
    )
    monkeypatch.setattr(
        service,
        "_extract_turn_facts",
        lambda message, catalog: BookingConversationService.BookingTurnFacts(
            service_name=None,
            service_id=None,
            organisation_id=None,
            date=None,
            time_preference=None,
            exact_time_minutes=None,
            staff_text=None,
            ordinal_text=None,
        ),
    )
    return service


class TestCustomerIdentityConflict:

    def test_matching_name_does_not_conflict(self) -> None:
        ref = ExistingCustomerReference(
            customer_id=1,
            organisation_id=1,
            stored_name="Kivaane",
            provided_name="Kivaane",
            normalized_phone="+94776655443",
        )
        assert ref.name_matches is True

    def test_different_name_enters_conflict_state(self) -> None:
        ref = ExistingCustomerReference(
            customer_id=1,
            organisation_id=1,
            stored_name="Kivaane",
            provided_name="Kivi",
            normalized_phone="+94776655443",
        )
        assert ref.name_matches is False

    def test_bare_yes_accepts_existing_identity(self, monkeypatch: pytest.MonkeyPatch) -> None:
        state = _make_conflict_state("Kivaane")
        service = _make_service(monkeypatch)
        captured: dict[str, BookingFlowState] = {}

        def fake_proposal(session, thread_id, updated: BookingFlowState):
            captured["state"] = updated
            return BookingConversationResult("proposal-ready", updated)

        monkeypatch.setattr(service, "_create_proposal", fake_proposal)

        result = service.process(session=object(), thread_id="t1", user_message="yes", current_state=state)
        assert result is not None
        assert result.response == "proposal-ready"
        assert captured["state"].customer_name == "Kivaane"
        assert captured["state"].identity_name_conflict is False

    def test_use_existing_name_advances_workflow(self, monkeypatch: pytest.MonkeyPatch) -> None:
        state = _make_conflict_state("Kivaane")
        service = _make_service(monkeypatch)
        captured: dict[str, BookingFlowState] = {}

        def fake_proposal(session, thread_id, updated: BookingFlowState):
            captured["state"] = updated
            return BookingConversationResult("proposal-ready", updated)

        monkeypatch.setattr(service, "_create_proposal", fake_proposal)

        result = service.process(session=object(), thread_id="t2", user_message="use the existing name", current_state=state)
        assert result is not None
        assert result.response == "proposal-ready"
        assert captured["state"].customer_name == "Kivaane"
        assert captured["state"].identity_name_conflict is False

    def test_insisting_on_different_name_gives_safe_options(self, monkeypatch: pytest.MonkeyPatch) -> None:
        state = _make_conflict_state("Kivaane")
        service = _make_service(monkeypatch)

        result = service.process(session=object(), thread_id="t3", user_message="No, use Kivi", current_state=state)
        assert result is not None
        assert "existing customer profile" in result.response
        assert "phone" in result.response
        assert "Could you confirm" not in result.response
        assert result.booking_flow.identity_name_conflict is True

    def test_second_insistence_returns_safe_options(self, monkeypatch: pytest.MonkeyPatch) -> None:
        state = _make_conflict_state("Kivaane")
        service = _make_service(monkeypatch)

        r1 = service.process(session=object(), thread_id="t4", user_message="No, my name is Kivi", current_state=state)
        assert r1 is not None
        assert "existing customer profile" in r1.response
        r2 = service.process(session=object(), thread_id="t4", user_message="I insist my name is Kivi", current_state=r1.booking_flow)
        assert r2 is not None
        assert "existing customer profile" in r2.response

    def test_stored_customer_identity_not_overwritten(self, monkeypatch: pytest.MonkeyPatch) -> None:
        state = _make_conflict_state("Kivaane")
        service = _make_service(monkeypatch)
        captured: dict[str, BookingFlowState] = {}

        def fake_proposal(session, thread_id, updated: BookingFlowState):
            captured["state"] = updated
            return BookingConversationResult("ok", updated)

        monkeypatch.setattr(service, "_create_proposal", fake_proposal)
        service.process(session=object(), thread_id="t5", user_message="yes", current_state=state)
        assert captured["state"].customer_name == "Kivaane"
        assert captured["state"].customer_name != "Kivi"

    def test_another_phone_exits_conflict(self, monkeypatch: pytest.MonkeyPatch) -> None:
        state = _make_conflict_state("Kivaane")
        service = _make_service(monkeypatch)
        captured: dict[str, BookingFlowState] = {}

        def fake_proposal(session, thread_id, updated: BookingFlowState):
            captured["state"] = updated
            return BookingConversationResult("ok", updated)

        monkeypatch.setattr(service, "_create_proposal", fake_proposal)

        result = service.process(session=object(), thread_id="t6", user_message="0771234567", current_state=state)
        assert result is not None
        assert captured["state"].identity_name_conflict is False
