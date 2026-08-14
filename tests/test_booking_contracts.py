"""Deterministic booking-flow contract tests before appointment writes exist."""

from datetime import date, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from app.agent.booking import (
    BookingFlowState,
    BookingProposal,
    CustomerDraft,
    DisplayedSlotOption,
    SelectedSlot,
    SlotSelectionError,
    resolve_displayed_slot_option,
)


BASE_START = datetime(2026, 8, 11, 9, 0, tzinfo=timezone.utc)


def make_option(
    ordinal: int,
    *,
    organisation_id: int = 1,
    service_id: int = 10,
    service_name: str = "Initial Consultation",
    staff_id: int = 20,
    staff_name: str = "Asha Perera",
    location_id: int | None = 30,
    location_name: str | None = "Main Office",
    start_time: datetime | None = None,
) -> DisplayedSlotOption:
    slot_start = start_time or BASE_START + timedelta(hours=ordinal - 1)
    return DisplayedSlotOption(
        ordinal=ordinal,
        organisation_id=organisation_id,
        service_id=service_id,
        service_name=service_name,
        staff_id=staff_id,
        staff_name=staff_name,
        location_id=location_id,
        location_name=location_name,
        start_time=slot_start,
        end_time=slot_start + timedelta(hours=1),
        duration_minutes=60,
        generated_at=datetime(2026, 8, 10, 8, 0, tzinfo=timezone.utc),
    )


def make_options() -> list[DisplayedSlotOption]:
    return [
        make_option(1, staff_id=20, staff_name="Asha Perera"),
        make_option(2, staff_id=21, staff_name="Nimal Fernando"),
        make_option(3, staff_id=22, staff_name="Maya Silva"),
    ]


@pytest.mark.parametrize(
    "choice",
    [
        "first",
        "1st",
        "1",
        "slot 1",
        "slot one",
        "book slot 1",
        "book slot one",
        "option 1",
        "option one",
        "the first one",
    ],
)
def test_first_ordinal_resolves_first_option(choice: str) -> None:
    assert resolve_displayed_slot_option(choice, make_options()).ordinal == 1


@pytest.mark.parametrize(
    "choice",
    [
        "second",
        "2nd",
        "2",
        "slot 2",
        "slot two",
        "book slot 2",
        "book slot two",
        "option 2",
        "option two",
        "the second one",
    ],
)
def test_second_ordinal_resolves_second_option(choice: str) -> None:
    assert resolve_displayed_slot_option(choice, make_options()).ordinal == 2


@pytest.mark.parametrize(
    "choice",
    [
        "third",
        "3rd",
        "3",
        "slot 3",
        "slot three",
        "book slot 3",
        "book slot three",
        "option 3",
        "option three",
        "the third one",
    ],
)
def test_third_ordinal_resolves_third_option(choice: str) -> None:
    assert resolve_displayed_slot_option(choice, make_options()).ordinal == 3


def test_ordinal_outside_range_is_rejected() -> None:
    with pytest.raises(SlotSelectionError, match="out of range"):
        resolve_displayed_slot_option("3", make_options()[:2])


def test_known_ordinal_outside_displayed_range_is_rejected() -> None:
    with pytest.raises(SlotSelectionError, match="out of range"):
        resolve_displayed_slot_option("fourth", make_options())


@pytest.mark.parametrize(
    "choice",
    [
        "last",
        "last slot",
        "last one",
        "the last one",
        "final option",
        "book the last slot",
    ],
)
def test_last_option_phrases_resolve_only_from_displayed_options(choice: str) -> None:
    assert resolve_displayed_slot_option(choice, make_options()).ordinal == 3


def test_numeric_selection_supports_every_existing_displayed_option() -> None:
    options = [make_option(index) for index in range(1, 7)]

    assert resolve_displayed_slot_option("option 6", options).ordinal == 6


def test_multiple_different_ordinals_are_rejected_as_ambiguous() -> None:
    with pytest.raises(SlotSelectionError, match="not recognized"):
        resolve_displayed_slot_option("first or second", make_options())
    with pytest.raises(SlotSelectionError, match="not recognized"):
        resolve_displayed_slot_option("first or last", make_options())


def test_ordinal_selection_with_empty_options_is_rejected() -> None:
    with pytest.raises(SlotSelectionError, match="No displayed options"):
        resolve_displayed_slot_option("first", [])


@pytest.mark.parametrize(
    "choice",
    [
        "book that slot",
        "that slot",
        "the available slot",
        "book the available slot",
        "the available one",
        "that one",
    ],
)
def test_sole_displayed_slot_can_be_selected_by_context_phrase(choice: str) -> None:
    only = make_option(1, staff_name="Nimal Fernando")

    assert resolve_displayed_slot_option(choice, [only]) == only


@pytest.mark.parametrize(
    "choice",
    ["book that slot", "that slot", "that one", "the available one"],
)
def test_context_slot_phrase_does_not_guess_with_multiple_slots(choice: str) -> None:
    with pytest.raises(SlotSelectionError, match="ambiguous"):
        resolve_displayed_slot_option(choice, make_options())


def test_selected_slot_contains_one_exact_staff() -> None:
    selected = SelectedSlot.from_displayed_option(make_option(1))

    assert selected.staff_id == 20
    assert selected.staff_name == "Asha Perera"
    assert " or " not in selected.staff_name


def test_same_slot_identity_produces_stable_fingerprint() -> None:
    first = make_option(1)
    second = make_option(1)

    assert first.fingerprint == second.fingerprint


def test_generated_at_does_not_change_fingerprint() -> None:
    first = make_option(1)
    second = make_option(1).model_copy(
        update={"generated_at": datetime(2026, 8, 10, 9, 0, tzinfo=timezone.utc)}
    )

    assert first.fingerprint == second.fingerprint


def test_different_staff_changes_fingerprint() -> None:
    first = make_option(1, staff_id=20, staff_name="Asha Perera")
    second = make_option(1, staff_id=21, staff_name="Nimal Fernando")

    assert first.fingerprint != second.fingerprint


def test_different_start_time_changes_fingerprint() -> None:
    first = make_option(1)
    second = make_option(1, start_time=BASE_START + timedelta(hours=2))

    assert first.fingerprint != second.fingerprint


def test_different_service_changes_fingerprint() -> None:
    first = make_option(1, service_id=10)
    second = make_option(1, service_id=11, service_name="Document Review")

    assert first.fingerprint != second.fingerprint


def test_different_organisation_changes_fingerprint() -> None:
    first = make_option(1, organisation_id=1)
    second = make_option(1, organisation_id=2)

    assert first.fingerprint != second.fingerprint


def test_booking_proposal_requires_exact_selected_slot() -> None:
    proposal = BookingProposal(
        thread_id="thread-1",
        organisation_id=1,
        selected_slot=SelectedSlot.from_displayed_option(make_option(1)),
        customer=CustomerDraft(name="Kavi", phone="+94770000000"),
        created_at=datetime(2026, 8, 10, 8, 30, tzinfo=timezone.utc),
    )

    assert proposal.selected_slot.staff_id == 20
    assert proposal.selected_slot.displayed_option_fingerprint


def test_booking_proposal_rejects_ambiguous_staff() -> None:
    with pytest.raises(ValidationError, match="exactly one staff"):
        SelectedSlot.from_displayed_option(
            make_option(1, staff_name="Asha Perera or Nimal Fernando")
        )


def test_booking_proposal_has_distinct_proposal_id() -> None:
    selected = SelectedSlot.from_displayed_option(make_option(1))
    created_at = datetime(2026, 8, 10, 8, 30, tzinfo=timezone.utc)

    first = BookingProposal(
        thread_id="thread-1",
        organisation_id=1,
        selected_slot=selected,
        created_at=created_at,
    )
    second = BookingProposal(
        thread_id="thread-1",
        organisation_id=1,
        selected_slot=selected,
        created_at=created_at,
    )

    assert first.proposal_id != second.proposal_id


def test_proposal_idempotency_identity_is_stable_for_the_proposal() -> None:
    proposal = BookingProposal(
        proposal_id="proposal-1",
        thread_id="thread-1",
        organisation_id=1,
        selected_slot=SelectedSlot.from_displayed_option(make_option(1)),
        created_at=datetime(2026, 8, 10, 8, 30, tzinfo=timezone.utc),
    )
    restored = BookingProposal.model_validate(proposal.model_dump())

    assert proposal.idempotency_key == restored.idempotency_key


def populated_state() -> BookingFlowState:
    selected = SelectedSlot.from_displayed_option(make_option(1))
    proposal = BookingProposal(
        thread_id="thread-1",
        organisation_id=1,
        selected_slot=selected,
        created_at=datetime(2026, 8, 10, 8, 30, tzinfo=timezone.utc),
    )
    return BookingFlowState(
        service_id=10,
        service_name="Initial Consultation",
        staff_id=20,
        staff_name="Asha Perera",
        date_preference=date(2026, 8, 11),
        time_preference="afternoon",
        displayed_options=make_options(),
        selected_slot=selected,
        proposal=proposal,
        confirmation_state="pending",
    )


def test_service_change_clears_dependent_state() -> None:
    changed = populated_state().on_service_change(
        service_id=11,
        service_name="Document Review",
    )

    assert changed.service_id == 11
    assert changed.staff_id is None
    assert changed.date_preference is None
    assert changed.time_preference is None
    assert changed.displayed_options == []
    assert changed.selected_slot is None
    assert changed.proposal is None
    assert changed.confirmation_state is None


def test_date_change_clears_slot_and_proposal() -> None:
    changed = populated_state().on_date_change(date(2026, 8, 12))

    assert changed.staff_id == 20
    assert changed.date_preference == date(2026, 8, 12)
    assert changed.displayed_options == []
    assert changed.selected_slot is None
    assert changed.proposal is None
    assert changed.confirmation_state is None


def test_time_preference_change_clears_slot_and_proposal() -> None:
    changed = populated_state().on_time_preference_change("morning")

    assert changed.time_preference == "morning"
    assert changed.displayed_options == []
    assert changed.selected_slot is None
    assert changed.proposal is None
    assert changed.confirmation_state is None


def test_staff_change_clears_slot_and_proposal() -> None:
    changed = populated_state().on_staff_change(
        staff_id=21,
        staff_name="Nimal Fernando",
    )

    assert changed.staff_id == 21
    assert changed.staff_name == "Nimal Fernando"
    assert changed.displayed_options == []
    assert changed.selected_slot is None
    assert changed.proposal is None
    assert changed.confirmation_state is None


def test_new_conversation_gives_empty_booking_state() -> None:
    empty = BookingFlowState.new_conversation()

    assert empty == BookingFlowState()
    assert empty.displayed_options == []
    assert empty.selected_slot is None
    assert empty.proposal is None
    assert empty.clarification_attempts == 0


def test_booking_clarification_counter_is_checkpoint_safe_and_resets_on_progress() -> None:
    clarified = BookingFlowState(service_name="Initial Consultation").with_clarification_attempt()
    clarified = clarified.with_clarification_attempt()

    assert clarified.clarification_attempts == 2
    assert clarified.model_dump(mode="json")["clarification_attempts"] == 2
    assert clarified.on_date_change(date(2026, 8, 11)).clarification_attempts == 0


def test_date_can_exist_while_time_preference_remains_null() -> None:
    state = BookingFlowState(date_preference=date(2026, 8, 11))

    assert state.date_preference == date(2026, 8, 11)
    assert state.time_preference is None


def test_booking_structures_serialize_safely() -> None:
    state = populated_state()
    dumped = state.model_dump(mode="json")
    restored = BookingFlowState.model_validate(dumped)

    assert isinstance(dumped["displayed_options"][0]["start_time"], str)
    assert restored == state


def test_cross_organisation_slot_proposal_mismatch_is_rejected() -> None:
    with pytest.raises(ValidationError, match="organisation"):
        BookingProposal(
            thread_id="thread-1",
            organisation_id=999,
            selected_slot=SelectedSlot.from_displayed_option(make_option(1)),
            created_at=datetime(2026, 8, 10, 8, 30, tzinfo=timezone.utc),
        )
