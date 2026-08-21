"""Focused tests for customer input and appointment-context hardening."""

from datetime import date, datetime, timedelta, timezone

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.agent.booking import (
    BookingFlowState,
    BookingProposal,
    CustomerDraft,
    DisplayedSlotOption,
    DisplayedDateOption,
    DisplayedServiceOption,
    SelectedSlot,
    SlotSelectionError,
    CandidateSelectionError,
    resolve_displayed_date_option,
    resolve_displayed_service_option,
    resolve_displayed_slot_option,
)
from app.agent.confirmation import decide_confirmation_with_context
from app.agent.cancellation_confirmation import decide_cancellation_with_context
from app.agent.rescheduling_confirmation import decide_reschedule_with_context
from app.agent.cancellation import (
    AppointmentCandidateSelectionError,
    CancellationFlowState,
    DisplayedAppointmentCandidate,
    resolve_displayed_appointment_candidate,
)
from app.agent.graph import build_conversation_graph
from app.agent.rescheduling import RescheduleFlowState
from app.services.booking import BookingResult
from app.services.customer_input import (
    CustomerInputError,
    parse_natural_date,
    parse_customer_name_field,
    parse_phone_field,
)
from app.services.agent import ConversationAgentService
from app.services.booking_conversation import BookingConversationService
from app.services.cancellation_conversation import CancellationConversationService
from app.services.rescheduling_conversation import RescheduleConversationService

FIXED_NOW = datetime(2026, 8, 10, 0, 0, tzinfo=timezone.utc)
SLOT_START = datetime(2026, 8, 11, 4, 30, tzinfo=timezone.utc)
SLOT_END = SLOT_START + timedelta(hours=1)


class NoCallModel:
    def invoke(self, input: object) -> object:
        raise AssertionError("model should not be called")


class RecordingBookingExecutor:
    def __init__(self) -> None:
        self.calls = 0

    def execute(self, proposal: BookingProposal) -> BookingResult:
        self.calls += 1
        return BookingResult(
            status="SUCCESS",
            message="confirmed",
            appointment_id=123,
            appointment_reference="APT-HARDENED-BOOK",
            customer_id=456,
            starts_at=proposal.selected_slot.start_time,
            ends_at=proposal.selected_slot.end_time,
        )


def lk_phone_policy(value: str) -> str:
    candidate = value.strip().replace(" ", "").replace("-", "")
    if candidate.startswith("+94") and len(candidate[1:]) == 11:
        return candidate
    if candidate.startswith("94") and len(candidate) == 11:
        return f"+{candidate}"
    if candidate.startswith("0") and len(candidate) == 10 and candidate.isdigit():
        return f"+94{candidate[1:]}"
    raise ValueError("invalid phone")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("today", date(2026, 8, 10)),
        ("tomorrow", date(2026, 8, 11)),
        ("day after tomorrow", date(2026, 8, 12)),
        ("next Monday", date(2026, 8, 17)),
        ("this Friday", date(2026, 8, 14)),
        ("11 August", date(2026, 8, 11)),
        ("11th August", date(2026, 8, 11)),
        ("11 th August", date(2026, 8, 11)),
        ("11th of August", date(2026, 8, 11)),
        ("August 11", date(2026, 8, 11)),
        ("August 11th", date(2026, 8, 11)),
        ("17th August", date(2026, 8, 17)),
        ("17 August", date(2026, 8, 17)),
        ("August 17", date(2026, 8, 17)),
        ("August 17th", date(2026, 8, 17)),
        ("next Friday morning", date(2026, 8, 14)),
        ("Monday afternoon", date(2026, 8, 17)),
        ("tomorrow evening", date(2026, 8, 11)),
        ("the twenty-fourth of August", date(2026, 8, 24)),
        ("twenty fourth of august", date(2026, 8, 24)),
        ("august twenty-fourth", date(2026, 8, 24)),
        ("the first of august", date(2027, 8, 1)),
        ("the thirty-first of august", date(2026, 8, 31)),
        ("the twentieth of august", date(2026, 8, 20)),
    ],
)
def test_natural_date_parser_uses_business_local_today(raw, expected) -> None:
    assert parse_natural_date(raw, today=date(2026, 8, 10)) == expected


@pytest.mark.parametrize("raw", ["on the 17th", "the 17th", "17"])
def test_standalone_day_resolves_only_when_date_stage_allows_it(raw) -> None:
    assert parse_natural_date(raw, today=date(2026, 8, 14)) is None
    assert parse_natural_date(
        raw,
        today=date(2026, 8, 14),
        allow_standalone_day=True,
    ) == date(2026, 8, 17)


def test_natural_date_parser_rejects_past_iso_without_guessing() -> None:
    assert parse_natural_date("2026-08-09", today=date(2026, 8, 10)) is None


def test_conflicting_mutation_sentence_requires_one_action_choice() -> None:
    response = ConversationAgentService._conflicting_mutation_response(
        "Cancel my appointment and book another one."
    )

    assert response is not None
    assert "one controlled action at a time" in response
    assert "cancelling the existing appointment" in response
    assert "creating a new booking" in response


@pytest.mark.parametrize(
    "message",
    [
        "i want to reschdeule my appointment",
        "can you rescedule my appointment",
        "please reshedule this booking",
        "resheddule appointment APT-ABC1234",
    ],
)
def test_reschedule_intent_accepts_conservative_typos(message) -> None:
    assert RescheduleConversationService._is_reschedule_intent(message)


@pytest.mark.parametrize(
    "message",
    [
        "i want to canel my appointment",
        "please cancell appointment APT-ABC1234",
        "cancelll my booking",
    ],
)
def test_cancellation_intent_accepts_conservative_typos(message) -> None:
    assert CancellationConversationService._is_cancellation_intent(message)


@pytest.mark.parametrize(
    "message",
    [
        "i want to bok an appointment",
        "please boook appointment",
        "start boking",
    ],
)
def test_booking_intent_accepts_conservative_typos(message) -> None:
    assert BookingConversationService._is_booking_intent(message)


@pytest.mark.parametrize(
    "message",
    [
        "the book is on the table",
        "cancel culture discussion",
        "this schedule looks busy",
    ],
)
def test_intent_typos_do_not_trigger_unrelated_words(message) -> None:
    assert not BookingConversationService._is_booking_intent(message)
    assert not CancellationConversationService._is_cancellation_intent(message)
    assert not RescheduleConversationService._is_reschedule_intent(message)


@pytest.mark.parametrize(
    "message",
    [
        "I want to speak to a person",
        "front desk please",
        "can I talk to a real person?",
        "human",
    ],
)
def test_human_handoff_is_truthful_for_demo(message) -> None:
    response = ConversationAgentService._human_handoff_response(message)

    assert response is not None
    assert "can't transfer" in response
    assert "demo chat" in response


def test_short_greeting_after_introduction_is_brief() -> None:
    assert ConversationAgentService._short_greeting_response("Hello") == (
        "Hello! How can I help you today?"
    )


def test_unrelated_question_gets_controlled_receptionist_boundary() -> None:
    response = ConversationAgentService._out_of_scope_response(
        "Who won the football match yesterday?"
    )

    assert response == (
        "I'm here to help with appointments, services and availability. "
        "I can help you book, view, cancel or reschedule an appointment."
    )


@pytest.mark.parametrize(
    "message",
    [
        "who is vijay",
        "who is tamil nadu cm",
        "what is the capital of france",
        "i want to know about vijay",
        "tell me about vijay",
    ],
)
def test_fresh_general_knowledge_questions_get_scope_boundary(message) -> None:
    response = ConversationAgentService._out_of_scope_response(message)

    assert response is not None
    assert "appointments, services and availability" in response
    assert "book, view, cancel or reschedule" in response


@pytest.mark.parametrize(
    "message",
    [
        "what services do you have",
        "what services do you offer",
        "tell me your services",
        "tell me about your services",
        "show available services",
        "what can I book",
    ],
)
def test_service_catalog_phrases_are_not_out_of_scope(message) -> None:
    assert ConversationAgentService._out_of_scope_response(message) is None
    assert BookingConversationService._is_service_catalog_request(message) is True


def test_unsupported_business_question_does_not_invent_information() -> None:
    response = ConversationAgentService._out_of_scope_response(
        "What is your refund policy?"
    )

    assert response is not None
    assert "don't have verified information" in response
    assert "RAG" not in response


@pytest.mark.parametrize(
    "message",
    ["ok", "okay", "alright", "got it", "cool", "thanks", "thank you"],
)
def test_neutral_acknowledgements_do_not_restart_stale_transaction(message) -> None:
    response = ConversationAgentService._neutral_acknowledgement_response(message)

    assert response is not None
    assert "I can help with services" in response


def test_completed_operation_followups_use_trusted_last_result() -> None:
    assert ConversationAgentService._completed_followup_response(
        "did it go through?",
        {"operation_type": "BOOK", "appointment_reference": "APT-BOOK1234"},
    ) == "Yes. Your appointment is confirmed. Reference: APT-BOOK1234."
    assert ConversationAgentService._completed_followup_response(
        "is that appointment gone?",
        {"operation_type": "CANCEL", "appointment_reference": "APT-CANCEL1234"},
    ) == "Yes. Appointment APT-CANCEL1234 is cancelled."
    rescheduled = ConversationAgentService._completed_followup_response(
        "what is the new reference?",
        {
            "operation_type": "RESCHEDULE",
            "replacement_reference": "APT-NEW1234",
            "starts_at": "2026-08-12T09:00:00+05:30",
        },
    )
    assert rescheduled is not None
    assert "New reference: APT-NEW1234" in rescheduled


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0774588691", "+94774588691"),
        ("+94774588691", "+94774588691"),
        ("94774588691", "+94774588691"),
        ("zero seven seven four five double eight six nine one", "+94774588691"),
        ("oh seven seven four five eight eight six nine one", "+94774588691"),
        ("zero seven seven four five triple eight six nine", "+94774588869"),
    ],
)
def test_phone_field_accepts_typed_and_spoken_demo_formats(raw, expected) -> None:
    assert parse_phone_field(raw, lk_phone_policy) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("my number is 0774588691", "+94774588691"),
        ("my phone number is 0774588691", "+94774588691"),
        ("phone 0774588691", "+94774588691"),
        ("contact number 0774588691", "+94774588691"),
        ("0774588691 is my number", "+94774588691"),
        ("0774588691 this is my phone number", "+94774588691"),
    ],
)
def test_phone_field_accepts_surrounding_phone_speech(raw, expected) -> None:
    assert parse_phone_field(raw, lk_phone_policy) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "zero seven",
        "zero seven double",
        "seven hills",
        "",
    ],
)
def test_phone_field_rejects_invalid_spoken_values(raw) -> None:
    with pytest.raises(CustomerInputError):
        parse_phone_field(raw, lk_phone_policy)


@pytest.mark.parametrize(
    "raw",
    [
        "Kivaane",
        "Kivaane Anton",
        "Anne-Marie",
        "O'Connor",
        "A. Perera",
        "Mohamed Ali",
    ],
)
def test_customer_name_field_keeps_flexible_real_names(raw) -> None:
    assert parse_customer_name_field(raw, lambda value: " ".join(value.split()))


@pytest.mark.parametrize(
    "raw",
    [
        "yes",
        "confirm",
        "cancel it",
        "first one",
        "yes confirm",
        "please confirm",
        "earliest",
        "latest",
        "never mind",
        "stop",
        "book it",
        "reschedule it",
    ],
)
def test_customer_name_field_rejects_workflow_commands(raw) -> None:
    with pytest.raises(CustomerInputError):
        parse_customer_name_field(raw, lambda value: value)


@pytest.mark.parametrize(
    "message",
    [
        "yes",
    ],
)
def test_booking_natural_confirmation_variants_require_matching_pending_context(message) -> None:
    flow = {
        "confirmation_state": "pending_confirmation",
        "proposal": {"proposal_id": "proposal-1"},
    }
    pending = {"proposal_id": "proposal-1"}

    assert decide_confirmation_with_context(message, flow, pending) == "CONFIRM"
    assert decide_confirmation_with_context(message, None, None) == "AMBIGUOUS"


@pytest.mark.parametrize(
    "message",
    [
        "yes confirm",
        "confirm",
        "confirm it",
        "okay confirm",
        "oki confirm",
        "ok confirm",
        "yeah confirm",
        "yes this one",
        "confirm booking",
    ],
)
def test_booking_explicit_confirmation_variants_are_recognized(message) -> None:
    flow = {
        "confirmation_state": "pending_confirmation",
        "proposal": {"proposal_id": "proposal-1"},
    }
    pending = {"proposal_id": "proposal-1"}

    assert decide_confirmation_with_context(message, flow, pending) == "CONFIRM"


@pytest.mark.parametrize(
    "message",
    ["yes this one", "confirm cancellation", "okay confirm", "ok confirm"],
)
def test_cancellation_confirmation_variants_only_work_with_matching_pending_context(message) -> None:
    flow = {
        "confirmation_state": "pending_confirmation",
        "proposal": {"proposal_id": "proposal-2"},
    }
    pending = {"proposal_id": "proposal-2"}

    assert decide_cancellation_with_context(message, flow, pending) == "CONFIRM"
    assert decide_cancellation_with_context(message, None, None) == "AMBIGUOUS"


@pytest.mark.parametrize(
    "message",
    ["yes this one", "confirm reschedule", "okay confirm", "ok confirm"],
)
def test_reschedule_confirmation_variants_only_work_with_matching_pending_context(message) -> None:
    flow = {
        "confirmation_state": "pending_confirmation",
        "proposal": {"proposal_id": "proposal-3", "operation_type": "RESCHEDULE"},
    }
    pending = {"proposal_id": "proposal-3", "operation_type": "RESCHEDULE"}

    assert decide_reschedule_with_context(message, flow, pending) == "CONFIRM"
    assert decide_reschedule_with_context(message, None, None) == "AMBIGUOUS"


def appointment_candidate(
    ordinal: int,
    reference: str,
    *,
    service_name: str = "Initial Consultation",
) -> DisplayedAppointmentCandidate:
    return DisplayedAppointmentCandidate(
        ordinal=ordinal,
        organisation_id=1,
        appointment_id=100 + ordinal,
        public_reference=reference,
        service_name=service_name,
        staff_name="Asha Perera",
        start_time=SLOT_START + timedelta(days=ordinal),
        end_time=SLOT_END + timedelta(days=ordinal),
        status="CONFIRMED",
        display_timezone="Asia/Colombo",
    )


def displayed_service_option(ordinal: int, service_name: str) -> DisplayedServiceOption:
    return DisplayedServiceOption(
        ordinal=ordinal,
        organisation_id=1,
        service_id=100 + ordinal,
        service_name=service_name,
        duration_minutes=30 + ordinal,
    )


def displayed_date_option(ordinal: int, selected_date: date) -> DisplayedDateOption:
    return DisplayedDateOption(ordinal=ordinal, selected_date=selected_date)


@pytest.mark.parametrize(
    "message",
    [
        "3",
        "three",
        "third",
        "third one",
        "the third one",
        "option 3",
        "option three",
        "choose 3",
        "choose three",
        "select 3",
        "select three",
        "pick 3",
        "pick three",
        "number 3",
        "number three",
        "go with 3",
        "go with three",
        "I'll take 3",
        "I'll take three",
    ],
)
def test_natural_cardinal_variants_resolve_current_service_candidate(message) -> None:
    services = [
        displayed_service_option(1, "Document Review"),
        displayed_service_option(2, "Follow-up Session"),
        displayed_service_option(3, "Initial Consultation"),
    ]

    assert resolve_displayed_service_option(message, services) == services[2]


def test_natural_cardinal_variants_resolve_current_date_slot_and_appointment_candidates() -> None:
    dates = [
        displayed_date_option(1, date(2026, 8, 11)),
        displayed_date_option(2, date(2026, 8, 12)),
        displayed_date_option(3, date(2026, 8, 13)),
    ]
    slots = [
        displayed_slot_option(index, hour=8 + index, staff_name=f"Staff {index}")
        for index in range(1, 4)
    ]
    appointments = [
        appointment_candidate(1, "APT-FIRST1111"),
        appointment_candidate(2, "APT-SECOND2222"),
        appointment_candidate(3, "APT-THIRD3333"),
    ]

    assert resolve_displayed_date_option("choose two", dates) == dates[1]
    assert resolve_displayed_slot_option("choose three", slots) == slots[2]
    assert resolve_displayed_appointment_candidate("choose three", appointments) == appointments[2]


def test_out_of_range_and_no_active_candidates_do_not_guess() -> None:
    services = [
        displayed_service_option(1, "Document Review"),
        displayed_service_option(2, "Follow-up Session"),
    ]

    with pytest.raises(CandidateSelectionError):
        resolve_displayed_service_option("choose three", services)
    with pytest.raises(CandidateSelectionError):
        resolve_displayed_service_option("choose three", [])


def test_single_displayed_appointment_allows_this_one() -> None:
    candidate = appointment_candidate(1, "APT-ONE1111")
    assert resolve_displayed_appointment_candidate("this appointment", [candidate]) == candidate
    assert (
        resolve_displayed_appointment_candidate(
            "reschedule this appointment",
            [candidate],
        )
        == candidate
    )


def test_multiple_displayed_appointments_require_precise_choice() -> None:
    first = appointment_candidate(1, "APT-FIRST1111")
    second = appointment_candidate(2, "APT-SECOND2222")
    with pytest.raises(AppointmentCandidateSelectionError):
        resolve_displayed_appointment_candidate("this appointment", [first, second])
    assert resolve_displayed_appointment_candidate("the second one", [first, second]) == second
    assert resolve_displayed_appointment_candidate("APT-FIRST1111", [first, second]) == first


def test_displayed_appointment_service_name_selection_is_exact_and_safe() -> None:
    first = appointment_candidate(
        1,
        "APT-DOC1111",
        service_name="Document Review",
    )
    second = appointment_candidate(
        2,
        "APT-INIT2222",
        service_name="Initial Consultation",
    )
    duplicate = appointment_candidate(
        3,
        "APT-DOC3333",
        service_name="Document Review",
    )

    assert (
        resolve_displayed_appointment_candidate(
            "cancel the document review",
            [first, second],
        )
        == first
    )
    with pytest.raises(AppointmentCandidateSelectionError):
        resolve_displayed_appointment_candidate(
            "cancel the document review",
            [first, second, duplicate],
        )


def displayed_slot() -> DisplayedSlotOption:
    return DisplayedSlotOption(
        ordinal=1,
        organisation_id=1,
        service_id=2,
        service_name="Initial Consultation",
        staff_id=3,
        staff_name="Asha Perera",
        location_id=4,
        location_name="Main Office",
        start_time=SLOT_START,
        end_time=SLOT_END,
        duration_minutes=60,
        generated_at=FIXED_NOW,
    )


def displayed_slot_option(
    ordinal: int,
    *,
    hour: int,
    staff_name: str,
    minute: int = 0,
) -> DisplayedSlotOption:
    start = datetime(2026, 8, 11, hour, minute, tzinfo=timezone.utc)
    return DisplayedSlotOption(
        ordinal=ordinal,
        organisation_id=1,
        service_id=2,
        service_name="Initial Consultation",
        staff_id=ordinal,
        staff_name=staff_name,
        location_id=4,
        location_name="Main Office",
        start_time=start,
        end_time=start + timedelta(hours=1),
        duration_minutes=60,
        generated_at=FIXED_NOW,
    )


def test_slot_language_resolves_only_against_current_displayed_options() -> None:
    first = displayed_slot_option(1, hour=9, staff_name="Asha Perera")
    second = displayed_slot_option(2, hour=14, staff_name="Mina Silva")
    third = displayed_slot_option(3, hour=16, staff_name="Nimal Perera")

    assert resolve_displayed_slot_option("earliest", [first, second, third]) == first
    assert resolve_displayed_slot_option("latest", [first, second, third]) == third
    assert resolve_displayed_slot_option("first available", [first, second, third]) == first
    assert resolve_displayed_slot_option("earliest one", [first, second, third]) == first
    assert resolve_displayed_slot_option("earlier slot", [first, second, third]) == first
    assert resolve_displayed_slot_option("latest one", [first, second, third]) == third
    assert resolve_displayed_slot_option("later one", [first, second, third]) == third
    assert resolve_displayed_slot_option("the available one", [second]) == second
    assert resolve_displayed_slot_option("the 2 PM one", [first, second, third]) == second

    with pytest.raises(SlotSelectionError):
        resolve_displayed_slot_option("the available one", [first, second])
    with pytest.raises(SlotSelectionError):
        resolve_displayed_slot_option(
            "the 2 PM one",
            [
                second,
                displayed_slot_option(3, hour=14, staff_name="Asha Perera"),
            ],
        )
    with pytest.raises(SlotSelectionError):
        resolve_displayed_slot_option("slot 9", [first, second, third])


def test_slot_ordinal_selection_maps_exact_current_displayed_candidate() -> None:
    options = [
        displayed_slot_option(index, hour=8 + index, staff_name=f"Staff {index}")
        for index in range(1, 10)
    ]

    assert resolve_displayed_slot_option("9th slot", options) == options[8]
    assert resolve_displayed_slot_option("slot 9", options) == options[8]


def test_slot_selection_natural_phrase_aliases_all_map_to_the_same_option() -> None:
    options = [
        displayed_slot_option(index, hour=8 + index, staff_name=f"Staff {index}")
        for index in range(1, 5)
    ]

    for phrase in ("first", "first one", "option one", "slot one", "number one"):
        assert resolve_displayed_slot_option(phrase, options) == options[0]
    for phrase in ("second", "second one", "option two", "slot two", "number two"):
        assert resolve_displayed_slot_option(phrase, options) == options[1]


def booking_proposal() -> BookingProposal:
    slot = SelectedSlot.from_displayed_option(displayed_slot())
    return BookingProposal(
        thread_id="hardening-thread",
        organisation_id=1,
        selected_slot=slot,
        customer_draft=CustomerDraft(name="Kivaane", phone="+94774588691"),
        created_at=FIXED_NOW,
        expires_at=FIXED_NOW + timedelta(minutes=15),
    )


def test_graph_records_completed_booking_for_safe_followup() -> None:
    executor = RecordingBookingExecutor()
    graph = build_conversation_graph(
        NoCallModel(),
        InMemorySaver(),
        booking_executor=executor,
    )
    proposal = booking_proposal()
    flow = BookingFlowState(
        active=True,
        organisation_id=1,
        service_id=2,
        service_name="Initial Consultation",
        displayed_options=[displayed_slot()],
        selected_slot=proposal.selected_slot,
        proposal=proposal,
        confirmation_state="pending_confirmation",
        customer_name="Kivaane",
        customer_phone="+94774588691",
    )
    config = {"configurable": {"thread_id": "hardening-thread"}}
    graph.invoke(
        {
            "history": [],
            "user_message": "prepare",
            "include_introduction": False,
            "booking_flow": flow.model_dump(mode="json"),
            "pending_booking_proposal": proposal.model_dump(mode="json"),
        },
        config=config,
    )
    output = graph.invoke(
        Command(
            resume={"decision": "CONFIRM", "proposal_id": proposal.proposal_id}
        ),
        config=config,
    )
    state = graph.get_state(config).values

    assert executor.calls == 1
    assert output["response"] == (
        "Your appointment has been confirmed.\n"
        "Reference: APT-HARDENED-BOOK\n"
        "Date: Tuesday, 11 August 2026\n"
        "Time: 10:00 AM - 11:00 AM"
    )
    assert state["last_operation_result"]["operation_type"] == "BOOK"
    assert state["pending_booking_proposal"] is None


def test_operation_switch_clear_rules_are_checkpoint_safe() -> None:
    booking_flow = BookingFlowState(
        active=True,
        displayed_options=[displayed_slot()],
        selected_slot=SelectedSlot.from_displayed_option(displayed_slot()),
        confirmation_state="pending_confirmation",
    )
    cancellation_flow = CancellationFlowState(
        active=True,
        displayed_appointment_candidates=[appointment_candidate(1, "APT-CLEAR1111")],
        confirmation_state="pending_confirmation",
    )
    reschedule_flow = RescheduleFlowState(
        active=True,
        displayed_options=[displayed_slot()],
        displayed_appointment_candidates=[appointment_candidate(1, "APT-CLEAR2222")],
        confirmation_state="pending_confirmation",
    )

    assert booking_flow.model_copy(
        update={
            "displayed_options": [],
            "selected_slot": None,
            "proposal": None,
            "confirmation_state": None,
        },
        deep=True,
    ).selected_slot is None
    assert cancellation_flow.model_copy(
        update={
            "displayed_appointment_candidates": [],
            "proposal": None,
            "confirmation_state": None,
        },
        deep=True,
    ).displayed_appointment_candidates == []
    assert reschedule_flow.clear_target(keep_preferences=False).displayed_options == []
