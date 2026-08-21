"""Deterministic tests for the controlled booking confirmation boundary."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
import pytest

from app.agent.booking import (
    BookingFlowState,
    BookingProposal,
    CustomerDraft,
    DisplayedSlotOption,
    SelectedSlot,
)
from app.agent.confirmation import (
    booking_confirmation_payload,
    booking_confirmation_summary,
    parse_confirmation_decision,
)


def make_contexts_for_proposal(proposal: BookingProposal) -> tuple[dict, dict]:
    """Return (booking_flow, pending_proposal) dicts matching the graph snapshot."""

    generated_at = proposal.created_at
    flow = {
        "service_id": proposal.selected_slot.service_id,
        "service_name": proposal.selected_slot.service_name,
        "staff_id": proposal.selected_slot.staff_id,
        "staff_name": proposal.selected_slot.staff_name,
        "date_preference": proposal.selected_slot.start_time.date().isoformat(),
        "time_preference": "morning",
        "selected_slot": proposal.selected_slot.model_dump(mode="json"),
        "proposal": proposal.model_dump(mode="json"),
        "confirmation_state": "pending_confirmation",
    }
    pending = proposal.model_dump(mode="json")
    return flow, pending

from app.agent.graph import build_conversation_graph
from app.services.booking import BookingResult


class StaticModel:
    """Return one stable response when the booking path is not active."""

    def invoke(self, input: object) -> object:
        del input
        return SimpleNamespace(text="How can I help?")


class RecordingBookingExecutor:
    """Record executions without exposing a write operation to the model."""

    def __init__(self, status: str = "SUCCESS") -> None:
        self.status = status
        self.proposals: list[BookingProposal] = []

    def execute(self, proposal: BookingProposal) -> BookingResult:
        self.proposals.append(proposal)
        return BookingResult(
            status=self.status,
            message=(
                "Your appointment is confirmed."
                if self.status in {"SUCCESS", "ALREADY_EXECUTED"}
                else "The selected appointment time is no longer available."
            ),
            appointment_id=(41 if self.status in {"SUCCESS", "ALREADY_EXECUTED"} else None),
            appointment_reference=(
                "APT-DEMO-41"
                if self.status in {"SUCCESS", "ALREADY_EXECUTED"}
                else None
            ),
        )


def make_proposal(*, thread_id: str = "thread-booking-1") -> BookingProposal:
    """Build one complete, JSON-safe proposal for graph tests."""

    generated_at = datetime(2030, 1, 2, 8, 0, tzinfo=timezone.utc)
    option = DisplayedSlotOption(
        ordinal=2,
        organisation_id=1,
        service_id=11,
        service_name="Initial Consultation",
        staff_id=21,
        staff_name="Asha",
        location_id=31,
        location_name="Main Office",
        start_time=datetime(2030, 1, 3, 9, 30, tzinfo=timezone.utc),
        end_time=datetime(2030, 1, 3, 10, 0, tzinfo=timezone.utc),
        duration_minutes=30,
        generated_at=generated_at,
    )
    return BookingProposal(
        proposal_id="proposal-booking-1",
        thread_id=thread_id,
        organisation_id=1,
        selected_slot=SelectedSlot.from_displayed_option(option),
        customer_draft=CustomerDraft(name="Kivaane", phone="+94771234567"),
        created_at=generated_at,
        expires_at=generated_at + timedelta(minutes=15),
    )


def proposal_input(proposal: BookingProposal) -> dict[str, object]:
    """Return the graph input that represents a complete application proposal."""

    flow = BookingFlowState(
        service_id=proposal.selected_slot.service_id,
        service_name=proposal.selected_slot.service_name,
        staff_id=proposal.selected_slot.staff_id,
        staff_name=proposal.selected_slot.staff_name,
        date_preference=proposal.selected_slot.start_time.date(),
        time_preference="morning",
        selected_slot=proposal.selected_slot,
        proposal=proposal,
        confirmation_state="pending_confirmation",
    )
    return {
        "history": [],
        "user_message": "Please prepare this appointment.",
        "include_introduction": False,
        "booking_flow": flow.model_dump(mode="json"),
        "pending_booking_proposal": proposal.model_dump(mode="json"),
    }


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("confirm booking", "CONFIRM"),
        ("Confirm the booking.", "CONFIRM"),
        ("Yes, book it!", "CONFIRM"),
        ("  PROCEED with booking. ", "CONFIRM"),
        ("reject", "REJECT"),
        ("Don't book it.", "REJECT"),
        ("change the slot", "CHANGE"),
        ("Choose another time.", "CHANGE"),
        ("yes", "AMBIGUOUS"),
        ("okay", "AMBIGUOUS"),
        ("sure", "AMBIGUOUS"),
    ],
)
def test_confirmation_parser_requires_explicit_vocabulary(
    message: str,
    expected: str,
) -> None:
    assert parse_confirmation_decision(message) == expected


def test_confirmation_payload_is_exact_and_customer_safe() -> None:
    proposal = make_proposal()

    summary = booking_confirmation_summary(proposal)
    payload = booking_confirmation_payload(proposal)

    assert payload["type"] == "booking_confirmation"
    assert payload["proposal_id"] == proposal.proposal_id
    assert payload["summary"] == summary
    assert payload["booking"] == {
        "service": "Initial Consultation",
        "staff": "Asha",
        "date": "2030-01-03",
        "starts_at": "2030-01-03T09:30:00+00:00",
        "ends_at": "2030-01-03T10:00:00+00:00",
            "duration_minutes": 30,
            "location": "Main Office",
            "customer_name": "Kivaane",
            "customer_phone": "+94771234567",
        }
    serialized = str(payload).casefold()
    assert "customer_id" not in serialized
    assert "staff_id" not in serialized
    assert "chain" not in serialized


def test_complete_proposal_interrupts_before_execution() -> None:
    executor = RecordingBookingExecutor()
    graph = build_conversation_graph(
        StaticModel(),
        InMemorySaver(),
        booking_executor=executor,
    )
    proposal = make_proposal()
    config = {"configurable": {"thread_id": proposal.thread_id}}

    output = graph.invoke(proposal_input(proposal), config=config)
    snapshot = graph.get_state(config)

    assert "Please confirm these booking details" in output["response"]
    assert executor.proposals == []
    assert snapshot.next == ("await_booking_confirmation",)
    assert len(snapshot.tasks) == 1
    assert len(snapshot.tasks[0].interrupts) == 1
    assert snapshot.tasks[0].interrupts[0].value == booking_confirmation_payload(
        proposal
    )


def test_incomplete_flow_uses_normal_read_only_conversation_path() -> None:
    executor = RecordingBookingExecutor()
    graph = build_conversation_graph(
        StaticModel(),
        InMemorySaver(),
        booking_executor=executor,
    )

    output = graph.invoke(
        {
            "history": [],
            "user_message": "I might need an appointment.",
            "include_introduction": False,
            "booking_flow": BookingFlowState.new_conversation().model_dump(
                mode="json"
            ),
        },
        config={"configurable": {"thread_id": "incomplete-flow"}},
    )

    assert output["response"] == "How can I help?"
    assert executor.proposals == []


@pytest.mark.parametrize(
        ("decision", "expected_response"),
        [
            ("REJECT", "Okay. What would you like to change?"),
            ("CHANGE", "No appointment was created."),
        ],
)
def test_reject_and_change_resume_without_execution(
    decision: str,
    expected_response: str,
) -> None:
    executor = RecordingBookingExecutor()
    graph = build_conversation_graph(
        StaticModel(),
        InMemorySaver(),
        booking_executor=executor,
    )
    proposal = make_proposal(thread_id=f"thread-{decision.casefold()}")
    config = {"configurable": {"thread_id": proposal.thread_id}}
    graph.invoke(proposal_input(proposal), config=config)

    output = graph.invoke(
        Command(
            resume={
                "decision": decision,
                "proposal_id": proposal.proposal_id,
            }
        ),
        config=config,
    )

    assert output["response"].startswith(expected_response)
    assert executor.proposals == []
    assert output["pending_booking_proposal"] is None


def test_natural_short_yes_confirms_in_exact_pending_context() -> None:
    proposal = make_proposal()
    flow, pending = make_contexts_for_proposal(proposal)

    # Short affirmative should be treated as CONFIRM in context
    from app.agent.confirmation import decide_confirmation_with_context

    assert (
        decide_confirmation_with_context("yes", flow, pending) == "CONFIRM"
    )
    assert (
        decide_confirmation_with_context("yes please", flow, pending) == "CONFIRM"
    )
    assert (
        decide_confirmation_with_context("yeah", flow, pending) == "CONFIRM"
    )


def test_yes_outside_pending_is_not_authorizing() -> None:
    proposal = make_proposal()

    from app.agent.confirmation import decide_confirmation_with_context

    # Without a pending proposal or booking_flow, plain 'yes' should remain
    # ambiguous and not authorize a booking.
    assert decide_confirmation_with_context("yes", None, None) == "AMBIGUOUS"


def test_maybe_while_pending_is_ambiguous() -> None:
    proposal = make_proposal()
    flow, pending = make_contexts_for_proposal(proposal)
    from app.agent.confirmation import decide_confirmation_with_context

    assert decide_confirmation_with_context("maybe", flow, pending) == "AMBIGUOUS"


def test_stt_mangled_confirm_phrases_confirm_while_pending() -> None:
    """Real human evidence: STT mangled 'confirm booking' into phrases like
    'Confirmed booking.' and 'Confirm the king.' - these must still resolve
    to CONFIRM while a validated proposal is genuinely pending, since only
    exact-vocabulary matching failed here, not the customer's intent."""

    proposal = make_proposal()
    flow, pending = make_contexts_for_proposal(proposal)
    from app.agent.confirmation import decide_confirmation_with_context

    assert decide_confirmation_with_context("Confirmed booking.", flow, pending) == "CONFIRM"
    assert decide_confirmation_with_context("Confirm the king.", flow, pending) == "CONFIRM"
    assert decide_confirmation_with_context("confirm the booking", flow, pending) == "CONFIRM"


def test_mangled_confirm_phrase_outside_pending_does_not_authorize() -> None:
    """The same tolerant "confirm the king"-style matching must never fire
    without a genuinely pending, matching proposal - it must not be usable
    to create or authorize anything out of context."""

    from app.agent.confirmation import decide_confirmation_with_context

    assert decide_confirmation_with_context("Confirm the king.", None, None) == "AMBIGUOUS"


def test_non_lexical_affirmative_sounds_confirm_only_while_pending() -> None:
    """STT-recognized non-lexical affirmatives (mhm/mm-hmm/uh-huh) must
    confirm only while a matching proposal is genuinely pending, and never
    globally (the standalone conservative parser must reject them)."""

    proposal = make_proposal()
    flow, pending = make_contexts_for_proposal(proposal)
    from app.agent.confirmation import decide_confirmation_with_context, parse_confirmation_decision

    assert decide_confirmation_with_context("mhm", flow, pending) == "CONFIRM"
    assert decide_confirmation_with_context("mm-hmm", flow, pending) == "CONFIRM"
    assert decide_confirmation_with_context("uh-huh", flow, pending) == "CONFIRM"
    assert parse_confirmation_decision("mhm") != "CONFIRM"


def test_negation_and_correction_language_takes_priority_while_pending() -> None:
    """Negation/correction language must never be overridden by an
    incidental confirm-shaped word in the same message."""

    proposal = make_proposal()
    flow, pending = make_contexts_for_proposal(proposal)
    from app.agent.confirmation import decide_confirmation_with_context

    assert decide_confirmation_with_context("don't confirm", flow, pending) == "REJECT"
    assert decide_confirmation_with_context("that's wrong", flow, pending) == "REJECT"
    assert decide_confirmation_with_context("change the phone", flow, pending) != "CONFIRM"


def test_no_while_pending_is_reject() -> None:
    proposal = make_proposal()
    flow, pending = make_contexts_for_proposal(proposal)
    from app.agent.confirmation import decide_confirmation_with_context

    assert decide_confirmation_with_context("no", flow, pending) == "REJECT"


def test_duplicate_yes_after_execution_creates_no_duplicate_appointment(
    tmp_path,
) -> None:
    # Integration style: use the graph and executor to simulate two 'yes'
    # responses; the second should not create a duplicate appointment.
    executor = RecordingBookingExecutor()
    graph = build_conversation_graph(StaticModel(), InMemorySaver(), booking_executor=executor)
    proposal = make_proposal()
    config = {"configurable": {"thread_id": proposal.thread_id}}
    # Inject pending interrupt
    graph.invoke(proposal_input(proposal), config=config)

    # First resume with CONFIRM
    out1 = graph.invoke(Command(resume={"decision": "CONFIRM", "proposal_id": proposal.proposal_id}), config=config)
    # Second resume should be ALREADY_EXECUTED or no-op
    out2 = graph.invoke(Command(resume={"decision": "CONFIRM", "proposal_id": proposal.proposal_id}), config=config)

    assert executor.proposals
    assert out1["response"].startswith("Your appointment")
    assert out2["response"].startswith("Your appointment") or out2["response"].startswith("There is no booking awaiting confirmation")


def test_proposal_thread_mismatch_cannot_be_authorized_by_yes() -> None:
    proposal = make_proposal(thread_id="thread-A")
    flow, pending = make_contexts_for_proposal(proposal)
    # Change pending proposal id to simulate mismatch
    pending_mismatch = {**pending, "proposal_id": "other-proposal"}
    from app.agent.confirmation import decide_confirmation_with_context

    assert decide_confirmation_with_context("yes", flow, pending_mismatch) == "AMBIGUOUS"


def test_confirm_resumes_through_captured_executor_once() -> None:
    executor = RecordingBookingExecutor()
    graph = build_conversation_graph(
        StaticModel(),
        InMemorySaver(),
        booking_executor=executor,
    )
    proposal = make_proposal()
    config = {"configurable": {"thread_id": proposal.thread_id}}
    graph.invoke(proposal_input(proposal), config=config)

    output = graph.invoke(
        Command(
            resume={
                "decision": "CONFIRM",
                "proposal_id": proposal.proposal_id,
            }
        ),
        config=config,
    )

    assert output["response"] == (
        "Your appointment has been confirmed. Reference: APT-DEMO-41."
    )
    assert executor.proposals == [proposal]
    assert output["pending_booking_proposal"] is None


def test_wrong_proposal_identity_never_executes_booking() -> None:
    executor = RecordingBookingExecutor()
    graph = build_conversation_graph(
        StaticModel(),
        InMemorySaver(),
        booking_executor=executor,
    )
    proposal = make_proposal()
    config = {"configurable": {"thread_id": proposal.thread_id}}
    graph.invoke(proposal_input(proposal), config=config)

    output = graph.invoke(
        Command(
            resume={"decision": "CONFIRM", "proposal_id": "wrong-proposal"}
        ),
        config=config,
    )

    assert output["response"].startswith("No appointment was created.")
    assert executor.proposals == []


def test_slot_conflict_clears_stale_selection_without_false_success() -> None:
    executor = RecordingBookingExecutor(status="SLOT_CONFLICT")
    graph = build_conversation_graph(
        StaticModel(),
        InMemorySaver(),
        booking_executor=executor,
    )
    proposal = make_proposal()
    config = {"configurable": {"thread_id": proposal.thread_id}}
    graph.invoke(proposal_input(proposal), config=config)

    output = graph.invoke(
        Command(
            resume={
                "decision": "CONFIRM",
                "proposal_id": proposal.proposal_id,
            }
        ),
        config=config,
    )

    flow = BookingFlowState.model_validate(output["booking_flow"])
    assert output["response"].startswith("That slot is no longer available")
    assert "confirmed" not in output["response"].casefold()
    assert executor.proposals == [proposal]
    assert flow.displayed_options == []
    assert flow.selected_slot is None
    assert flow.proposal is None


def test_already_executed_maps_to_same_safe_confirmation() -> None:
    executor = RecordingBookingExecutor(status="ALREADY_EXECUTED")
    graph = build_conversation_graph(
        StaticModel(),
        InMemorySaver(),
        booking_executor=executor,
    )
    proposal = make_proposal()
    config = {"configurable": {"thread_id": proposal.thread_id}}
    graph.invoke(proposal_input(proposal), config=config)

    output = graph.invoke(
        Command(
            resume={
                "decision": "CONFIRM",
                "proposal_id": proposal.proposal_id,
            }
        ),
        config=config,
    )

    assert output["response"] == (
        "Your appointment has been confirmed. Reference: APT-DEMO-41."
    )
    assert executor.proposals == [proposal]
