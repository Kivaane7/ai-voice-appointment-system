"""Conversation-aware LangGraph with an optional read-only tool loop."""

import json
import re
from datetime import datetime
from typing import Literal, NotRequired, Protocol, TypedDict
from zoneinfo import ZoneInfo

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.agent.booking import BookingFlowState, BookingProposal
from app.agent.cancellation import CancellationFlowState, CancellationProposal
from app.agent.cancellation_confirmation import (
    cancellation_confirmation_payload,
    cancellation_confirmation_summary,
)
from app.agent.rescheduling import RescheduleFlowState, RescheduleProposal
from app.agent.rescheduling_confirmation import (
    reschedule_confirmation_payload,
    reschedule_confirmation_summary,
)
from app.agent.confirmation import (
    booking_confirmation_payload,
    booking_confirmation_summary,
)
from app.agent.prompts import build_receptionist_system_prompt
from app.services.booking import BookingResult
from app.services.cancellation import CancellationResult
from app.services.display_formatting import friendly_date, friendly_time_range
from app.services.rescheduling import RescheduleResult

INTRODUCTION = "Hello! I'm the AI appointment assistant."


class HistoryMessage(TypedDict):
    """One persisted user or assistant message supplied as model context."""

    role: Literal["user", "assistant"]
    content: str


class ToolAuditEvent(TypedDict):
    """Safe information returned to the service for structured audit events."""

    tool_name: str
    status: Literal["succeeded", "failed"]
    result_status: str
    result_count: int | None


class AgentState(TypedDict):
    """Replacement state for one application-authoritative conversation turn."""

    history: list[HistoryMessage]
    user_message: str
    include_introduction: bool
    response: NotRequired[str]
    working_messages: NotRequired[list[BaseMessage]]
    pending_tool_calls: NotRequired[list[dict[str, object]]]
    tool_rounds: NotRequired[int]
    tool_events: NotRequired[list[ToolAuditEvent]]
    tool_response: NotRequired[str | None]
    booking_flow: NotRequired[dict[str, object]]
    booking_discovery: NotRequired[dict[str, object] | None]
    pending_booking_proposal: NotRequired[dict[str, object] | None]
    booking_decision: NotRequired[str | None]
    booking_events: NotRequired[list[dict[str, str]]]
    cancellation_flow: NotRequired[dict[str, object]]
    pending_cancellation_proposal: NotRequired[dict[str, object] | None]
    cancellation_decision: NotRequired[str | None]
    cancellation_events: NotRequired[list[dict[str, str]]]
    reschedule_flow: NotRequired[dict[str, object]]
    pending_reschedule_proposal: NotRequired[dict[str, object] | None]
    reschedule_decision: NotRequired[str | None]
    reschedule_events: NotRequired[list[dict[str, str]]]
    view_appointments_flow: NotRequired[dict[str, object] | None]
    application_response: NotRequired[str | None]
    last_operation_result: NotRequired[dict[str, object] | None]


class ChatModel(Protocol):
    """Minimum model behavior required by the graph."""

    def invoke(self, input: object) -> object:
        """Return one provider response for supplied messages."""


class ToolBindableChatModel(ChatModel, Protocol):
    """Model behavior required when approved tools are enabled."""

    def bind_tools(self, tools: list[BaseTool]) -> ChatModel:
        """Return a model configured with only the supplied tools."""


class BookingExecutor(Protocol):
    """Application-owned write boundary captured outside the model tool list."""

    def execute(self, proposal: BookingProposal) -> BookingResult:
        """Execute one previously confirmed booking proposal."""


class CancellationExecutor(Protocol):
    """Application-owned cancellation boundary kept outside model tools."""

    def execute(self, proposal: CancellationProposal) -> CancellationResult:
        """Execute one explicitly confirmed cancellation proposal."""


class RescheduleExecutor(Protocol):
    """Application-owned reschedule boundary kept outside model tools."""

    def execute(self, proposal: RescheduleProposal) -> RescheduleResult:
        """Execute one explicitly confirmed reschedule proposal."""


class AgentResponseError(RuntimeError):
    """Raised when the provider response or tool loop is unusable."""


def extract_response_text(provider_response: object) -> str:
    """Extract text from current or legacy LangChain message shapes."""

    text = getattr(provider_response, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()

    content = getattr(provider_response, "content", None)
    if isinstance(content, str) and content.strip():
        return content.strip()
    if isinstance(content, list):
        blocks = [
            block.get("text", "").strip()
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        ]
        combined = " ".join(block for block in blocks if block)
        if combined:
            return combined

    raise AgentResponseError("The AI provider returned no response text.")


def _with_intro(answer: str, *, include_introduction: bool) -> str:
    if not include_introduction:
        return answer
    cleaned = re.sub(
        r"^\s*(?:hello|hi|hey)[!.]?\s*",
        "",
        answer,
        flags=re.IGNORECASE,
    ).strip()
    if not cleaned:
        return INTRODUCTION
    return f"{INTRODUCTION} {cleaned}"


def _tool_calls(provider_response: object) -> list[dict[str, object]]:
    calls = getattr(provider_response, "tool_calls", None)
    if not isinstance(calls, list):
        return []
    return [call for call in calls if isinstance(call, dict)]


def build_conversation_graph(
    model: ChatModel,
    checkpointer: BaseCheckpointSaver,
    *,
    tools: list[BaseTool] | None = None,
    business_timezone: str = "Asia/Colombo",
    max_tool_rounds: int = 3,
    booking_executor: BookingExecutor | None = None,
    cancellation_executor: CancellationExecutor | None = None,
    reschedule_executor: RescheduleExecutor | None = None,
):
    """Compile a history-aware model call and bounded read-only tool loop."""

    approved_tools = list(tools or [])
    tools_by_name = {tool.name: tool for tool in approved_tools}
    if approved_tools:
        bind_tools = getattr(model, "bind_tools", None)
        if not callable(bind_tools):
            raise TypeError("The configured chat model does not support tools.")
        active_model = bind_tools(approved_tools)
    else:
        active_model = model

    def initial_messages(state: AgentState) -> list[BaseMessage]:
        system_prompt = build_receptionist_system_prompt(
            current_date=datetime.now(ZoneInfo(business_timezone)).date(),
            business_timezone=business_timezone,
        )
        provider_messages: list[BaseMessage] = [SystemMessage(system_prompt)]
        provider_messages.extend(
            (
                HumanMessage(content=message["content"])
                if message["role"] == "user"
                else AIMessage(content=message["content"])
            )
            for message in state["history"]
        )
        provider_messages.append(HumanMessage(content=state["user_message"]))
        return provider_messages

    def respond_with_history(state: AgentState) -> dict[str, object]:
        provider_messages = state.get("working_messages") or initial_messages(
            state
        )
        provider_response = active_model.invoke(provider_messages)
        calls = _tool_calls(provider_response)
        if calls:
            rounds = state.get("tool_rounds", 0) + 1
            if rounds > max_tool_rounds:
                raise AgentResponseError(
                    "The AI provider exceeded the approved tool-call limit."
                )
            ai_message = (
                provider_response
                if isinstance(provider_response, BaseMessage)
                else AIMessage(content="", tool_calls=calls)
            )
            return {
                "working_messages": [*provider_messages, ai_message],
                "pending_tool_calls": calls,
                "tool_rounds": rounds,
            }

        answer = extract_response_text(provider_response)
        response = _with_intro(
            answer,
            include_introduction=state["include_introduction"],
        )
        return {
            "response": response,
            "working_messages": [],
            "pending_tool_calls": [],
        }

    def execute_readonly_tools(state: AgentState) -> dict[str, object]:
        working_messages = list(state.get("working_messages", []))
        audit_events = list(state.get("tool_events", []))
        tool_messages: list[ToolMessage] = []
        booking_discovery = state.get("booking_discovery")
        tool_response: str | None = None

        for index, call in enumerate(state.get("pending_tool_calls", [])):
            name = str(call.get("name", ""))
            call_id = str(call.get("id") or f"tool-call-{index}")
            arguments = call.get("args", {})
            if not isinstance(arguments, dict):
                arguments = {}
            tool = tools_by_name.get(name)
            if name in {"list_services", "find_staff", "find_availability"}:
                # A new catalog query invalidates any older selectable list.
                booking_discovery = None
            if tool is None:
                result: dict[str, object] = {
                    "status": "error",
                    "message": "The requested tool is not approved.",
                }
            else:
                try:
                    raw_result = tool.invoke(arguments)
                    private_context = getattr(
                        raw_result,
                        "booking_context",
                        None,
                    )
                    if isinstance(private_context, dict):
                        booking_discovery = private_context
                    result = (
                        raw_result
                        if isinstance(raw_result, dict)
                        else {
                            "status": "error",
                            "message": "The tool returned an invalid result.",
                        }
                    )
                except Exception:
                    result = {
                        "status": "error",
                        "message": "The requested information could not be checked.",
                    }

            result_status = str(result.get("status", "error"))
            if name == "find_availability" and isinstance(
                booking_discovery,
                dict,
            ):
                discovery = BookingFlowState.model_validate(booking_discovery)
                if result_status == "ok" and discovery.displayed_options:
                    lines = [
                        "Here are the available appointment times for "
                        f"{discovery.service_name} on "
                        f"{discovery.date_preference.isoformat()}:"
                    ]
                    for option in discovery.displayed_options:
                        local_start = option.start_time.astimezone(
                            ZoneInfo(business_timezone)
                        )
                        location = (
                            f" at {option.location_name}"
                            if option.location_name
                            else ""
                        )
                        lines.append(
                            f"{option.ordinal}. {local_start.strftime('%H:%M')} - "
                            f"{option.staff_name}{location}"
                        )
                    lines.append(
                        "Reply with an option number, its ordinal, or say the last option."
                    )
                    tool_response = "\n".join(lines)
                elif result_status == "no_results":
                    tool_response = str(
                        result.get(
                            "message",
                            "No matching available slots were found.",
                        )
                    )
            elif name == "list_services" and isinstance(booking_discovery, dict):
                discovery = BookingFlowState.model_validate(booking_discovery)
                if result_status == "ok" and discovery.displayed_service_options:
                    lines = ["Here are the services currently available:"]
                    for option in discovery.displayed_service_options:
                        lines.append(
                            f"{option.ordinal}. {option.service_name} "
                            f"({option.duration_minutes} minutes)"
                        )
                    lines.append("Which service would you like?")
                    tool_response = "\n".join(lines)

            count = result.get("count")
            audit_events.append(
                ToolAuditEvent(
                    tool_name=name or "unknown",
                    status=(
                        "failed" if result_status == "error" else "succeeded"
                    ),
                    result_status=result_status,
                    result_count=count if isinstance(count, int) else None,
                )
            )
            tool_messages.append(
                ToolMessage(
                    content=json.dumps(result, ensure_ascii=True, default=str),
                    tool_call_id=call_id,
                    name=name or "unknown",
                )
            )

        return {
            "working_messages": [*working_messages, *tool_messages],
            "pending_tool_calls": [],
            "tool_events": audit_events,
            "booking_discovery": booking_discovery,
            "tool_response": tool_response,
        }

    def route_after_tools(state: AgentState) -> str:
        if state.get("tool_response") is not None:
            return "return_tool_response"
        return "respond_with_history"

    def return_tool_response(state: AgentState) -> dict[str, object]:
        answer = str(state.get("tool_response", ""))
        response = _with_intro(
            answer,
            include_introduction=state["include_introduction"],
        )
        return {
            "response": response,
            "tool_response": None,
            "working_messages": [],
            "pending_tool_calls": [],
        }

    def route_after_assistant(state: AgentState) -> str:
        return "execute_readonly_tools" if state.get("pending_tool_calls") else END

    def route_start(state: AgentState) -> str:
        if state.get("pending_reschedule_proposal") is not None:
            return "prepare_reschedule_confirmation"
        if state.get("pending_cancellation_proposal") is not None:
            return "prepare_cancellation_confirmation"
        if state.get("pending_booking_proposal") is not None:
            return "prepare_booking_confirmation"
        if state.get("application_response") is not None:
            return "return_application_response"
        return "respond_with_history"

    def return_application_response(state: AgentState) -> dict[str, object]:
        return {
            "response": str(state.get("application_response", "")),
            "application_response": None,
            "booking_events": [],
            "cancellation_events": [],
            "reschedule_events": [],
        }

    def prepare_reschedule_confirmation(state: AgentState) -> dict[str, object]:
        proposal = RescheduleProposal.model_validate(
            state["pending_reschedule_proposal"]
        )
        return {
            "response": reschedule_confirmation_summary(proposal),
            "application_response": None,
            "reschedule_decision": None,
            "reschedule_events": [
                {
                    "event_type": "reschedule_confirmation_requested",
                    "status": "succeeded",
                }
            ],
        }

    def await_reschedule_confirmation(state: AgentState) -> dict[str, object]:
        proposal = RescheduleProposal.model_validate(
            state["pending_reschedule_proposal"]
        )
        resumed = interrupt(reschedule_confirmation_payload(proposal))
        decision = resumed.get("decision") if isinstance(resumed, dict) else None
        proposal_id = resumed.get("proposal_id") if isinstance(resumed, dict) else None
        if proposal_id != proposal.proposal_id:
            decision = "AMBIGUOUS"
        if decision not in {"CONFIRM", "REJECT"}:
            decision = "AMBIGUOUS"
        return {"reschedule_decision": decision}

    def route_after_reschedule_confirmation(state: AgentState) -> str:
        if state.get("reschedule_decision") == "CONFIRM":
            return "execute_confirmed_reschedule"
        return "reject_reschedule"

    def _format_reschedule_options(options: list[object]) -> str:
        lines = ["Please choose another available replacement time:"]
        for option in options:
            ordinal = getattr(option, "ordinal", "")
            starts_at = getattr(option, "start_time", None)
            ends_at = getattr(option, "end_time", None)
            staff_name = getattr(option, "staff_name", "")
            location_name = getattr(option, "location_name", None)
            time_text = (
                f"{friendly_date(starts_at, timezone_name=business_timezone)} at "
                f"{friendly_time_range(starts_at, ends_at, timezone_name=business_timezone)}"
                if starts_at and ends_at
                else ""
            )
            location = f" at {location_name}" if location_name else ""
            lines.append(f"{ordinal}. {time_text} - {staff_name}{location}")
        lines.append("Reply with first, second, third, or the option number.")
        return "\n".join(lines)

    def execute_confirmed_reschedule(state: AgentState) -> dict[str, object]:
        proposal = RescheduleProposal.model_validate(
            state["pending_reschedule_proposal"]
        )
        if reschedule_executor is None:
            result = RescheduleResult(
                status="FAILED",
                message="The appointment could not be rescheduled.",
            )
        else:
            result = reschedule_executor.execute(proposal)
        succeeded = result.status in {"SUCCESS", "ALREADY_EXECUTED"}
        if succeeded:
            date_text = (
                friendly_date(result.starts_at, timezone_name=business_timezone)
                if result.starts_at
                else ""
            )
            time_text = (
                friendly_time_range(
                    result.starts_at,
                    result.ends_at,
                    timezone_name=business_timezone,
                )
                if result.starts_at and result.ends_at
                else ""
            )
            location = result.location_name or "Not specified"
            response = (
                "Your appointment has been rescheduled. "
                f"New reference: {result.replacement_reference}.\n"
                f"Service: {result.service_name}\n"
                f"Staff: {result.staff_name}\n"
                f"Date: {date_text}\n"
                f"Time: {time_text}\n"
                f"Location: {location}\n"
                "The previous appointment was replaced."
            )
            reschedule_flow = RescheduleFlowState.new_conversation().model_dump(
                mode="json"
            )
            last_operation_result: dict[str, object] | None = {
                "operation_type": "RESCHEDULE",
                "status": result.status,
                "source_appointment_id": result.source_appointment_id,
                "replacement_reference": result.replacement_reference,
                "service_name": result.service_name,
                "staff_name": result.staff_name,
                "location_name": result.location_name,
                "starts_at": result.starts_at.isoformat() if result.starts_at else None,
                "ends_at": result.ends_at.isoformat() if result.ends_at else None,
            }
        elif result.status == "SLOT_CONFLICT":
            current = RescheduleFlowState.model_validate(
                state.get("reschedule_flow", {})
            )
            reschedule_flow = current.model_copy(
                update={
                    "displayed_options": result.alternatives,
                    "selected_slot": None,
                    "proposal": None,
                    "confirmation_state": None,
                },
                deep=True,
            ).model_dump(mode="json")
            response = result.message
            if result.alternatives:
                response += "\n" + _format_reschedule_options(result.alternatives)
            else:
                response += " Please choose another date or time preference."
            last_operation_result = None
        elif result.status == "NO_CHANGE":
            current = RescheduleFlowState.model_validate(
                state.get("reschedule_flow", {})
            )
            reschedule_flow = current.model_copy(
                update={
                    "selected_slot": None,
                    "proposal": None,
                    "confirmation_state": None,
                },
                deep=True,
            ).model_dump(mode="json")
            response = result.message
            last_operation_result = None
        else:
            response = result.message
            reschedule_flow = state.get("reschedule_flow", {})
            last_operation_result = None
        return {
            "response": response,
            "reschedule_flow": reschedule_flow,
            "pending_reschedule_proposal": None,
            "last_operation_result": last_operation_result,
            "reschedule_events": [
                {
                    "event_type": "reschedule_confirmation_approved",
                    "status": "succeeded",
                },
                {
                    "event_type": (
                        "reschedule_execution_succeeded"
                        if succeeded
                        else "reschedule_slot_conflict"
                        if result.status == "SLOT_CONFLICT"
                        else "reschedule_execution_failed"
                    ),
                    "status": "succeeded" if succeeded else "failed",
                },
            ],
        }

    def reject_reschedule(state: AgentState) -> dict[str, object]:
        current = RescheduleFlowState.model_validate(
            state.get("reschedule_flow", {})
        )
        updated = current.model_copy(
            update={"proposal": None, "confirmation_state": "rejected"},
            deep=True,
        )
        return {
            "response": (
                "Okay, I won't make that change. Would you like to choose "
                "another date or time?"
            ),
            "reschedule_flow": updated.model_dump(mode="json"),
            "pending_reschedule_proposal": None,
            "reschedule_events": [
                {
                    "event_type": "reschedule_confirmation_rejected",
                    "status": "succeeded",
                }
            ],
        }

    def prepare_cancellation_confirmation(state: AgentState) -> dict[str, object]:
        proposal = CancellationProposal.model_validate(
            state["pending_cancellation_proposal"]
        )
        return {
            "response": cancellation_confirmation_summary(proposal),
            "application_response": None,
            "cancellation_decision": None,
            "cancellation_events": [
                {
                    "event_type": "cancellation_confirmation_requested",
                    "status": "succeeded",
                }
            ],
        }

    def await_cancellation_confirmation(state: AgentState) -> dict[str, object]:
        proposal = CancellationProposal.model_validate(
            state["pending_cancellation_proposal"]
        )
        resumed = interrupt(cancellation_confirmation_payload(proposal))
        decision = resumed.get("decision") if isinstance(resumed, dict) else None
        proposal_id = resumed.get("proposal_id") if isinstance(resumed, dict) else None
        if proposal_id != proposal.proposal_id:
            decision = "AMBIGUOUS"
        if decision not in {"CONFIRM", "REJECT"}:
            decision = "AMBIGUOUS"
        return {"cancellation_decision": decision}

    def route_after_cancellation_confirmation(state: AgentState) -> str:
        if state.get("cancellation_decision") == "CONFIRM":
            return "execute_confirmed_cancellation"
        return "reject_cancellation"

    def execute_confirmed_cancellation(state: AgentState) -> dict[str, object]:
        proposal = CancellationProposal.model_validate(
            state["pending_cancellation_proposal"]
        )
        if cancellation_executor is None:
            result = CancellationResult(
                status="FAILED",
                message="The appointment could not be cancelled.",
            )
        else:
            result = cancellation_executor.execute(proposal)
        succeeded = result.status in {"SUCCESS", "ALREADY_EXECUTED"}
        if succeeded:
            response = (
                "Your appointment has been cancelled. "
                f"Reference: {result.appointment_reference}."
            )
            cancellation_flow = CancellationFlowState.new_conversation().model_dump(
                mode="json"
            )
            last_operation_result: dict[str, object] | None = {
                "operation_type": "CANCEL",
                "status": result.status,
                "appointment_id": result.appointment_id,
                "appointment_reference": result.appointment_reference,
            }
        else:
            response = result.message
            cancellation_flow = state.get("cancellation_flow", {})
            last_operation_result = None
        return {
            "response": response,
            "cancellation_flow": cancellation_flow,
            "pending_cancellation_proposal": None,
            "last_operation_result": last_operation_result,
            "cancellation_events": [
                {
                    "event_type": "cancellation_confirmation_approved",
                    "status": "succeeded",
                },
                {
                    "event_type": (
                        "cancellation_execution_succeeded"
                        if succeeded
                        else "cancellation_execution_failed"
                    ),
                    "status": "succeeded" if succeeded else "failed",
                },
            ],
        }

    def reject_cancellation(state: AgentState) -> dict[str, object]:
        current = CancellationFlowState.model_validate(
            state.get("cancellation_flow", {})
        )
        updated = current.model_copy(
            update={"proposal": None, "confirmation_state": "rejected"},
            deep=True,
        )
        return {
            "response": "Okay, I won't cancel the appointment.",
            "cancellation_flow": updated.model_dump(mode="json"),
            "pending_cancellation_proposal": None,
            "cancellation_events": [
                {
                    "event_type": "cancellation_confirmation_rejected",
                    "status": "succeeded",
                }
            ],
        }

    def prepare_booking_confirmation(state: AgentState) -> dict[str, object]:
        proposal = BookingProposal.model_validate(
            state["pending_booking_proposal"]
        )
        return {
            "response": booking_confirmation_summary(proposal),
            "application_response": None,
            "booking_decision": None,
            "booking_events": [
                {
                    "event_type": "booking_confirmation_requested",
                    "status": "succeeded",
                }
            ],
        }

    def await_booking_confirmation(state: AgentState) -> dict[str, object]:
        proposal = BookingProposal.model_validate(
            state["pending_booking_proposal"]
        )
        resumed = interrupt(booking_confirmation_payload(proposal))
        decision = resumed.get("decision") if isinstance(resumed, dict) else None
        proposal_id = resumed.get("proposal_id") if isinstance(resumed, dict) else None
        if proposal_id != proposal.proposal_id:
            decision = "AMBIGUOUS"
        if decision not in {"CONFIRM", "REJECT", "CHANGE"}:
            decision = "AMBIGUOUS"
        return {"booking_decision": decision}

    def route_after_booking_confirmation(state: AgentState) -> str:
        decision = state.get("booking_decision")
        if decision == "CONFIRM":
            return "execute_confirmed_booking"
        if decision == "REJECT":
            return "reject_booking"
        return "change_booking"

    def execute_confirmed_booking(state: AgentState) -> dict[str, object]:
        proposal = BookingProposal.model_validate(
            state["pending_booking_proposal"]
        )
        if booking_executor is None:
            result = BookingResult(
                status="FAILED",
                message="The appointment could not be created.",
            )
        else:
            result = booking_executor.execute(proposal)
        event_status = "succeeded" if result.status in {
            "SUCCESS",
            "ALREADY_EXECUTED",
        } else "failed"
        event_type = {
            "SUCCESS": "booking_execution_succeeded",
            "ALREADY_EXECUTED": "booking_execution_succeeded",
            "SLOT_CONFLICT": "booking_slot_conflict",
        }.get(result.status, "booking_execution_failed")
        if result.status in {"SUCCESS", "ALREADY_EXECUTED"}:
            if result.starts_at and result.ends_at:
                response_lines = [
                    "Your appointment has been confirmed.",
                    f"Reference: {result.appointment_reference}",
                ]
                response_lines.extend(
                    [
                        "Date: "
                        f"{friendly_date(result.starts_at, timezone_name=business_timezone)}",
                        "Time: "
                        f"{friendly_time_range(result.starts_at, result.ends_at, timezone_name=business_timezone)}",
                    ]
                )
                response = "\n".join(response_lines)
            else:
                response = (
                    "Your appointment has been confirmed. "
                    f"Reference: {result.appointment_reference}."
                )
            booking_flow = BookingFlowState.new_conversation().model_dump(
                mode="json"
            )
            last_operation_result: dict[str, object] | None = {
                "operation_type": "BOOK",
                "status": result.status,
                "appointment_id": result.appointment_id,
                "appointment_reference": result.appointment_reference,
                "starts_at": result.starts_at.isoformat() if result.starts_at else None,
                "ends_at": result.ends_at.isoformat() if result.ends_at else None,
            }
        elif result.status == "SLOT_CONFLICT":
            response = (
                "That slot is no longer available. Please choose another time."
            )
            current = BookingFlowState.model_validate(
                state.get("booking_flow", {})
            )
            booking_flow = current.on_time_preference_change(None).model_dump(
                mode="json"
            )
            last_operation_result = None
        elif result.status == "CUSTOMER_CONFLICT":
            response = (
                "I could not safely verify the customer details. "
                "Please provide the name and phone number again."
            )
            booking_flow = state.get("booking_flow", {})
            last_operation_result = None
        else:
            response = result.message
            booking_flow = state.get("booking_flow", {})
            last_operation_result = None
        return {
            "response": response,
            "booking_flow": booking_flow,
            "pending_booking_proposal": None,
            "last_operation_result": last_operation_result,
            "booking_events": [
                {
                    "event_type": "booking_confirmation_approved",
                    "status": "succeeded",
                },
                {"event_type": event_type, "status": event_status},
            ],
        }

    def reject_booking(state: AgentState) -> dict[str, object]:
        current = BookingFlowState.model_validate(state.get("booking_flow", {}))
        # Clear the ephemeral offered-slot state along with the proposal -
        # a rejected proposal's displayed options are no longer valid, and
        # leaving them in place let a later, genuinely new answer (e.g. a
        # freshly-asked time-preference reply) get misinterpreted as a
        # stale slot selection instead. Service/date/time preferences stay
        # so the customer can still revise just one detail of this same
        # booking attempt without restating everything.
        updated = current.model_copy(
            update={
                "proposal": None,
                "confirmation_state": "rejected",
                "displayed_options": [],
                "selected_slot": None,
            },
            deep=True,
        )
        return {
            "response": "Okay. What would you like to change?",
            "booking_flow": updated.model_dump(mode="json"),
            "pending_booking_proposal": None,
            "booking_events": [
                {
                    "event_type": "booking_confirmation_rejected",
                    "status": "succeeded",
                }
            ],
        }

    def change_booking(state: AgentState) -> dict[str, object]:
        current = BookingFlowState.model_validate(state.get("booking_flow", {}))
        updated = current.on_time_preference_change(None)
        return {
            "response": (
                "No appointment was created. Do you prefer morning, "
                "afternoon, evening, or any available time?"
            ),
            "booking_flow": updated.model_dump(mode="json"),
            "pending_booking_proposal": None,
            "booking_events": [
                {
                    "event_type": "booking_confirmation_changed",
                    "status": "succeeded",
                }
            ],
        }

    builder = StateGraph(AgentState)
    builder.add_node("respond_with_history", respond_with_history)
    builder.add_node("execute_readonly_tools", execute_readonly_tools)
    builder.add_node("return_tool_response", return_tool_response)
    builder.add_node("return_application_response", return_application_response)
    builder.add_node(
        "prepare_reschedule_confirmation",
        prepare_reschedule_confirmation,
    )
    builder.add_node(
        "await_reschedule_confirmation",
        await_reschedule_confirmation,
    )
    builder.add_node("execute_confirmed_reschedule", execute_confirmed_reschedule)
    builder.add_node("reject_reschedule", reject_reschedule)
    builder.add_node(
        "prepare_cancellation_confirmation",
        prepare_cancellation_confirmation,
    )
    builder.add_node(
        "await_cancellation_confirmation",
        await_cancellation_confirmation,
    )
    builder.add_node(
        "execute_confirmed_cancellation",
        execute_confirmed_cancellation,
    )
    builder.add_node("reject_cancellation", reject_cancellation)
    builder.add_node(
        "prepare_booking_confirmation",
        prepare_booking_confirmation,
    )
    builder.add_node("await_booking_confirmation", await_booking_confirmation)
    builder.add_node("execute_confirmed_booking", execute_confirmed_booking)
    builder.add_node("reject_booking", reject_booking)
    builder.add_node("change_booking", change_booking)
    builder.add_conditional_edges(
        START,
        route_start,
        {
            "prepare_reschedule_confirmation": "prepare_reschedule_confirmation",
            "prepare_cancellation_confirmation": "prepare_cancellation_confirmation",
            "prepare_booking_confirmation": "prepare_booking_confirmation",
            "return_application_response": "return_application_response",
            "respond_with_history": "respond_with_history",
        },
    )
    builder.add_conditional_edges(
        "respond_with_history",
        route_after_assistant,
        {
            "execute_readonly_tools": "execute_readonly_tools",
            END: END,
        },
    )
    builder.add_conditional_edges(
        "execute_readonly_tools",
        route_after_tools,
        {
            "return_tool_response": "return_tool_response",
            "respond_with_history": "respond_with_history",
        },
    )
    builder.add_edge("return_tool_response", END)
    builder.add_edge("return_application_response", END)
    builder.add_edge(
        "prepare_reschedule_confirmation",
        "await_reschedule_confirmation",
    )
    builder.add_conditional_edges(
        "await_reschedule_confirmation",
        route_after_reschedule_confirmation,
        {
            "execute_confirmed_reschedule": "execute_confirmed_reschedule",
            "reject_reschedule": "reject_reschedule",
        },
    )
    builder.add_edge("execute_confirmed_reschedule", END)
    builder.add_edge("reject_reschedule", END)
    builder.add_edge(
        "prepare_cancellation_confirmation",
        "await_cancellation_confirmation",
    )
    builder.add_conditional_edges(
        "await_cancellation_confirmation",
        route_after_cancellation_confirmation,
        {
            "execute_confirmed_cancellation": "execute_confirmed_cancellation",
            "reject_cancellation": "reject_cancellation",
        },
    )
    builder.add_edge("execute_confirmed_cancellation", END)
    builder.add_edge("reject_cancellation", END)
    builder.add_edge(
        "prepare_booking_confirmation",
        "await_booking_confirmation",
    )
    builder.add_conditional_edges(
        "await_booking_confirmation",
        route_after_booking_confirmation,
        {
            "execute_confirmed_booking": "execute_confirmed_booking",
            "reject_booking": "reject_booking",
            "change_booking": "change_booking",
        },
    )
    builder.add_edge("execute_confirmed_booking", END)
    builder.add_edge("reject_booking", END)
    builder.add_edge("change_booking", END)
    compiled_graph = builder.compile(checkpointer=checkpointer)
    setattr(compiled_graph, "_receptionist_tools_enabled", bool(approved_tools))
    return compiled_graph
