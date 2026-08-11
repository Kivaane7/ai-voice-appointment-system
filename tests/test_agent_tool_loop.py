"""Deterministic tests for the bounded read-only LangGraph tool loop."""

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.graph import INTRODUCTION, build_conversation_graph
from app.agent.tools import ReceptionistToolResult


class ToolCallingModel:
    def __init__(self) -> None:
        self.calls: list[list[object]] = []
        self.bound_tool_names: list[str] = []

    def bind_tools(self, tools):
        self.bound_tool_names = [item.name for item in tools]
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        if not any(isinstance(message, ToolMessage) for message in messages):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "list_services",
                        "args": {},
                        "id": "catalog-call-1",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(
            content="We offer Initial Consultation and Document Review."
        )


@tool
def list_services() -> dict[str, object]:
    """Return fictional active services for a deterministic test."""

    return ReceptionistToolResult(
        {
            "status": "ok",
            "count": 2,
            "services": [
                {"name": "Initial Consultation"},
                {"name": "Document Review"},
            ],
        },
        booking_context={"service_id": 7, "displayed_options": []},
    )


def test_graph_executes_only_bound_readonly_tool_and_clears_working_state() -> None:
    model = ToolCallingModel()
    graph = build_conversation_graph(
        model,
        InMemorySaver(),
        tools=[list_services],
        business_timezone="Asia/Colombo",
    )

    result = graph.invoke(
        {
            "history": [],
            "user_message": "What services do you offer?",
            "include_introduction": True,
            "working_messages": [],
            "pending_tool_calls": [],
            "tool_rounds": 0,
            "tool_events": [],
        },
        config={"configurable": {"thread_id": "tool-test-thread"}},
    )

    assert model.bound_tool_names == ["list_services"]
    assert len(model.calls) == 2
    assert any(isinstance(message, ToolMessage) for message in model.calls[1])
    tool_message = next(
        message for message in model.calls[1] if isinstance(message, ToolMessage)
    )
    assert "service_id" not in str(tool_message.content)
    assert result["response"] == (
        f"{INTRODUCTION} We offer Initial Consultation and Document Review."
    )
    assert result["working_messages"] == []
    assert result["pending_tool_calls"] == []
    assert result["tool_events"] == [
        {
            "tool_name": "list_services",
            "status": "succeeded",
            "result_status": "ok",
            "result_count": 2,
        }
    ]
    assert result["booking_discovery"] == {
        "service_id": 7,
        "displayed_options": [],
    }


class BookingBoundaryModel:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return AIMessage(
            content=(
                "I can retain that selection, but booking execution is not "
                "enabled yet, so I have not booked it."
            )
        )


def test_booking_request_cannot_claim_completion_without_write_tool() -> None:
    graph = build_conversation_graph(
        BookingBoundaryModel(),
        InMemorySaver(),
        tools=[list_services],
    )

    result = graph.invoke(
        {
            "history": [],
            "user_message": "Book the earliest slot.",
            "include_introduction": False,
            "working_messages": [],
            "pending_tool_calls": [],
            "tool_rounds": 0,
            "tool_events": [],
        },
        config={"configurable": {"thread_id": "booking-boundary"}},
    )

    assert "not booked" in result["response"]
    assert result["tool_events"] == []
