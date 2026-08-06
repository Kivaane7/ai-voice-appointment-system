"""Conversation-aware LangGraph with an optional read-only tool loop."""

import json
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

from app.agent.prompts import build_receptionist_system_prompt

INTRODUCTION = "Hello, I'm the AI appointment assistant."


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


class ChatModel(Protocol):
    """Minimum model behavior required by the graph."""

    def invoke(self, input: object) -> object:
        """Return one provider response for supplied messages."""


class ToolBindableChatModel(ChatModel, Protocol):
    """Model behavior required when approved tools are enabled."""

    def bind_tools(self, tools: list[BaseTool]) -> ChatModel:
        """Return a model configured with only the supplied tools."""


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
        response = (
            f"{INTRODUCTION} {answer}"
            if state["include_introduction"]
            else answer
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

        for index, call in enumerate(state.get("pending_tool_calls", [])):
            name = str(call.get("name", ""))
            call_id = str(call.get("id") or f"tool-call-{index}")
            arguments = call.get("args", {})
            if not isinstance(arguments, dict):
                arguments = {}
            tool = tools_by_name.get(name)
            if tool is None:
                result: dict[str, object] = {
                    "status": "error",
                    "message": "The requested tool is not approved.",
                }
            else:
                try:
                    raw_result = tool.invoke(arguments)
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
        }

    def route_after_assistant(state: AgentState) -> str:
        return "execute_readonly_tools" if state.get("pending_tool_calls") else END

    builder = StateGraph(AgentState)
    builder.add_node("respond_with_history", respond_with_history)
    builder.add_node("execute_readonly_tools", execute_readonly_tools)
    builder.add_edge(START, "respond_with_history")
    builder.add_conditional_edges(
        "respond_with_history",
        route_after_assistant,
        {
            "execute_readonly_tools": "execute_readonly_tools",
            END: END,
        },
    )
    builder.add_edge("execute_readonly_tools", "respond_with_history")
    compiled_graph = builder.compile(checkpointer=checkpointer)
    setattr(compiled_graph, "_receptionist_tools_enabled", bool(approved_tools))
    return compiled_graph
