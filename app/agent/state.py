"""LangGraph state dictionary for the appointment agent."""

from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """The state of the conversation and appointment booking process."""

    tenant_id: int
    messages: Annotated[list[BaseMessage], add_messages]

    # Conversation control
    current_intent: str | None

    # Booking context
    service_id: int | None
    staff_id: int | None
    location_id: int | None
    requested_date: str | None
    requested_time: str | None

    # User context
    customer_name: str | None
    customer_phone: str | None
    customer_email: str | None

    # Temporary hold reference
    hold_session_id: str | None
