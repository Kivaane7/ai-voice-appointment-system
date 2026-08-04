"""One-node LangGraph workflow for one turn with application-loaded history."""

from typing import Literal, NotRequired, Protocol, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

INTRODUCTION = "Hello, I'm the AI appointment assistant."
SYSTEM_PROMPT = """You are a concise, domain-neutral appointment assistant.
Respond naturally to the user's latest message using the supplied conversation history.
Acknowledge user-provided facts that are relevant to the appointment interaction.
Answer contextual questions about information already stated, including the user's name,
appointment need, requested service, date or time preference, and requests to repeat or
summarize earlier information. Do not invent information that the user did not provide.
Stay focused on appointment-related interactions and politely redirect unrelated requests.
Do not claim that an appointment was booked, changed, or cancelled because appointment
tools are not available yet. Do not introduce yourself because the application controls
the introduction.
"""


class HistoryMessage(TypedDict):
    """One persisted user or assistant message supplied as model context."""

    role: Literal["user", "assistant"]
    content: str


class AgentState(TypedDict):
    """Input and output state for one conversation-aware agent execution."""

    history: list[HistoryMessage]
    user_message: str
    include_introduction: bool
    response: NotRequired[str]


class ChatModel(Protocol):
    """Minimum model behavior required by the single-turn graph."""

    def invoke(self, input: object) -> object:
        """Return one provider response for the supplied messages."""


class AgentResponseError(RuntimeError):
    """Raised when the provider response has no usable text."""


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


def build_conversation_graph(
    model: ChatModel,
    checkpointer: BaseCheckpointSaver,
):
    """Compile one history-aware model call with an injected checkpointer."""

    def respond_with_history(state: AgentState) -> dict[str, str]:
        provider_messages: list[BaseMessage] = [SystemMessage(SYSTEM_PROMPT)]
        provider_messages.extend(
            (
                HumanMessage(content=message["content"])
                if message["role"] == "user"
                else AIMessage(content=message["content"])
            )
            for message in state["history"]
        )
        provider_messages.append(HumanMessage(content=state["user_message"]))

        provider_response = model.invoke(provider_messages)
        answer = extract_response_text(provider_response)
        response = (
            f"{INTRODUCTION} {answer}"
            if state["include_introduction"]
            else answer
        )
        return {"response": response}

    builder = StateGraph(AgentState)
    builder.add_node("respond_with_history", respond_with_history)
    builder.add_edge(START, "respond_with_history")
    builder.add_edge("respond_with_history", END)
    return builder.compile(checkpointer=checkpointer)
