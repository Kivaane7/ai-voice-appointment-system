"""One-node LangGraph workflow for a single-turn introduction and response."""

from typing import NotRequired, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph

INTRODUCTION = "Hello, I'm the AI appointment assistant."
SYSTEM_PROMPT = """You are a concise, domain-neutral appointment assistant.
Answer the user's message in one short sentence after the application introduction.
Explain only that you can help with appointment-related questions and requests.
Do not claim that an appointment was booked, changed, or cancelled.
Do not repeat the introduction because the application adds it separately.
"""


class AgentState(TypedDict):
    """Input and output state for one independent agent execution."""

    user_message: str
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


def build_single_turn_graph(model: ChatModel):
    """Compile a graph that makes exactly one model call and then ends."""

    def introduce_and_respond(state: AgentState) -> dict[str, str]:
        provider_response = model.invoke(
            [
                ("system", SYSTEM_PROMPT),
                ("human", state["user_message"]),
            ]
        )
        answer = extract_response_text(provider_response)
        return {"response": f"{INTRODUCTION} {answer}"}

    builder = StateGraph(AgentState)
    builder.add_node("introduce_and_respond", introduce_and_respond)
    builder.add_edge(START, "introduce_and_respond")
    builder.add_edge("introduce_and_respond", END)
    return builder.compile()
