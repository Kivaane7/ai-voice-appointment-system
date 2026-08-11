"""Unit tests for the one-node conversation-aware LangGraph workflow."""

from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
import pytest

from app.agent.graph import (
    INTRODUCTION,
    AgentResponseError,
    build_conversation_graph,
    extract_response_text,
)


class RecordingModel:
    """Deterministic model replacement that records every invocation."""

    def __init__(self) -> None:
        self.calls: list[object] = []

    def invoke(self, input: object) -> object:
        self.calls.append(input)
        return SimpleNamespace(text="I can help with appointment-related requests.")


class GreetingModel:
    def invoke(self, input: object) -> object:
        del input
        return SimpleNamespace(text="Hello! How can I help with appointments today?")


def checkpoint_config(thread_id: str) -> dict[str, dict[str, str]]:
    """Return the minimum execution config required by a checkpointer."""

    return {"configurable": {"thread_id": thread_id}}


def test_first_turn_adds_introduction_and_calls_model_once() -> None:
    model = RecordingModel()
    checkpointer = InMemorySaver()
    graph = build_conversation_graph(model, checkpointer)

    result = graph.invoke(
        {
            "history": [],
            "user_message": "What can you do?",
            "include_introduction": True,
        },
        config=checkpoint_config("first-turn"),
    )

    assert result["response"] == (
        f"{INTRODUCTION} I can help with appointment-related requests."
    )
    assert len(model.calls) == 1
    assert isinstance(model.calls[0][0], SystemMessage)
    assert isinstance(model.calls[0][1], HumanMessage)
    assert model.calls[0][1].content == "What can you do?"
    assert graph.checkpointer is checkpointer


def test_first_turn_does_not_duplicate_model_greeting() -> None:
    graph = build_conversation_graph(GreetingModel(), InMemorySaver())

    result = graph.invoke(
        {
            "history": [],
            "user_message": "hi",
            "include_introduction": True,
        },
        config=checkpoint_config("first-turn-greeting"),
    )

    assert result["response"] == (
        f"{INTRODUCTION} How can I help with appointments today?"
    )
    assert result["response"].casefold().count("hello") == 1


def test_follow_up_sends_ordered_history_without_repeating_introduction() -> None:
    model = RecordingModel()
    checkpointer = InMemorySaver()
    graph = build_conversation_graph(model, checkpointer)

    result = graph.invoke(
        {
            "history": [
                {"role": "user", "content": "My name is Kivi."},
                {"role": "assistant", "content": f"{INTRODUCTION} Nice to meet you."},
            ],
            "user_message": "What is my name?",
            "include_introduction": False,
        },
        config=checkpoint_config("follow-up"),
    )

    assert result["response"] == "I can help with appointment-related requests."
    messages = model.calls[0]
    assert [type(message) for message in messages] == [
        SystemMessage,
        HumanMessage,
        AIMessage,
        HumanMessage,
    ]
    assert [message.content for message in messages[1:]] == [
        "My name is Kivi.",
        f"{INTRODUCTION} Nice to meet you.",
        "What is my name?",
    ]
    assert sum(
        isinstance(message, HumanMessage)
        and message.content == "What is my name?"
        for message in messages
    ) == 1
    assert graph.checkpointer is checkpointer


def test_separate_graph_calls_receive_only_their_supplied_thread_history() -> None:
    model = RecordingModel()
    graph = build_conversation_graph(model, InMemorySaver())

    graph.invoke(
        {
            "history": [
                {
                    "role": "user",
                    "content": "My name is Asha and I need a consultation.",
                },
                {"role": "assistant", "content": "I can help with that."},
            ],
            "user_message": "What did I tell you?",
            "include_introduction": False,
        },
        config=checkpoint_config("conversation-a"),
    )
    graph.invoke(
        {
            "history": [],
            "user_message": "What is my name?",
            "include_introduction": True,
        },
        config=checkpoint_config("conversation-b"),
    )

    first_call, separate_call = model.calls
    assert [message.content for message in first_call[1:]] == [
        "My name is Asha and I need a consultation.",
        "I can help with that.",
        "What did I tell you?",
    ]
    assert [message.content for message in separate_call[1:]] == [
        "What is my name?"
    ]
    assert all("Asha" not in str(message.content) for message in separate_call)


def test_extract_response_text_supports_gemini_content_blocks() -> None:
    response = SimpleNamespace(
        text=None,
        content=[
            {"type": "thinking", "thinking": "hidden"},
            {"type": "text", "text": "A concise answer."},
        ],
    )

    assert extract_response_text(response) == "A concise answer."


def test_extract_response_text_rejects_empty_provider_response() -> None:
    with pytest.raises(AgentResponseError, match="no response text"):
        extract_response_text(SimpleNamespace(text="", content=[]))
