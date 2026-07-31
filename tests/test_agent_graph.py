"""Unit tests for the one-node, single-turn LangGraph workflow."""

from types import SimpleNamespace

import pytest

from app.agent.graph import (
    INTRODUCTION,
    AgentResponseError,
    build_single_turn_graph,
    extract_response_text,
)


class RecordingModel:
    """Deterministic model replacement that records its only invocation."""

    def __init__(self) -> None:
        self.calls: list[object] = []

    def invoke(self, input: object) -> object:
        self.calls.append(input)
        return SimpleNamespace(text="I can help with appointment-related requests.")


def test_single_turn_graph_introduces_itself_and_calls_model_once() -> None:
    model = RecordingModel()
    graph = build_single_turn_graph(model)

    result = graph.invoke({"user_message": "What can you do?"})

    assert result["response"] == (
        f"{INTRODUCTION} I can help with appointment-related requests."
    )
    assert len(model.calls) == 1
    assert model.calls[0][1] == ("human", "What can you do?")
    assert graph.checkpointer is None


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
