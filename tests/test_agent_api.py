"""API tests for the single-turn agent endpoint without live AI calls."""

from fastapi.testclient import TestClient

from app.api.routes.agent import get_single_turn_agent_service
from app.core.config import Settings
from app.main import create_app
from app.services.agent import AgentTurnResult


class FakeAgentService:
    """Return one deterministic response without touching a provider or database."""

    def __init__(self) -> None:
        self.messages: list[str] = []

    def respond(self, user_message: str) -> AgentTurnResult:
        self.messages.append(user_message)
        return AgentTurnResult(
            conversation_id=42,
            thread_id="test-thread-id",
            response="Hello, I'm the AI appointment assistant. I can help.",
            provider="gemini",
            model="gemini-3.5-flash-lite",
        )


def test_agent_message_returns_one_independent_response(tmp_path) -> None:
    fake_service = FakeAgentService()
    application = create_app(
        Settings(log_file=tmp_path / "agent-api.log", _env_file=None)
    )
    application.dependency_overrides[get_single_turn_agent_service] = (
        lambda: fake_service
    )

    with TestClient(application) as client:
        response = client.post("/agent/message", json={"message": "  Hello  "})

    assert response.status_code == 200
    assert response.json() == {
        "conversation_id": 42,
        "thread_id": "test-thread-id",
        "response": "Hello, I'm the AI appointment assistant. I can help.",
        "provider": "gemini",
        "model": "gemini-3.5-flash-lite",
    }
    assert fake_service.messages == ["Hello"]


def test_agent_message_rejects_blank_input(tmp_path) -> None:
    application = create_app(
        Settings(log_file=tmp_path / "agent-api.log", _env_file=None)
    )
    application.dependency_overrides[get_single_turn_agent_service] = (
        lambda: FakeAgentService()
    )

    with TestClient(application) as client:
        response = client.post("/agent/message", json={"message": "   "})

    assert response.status_code == 422
