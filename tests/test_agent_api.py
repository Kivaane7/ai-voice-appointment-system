"""API tests for stateful conversation requests without live AI calls."""

from fastapi.testclient import TestClient

from app.api.routes.agent import get_conversation_agent_service
from app.core.config import Settings
from app.main import create_app
from app.services.agent import (
    AgentExecutionError,
    AgentTurnResult,
    ConversationNotFoundError,
)

THREAD_ID = "5b6f4f20-ae0c-4d97-a3a3-cf45d547f3ef"


class FakeAgentService:
    """Return deterministic responses while recording the API contract."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    def respond(
        self,
        user_message: str,
        thread_id: str | None = None,
    ) -> AgentTurnResult:
        self.calls.append((user_message, thread_id))
        return AgentTurnResult(
            conversation_id=42,
            thread_id=thread_id or THREAD_ID,
            response="Hello, I'm the AI appointment assistant. I can help.",
            provider="gemini",
            model="gemini-3.5-flash-lite",
        )


def create_test_client(tmp_path, service) -> TestClient:
    """Create an application whose conversation service is deterministic."""

    application = create_app(
        Settings(log_file=tmp_path / "agent-api.log", _env_file=None)
    )
    application.dependency_overrides[get_conversation_agent_service] = (
        lambda: service
    )
    return TestClient(application)


def test_agent_message_creates_conversation_without_thread_id(tmp_path) -> None:
    fake_service = FakeAgentService()

    with create_test_client(tmp_path, fake_service) as client:
        response = client.post("/agent/message", json={"message": "  Hello  "})

    assert response.status_code == 200
    assert response.json() == {
        "conversation_id": 42,
        "thread_id": THREAD_ID,
        "response": "Hello, I'm the AI appointment assistant. I can help.",
        "provider": "gemini",
        "model": "gemini-3.5-flash-lite",
    }
    assert fake_service.calls == [("Hello", None)]


def test_agent_message_continues_valid_thread(tmp_path) -> None:
    fake_service = FakeAgentService()

    with create_test_client(tmp_path, fake_service) as client:
        response = client.post(
            "/agent/message",
            json={"message": "What did I say?", "thread_id": THREAD_ID},
        )

    assert response.status_code == 200
    assert response.json()["conversation_id"] == 42
    assert response.json()["thread_id"] == THREAD_ID
    assert fake_service.calls == [("What did I say?", THREAD_ID)]


def test_agent_message_returns_404_for_unknown_thread(tmp_path) -> None:
    class MissingConversationService(FakeAgentService):
        def respond(
            self,
            user_message: str,
            thread_id: str | None = None,
        ) -> AgentTurnResult:
            del user_message, thread_id
            raise ConversationNotFoundError("Conversation thread was not found.")

    with create_test_client(tmp_path, MissingConversationService()) as client:
        response = client.post(
            "/agent/message",
            json={"message": "Continue", "thread_id": THREAD_ID},
        )

    assert response.status_code == 404
    assert response.json() == {"detail": "Conversation thread was not found."}


def test_agent_message_rejects_invalid_thread_id(tmp_path) -> None:
    fake_service = FakeAgentService()

    with create_test_client(tmp_path, fake_service) as client:
        response = client.post(
            "/agent/message",
            json={"message": "Continue", "thread_id": "not-a-uuid"},
        )

    assert response.status_code == 422
    assert fake_service.calls == []


def test_agent_message_rejects_blank_follow_up_without_service_call(tmp_path) -> None:
    fake_service = FakeAgentService()

    with create_test_client(tmp_path, fake_service) as client:
        response = client.post(
            "/agent/message",
            json={"message": "   ", "thread_id": THREAD_ID},
        )

    assert response.status_code == 422
    assert fake_service.calls == []


def test_agent_message_preserves_safe_provider_failure(tmp_path) -> None:
    class FailingAgentService(FakeAgentService):
        def respond(
            self,
            user_message: str,
            thread_id: str | None = None,
        ) -> AgentTurnResult:
            del user_message, thread_id
            raise AgentExecutionError("The AI provider request failed.")

    with create_test_client(tmp_path, FailingAgentService()) as client:
        response = client.post("/agent/message", json={"message": "Hello"})

    assert response.status_code == 502
    assert response.json() == {"detail": "The AI provider request failed."}
