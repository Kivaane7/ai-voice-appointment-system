"""Single-turn agent orchestration and persistence."""

import logging
from dataclasses import dataclass
from typing import Protocol
from uuid import uuid4

from sqlalchemy.orm import Session

from app.db.models import AIConversation, AIEvent, AIMessage

logger = logging.getLogger(__name__)


class AgentGraph(Protocol):
    """Minimum compiled graph behavior required by the service."""

    def invoke(self, input: object) -> dict[str, object]:
        """Execute one graph turn."""


class AgentExecutionError(RuntimeError):
    """Raised after a failed model execution has been recorded safely."""


@dataclass(frozen=True)
class AgentTurnResult:
    """Public result of one completed agent turn."""

    conversation_id: int
    thread_id: str
    response: str
    provider: str
    model: str


class SingleTurnAgentService:
    """Run one isolated agent turn and save its audit records."""

    def __init__(
        self,
        *,
        session: Session,
        graph: AgentGraph,
        provider: str,
        model_name: str,
    ) -> None:
        self._session = session
        self._graph = graph
        self._provider = provider
        self._model_name = model_name

    def respond(self, user_message: str) -> AgentTurnResult:
        """Execute one model call and persist the complete single-turn record."""

        thread_id = str(uuid4())
        conversation = AIConversation(thread_id=thread_id, status="active")
        self._session.add(conversation)
        self._session.flush()

        self._session.add(
            AIMessage(
                conversation_id=conversation.id,
                role="user",
                content=user_message,
            )
        )
        event = AIEvent(
            conversation_id=conversation.id,
            event_type="model_call",
            node_name="introduce_and_respond",
            model_name=self._model_name,
            status="pending",
        )
        self._session.add(event)

        logger.info(
            "agent_turn_started thread_id=%s provider=%s model=%s",
            thread_id,
            self._provider,
            self._model_name,
        )

        try:
            graph_output = self._graph.invoke({"user_message": user_message})
            response = str(graph_output.get("response", "")).strip()
            if not response:
                raise AgentExecutionError("The agent graph returned no response.")
        except Exception as exc:
            conversation.status = "failed"
            event.status = "failed"
            event.error_message = f"Agent execution failed: {type(exc).__name__}"
            self._session.commit()
            logger.error(
                "agent_turn_failed thread_id=%s provider=%s model=%s error_type=%s",
                thread_id,
                self._provider,
                self._model_name,
                type(exc).__name__,
            )
            raise AgentExecutionError("The AI provider request failed.") from exc

        self._session.add(
            AIMessage(
                conversation_id=conversation.id,
                role="assistant",
                content=response,
            )
        )
        conversation.status = "completed"
        event.status = "succeeded"
        self._session.commit()

        logger.info(
            "agent_turn_completed thread_id=%s conversation_id=%s",
            thread_id,
            conversation.id,
        )
        return AgentTurnResult(
            conversation_id=conversation.id,
            thread_id=thread_id,
            response=response,
            provider=self._provider,
            model=self._model_name,
        )
