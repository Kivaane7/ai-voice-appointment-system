"""Conversation-aware agent orchestration and persistence."""

import logging
from dataclasses import dataclass
from typing import Protocol
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent.graph import HistoryMessage
from app.db.models import AIConversation, AIEvent, AIMessage

logger = logging.getLogger(__name__)


class AgentGraph(Protocol):
    """Minimum compiled graph behavior required by the service."""

    def invoke(self, input: object) -> dict[str, object]:
        """Execute one graph turn."""


class AgentExecutionError(RuntimeError):
    """Raised after a failed model execution has been recorded safely."""


class ConversationNotFoundError(RuntimeError):
    """Raised when a supplied thread ID has no matching conversation."""


@dataclass(frozen=True)
class AgentTurnResult:
    """Public result of one completed agent turn."""

    conversation_id: int
    thread_id: str
    response: str
    provider: str
    model: str


class ConversationAgentService:
    """Create or continue one conversation and save each completed turn."""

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

    def _resolve_conversation(self, thread_id: str | None) -> AIConversation:
        """Create a conversation or load the one identified by a thread ID."""

        if thread_id is None:
            conversation = AIConversation(
                thread_id=str(uuid4()),
                status="active",
            )
            self._session.add(conversation)
            self._session.flush()
            return conversation

        conversation = self._session.scalar(
            select(AIConversation).where(AIConversation.thread_id == thread_id)
        )
        if conversation is None:
            raise ConversationNotFoundError("Conversation thread was not found.")
        return conversation

    def _load_history(self, conversation_id: int) -> list[HistoryMessage]:
        """Load persisted user and assistant messages in stable insertion order."""

        messages = self._session.scalars(
            select(AIMessage)
            .where(
                AIMessage.conversation_id == conversation_id,
                AIMessage.role.in_(("user", "assistant")),
            )
            .order_by(AIMessage.id)
        ).all()
        return [
            HistoryMessage(role=message.role, content=message.content)
            for message in messages
            if message.role in {"user", "assistant"}
        ]

    def respond(
        self,
        user_message: str,
        thread_id: str | None = None,
    ) -> AgentTurnResult:
        """Execute one model call while creating or continuing a conversation."""

        conversation = self._resolve_conversation(thread_id)
        history = self._load_history(conversation.id)
        include_introduction = not any(
            message["role"] == "assistant" for message in history
        )
        conversation.status = "active"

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
            node_name="respond_with_history",
            model_name=self._model_name,
            status="pending",
        )
        self._session.add(event)

        logger.info(
            "agent_turn_started thread_id=%s provider=%s model=%s",
            conversation.thread_id,
            self._provider,
            self._model_name,
        )

        try:
            graph_output = self._graph.invoke(
                {
                    "history": history,
                    "user_message": user_message,
                    "include_introduction": include_introduction,
                }
            )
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
                conversation.thread_id,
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
            thread_id=conversation.thread_id,
            response=response,
            provider=self._provider,
            model=self._model_name,
        )
