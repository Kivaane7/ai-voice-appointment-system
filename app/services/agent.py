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

    def invoke(
        self,
        input: object,
        config: object | None = None,
    ) -> dict[str, object]:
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
        graph: AgentGraph,
        provider: str,
        model_name: str,
    ) -> None:
        self._graph = graph
        self._provider = provider
        self._model_name = model_name

    @staticmethod
    def _resolve_conversation(
        session: Session,
        thread_id: str | None,
    ) -> AIConversation:
        """Create a conversation or load the one identified by a thread ID."""

        if thread_id is None:
            conversation = AIConversation(
                thread_id=str(uuid4()),
                status="active",
            )
            session.add(conversation)
            session.flush()
            return conversation

        conversation = session.scalar(
            select(AIConversation).where(AIConversation.thread_id == thread_id)
        )
        if conversation is None:
            raise ConversationNotFoundError("Conversation thread was not found.")
        return conversation

    @staticmethod
    def _load_history(
        session: Session,
        conversation_id: int,
    ) -> list[HistoryMessage]:
        """Load persisted user and assistant messages in stable insertion order."""

        messages = session.scalars(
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
        session: Session,
        thread_id: str | None = None,
    ) -> AgentTurnResult:
        """Execute one model call while creating or continuing a conversation."""

        conversation = self._resolve_conversation(session, thread_id)
        history = self._load_history(session, conversation.id)
        include_introduction = not any(
            message["role"] == "assistant" for message in history
        )
        conversation.status = "active"

        session.add(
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
        session.add(event)

        logger.info(
            "agent_turn_started thread_id=%s provider=%s model=%s",
            conversation.thread_id,
            self._provider,
            self._model_name,
        )

        try:
            graph_input: dict[str, object] = {
                "history": history,
                "user_message": user_message,
                "include_introduction": include_introduction,
            }
            if getattr(self._graph, "_receptionist_tools_enabled", False):
                graph_input.update(
                    {
                        "working_messages": [],
                        "pending_tool_calls": [],
                        "tool_rounds": 0,
                        "tool_events": [],
                    }
                )
            graph_output = self._graph.invoke(
                graph_input,
                config={
                    "configurable": {
                        "thread_id": str(conversation.thread_id),
                    }
                },
            )
            response = str(graph_output.get("response", "")).strip()
            if not response:
                raise AgentExecutionError("The agent graph returned no response.")
        except Exception as exc:
            conversation.status = "failed"
            event.status = "failed"
            event.error_message = f"Agent execution failed: {type(exc).__name__}"
            session.commit()
            logger.error(
                "agent_turn_failed thread_id=%s provider=%s model=%s error_type=%s",
                conversation.thread_id,
                self._provider,
                self._model_name,
                type(exc).__name__,
            )
            raise AgentExecutionError("The AI provider request failed.") from exc

        session.add(
            AIMessage(
                conversation_id=conversation.id,
                role="assistant",
                content=response,
            )
        )
        tool_events = graph_output.get("tool_events", [])
        if isinstance(tool_events, list):
            for tool_event in tool_events:
                if not isinstance(tool_event, dict):
                    continue
                tool_name = str(tool_event.get("tool_name", "unknown"))[:128]
                result_status = str(
                    tool_event.get("result_status", "unknown")
                )[:64]
                audit_status = (
                    "failed"
                    if tool_event.get("status") == "failed"
                    else "succeeded"
                )
                session.add(
                    AIEvent(
                        conversation_id=conversation.id,
                        event_type=f"tool_{result_status}"[:64],
                        node_name=tool_name,
                        model_name=None,
                        status=audit_status,
                        error_message=(
                            "The read-only tool could not complete."
                            if audit_status == "failed"
                            else None
                        ),
                    )
                )
        conversation.status = "completed"
        event.status = "succeeded"
        session.commit()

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
