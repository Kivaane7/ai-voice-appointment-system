"""HTTP endpoint for creating or continuing an agent conversation."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from app.agent.graph import build_conversation_graph
from app.agent.model import AgentConfigurationError, create_chat_model
from app.core.config import Settings
from app.db.session import get_db_session
from app.services.agent import (
    AgentExecutionError,
    ConversationAgentService,
    ConversationNotFoundError,
)

router = APIRouter(prefix="/agent", tags=["agent"])


class AgentMessageRequest(BaseModel):
    """One user message with an optional existing conversation thread."""

    message: str = Field(min_length=1, max_length=4_000)
    thread_id: UUID | None = None

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        """Reject whitespace-only requests and store normalized text."""

        normalized = value.strip()
        if not normalized:
            raise ValueError("Message must not be blank.")
        return normalized


class AgentMessageResponse(BaseModel):
    """Result of one completed conversation turn."""

    conversation_id: int
    thread_id: str
    response: str
    provider: str
    model: str


def get_conversation_agent_service(
    request: Request,
    session: Annotated[Session, Depends(get_db_session)],
) -> ConversationAgentService:
    """Build request-scoped agent dependencies from protected app settings."""

    settings: Settings = request.app.state.settings
    try:
        model = create_chat_model(settings)
    except AgentConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return ConversationAgentService(
        session=session,
        graph=build_conversation_graph(model),
        provider=settings.ai_provider,
        model_name=settings.gemini_model,
    )


@router.post("/message", response_model=AgentMessageResponse)
def send_agent_message(
    payload: AgentMessageRequest,
    service: Annotated[
        ConversationAgentService,
        Depends(get_conversation_agent_service),
    ],
) -> AgentMessageResponse:
    """Create or continue one conversation using application-stored history."""

    try:
        result = service.respond(
            payload.message,
            thread_id=str(payload.thread_id) if payload.thread_id else None,
        )
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation thread was not found.",
        ) from exc
    except AgentExecutionError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The AI provider request failed.",
        ) from exc

    return AgentMessageResponse(
        conversation_id=result.conversation_id,
        thread_id=result.thread_id,
        response=result.response,
        provider=result.provider,
        model=result.model,
    )
