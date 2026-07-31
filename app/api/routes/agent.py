"""HTTP endpoint for the one-way, single-turn agent phase."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from app.agent.graph import build_single_turn_graph
from app.agent.model import AgentConfigurationError, create_chat_model
from app.core.config import Settings
from app.db.session import get_db_session
from app.services.agent import AgentExecutionError, SingleTurnAgentService

router = APIRouter(prefix="/agent", tags=["agent"])


class AgentMessageRequest(BaseModel):
    """One independent user message."""

    message: str = Field(min_length=1, max_length=4_000)

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        """Reject whitespace-only requests and store normalized text."""

        normalized = value.strip()
        if not normalized:
            raise ValueError("Message must not be blank.")
        return normalized


class AgentMessageResponse(BaseModel):
    """Result of one completed single-turn agent request."""

    conversation_id: int
    thread_id: str
    response: str
    provider: str
    model: str


def get_single_turn_agent_service(
    request: Request,
    session: Annotated[Session, Depends(get_db_session)],
) -> SingleTurnAgentService:
    """Build request-scoped agent dependencies from protected app settings."""

    settings: Settings = request.app.state.settings
    try:
        model = create_chat_model(settings)
    except AgentConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return SingleTurnAgentService(
        session=session,
        graph=build_single_turn_graph(model),
        provider=settings.ai_provider,
        model_name=settings.gemini_model,
    )


@router.post("/message", response_model=AgentMessageResponse)
def send_agent_message(
    payload: AgentMessageRequest,
    service: Annotated[
        SingleTurnAgentService,
        Depends(get_single_turn_agent_service),
    ],
) -> AgentMessageResponse:
    """Run one independent agent turn; no checkpoint or memory is loaded."""

    try:
        result = service.respond(payload.message)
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
