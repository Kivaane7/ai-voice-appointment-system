"""Application-lifetime agent runtime construction."""

from collections.abc import Callable
from dataclasses import dataclass

from app.agent.checkpoint import (
    CheckpointResource,
    create_checkpoint_resource,
)
from app.agent.graph import ChatModel, build_conversation_graph
from app.agent.model import create_chat_model
from app.core.config import Settings
from app.services.agent import ConversationAgentService

CheckpointFactory = Callable[[Settings], CheckpointResource]
ModelFactory = Callable[[Settings], ChatModel]


@dataclass
class AgentRuntime:
    """Shared graph service plus the resource that owns its checkpointer."""

    service: ConversationAgentService
    checkpoint_resource: CheckpointResource

    def close(self) -> None:
        """Release checkpoint resources safely."""

        self.checkpoint_resource.close()


def create_agent_runtime(
    settings: Settings,
    *,
    checkpoint_factory: CheckpointFactory = create_checkpoint_resource,
    model_factory: ModelFactory = create_chat_model,
) -> AgentRuntime:
    """Create one shared agent runtime and clean up partial failures."""

    checkpoint_resource = checkpoint_factory(settings)
    try:
        model = model_factory(settings)
        graph = build_conversation_graph(
            model,
            checkpoint_resource.checkpointer,
        )
        service = ConversationAgentService(
            graph=graph,
            provider=settings.ai_provider,
            model_name=settings.gemini_model,
        )
        return AgentRuntime(
            service=service,
            checkpoint_resource=checkpoint_resource,
        )
    except Exception:
        checkpoint_resource.close()
        raise
