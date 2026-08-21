"""Application-lifetime agent runtime construction."""

from collections.abc import Callable
from dataclasses import dataclass

from app.agent.checkpoint import (
    CheckpointResource,
    create_checkpoint_resource,
)
from app.agent.graph import ChatModel, build_conversation_graph
from app.agent.model import create_chat_model, get_active_model_profile
from app.agent.tools import create_readonly_receptionist_tools
from app.core.config import Settings
from app.db.session import get_session_factory
from app.services.agent import ConversationAgentService
from app.services.booking import BookingExecutionService
from app.services.booking_conversation import BookingConversationService
from app.services.cancellation import CancellationExecutionService
from app.services.cancellation_conversation import CancellationConversationService
from app.services.handoff import HumanHandoffService
from app.services.knowledge import KnowledgeService
from app.services.outcomes import ConversationOutcomeService
from app.services.rescheduling import RescheduleExecutionService
from app.services.rescheduling_conversation import RescheduleConversationService
from app.voice.provider_registry import (
    create_legacy_speech_to_text_adapter,
    create_legacy_text_to_speech_adapter,
    create_speech_to_text_adapter,
    create_text_to_speech_adapter,
)
from app.voice.providers import SileroVoiceActivityDetector
from app.voice.session import VoiceSessionService

CheckpointFactory = Callable[[Settings], CheckpointResource]
ModelFactory = Callable[[Settings], ChatModel]


@dataclass
class AgentRuntime:
    """Shared graph service plus the resource that owns its checkpointer."""

    service: ConversationAgentService
    checkpoint_resource: CheckpointResource
    voice_session_service: VoiceSessionService | None = None
    voice_session_service_telephony: VoiceSessionService | None = None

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
        model_profile = get_active_model_profile(settings)
        model = model_factory(settings)
        tools = (
            create_readonly_receptionist_tools(
                session_factory=get_session_factory(),
                organisation_slug=settings.demo_organisation_slug,
                result_limit=settings.catalog_result_limit,
            )
            if callable(getattr(model, "bind_tools", None))
            else []
        )
        graph = build_conversation_graph(
            model,
            checkpoint_resource.checkpointer,
            tools=tools,
            business_timezone=settings.demo_business_timezone,
            booking_executor=BookingExecutionService(get_session_factory()),
            cancellation_executor=CancellationExecutionService(
                get_session_factory()
            ),
            reschedule_executor=RescheduleExecutionService(
                get_session_factory(),
                result_limit=settings.catalog_result_limit,
            ),
        )
        service = ConversationAgentService(
            graph=graph,
            provider=settings.ai_provider,
            model_name=model_profile.model_id,
            booking_conversation=BookingConversationService(
                organisation_slug=settings.demo_organisation_slug,
                business_timezone=settings.demo_business_timezone,
                result_limit=settings.catalog_result_limit,
                demo_phone_region=settings.demo_phone_region,
            ),
            cancellation_conversation=CancellationConversationService(
                organisation_slug=settings.demo_organisation_slug,
            ),
            knowledge_service=KnowledgeService(
                organisation_slug=settings.demo_organisation_slug,
                top_k=settings.catalog_result_limit,
            ),
            handoff_service=HumanHandoffService(
                organisation_slug=settings.demo_organisation_slug,
            ),
            reschedule_conversation=RescheduleConversationService(
                organisation_slug=settings.demo_organisation_slug,
                business_timezone=settings.demo_business_timezone,
                result_limit=settings.catalog_result_limit,
            ),
            outcome_service=ConversationOutcomeService(
                organisation_slug=settings.demo_organisation_slug,
                session_factory=get_session_factory(),
            ),
        )
        # Browser Web Call V2 pipeline: Moonshine STT / Kokoro TTS primary, with the
        # legacy faster-whisper/PocketTTS adapters as configured runtime fallbacks.
        voice_session_service = VoiceSessionService(
            service,
            vad_factory=SileroVoiceActivityDetector,
            speech_to_text=create_speech_to_text_adapter(settings),
            text_to_speech=create_text_to_speech_adapter(settings),
            observability=ConversationOutcomeService(
                organisation_slug=settings.demo_organisation_slug,
                session_factory=get_session_factory(),
            ),
            barge_in_enabled=settings.voice_barge_in_enabled,
        )
        # Twilio/PSTN keeps the original faster-whisper/PocketTTS stack untouched,
        # on its own VoiceSessionService instance so the browser provider upgrade
        # cannot change phone-call audio behaviour.
        voice_session_service_telephony = VoiceSessionService(
            service,
            vad_factory=SileroVoiceActivityDetector,
            speech_to_text=create_legacy_speech_to_text_adapter(),
            text_to_speech=create_legacy_text_to_speech_adapter(),
            observability=ConversationOutcomeService(
                organisation_slug=settings.demo_organisation_slug,
                session_factory=get_session_factory(),
            ),
        )
        return AgentRuntime(
            service=service,
            checkpoint_resource=checkpoint_resource,
            voice_session_service=voice_session_service,
            voice_session_service_telephony=voice_session_service_telephony,
        )
    except Exception:
        checkpoint_resource.close()
        raise
