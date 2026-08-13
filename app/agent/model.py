"""AI provider configuration and model construction."""

from langchain_google_genai import ChatGoogleGenerativeAI

from app.agent.model_registry import ModelProfile, resolve_model_profile
from app.core.config import Settings


class AgentConfigurationError(RuntimeError):
    """Raised when required AI provider configuration is unavailable."""


def require_google_api_key(settings: Settings) -> str:
    """Return the protected Google API key or fail with a safe message."""

    if settings.google_api_key is None:
        raise AgentConfigurationError(
            "GOOGLE_API_KEY is required for the Gemini single-turn agent."
        )
    return settings.google_api_key.get_secret_value()


def get_active_model_profile(settings: Settings) -> ModelProfile:
    """Resolve the configured profile at the LLM/provider boundary."""

    return resolve_model_profile(settings.ai_model_profile)


def create_chat_model(settings: Settings) -> ChatGoogleGenerativeAI:
    """Create the configured Gemini chat model without making a network call."""

    profile = get_active_model_profile(settings)
    return ChatGoogleGenerativeAI(
        model=profile.model_id,
        api_key=require_google_api_key(settings),
        max_retries=2,
    )
