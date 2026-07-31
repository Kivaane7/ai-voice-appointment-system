"""Tests for protected Gemini configuration and model construction."""

import pytest

from app.agent import model as model_module
from app.agent.model import AgentConfigurationError, create_chat_model
from app.core.config import Settings


def test_google_api_key_is_required_and_secret() -> None:
    with pytest.raises(AgentConfigurationError, match="GOOGLE_API_KEY is required"):
        create_chat_model(Settings(google_api_key=None, _env_file=None))

    settings = Settings(google_api_key="private-google-key", _env_file=None)
    assert "private-google-key" not in repr(settings)


def test_model_factory_uses_configured_stable_model(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeGeminiModel:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(model_module, "ChatGoogleGenerativeAI", FakeGeminiModel)
    settings = Settings(
        google_api_key="private-google-key",
        gemini_model="gemini-3.5-flash-lite",
        _env_file=None,
    )

    created_model = create_chat_model(settings)

    assert isinstance(created_model, FakeGeminiModel)
    assert captured == {
        "model": "gemini-3.5-flash-lite",
        "api_key": "private-google-key",
        "max_retries": 2,
    }
