"""Tests for protected Gemini configuration and model construction."""

import pytest

from app.agent import model as model_module
from app.agent.model import AgentConfigurationError, create_chat_model
from app.agent.model_registry import MODEL_PROFILES, resolve_model_profile
from app.core.config import Settings
from scripts.evaluate_model_replies import SCENARIOS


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
        ai_model_profile="model_1",
        _env_file=None,
    )

    created_model = create_chat_model(settings)

    assert isinstance(created_model, FakeGeminiModel)
    assert captured == {
        "model": "gemini-3.5-flash-lite",
        "api_key": "private-google-key",
        "max_retries": 2,
    }


def test_model_registry_resolves_all_tl_comparison_profiles() -> None:
    assert resolve_model_profile("model_1").model_id == "gemini-3.5-flash-lite"
    assert resolve_model_profile("model_2").model_id == "gemini-3.5-flash"
    assert resolve_model_profile("model_3").model_id == "gemini-3.6-flash"
    assert resolve_model_profile("model_4").model_id == "gemini-3.7-flash"


def test_default_model_profile_remains_model_1() -> None:
    settings = Settings(_env_file=None)

    assert settings.ai_model_profile == "model_1"
    assert resolve_model_profile(settings.ai_model_profile).model_id == (
        "gemini-3.5-flash-lite"
    )


def test_gemini_3_7_flash_profile_is_optional_not_default() -> None:
    """model_4 (gemini-3.7-flash) is a selectable profile but never the default."""

    assert "model_4" in MODEL_PROFILES
    assert resolve_model_profile("model_4").model_id == "gemini-3.7-flash"
    assert Settings(_env_file=None).ai_model_profile != "model_4"


def test_invalid_model_profile_is_rejected_clearly() -> None:
    with pytest.raises(ValueError, match="Unknown AI_MODEL_PROFILE 'model_999'"):
        Settings(ai_model_profile="model_999", _env_file=None)


def test_model_registry_does_not_store_api_keys() -> None:
    registry_text = repr(MODEL_PROFILES)

    assert "api_key" not in registry_text
    assert "GOOGLE_API_KEY" not in registry_text
    assert "private-google-key" not in registry_text


def test_model_factory_uses_selected_profile(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeGeminiModel:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(model_module, "ChatGoogleGenerativeAI", FakeGeminiModel)
    settings = Settings(
        google_api_key="private-google-key",
        ai_model_profile="model_3",
        _env_file=None,
    )

    create_chat_model(settings)

    assert captured["model"] == "gemini-3.6-flash"
    assert captured["api_key"] == "private-google-key"


def test_gemini_3_5_flash_profile_is_already_registered_and_selectable(monkeypatch) -> None:
    """gemini-3.5-flash is already represented as model_2 - no new profile is
    needed for the flash-lite vs flash comparison. This proves it resolves,
    is explicitly selectable through create_chat_model, and does not disturb
    model_1 (default) or model_4 (gemini-3.7-flash)."""

    assert resolve_model_profile("model_2").model_id == "gemini-3.5-flash"
    assert resolve_model_profile("model_1").model_id == "gemini-3.5-flash-lite"
    assert resolve_model_profile("model_4").model_id == "gemini-3.7-flash"
    assert Settings(_env_file=None).ai_model_profile == "model_1"

    captured: dict[str, object] = {}

    class FakeGeminiModel:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(model_module, "ChatGoogleGenerativeAI", FakeGeminiModel)
    settings = Settings(
        google_api_key="private-google-key",
        ai_model_profile="model_2",
        _env_file=None,
    )

    create_chat_model(settings)

    assert captured["model"] == "gemini-3.5-flash"
    assert captured["api_key"] == "private-google-key"


def test_evaluation_harness_uses_fixed_small_scenario_set() -> None:
    assert len(SCENARIOS) == 6
    assert [scenario.name for scenario in SCENARIOS] == [
        "Greeting / naturalness",
        "Service discovery",
        "Natural booking",
        "Interruption",
        "Ambiguous request",
        "Correction / context",
    ]
