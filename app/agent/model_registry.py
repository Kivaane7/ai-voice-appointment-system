"""Central registry for supported appointment-agent model profiles."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping


class ModelProfileError(ValueError):
    """Raised when a configured model profile is not registered."""


@dataclass(frozen=True)
class ModelProfile:
    """A selectable LLM profile without credentials or business logic."""

    key: str
    provider: str
    model_id: str
    label: str


MODEL_1 = "model_1"
DEFAULT_MODEL_PROFILE = MODEL_1

_MODEL_PROFILES: dict[str, ModelProfile] = {
    MODEL_1: ModelProfile(
        key=MODEL_1,
        provider="gemini",
        model_id="gemini-3.5-flash-lite",
        label="Fast / current default",
    ),
    "model_2": ModelProfile(
        key="model_2",
        provider="gemini",
        model_id="gemini-3.5-flash",
        label="Stronger comparison",
    ),
    "model_3": ModelProfile(
        key="model_3",
        provider="gemini",
        model_id="gemini-3.6-flash",
        label="Latest balanced comparison",
    ),
    "model_4": ModelProfile(
        key="model_4",
        provider="gemini",
        model_id="gemini-3.7-flash",
        label="Optional temporary candidate - not the default; see docs/model_reply_evaluation.md for known empty-content/latency risk",
    ),
}

MODEL_PROFILES: Mapping[str, ModelProfile] = MappingProxyType(_MODEL_PROFILES)


def resolve_model_profile(profile_key: str | None) -> ModelProfile:
    """Return the configured model profile or fail with a clear safe error."""

    key = (profile_key or DEFAULT_MODEL_PROFILE).strip()
    try:
        return MODEL_PROFILES[key]
    except KeyError as exc:
        available = ", ".join(sorted(MODEL_PROFILES))
        raise ModelProfileError(
            f"Unknown AI_MODEL_PROFILE '{key}'. Available profiles: {available}."
        ) from exc
