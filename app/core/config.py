"""Environment-based application configuration."""

from functools import lru_cache
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.agent.model_registry import DEFAULT_MODEL_PROFILE, resolve_model_profile


class Settings(BaseSettings):
    """Validated settings loaded from environment variables or `.env`."""

    app_name: str = "AI Voice Appointment System"
    app_env: str = "development"
    log_level: str = "INFO"
    log_file: Path = Path("logs/app.log")
    demo_organisation_slug: str = "techorin-demo"
    demo_business_timezone: str = "Asia/Colombo"
    # Optional demo phone region (ISO country code) for tenant-specific validation.
    # When set to 'LK' the booking flow will accept Sri Lanka local numbers like
    # 0771234567 and normalize them to +94771234567 for the demo tenant.
    demo_phone_region: str | None = "LK"
    # Demo-safety escape hatch: when False, the browser Web Call assistant
    # keeps listening while it speaks but never uses playback-phase input
    # to interrupt or commit a turn (half-duplex). Existing guarded
    # provisional/confirmed barge-in stays the default (True).
    # Defaults to half-duplex (False) for CEO-demo stability: guarded
    # full-duplex barge-in exists and is fully implemented, but has not
    # separately passed a dedicated human acceptance test free of the
    # known real-model STT variance seen in bounded integration runs.
    # Flip to True only after such a verified pass.
    voice_barge_in_enabled: bool = False
    catalog_result_limit: int = Field(default=10, ge=1, le=50)
    reminder_lead_time_hours: int = Field(default=24, ge=0, le=24 * 30)
    database_url: SecretStr | None = None
    test_database_url: SecretStr | None = None
    database_echo: bool = False
    checkpoint_backend: Literal["memory", "postgres"] = "memory"
    checkpoint_database_url: SecretStr | None = None
    checkpoint_pool_min_size: int = Field(default=1, ge=1)
    checkpoint_pool_max_size: int = Field(default=5, ge=1)
    checkpoint_setup_on_startup: bool = False
    langgraph_strict_msgpack: bool = True
    ai_provider: Literal["gemini"] = "gemini"
    ai_model_profile: str = DEFAULT_MODEL_PROFILE
    google_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    stt_primary_provider: Literal["moonshine", "faster_whisper"] = "moonshine"
    stt_fallback_provider: Literal["moonshine", "faster_whisper", "none"] = "faster_whisper"
    tts_primary_provider: Literal["kokoro", "pocket_tts"] = "kokoro"
    tts_fallback_provider: Literal["kokoro", "pocket_tts", "none"] = "pocket_tts"
    moonshine_model: str = "moonshine/base"
    kokoro_voice: str = "af_heart"
    voice_partial_transcripts_enabled: bool = True
    webrtc_ice_urls: str = ""
    webrtc_turn_username: str | None = None
    webrtc_turn_password: SecretStr | None = None
    public_base_url: str | None = None
    twilio_account_sid: str | None = None
    twilio_auth_token: SecretStr | None = None
    twilio_phone_number: str | None = None
    twilio_validate_signatures: bool = True
    notification_from_email: str | None = None
    smtp_host: str | None = None
    smtp_port: int = Field(default=587, ge=1, le=65535)
    smtp_username: str | None = None
    smtp_password: SecretStr | None = None
    smtp_use_tls: bool = True
    google_calendar_enabled: bool = False
    google_calendar_id: str = "primary"
    google_calendar_credentials_file: Path | None = None
    google_calendar_scopes: str = "https://www.googleapis.com/auth/calendar.events"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @model_validator(mode="after")
    def checkpoint_pool_bounds_are_valid(self) -> "Settings":
        """Reject an invalid pool range before any connection is opened."""

        if self.checkpoint_pool_max_size < self.checkpoint_pool_min_size:
            raise ValueError(
                "CHECKPOINT_POOL_MAX_SIZE must be greater than or equal to "
                "CHECKPOINT_POOL_MIN_SIZE."
            )
        try:
            ZoneInfo(self.demo_business_timezone)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(
                "DEMO_BUSINESS_TIMEZONE must be a valid IANA timezone."
            ) from exc
        profile = resolve_model_profile(self.ai_model_profile)
        if profile.provider != self.ai_provider:
            raise ValueError(
                "AI_MODEL_PROFILE provider must match AI_PROVIDER. "
                f"Profile '{profile.key}' uses provider '{profile.provider}'."
            )
        return self


@lru_cache
def get_settings() -> Settings:
    """Return one settings instance for the application process."""

    return Settings()
