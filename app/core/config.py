"""Environment-based application configuration."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validated settings loaded from environment variables or `.env`."""

    app_name: str = "AI Voice Appointment System"
    app_env: str = "development"
    log_level: str = "INFO"
    log_file: Path = Path("logs/app.log")
    database_url: SecretStr | None = None
    test_database_url: SecretStr | None = None
    database_echo: bool = False
    ai_provider: Literal["gemini"] = "gemini"
    google_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return one settings instance for the application process."""

    return Settings()
