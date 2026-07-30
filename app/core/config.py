"""Environment-based application configuration."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validated settings loaded from environment variables or `.env`."""

    app_name: str = "AI Voice Appointment System"
    app_env: str = "development"
    log_level: str = "INFO"
    log_file: Path = Path("logs/app.log")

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
