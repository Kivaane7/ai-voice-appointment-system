"""PostgreSQL engine and session lifecycle helpers."""

from collections.abc import Generator
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings


def require_database_url(settings: Settings) -> str:
    """Return the configured database URL without exposing it in settings output."""

    if settings.database_url is None:
        raise RuntimeError(
            "DATABASE_URL is required. Copy .env.example to .env and configure "
            "a PostgreSQL connection URL."
        )
    return settings.database_url.get_secret_value()


@lru_cache
def get_engine() -> Engine:
    """Create one pooled PostgreSQL engine for the application process."""

    settings = get_settings()
    return create_engine(
        require_database_url(settings),
        echo=settings.database_echo,
        pool_pre_ping=True,
    )


@lru_cache
def get_session_factory() -> sessionmaker[Session]:
    """Return the application session factory."""

    return sessionmaker(
        bind=get_engine(),
        autoflush=False,
        expire_on_commit=False,
    )


def get_db_session() -> Generator[Session, None, None]:
    """Yield a transaction-capable session for future FastAPI dependencies."""

    with get_session_factory()() as session:
        yield session
