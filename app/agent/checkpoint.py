"""Checkpoint resource construction independent of application persistence."""

from collections.abc import Callable
from dataclasses import dataclass, field

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from sqlalchemy.engine import make_url

from app.core.config import Settings


class CheckpointConfigurationError(RuntimeError):
    """Raised when checkpoint resources cannot be configured safely."""


@dataclass
class CheckpointResource:
    """One checkpointer and its optional application-lifetime cleanup."""

    checkpointer: BaseCheckpointSaver
    _close_callback: Callable[[], None] | None = None
    _closed: bool = field(default=False, init=False)

    def close(self) -> None:
        """Close the underlying resource at most once."""

        if self._closed:
            return
        self._closed = True
        if self._close_callback is not None:
            self._close_callback()


def _serializer(settings: Settings) -> JsonPlusSerializer:
    """Create an explicitly strict or permissive checkpoint serializer."""

    return JsonPlusSerializer(
        allowed_msgpack_modules=(
            None if settings.langgraph_strict_msgpack else True
        )
    )


def _checkpoint_database_url(settings: Settings) -> str:
    """Return a Psycopg-compatible checkpoint URL without exposing it."""

    protected_url = settings.checkpoint_database_url or settings.database_url
    if protected_url is None:
        raise CheckpointConfigurationError(
            "A checkpoint database URL is required for the postgres backend."
        )
    return _postgres_connection_url(protected_url.get_secret_value())[0]


def _postgres_connection_url(database_url: str) -> tuple[str, str]:
    """Return a Psycopg URL and database name from a protected setting."""

    try:
        parsed_url = make_url(database_url)
    except Exception as exc:
        raise CheckpointConfigurationError(
            "The checkpoint database URL is invalid."
        ) from exc

    if parsed_url.drivername not in {"postgresql", "postgresql+psycopg"}:
        raise CheckpointConfigurationError(
            "The checkpoint database URL must use PostgreSQL."
        )

    database_name = parsed_url.database or ""
    if not database_name:
        raise CheckpointConfigurationError(
            "The checkpoint database URL must include a database name."
        )

    psycopg_url = parsed_url.set(drivername="postgresql").render_as_string(
        hide_password=False
    )
    return psycopg_url, database_name


def _test_checkpoint_database_url(settings: Settings) -> str:
    """Require an explicit checkpoint URL for a dedicated test database."""

    protected_url = settings.checkpoint_database_url
    if protected_url is None:
        raise CheckpointConfigurationError(
            "A dedicated test checkpoint database URL is required."
        )

    database_url, database_name = _postgres_connection_url(
        protected_url.get_secret_value()
    )
    if not database_name.endswith("_test"):
        raise CheckpointConfigurationError(
            "Checkpoint setup is allowed only for a database ending in _test."
        )
    return database_url


def _open_postgres_pool(
    database_url: str,
    settings: Settings,
) -> ConnectionPool:
    """Open the dedicated synchronous pool required by PostgresSaver."""

    pool = ConnectionPool(
        conninfo=database_url,
        min_size=settings.checkpoint_pool_min_size,
        max_size=settings.checkpoint_pool_max_size,
        open=False,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
    )
    try:
        pool.open(wait=True)
        return pool
    except Exception:
        pool.close()
        raise


def setup_test_checkpoint_database(settings: Settings) -> None:
    """Create saver-owned tables only in an explicit `_test` database."""

    database_url = _test_checkpoint_database_url(settings)
    pool: ConnectionPool | None = None
    try:
        pool = _open_postgres_pool(database_url, settings)
        PostgresSaver(pool, serde=_serializer(settings)).setup()
    except Exception as exc:
        if isinstance(exc, CheckpointConfigurationError):
            raise
        raise CheckpointConfigurationError(
            "The test checkpoint database setup failed."
        ) from exc
    finally:
        if pool is not None:
            pool.close()


def create_checkpoint_resource(settings: Settings) -> CheckpointResource:
    """Create the selected saver without running checkpoint database setup."""

    serializer = _serializer(settings)
    if settings.checkpoint_backend == "memory":
        return CheckpointResource(InMemorySaver(serde=serializer))

    if settings.checkpoint_setup_on_startup:
        raise CheckpointConfigurationError(
            "Automatic checkpoint setup is disabled; use the controlled "
            "test setup path."
        )

    pool: ConnectionPool | None = None
    try:
        pool = _open_postgres_pool(
            _checkpoint_database_url(settings),
            settings,
        )
        saver = PostgresSaver(pool, serde=serializer)
        return CheckpointResource(saver, pool.close)
    except Exception as exc:
        if pool is not None:
            pool.close()
        if isinstance(exc, CheckpointConfigurationError):
            raise
        raise CheckpointConfigurationError(
            "The checkpoint resource could not be started."
        ) from exc
