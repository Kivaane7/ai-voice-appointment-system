"""Checkpoint resource construction independent of application persistence."""

from collections.abc import Callable
from dataclasses import dataclass, field

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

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
    """Return a protected checkpoint URL without including it in errors."""

    protected_url = settings.checkpoint_database_url or settings.database_url
    if protected_url is None:
        raise CheckpointConfigurationError(
            "A checkpoint database URL is required for the postgres backend."
        )
    return protected_url.get_secret_value()


def create_checkpoint_resource(settings: Settings) -> CheckpointResource:
    """Create the selected saver without running checkpoint database setup."""

    serializer = _serializer(settings)
    if settings.checkpoint_backend == "memory":
        return CheckpointResource(InMemorySaver(serde=serializer))

    if settings.checkpoint_setup_on_startup:
        raise CheckpointConfigurationError(
            "Automatic checkpoint setup is not available in Phase 6A."
        )

    pool: ConnectionPool | None = None
    try:
        pool = ConnectionPool(
            conninfo=_checkpoint_database_url(settings),
            min_size=settings.checkpoint_pool_min_size,
            max_size=settings.checkpoint_pool_max_size,
            open=False,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
            },
        )
        pool.open(wait=True)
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
