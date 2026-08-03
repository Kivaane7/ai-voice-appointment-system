"""Unit tests for checkpoint resource selection without live PostgreSQL."""

from langgraph.checkpoint.memory import InMemorySaver
import pytest

from app.agent import checkpoint
from app.core.config import Settings


def test_memory_backend_uses_in_memory_saver_without_pool() -> None:
    resource = checkpoint.create_checkpoint_resource(
        Settings(checkpoint_backend="memory", _env_file=None)
    )

    assert isinstance(resource.checkpointer, InMemorySaver)
    resource.close()


def test_postgres_factory_opens_and_closes_pool_without_running_setup(
    monkeypatch,
) -> None:
    events: list[str] = []

    class FakePool:
        def __init__(self, **kwargs) -> None:
            assert "checkpoint-password" in kwargs["conninfo"]
            events.append("created")

        def open(self, *, wait: bool) -> None:
            assert wait is True
            events.append("opened")

        def close(self) -> None:
            events.append("closed")

    class FakeSaver:
        def __init__(self, pool, *, serde) -> None:
            del pool, serde
            events.append("saver")

        def setup(self) -> None:
            events.append("setup")

    monkeypatch.setattr(checkpoint, "ConnectionPool", FakePool)
    monkeypatch.setattr(checkpoint, "PostgresSaver", FakeSaver)

    resource = checkpoint.create_checkpoint_resource(
        Settings(
            checkpoint_backend="postgres",
            checkpoint_database_url=(
                "postgresql://checkpoint_user:checkpoint-password@localhost/db"
            ),
            _env_file=None,
        )
    )
    resource.close()

    assert events == ["created", "opened", "saver", "closed"]


def test_postgres_partial_failure_closes_pool(monkeypatch) -> None:
    close_calls = 0

    class FakePool:
        def __init__(self, **kwargs) -> None:
            del kwargs

        def open(self, *, wait: bool) -> None:
            del wait

        def close(self) -> None:
            nonlocal close_calls
            close_calls += 1

    class FailingSaver:
        def __init__(self, pool, *, serde) -> None:
            del pool, serde
            raise RuntimeError("saver failed")

    monkeypatch.setattr(checkpoint, "ConnectionPool", FakePool)
    monkeypatch.setattr(checkpoint, "PostgresSaver", FailingSaver)

    with pytest.raises(
        checkpoint.CheckpointConfigurationError,
        match="could not be started",
    ):
        checkpoint.create_checkpoint_resource(
            Settings(
                checkpoint_backend="postgres",
                checkpoint_database_url="postgresql://placeholder/test",
                _env_file=None,
            )
        )

    assert close_calls == 1


def test_phase_6a_rejects_automatic_postgres_setup() -> None:
    with pytest.raises(
        checkpoint.CheckpointConfigurationError,
        match="not available in Phase 6A",
    ):
        checkpoint.create_checkpoint_resource(
            Settings(
                checkpoint_backend="postgres",
                checkpoint_database_url="postgresql://placeholder/test",
                checkpoint_setup_on_startup=True,
                _env_file=None,
            )
        )
