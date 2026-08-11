"""Tests for the Phase 6A application-lifetime agent runtime seam."""

from types import SimpleNamespace

from fastapi import HTTPException
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
import pytest

from app.agent.checkpoint import CheckpointResource
from app.agent.runtime import create_agent_runtime
from app.api.routes.agent import get_conversation_agent_service
from app.core.config import Settings
from app.main import create_app


class CloseRecordingRuntime:
    """Minimal shared runtime with observable shutdown behavior."""

    service = object()

    def __init__(self) -> None:
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1


def test_application_creates_runtime_once_and_closes_it_once(tmp_path) -> None:
    runtime = CloseRecordingRuntime()
    factory_calls = 0

    def runtime_factory(settings: Settings):
        nonlocal factory_calls
        del settings
        factory_calls += 1
        return runtime

    application = create_app(
        Settings(log_file=tmp_path / "lifecycle.log", _env_file=None),
        runtime_factory=runtime_factory,
    )

    with TestClient(application) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/health").status_code == 200
        assert factory_calls == 1
        assert application.state.agent_runtime is runtime

    assert runtime.close_calls == 1
    assert application.state.agent_runtime is None


def test_partial_runtime_startup_closes_checkpoint_resource(tmp_path) -> None:
    close_calls = 0

    def close_resource() -> None:
        nonlocal close_calls
        close_calls += 1

    resource = CheckpointResource(InMemorySaver(), close_resource)

    def failing_model_factory(settings: Settings):
        del settings
        raise RuntimeError("model construction failed")

    with pytest.raises(RuntimeError, match="model construction failed"):
        create_agent_runtime(
            Settings(log_file=tmp_path / "partial.log", _env_file=None),
            checkpoint_factory=lambda _: resource,
            model_factory=failing_model_factory,
        )

    assert close_calls == 1


def test_checkpoint_resource_close_is_idempotent() -> None:
    close_calls = 0

    def close_resource() -> None:
        nonlocal close_calls
        close_calls += 1

    resource = CheckpointResource(InMemorySaver(), close_resource)
    resource.close()
    resource.close()

    assert close_calls == 1


def test_missing_runtime_returns_controlled_unavailable_error() -> None:
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(agent_runtime=None))
    )

    with pytest.raises(HTTPException) as exc_info:
        get_conversation_agent_service(request)

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == "Agent runtime is unavailable."


def test_runtime_failure_log_does_not_expose_checkpoint_secret(
    tmp_path,
    caplog,
) -> None:
    secret = "never-print-this-checkpoint-password"
    settings = Settings(
        log_file=tmp_path / "secret.log",
        checkpoint_database_url=(
            f"postgresql://checkpoint_user:{secret}@localhost/checkpoints"
        ),
        _env_file=None,
    )

    def failing_runtime_factory(settings: Settings):
        del settings
        raise RuntimeError("safe startup failure")

    application = create_app(settings, runtime_factory=failing_runtime_factory)
    with pytest.raises(RuntimeError, match="safe startup failure"):
        with TestClient(application):
            pass

    assert secret not in caplog.text
