"""Tests for the public health endpoint."""

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


class NoopRuntime:
    """Avoid model and checkpoint network dependencies in health tests."""

    service = object()

    def close(self) -> None:
        pass


def create_test_app(settings: Settings):
    """Create an app with an injected no-op agent runtime."""

    return create_app(settings, runtime_factory=lambda _: NoopRuntime())


def test_health_returns_service_status(tmp_path) -> None:
    settings = Settings(
        app_name="Test Appointment Service",
        app_env="test",
        log_file=tmp_path / "test.log",
        _env_file=None,
    )

    with TestClient(create_test_app(settings)) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "Test Appointment Service",
        "environment": "test",
    }


def test_unknown_route_returns_not_found(tmp_path) -> None:
    settings = Settings(log_file=tmp_path / "test.log", _env_file=None)

    with TestClient(create_test_app(settings)) as client:
        response = client.get("/not-a-route")

    assert response.status_code == 404
