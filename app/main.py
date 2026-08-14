"""FastAPI application entry point."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Protocol

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes.agent import router as agent_router
from app.api.routes.catalog import router as catalog_router
from app.api.routes.control import router as control_router
from app.api.routes.health import router as health_router
from app.api.routes.telephony import router as telephony_router
from app.api.routes.voice import router as voice_router
from app.agent.runtime import AgentRuntime, create_agent_runtime
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging

logger = logging.getLogger(__name__)


class RuntimeFactory(Protocol):
    """Build one closeable application-lifetime agent runtime."""

    def __call__(self, settings: Settings) -> AgentRuntime:
        """Create the runtime."""


def create_app(
    settings: Settings | None = None,
    *,
    runtime_factory: RuntimeFactory = create_agent_runtime,
) -> FastAPI:
    """Create and configure the FastAPI application."""

    app_settings = settings or get_settings()
    configure_logging(app_settings)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        logger.info("Starting %s", app_settings.app_name)
        runtime: AgentRuntime | None = None
        try:
            runtime = runtime_factory(app_settings)
            application.state.agent_runtime = runtime
            yield
        except Exception as exc:
            logger.error(
                "Agent runtime lifecycle failed error_type=%s",
                type(exc).__name__,
            )
            raise
        finally:
            peer_connections = getattr(application.state, "webrtc_peer_connections", set())
            for peer in list(peer_connections):
                await peer.close()
            peer_connections.clear()
            application.state.agent_runtime = None
            if runtime is not None:
                runtime.close()
            logger.info("Stopping %s", app_settings.app_name)

    application = FastAPI(
        title=app_settings.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.settings = app_settings
    application.state.agent_runtime = None
    application.include_router(agent_router)
    application.include_router(catalog_router)
    application.include_router(control_router)
    application.include_router(health_router)
    application.include_router(telephony_router)
    application.include_router(voice_router)

    demo_static_dir = Path(__file__).resolve().parent.parent / "static" / "demo"
    if demo_static_dir.exists():
        application.mount(
            "/demo",
            StaticFiles(directory=demo_static_dir, html=True),
            name="demo",
        )

    control_static_dir = Path(__file__).resolve().parent.parent / "static" / "control"
    if control_static_dir.exists():
        application.mount(
            "/control",
            StaticFiles(directory=control_static_dir, html=True),
            name="control",
        )

    return application


app = create_app()
