"""Protected PostgreSQL tests for the read-only receptionist catalog."""

from datetime import date, timedelta
from pathlib import Path

from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, delete, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from app.api.routes.catalog import router as catalog_router
from app.core.config import Settings, get_settings
from app.db.models.appointment import Service
from app.db.models.tenancy import Organisation
from app.db.session import get_db_session
from app.services.catalog import (
    AmbiguousServiceError,
    CatalogService,
    ServiceNotFoundError,
)
from scripts.seed_demo_appointment_data import _next_weekday, seed_demo_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def require_catalog_test_settings() -> tuple[Settings, str]:
    configured = Settings().test_database_url
    if configured is None:
        pytest.skip("TEST_DATABASE_URL is not configured")
    database_url = configured.get_secret_value()
    database_name = make_url(database_url).database or ""
    if not database_name.endswith("_test"):
        pytest.fail("TEST_DATABASE_URL must target a database ending in _test")
    return (
        Settings(
            database_url=database_url,
            test_database_url=database_url,
            demo_organisation_slug="techorin-demo-test",
            demo_business_timezone="Asia/Colombo",
            catalog_result_limit=10,
            _env_file=None,
        ),
        database_url,
    )


def prepare_schema(database_url: str) -> None:
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")


@pytest.mark.integration
def test_seed_is_idempotent_and_catalog_excludes_occupied_periods() -> None:
    settings, database_url = require_catalog_test_settings()
    prepare_schema(database_url)
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    today = date.today()
    target_date = _next_weekday(today)

    try:
        first = seed_demo_data(
            settings=settings,
            session_factory=factory,
            today=today,
        )
        second = seed_demo_data(
            settings=settings,
            session_factory=factory,
            today=today,
        )

        assert first["organisations"] == 1
        assert first["services"] == 3
        assert first["staff"] == 3
        assert all(count == 0 for count in second.values())

        with factory() as session:
            catalog = CatalogService(
                session,
                organisation_slug=settings.demo_organisation_slug,
                result_limit=20,
            )
            services = catalog.list_services()
            fuzzy_service = catalog.resolve_service_for_booking(
                "initial consultancy"
            )
            typo_service = catalog.resolve_service_for_booking(
                "initial consultatnt"
            )
            stt_service = catalog.resolve_service_for_booking(
                "initial cnsultancy"
            )
            staff = catalog.find_staff("Initial Consultation")
            slots = catalog.find_availability(
                service_name="Initial Consultation",
                requested_date=target_date,
                time_of_day="afternoon",
            )

        assert [service.name for service in services] == [
            "Document Review",
            "Follow-up Session",
            "Initial Consultation",
        ]
        assert fuzzy_service.service_name == "Initial Consultation"
        assert typo_service.service_name == "Initial Consultation"
        assert stt_service.service_name == "Initial Consultation"
        with factory() as session:
            catalog = CatalogService(
                session,
                organisation_slug=settings.demo_organisation_slug,
            )
            with pytest.raises(ServiceNotFoundError):
                catalog.resolve_service_for_booking("spaceship repair")

            organisation_id = session.scalar(
                select(Organisation.id).where(
                    Organisation.slug == settings.demo_organisation_slug
                )
            )
            assert organisation_id is not None
            session.add_all(
                [
                    Service(
                        organisation_id=organisation_id,
                        name="Initial Consult Alpha",
                        duration_minutes=30,
                        is_active=True,
                    ),
                    Service(
                        organisation_id=organisation_id,
                        name="Initial Consult Alphi",
                        duration_minutes=30,
                        is_active=True,
                    ),
                    Service(
                        organisation_id=organisation_id,
                        name="Inactive Consultancy",
                        duration_minutes=30,
                        is_active=False,
                    ),
                ]
            )
            session.flush()
            with pytest.raises(AmbiguousServiceError):
                catalog.resolve_service_for_booking("Initial Conslt Alpha")
            with pytest.raises(ServiceNotFoundError):
                catalog.resolve_service_for_booking("Inactive Consultancy")
        assert [member.display_name for member in staff] == [
            "Asha Perera",
            "Nimal Fernando",
        ]
        assert slots
        assert all(slot.starts_at >= target_date.isoformat() for slot in slots)
        assert not any(
            slot.staff_name == "Asha Perera"
            and "T12:" in slot.starts_at
            for slot in slots
        )
        assert not any(
            slot.staff_name == "Nimal Fernando"
            and "T15:" in slot.starts_at
            for slot in slots
        )
    finally:
        with factory.begin() as session:
            organisation_id = session.scalar(
                select(Organisation.id).where(
                    Organisation.slug == settings.demo_organisation_slug
                )
            )
            if organisation_id is not None:
                session.execute(
                    delete(Organisation).where(
                        Organisation.id == organisation_id
                    )
                )
        engine.dispose()


@pytest.mark.integration
def test_catalog_http_endpoints_are_read_only_and_customer_safe() -> None:
    settings, database_url = require_catalog_test_settings()
    prepare_schema(database_url)
    engine = create_engine(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    today = date.today()
    target_date = _next_weekday(today)
    seed_demo_data(
        settings=settings,
        session_factory=factory,
        today=today,
    )

    application = FastAPI()
    application.include_router(catalog_router)

    def test_session():
        with factory() as session:
            yield session

    application.dependency_overrides[get_db_session] = test_session
    application.dependency_overrides[get_settings] = lambda: settings

    try:
        with TestClient(application) as client:
            services = client.get("/catalog/services")
            staff = client.get(
                "/catalog/staff",
                params={"service": "Initial Consultation"},
            )
            availability = client.get(
                "/catalog/availability",
                params={
                    "service": "Initial Consultation",
                    "date": target_date.isoformat(),
                    "time_of_day": "afternoon",
                },
            )
            past = client.get(
                "/catalog/availability",
                params={
                    "service": "Initial Consultation",
                    "date": (today - timedelta(days=1)).isoformat(),
                },
            )
            write_attempt = client.post(
                "/catalog/services",
                json={"name": "Not Allowed"},
            )

        assert services.status_code == 200
        assert all("id" not in item for item in services.json())
        assert staff.status_code == 200
        assert staff.json() == [
            {"display_name": "Asha Perera"},
            {"display_name": "Nimal Fernando"},
        ]
        assert availability.status_code == 200
        assert availability.json()
        assert all("staff_id" not in item for item in availability.json())
        assert past.status_code == 422
        assert write_attempt.status_code == 405
    finally:
        with factory.begin() as session:
            organisation_id = session.scalar(
                select(Organisation.id).where(
                    Organisation.slug == settings.demo_organisation_slug
                )
            )
            if organisation_id is not None:
                session.execute(
                    delete(Organisation).where(
                        Organisation.id == organisation_id
                    )
                )
        engine.dispose()
