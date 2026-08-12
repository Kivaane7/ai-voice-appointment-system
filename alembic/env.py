"""Alembic environment bound to application settings and model metadata."""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool

from app.core.config import get_settings
from app.db.base import Base
from app.db.models import (
    AIConversation,
    AIEvent,
    AIMessage,
    Appointment,
    AppointmentHold,
    AppointmentReminder,
    AppointmentStatusHistory,
    AvailabilityRule,
    BlockedPeriod,
    Customer,
    Location,
    Organisation,
    Service,
    Staff,
    StaffService,
    User,
)
from app.db.session import require_database_url

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def get_database_url() -> str:
    """Use an injected test URL or the protected application setting."""

    injected_url = config.attributes.get("database_url")
    if injected_url is not None:
        return str(injected_url)
    return require_database_url(get_settings())


def run_migrations_offline() -> None:
    """Render migration SQL without opening a database connection."""

    context.configure(
        url=get_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations against the configured PostgreSQL database."""

    connectable = create_engine(
        get_database_url(),
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
