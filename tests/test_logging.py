"""Tests for application logging configuration."""

import logging

from app.core.config import Settings
from app.core.logging import configure_logging


def test_configure_logging_writes_to_file(tmp_path) -> None:
    log_file = tmp_path / "nested" / "app.log"
    settings = Settings(log_file=log_file, _env_file=None)

    configure_logging(settings)
    logging.getLogger("tests").info("foundation logging works")

    for handler in logging.getLogger().handlers:
        handler.flush()

    assert log_file.exists()
    assert "foundation logging works" in log_file.read_text(encoding="utf-8")
