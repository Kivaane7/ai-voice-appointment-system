"""Application logging configuration."""

import logging.config
from pathlib import Path

from app.core.config import Settings


def configure_logging(settings: Settings) -> None:
    """Configure consistent console and rotating-file application logs."""

    log_file = Path(settings.log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "standard": {
                    "format": (
                        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
                    )
                }
            },
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "formatter": "standard",
                },
                "file": {
                    "class": "logging.handlers.RotatingFileHandler",
                    "formatter": "standard",
                    "filename": str(log_file),
                    "maxBytes": 5_242_880,
                    "backupCount": 3,
                    "encoding": "utf-8",
                },
            },
            "root": {
                "level": settings.log_level.upper(),
                "handlers": ["console", "file"],
            },
        }
    )
