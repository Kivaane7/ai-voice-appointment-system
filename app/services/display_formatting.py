"""Customer-facing date and time formatting helpers."""

from datetime import date, datetime
from zoneinfo import ZoneInfo


def friendly_date(value: date | datetime, *, timezone_name: str | None = None) -> str:
    """Format a date for concise customer-facing appointment messages."""

    if isinstance(value, datetime):
        if timezone_name is not None:
            value = value.astimezone(ZoneInfo(timezone_name))
        selected_date = value.date()
    else:
        selected_date = value
    return selected_date.strftime("%A, %d %B %Y").replace(" 0", " ")


def friendly_time(value: datetime, *, timezone_name: str | None = None) -> str:
    """Format one appointment time in 12-hour customer-facing style."""

    if timezone_name is not None:
        value = value.astimezone(ZoneInfo(timezone_name))
    return value.strftime("%I:%M %p").lstrip("0")


def friendly_time_range(
    start: datetime,
    end: datetime,
    *,
    timezone_name: str | None = None,
) -> str:
    """Format an appointment time range in customer-facing style."""

    return (
        f"{friendly_time(start, timezone_name=timezone_name)} - "
        f"{friendly_time(end, timezone_name=timezone_name)}"
    )
