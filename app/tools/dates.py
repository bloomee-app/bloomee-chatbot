"""Date normalisation for tool arguments.

The upstream API requires ``date`` / ``start_date``, but the model frequently omits
them or supplies plain language. Normalising here -- rather than relying on the
prompt -- is what keeps those calls off the 422 path.
"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, timedelta

_ISO = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_OFFSET = re.compile(r"^([+-])\s*(\d{1,4})\s*(d|day|days|w|week|weeks)$", re.IGNORECASE)
_IN_N = re.compile(r"^in\s+(\d{1,4})\s*(d|day|days|w|week|weeks)$", re.IGNORECASE)

_WORD_OFFSETS: dict[str, int] = {
    "today": 0,
    "now": 0,
    "tonight": 0,
    "tomorrow": 1,
    "yesterday": -1,
    "next week": 7,
    "in a week": 7,
    "last week": -7,
    "next month": 30,
    "in a month": 30,
}

_WEEK_UNITS = frozenset({"w", "week", "weeks"})


class DateParseError(ValueError):
    """Raised when a supplied date cannot be interpreted."""


def _apply_unit(amount: int, unit: str) -> int:
    return amount * 7 if unit.lower() in _WEEK_UNITS else amount


def normalise_date(value: str | None, *, now_utc: datetime) -> str:
    """Return a ``YYYY-MM-DD`` string.

    ``None`` or blank resolves to today in UTC, which is what makes the date
    argument safe to omit at the model layer.
    """
    today = now_utc.astimezone(UTC).date()
    if value is None:
        return today.isoformat()

    text = value.strip().lower()
    if not text:
        return today.isoformat()

    if (m := _ISO.match(text)) is not None:
        try:
            parsed = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError as exc:
            raise DateParseError(f"'{value}' is not a valid calendar date") from exc
        return parsed.isoformat()

    if text in _WORD_OFFSETS:
        return (today + timedelta(days=_WORD_OFFSETS[text])).isoformat()

    if (m := _OFFSET.match(text)) is not None:
        days = _apply_unit(int(m.group(2)), m.group(3))
        delta = days if m.group(1) == "+" else -days
        return (today + timedelta(days=delta)).isoformat()

    if (m := _IN_N.match(text)) is not None:
        return (today + timedelta(days=_apply_unit(int(m.group(1)), m.group(2)))).isoformat()

    # Tolerate a full ISO-8601 timestamp: the prompt asks for ISO 8601 and some
    # models supply the time component too.
    try:
        return datetime.fromisoformat(value.strip()).date().isoformat()
    except ValueError as exc:
        raise DateParseError(f"could not interpret '{value}' as a date; use YYYY-MM-DD") from exc


def clamp_days(value: int | None, *, default: int = 7, lo: int = 1, hi: int = 90) -> int:
    """Clamp a forecast horizon into the range the upstream API accepts."""
    if value is None:
        return default
    return max(lo, min(hi, value))


def utcnow() -> datetime:
    return datetime.now(UTC)


__all__ = ["DateParseError", "clamp_days", "normalise_date", "utcnow"]
