"""Date normalisation and horizon clamping.

These are the mechanics that keep an omitted or plain-language date off the
upstream 422 path.
"""

from __future__ import annotations

import pytest

from app.tools.dates import DateParseError, clamp_days, normalise_date
from tests.conftest import FROZEN_NOW, FROZEN_TODAY


@pytest.mark.parametrize(
    ("supplied", "expected"),
    [
        (None, FROZEN_TODAY),
        ("", FROZEN_TODAY),
        ("   ", FROZEN_TODAY),
        ("today", FROZEN_TODAY),
        ("Today", FROZEN_TODAY),
        ("now", FROZEN_TODAY),
        ("tomorrow", "2026-07-31"),
        ("yesterday", "2026-07-29"),
        ("next week", "2026-08-06"),
        ("last week", "2026-07-23"),
        ("in a week", "2026-08-06"),
        ("next month", "2026-08-29"),
        ("2026-04-15", "2026-04-15"),
        ("+3d", "2026-08-02"),
        ("+2 weeks", "2026-08-13"),
        ("-5 days", "2026-07-25"),
        ("in 10 days", "2026-08-09"),
        ("2026-04-15T09:30:00", "2026-04-15"),
        ("2026-04-15T09:30:00+00:00", "2026-04-15"),
    ],
)
def test_normalise_date(supplied: str | None, expected: str) -> None:
    assert normalise_date(supplied, now_utc=FROZEN_NOW) == expected


@pytest.mark.parametrize("bad", ["not a date", "2026-13-01", "2026-02-30", "someday", "15/04/2026"])
def test_unparseable_dates_raise(bad: str) -> None:
    with pytest.raises(DateParseError):
        normalise_date(bad, now_utc=FROZEN_NOW)


def test_error_message_guides_the_model() -> None:
    with pytest.raises(DateParseError, match="YYYY-MM-DD"):
        normalise_date("whenever", now_utc=FROZEN_NOW)


@pytest.mark.parametrize(
    ("supplied", "expected"),
    [(None, 7), (1, 1), (7, 7), (90, 90), (0, 1), (-5, 1), (91, 90), (500, 90), (10_000, 90)],
)
def test_clamp_days(supplied: int | None, expected: int) -> None:
    assert clamp_days(supplied) == expected
