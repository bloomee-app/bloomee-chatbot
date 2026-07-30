"""Forecast read timeouts scale with the requested horizon.

Measured upstream cost is roughly 1.2s per requested day (7d~12s, 14d~21s,
30d~35s, 90d>180s), so a flat timeout fails every horizon past a fortnight.
"""

from __future__ import annotations

import httpx
import pytest
import respx

from app.config import Settings
from app.tools.ndvi_client import NdviClient
from tests.fixtures import forecast_payload

BASE = "https://ndvi.test"


@pytest.mark.parametrize(
    ("days", "at_least"),
    [(1, 17.0), (7, 29.0), (14, 43.0), (30, 75.0), (90, 195.0)],
)
def test_timeout_budget_exceeds_measured_upstream_cost(
    settings: Settings, days: int, at_least: float
) -> None:
    # ~1.2s/day measured; the budget must sit comfortably above it.
    assert settings.forecast_timeout(days) >= at_least


def test_timeout_is_capped(settings: Settings) -> None:
    assert settings.forecast_timeout(90) <= settings.ndvi_forecast_timeout_max_seconds


def test_flat_timeout_would_have_been_too_small(settings: Settings) -> None:
    # Guards the regression: 14 days measured at ~21s against a 20s flat default.
    assert settings.forecast_timeout(14) > settings.ndvi_api_timeout_seconds


@respx.mock
async def test_forecast_sends_a_scaled_timeout(settings: Settings) -> None:
    captured: list[httpx.Timeout] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(request.extensions.get("timeout"))  # type: ignore[arg-type]
        return httpx.Response(200, json=forecast_payload(30))

    respx.get(f"{BASE}/predict/netherlands_tulips/forecast").mock(side_effect=_handler)

    client = NdviClient(settings)
    await client.forecast("netherlands_tulips", start_date="2026-07-30", days=30)

    assert captured, "request was not issued"
    assert captured[0]["read"] == pytest.approx(settings.forecast_timeout(30))


@respx.mock
async def test_single_date_prediction_keeps_the_default_timeout(settings: Settings) -> None:
    captured: list[dict[str, float | None]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(request.extensions.get("timeout"))  # type: ignore[arg-type]
        return httpx.Response(200, json={})

    respx.get(f"{BASE}/predict/japan_cherry").mock(side_effect=_handler)

    client = NdviClient(settings)
    await client.predict("japan_cherry", date="2026-07-30")

    assert captured[0]["read"] == pytest.approx(settings.ndvi_api_timeout_seconds)
