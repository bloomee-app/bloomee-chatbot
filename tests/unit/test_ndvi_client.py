"""Upstream client: timeouts, retries and error mapping."""

from __future__ import annotations

import httpx
import pytest
import respx

from app.config import Settings
from app.errors import ToolErrorCode
from app.tools.ndvi_client import NdviApiError, NdviClient
from tests.fixtures import PREDICT_PAYLOAD, REGIONS_PAYLOAD

BASE = "https://ndvi.test"


@pytest.fixture
def client(settings: Settings) -> NdviClient:
    return NdviClient(settings)


@respx.mock
async def test_list_regions(client: NdviClient) -> None:
    respx.get(f"{BASE}/regions").mock(return_value=httpx.Response(200, json=REGIONS_PAYLOAD))
    result = await client.list_regions()
    assert result["total_regions"] == 8


@respx.mock
async def test_predict_sends_exactly_the_supported_params(client: NdviClient) -> None:
    route = respx.get(f"{BASE}/predict/japan_cherry").mock(
        return_value=httpx.Response(200, json=PREDICT_PAYLOAD)
    )
    await client.predict("japan_cherry", date="2026-07-30")

    params = route.calls.last.request.url.params
    assert dict(params) == {"date": "2026-07-30", "use_simple_model": "false"}
    # include_weather / include_images are not model-controllable and must not
    # be sent; upstream defaults apply.
    assert "include_weather" not in params
    assert "include_images" not in params


@respx.mock
async def test_forecast_params(client: NdviClient) -> None:
    route = respx.get(f"{BASE}/predict/netherlands_tulips/forecast").mock(
        return_value=httpx.Response(200, json={"predictions": []})
    )
    await client.forecast("netherlands_tulips", start_date="2026-08-01", days=14)

    assert dict(route.calls.last.request.url.params) == {
        "start_date": "2026-08-01",
        "days": "14",
        "use_simple_model": "false",
    }


@respx.mock
async def test_retries_then_succeeds(client: NdviClient) -> None:
    route = respx.get(f"{BASE}/regions").mock(
        side_effect=[
            httpx.Response(503),
            httpx.Response(200, json=REGIONS_PAYLOAD),
        ]
    )
    result = await client.list_regions()
    assert result["total_regions"] == 8
    assert route.call_count == 2


@respx.mock
async def test_404_is_not_retried(client: NdviClient) -> None:
    route = respx.get(f"{BASE}/predict/tokyo").mock(return_value=httpx.Response(404, json={}))
    with pytest.raises(NdviApiError) as exc:
        await client.predict("tokyo", date="2026-07-30")
    assert exc.value.code is ToolErrorCode.INVALID_REGION
    assert route.call_count == 1, "4xx other than 429 must not be retried"


@respx.mock
async def test_exhausted_retries_raise_unavailable(client: NdviClient) -> None:
    route = respx.get(f"{BASE}/regions").mock(return_value=httpx.Response(503))
    with pytest.raises(NdviApiError) as exc:
        await client.list_regions()
    assert exc.value.code is ToolErrorCode.UPSTREAM_UNAVAILABLE
    assert route.call_count == 3, "initial attempt plus two retries"


@respx.mock
async def test_timeout_maps_to_typed_error(client: NdviClient) -> None:
    respx.get(f"{BASE}/regions").mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(NdviApiError) as exc:
        await client.list_regions()
    assert exc.value.code is ToolErrorCode.UPSTREAM_TIMEOUT


@respx.mock
async def test_422_maps_to_upstream_validation(client: NdviClient) -> None:
    respx.get(f"{BASE}/predict/japan_cherry").mock(return_value=httpx.Response(422, json={}))
    with pytest.raises(NdviApiError) as exc:
        await client.predict("japan_cherry", date="2026-07-30")
    assert exc.value.code is ToolErrorCode.UPSTREAM_VALIDATION


@respx.mock
async def test_429_maps_to_rate_limited_and_is_retried(client: NdviClient) -> None:
    route = respx.get(f"{BASE}/regions").mock(return_value=httpx.Response(429))
    with pytest.raises(NdviApiError) as exc:
        await client.list_regions()
    assert exc.value.code is ToolErrorCode.RATE_LIMITED
    assert route.call_count == 3


@respx.mock
async def test_error_details_never_leak_internals(client: NdviClient) -> None:
    respx.get(f"{BASE}/regions").mock(
        return_value=httpx.Response(500, text="Traceback: /srv/app/secret.py line 3")
    )
    with pytest.raises(NdviApiError) as exc:
        await client.list_regions()
    assert "Traceback" not in exc.value.detail
    assert "ndvi.test" not in exc.value.detail


@respx.mock
async def test_healthcheck(client: NdviClient) -> None:
    respx.get(f"{BASE}/health").mock(return_value=httpx.Response(200, json={"status": "healthy"}))
    assert await client.healthcheck() is True


@respx.mock
async def test_healthcheck_false_on_error(client: NdviClient) -> None:
    respx.get(f"{BASE}/health").mock(side_effect=httpx.ConnectError("down"))
    assert await client.healthcheck() is False
