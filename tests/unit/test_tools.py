"""The four bound tools: schemas, defaulting, validation and error mapping."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

import httpx
import pytest
import respx

from app.config import Settings
from app.errors import ToolErrorCode
from app.tools.compact import FORECAST_FULL_LIMIT
from app.tools.ndvi_client import NdviClient
from app.tools.regions import RegionCache
from app.tools.registry import (
    TOOL_CURRENT_TIME,
    TOOL_FORECAST,
    TOOL_LIST_REGIONS,
    TOOL_NAMES,
    TOOL_PREDICT,
    build_tools,
)
from tests.conftest import FROZEN_NOW, FROZEN_TODAY
from tests.fixtures import PREDICT_PAYLOAD, REGION_IDS, REGIONS_PAYLOAD, forecast_payload

BASE = "https://ndvi.test"


@pytest.fixture
def tools(settings: Settings) -> dict[str, Any]:
    client = NdviClient(settings)
    cache = RegionCache(client, settings.regions_cache_ttl_seconds)

    def now() -> datetime:
        return FROZEN_NOW

    return {t.name: t for t in build_tools(client=client, region_cache=cache, now_provider=now)}


def _mock_regions() -> respx.Route:
    return respx.get(f"{BASE}/regions").mock(return_value=httpx.Response(200, json=REGIONS_PAYLOAD))


# --- registry -----------------------------------------------------------


def test_exactly_four_tools_with_fixed_names(tools: dict[str, Any]) -> None:
    assert set(tools) == TOOL_NAMES
    assert len(tools) == 4


def test_no_retrieval_tool_is_bound(tools: dict[str, Any]) -> None:
    # Retrieval is a graph node, not a tool -- the model must not be able to skip it.
    assert not {n for n in tools if any(w in n for w in ("search", "retriev", "knowledge"))}


# --- current_time -------------------------------------------------------


async def test_current_time_takes_no_arguments(tools: dict[str, Any]) -> None:
    schema = tools[TOOL_CURRENT_TIME].args_schema.model_json_schema()
    assert schema.get("properties", {}) == {}


async def test_current_time_returns_utc_in_the_expected_format(tools: dict[str, Any]) -> None:
    value = await tools[TOOL_CURRENT_TIME].ainvoke({})
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", value)
    assert value.startswith(FROZEN_TODAY)


# --- list_regions -------------------------------------------------------


@respx.mock
async def test_list_regions_returns_catalogue(tools: dict[str, Any]) -> None:
    _mock_regions()
    result = await tools[TOOL_LIST_REGIONS].ainvoke({})
    assert result["total_regions"] == 8
    assert [r["id"] for r in result["regions"]] == REGION_IDS


@respx.mock
async def test_region_catalogue_is_cached(tools: dict[str, Any]) -> None:
    route = _mock_regions()
    respx.get(f"{BASE}/predict/japan_cherry").mock(
        return_value=httpx.Response(200, json=PREDICT_PAYLOAD)
    )
    for _ in range(10):
        await tools[TOOL_PREDICT].ainvoke({"region": "japan_cherry"})
    assert route.call_count == 1, "ten turns must issue at most one catalogue fetch"


# --- predict: defaulting ------------------------------------------------


@respx.mock
async def test_omitted_date_defaults_to_today_utc(tools: dict[str, Any]) -> None:
    _mock_regions()
    route = respx.get(f"{BASE}/predict/japan_cherry").mock(
        return_value=httpx.Response(200, json=PREDICT_PAYLOAD)
    )
    await tools[TOOL_PREDICT].ainvoke({"region": "japan_cherry"})
    assert route.calls.last.request.url.params["date"] == FROZEN_TODAY


@respx.mock
@pytest.mark.parametrize(
    ("supplied", "expected"),
    [("today", FROZEN_TODAY), ("tomorrow", "2026-07-31"), ("2026-04-15", "2026-04-15")],
)
async def test_relative_dates_are_normalised(
    tools: dict[str, Any], supplied: str, expected: str
) -> None:
    _mock_regions()
    route = respx.get(f"{BASE}/predict/japan_cherry").mock(
        return_value=httpx.Response(200, json=PREDICT_PAYLOAD)
    )
    await tools[TOOL_PREDICT].ainvoke({"region": "japan_cherry", "date": supplied})
    assert route.calls.last.request.url.params["date"] == expected


@respx.mock
async def test_unparseable_date_returns_typed_error(tools: dict[str, Any]) -> None:
    _mock_regions()
    result = await tools[TOOL_PREDICT].ainvoke({"region": "japan_cherry", "date": "someday"})
    assert result["error"] == ToolErrorCode.INVALID_DATE


@respx.mock
async def test_date_matrix_never_produces_a_422(tools: dict[str, Any]) -> None:
    """The upstream 422 path is what defaulting exists to prevent."""
    _mock_regions()

    def _handler(request: httpx.Request) -> httpx.Response:
        if "date" not in request.url.params or not request.url.params["date"]:
            return httpx.Response(422, json={"detail": [{"msg": "field required"}]})
        return httpx.Response(200, json=PREDICT_PAYLOAD)

    respx.get(f"{BASE}/predict/japan_cherry").mock(side_effect=_handler)

    for supplied in (None, "", "today", "tomorrow", "next week", "2026-04-15", "+3d"):
        args: dict[str, Any] = {"region": "japan_cherry"}
        if supplied is not None:
            args["date"] = supplied
        result = await tools[TOOL_PREDICT].ainvoke(args)
        assert "error" not in result, f"{supplied!r} produced {result}"


# --- predict: region validation -----------------------------------------


@respx.mock
async def test_invalid_region_is_rejected_before_the_upstream_call(
    tools: dict[str, Any],
) -> None:
    _mock_regions()
    route = respx.get(url__regex=rf"{BASE}/predict/.*").mock(
        return_value=httpx.Response(200, json=PREDICT_PAYLOAD)
    )
    result = await tools[TOOL_PREDICT].ainvoke({"region": "tokyo"})

    assert result["error"] == ToolErrorCode.INVALID_REGION
    assert "japan_cherry" in result["detail"], "the correction must list valid codes"
    assert route.call_count == 0, "an invalid region must never reach the upstream API"


@respx.mock
@pytest.mark.parametrize(
    ("supplied", "expected"),
    [
        ("japan_cherry", "japan_cherry"),
        ("Japan_Cherry", "japan_cherry"),
        ("netherlands", "netherlands_tulips"),
        ("tulips", "netherlands_tulips"),
        ("bandung", "bandung_floriculture"),
    ],
)
async def test_loose_region_names_resolve(
    tools: dict[str, Any], supplied: str, expected: str
) -> None:
    _mock_regions()
    route = respx.get(url__regex=rf"{BASE}/predict/.*").mock(
        return_value=httpx.Response(200, json=PREDICT_PAYLOAD)
    )
    await tools[TOOL_PREDICT].ainvoke({"region": supplied})
    assert route.calls.last.request.url.path == f"/predict/{expected}"


@respx.mock
async def test_ambiguous_region_asks_rather_than_guessing(tools: dict[str, Any]) -> None:
    _mock_regions()
    result = await tools[TOOL_PREDICT].ainvoke({"region": "cherry"})
    # "cherry" matches both japan_cherry and usa_cherry_dc.
    assert result["error"] == ToolErrorCode.INVALID_REGION


# --- predict: output shape ----------------------------------------------


@respx.mock
async def test_prediction_output_shape(tools: dict[str, Any]) -> None:
    _mock_regions()
    respx.get(f"{BASE}/predict/japan_cherry").mock(
        return_value=httpx.Response(200, json=PREDICT_PAYLOAD)
    )
    result = await tools[TOOL_PREDICT].ainvoke({"region": "japan_cherry"})

    assert result["ndvi_score"] == 0.3821
    assert result["bloom_status"] == "Early Bloom"
    assert result["region_name"] == "Japan Cherry Blossoms"
    # confidence is a model-identity string, not a probability
    assert "confidence" not in result
    assert result["model_used"].startswith("Using full")
    # no multimodal output in v1
    assert "satellite_image_url" not in result
    assert "satellite_image_date" not in result
    # weather reduced to the fields that matter
    assert set(result["weather"]) == {
        "temperature_mean_c",
        "precipitation_mm",
        "humidity_mean_percent",
    }


# --- forecast -----------------------------------------------------------


@respx.mock
async def test_forecast_defaults(tools: dict[str, Any]) -> None:
    _mock_regions()
    route = respx.get(f"{BASE}/predict/netherlands_tulips/forecast").mock(
        return_value=httpx.Response(200, json=forecast_payload(7))
    )
    await tools[TOOL_FORECAST].ainvoke({"region": "netherlands_tulips"})

    params = route.calls.last.request.url.params
    assert params["start_date"] == FROZEN_TODAY
    assert params["days"] == "7"


@respx.mock
@pytest.mark.parametrize(("supplied", "sent"), [(500, "90"), (0, "1"), (-3, "1"), (30, "30")])
async def test_days_is_clamped_before_the_wire(
    tools: dict[str, Any], supplied: int, sent: str
) -> None:
    _mock_regions()
    route = respx.get(f"{BASE}/predict/netherlands_tulips/forecast").mock(
        return_value=httpx.Response(200, json=forecast_payload(7))
    )
    await tools[TOOL_FORECAST].ainvoke({"region": "netherlands_tulips", "days": supplied})
    assert route.calls.last.request.url.params["days"] == sent


@respx.mock
async def test_long_forecast_is_summarised(tools: dict[str, Any]) -> None:
    _mock_regions()
    respx.get(f"{BASE}/predict/netherlands_tulips/forecast").mock(
        return_value=httpx.Response(200, json=forecast_payload(90))
    )
    result = await tools[TOOL_FORECAST].ainvoke({"region": "netherlands_tulips", "days": 90})

    assert len(result["predictions"]) < 90
    assert "note" in result
    # A rough token proxy: 4 chars per token, must stay well inside the window.
    assert len(str(result)) / 4 < 1500


@respx.mock
async def test_short_forecast_is_returned_in_full(tools: dict[str, Any]) -> None:
    _mock_regions()
    respx.get(f"{BASE}/predict/netherlands_tulips/forecast").mock(
        return_value=httpx.Response(200, json=forecast_payload(FORECAST_FULL_LIMIT))
    )
    result = await tools[TOOL_FORECAST].ainvoke({"region": "netherlands_tulips", "days": 14})
    assert len(result["predictions"]) == FORECAST_FULL_LIMIT
    assert "note" not in result


@respx.mock
async def test_forecast_reports_trend_and_range(tools: dict[str, Any]) -> None:
    _mock_regions()
    respx.get(f"{BASE}/predict/netherlands_tulips/forecast").mock(
        return_value=httpx.Response(200, json=forecast_payload(10))
    )
    result = await tools[TOOL_FORECAST].ainvoke({"region": "netherlands_tulips", "days": 10})
    assert result["trend"] == "rising"
    assert result["ndvi_range"]["min"] < result["ndvi_range"]["max"]


# --- error propagation --------------------------------------------------


@respx.mock
async def test_upstream_outage_surfaces_as_typed_error(tools: dict[str, Any]) -> None:
    _mock_regions()
    respx.get(f"{BASE}/predict/japan_cherry").mock(return_value=httpx.Response(503))
    result = await tools[TOOL_PREDICT].ainvoke({"region": "japan_cherry"})

    assert result["error"] == ToolErrorCode.UPSTREAM_UNAVAILABLE
    assert not re.search(r"\d\.\d{2,}", result["detail"]), "must not imply an NDVI value"


@respx.mock
async def test_region_catalogue_outage_is_reported(tools: dict[str, Any]) -> None:
    respx.get(f"{BASE}/regions").mock(return_value=httpx.Response(503))
    result = await tools[TOOL_LIST_REGIONS].ainvoke({})
    assert result["error"] == ToolErrorCode.UPSTREAM_UNAVAILABLE


@respx.mock
async def test_all_tool_error_codes_are_reachable(tools: dict[str, Any]) -> None:
    """Each documented code must be producible."""
    produced: set[str] = set()

    respx.get(f"{BASE}/regions").mock(return_value=httpx.Response(503))
    produced.add((await tools[TOOL_LIST_REGIONS].ainvoke({}))["error"])
    respx.get(f"{BASE}/regions").mock(side_effect=httpx.ReadTimeout("x"))
    produced.add((await tools[TOOL_LIST_REGIONS].ainvoke({}))["error"])
    respx.get(f"{BASE}/regions").mock(return_value=httpx.Response(429))
    produced.add((await tools[TOOL_LIST_REGIONS].ainvoke({}))["error"])

    _mock_regions()
    produced.add((await tools[TOOL_PREDICT].ainvoke({"region": "atlantis"}))["error"])
    produced.add(
        (await tools[TOOL_PREDICT].ainvoke({"region": "japan_cherry", "date": "xx"}))["error"]
    )
    respx.get(f"{BASE}/predict/japan_cherry").mock(return_value=httpx.Response(422))
    produced.add((await tools[TOOL_PREDICT].ainvoke({"region": "japan_cherry"}))["error"])

    assert produced == {str(c) for c in ToolErrorCode}
