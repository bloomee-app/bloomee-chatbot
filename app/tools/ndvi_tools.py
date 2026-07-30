"""The four tools bound to the agent.

Tool names are fixed by the prompt, which references them literally -- renaming
one silently breaks tool selection.

Argument handling is deliberately forgiving at the model boundary and strict at
the wire: dates may be omitted or written in plain language, horizons may be out
of range, and region strings may be loose. Everything is normalised, validated
and clamped here so a small model cannot produce an unservable request.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Coroutine
from datetime import datetime
from typing import Annotated, Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.errors import ToolErrorCode, tool_error
from app.observability import TOOL_CALLS, TOOL_DURATION, get_logger
from app.tools.compact import compact_forecast, compact_prediction
from app.tools.dates import DateParseError, clamp_days, normalise_date
from app.tools.ndvi_client import NdviApiError, NdviClient
from app.tools.regions import RegionCache

log = get_logger(__name__)

TOOL_CURRENT_TIME = "current_time"
TOOL_LIST_REGIONS = "list_regions_regions_get"
TOOL_PREDICT = "predict_ndvi_predict__region__get"
TOOL_FORECAST = "forecast_ndvi_predict__region__forecast_get"

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


class _NoArgs(BaseModel):
    pass


class PredictArgs(BaseModel):
    region: Annotated[str, Field(description="Region identifier, e.g. 'japan_cherry'.")]
    date: Annotated[
        str | None,
        Field(
            default=None,
            description=(
                "Date for the prediction. Accepts YYYY-MM-DD or plain language such as "
                "'today' or 'tomorrow'. Omit entirely if the user did not give one."
            ),
        ),
    ] = None
    use_simple_model: Annotated[
        bool,
        Field(default=False, description="True for the faster 16-feature model."),
    ] = False


class ForecastArgs(BaseModel):
    region: Annotated[str, Field(description="Region identifier, e.g. 'netherlands_tulips'.")]
    start_date: Annotated[
        str | None,
        Field(
            default=None,
            description=(
                "First day of the forecast. Accepts YYYY-MM-DD or plain language. "
                "Omit entirely if the user did not give one."
            ),
        ),
    ] = None
    days: Annotated[
        int | None,
        Field(default=None, description="Number of days to forecast, 1 to 90. Omit for 7."),
    ] = None
    use_simple_model: Annotated[
        bool,
        Field(default=False, description="True for the faster 16-feature model."),
    ] = False


def _observe(tool: str, outcome: str, started: float) -> None:
    TOOL_CALLS.labels(tool=tool, outcome=outcome).inc()
    TOOL_DURATION.labels(tool=tool).observe(time.perf_counter() - started)


async def _resolve_region(
    cache: RegionCache, raw: str, tool: str, started: float
) -> str | dict[str, str]:
    """Return a valid region id, or a corrective tool payload."""
    try:
        resolved = await cache.resolve(raw)
        known = await cache.ids()
    except NdviApiError as exc:
        _observe(tool, "error", started)
        return tool_error(exc.code, exc.detail)

    if resolved is None:
        _observe(tool, "invalid_args", started)
        return tool_error(
            ToolErrorCode.INVALID_REGION,
            f"Unknown or ambiguous region '{raw}'. Valid regions: {', '.join(known)}.",
        )
    return resolved


def build_tools(
    *,
    client: NdviClient,
    region_cache: RegionCache,
    now_provider: Callable[[], datetime],
) -> list[StructuredTool]:
    """Construct the tool set. ``now_provider`` is injected so a turn resolves
    'today' once and cannot straddle a midnight boundary."""

    async def current_time() -> str:
        started = time.perf_counter()
        value = now_provider().strftime(TIME_FORMAT)
        _observe(TOOL_CURRENT_TIME, "ok", started)
        return value

    async def list_regions() -> dict[str, Any]:
        started = time.perf_counter()
        try:
            regions = await region_cache.get()
        except NdviApiError as exc:
            _observe(TOOL_LIST_REGIONS, "error", started)
            return tool_error(exc.code, exc.detail)
        _observe(TOOL_LIST_REGIONS, "ok", started)
        return {
            "total_regions": len(regions),
            "regions": [
                {
                    "id": r.id,
                    "name": r.name,
                    "description": r.description,
                    "simple_model_loaded": r.simple_model_loaded,
                    "full_model_loaded": r.full_model_loaded,
                }
                for r in regions
            ],
        }

    async def predict_ndvi(
        region: str, date: str | None = None, use_simple_model: bool = False
    ) -> dict[str, Any]:
        started = time.perf_counter()
        resolved = await _resolve_region(region_cache, region, TOOL_PREDICT, started)
        if isinstance(resolved, dict):
            return resolved

        try:
            iso_date = normalise_date(date, now_utc=now_provider())
        except DateParseError as exc:
            _observe(TOOL_PREDICT, "invalid_args", started)
            return tool_error(ToolErrorCode.INVALID_DATE, str(exc))

        try:
            payload = await client.predict(
                resolved, date=iso_date, use_simple_model=use_simple_model
            )
        except NdviApiError as exc:
            _observe(TOOL_PREDICT, "error", started)
            return tool_error(exc.code, exc.detail)

        _observe(TOOL_PREDICT, "ok", started)
        return compact_prediction(payload)

    async def forecast_ndvi(
        region: str,
        start_date: str | None = None,
        days: int | None = None,
        use_simple_model: bool = False,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        resolved = await _resolve_region(region_cache, region, TOOL_FORECAST, started)
        if isinstance(resolved, dict):
            return resolved

        try:
            iso_start = normalise_date(start_date, now_utc=now_provider())
        except DateParseError as exc:
            _observe(TOOL_FORECAST, "invalid_args", started)
            return tool_error(ToolErrorCode.INVALID_DATE, str(exc))

        horizon = clamp_days(days)
        try:
            payload = await client.forecast(
                resolved,
                start_date=iso_start,
                days=horizon,
                use_simple_model=use_simple_model,
            )
        except NdviApiError as exc:
            _observe(TOOL_FORECAST, "error", started)
            return tool_error(exc.code, exc.detail)

        _observe(TOOL_FORECAST, "ok", started)
        return compact_forecast(payload)

    return [
        StructuredTool.from_function(
            coroutine=current_time,
            name=TOOL_CURRENT_TIME,
            description="A tool for getting the current time.",
            args_schema=_NoArgs,
        ),
        StructuredTool.from_function(
            coroutine=list_regions,
            name=TOOL_LIST_REGIONS,
            description="List all available regions with model availability",
            args_schema=_NoArgs,
        ),
        StructuredTool.from_function(
            coroutine=predict_ndvi,
            name=TOOL_PREDICT,
            description=(
                "Predict the NDVI score for one region on one date. Returns the NDVI value "
                "(0-1 scale) and the authoritative bloom status. Omit date to use today (UTC)."
            ),
            args_schema=PredictArgs,
        ),
        StructuredTool.from_function(
            coroutine=forecast_ndvi,
            name=TOOL_FORECAST,
            description=(
                "Get a multi-day NDVI forecast for one region. Returns per-day NDVI values "
                "and bloom status. Omit start_date to begin today (UTC); omit days for 7."
            ),
            args_schema=ForecastArgs,
        ),
    ]


ToolCoroutine = Coroutine[Any, Any, Any]

__all__ = [
    "TIME_FORMAT",
    "TOOL_CURRENT_TIME",
    "TOOL_FORECAST",
    "TOOL_LIST_REGIONS",
    "TOOL_PREDICT",
    "ForecastArgs",
    "PredictArgs",
    "build_tools",
]
