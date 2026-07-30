"""Compaction of upstream payloads before they enter the model context.

Three things happen here: weather is reduced to the fields that matter for bloom
reasoning, satellite image references are dropped (no multimodal output), and
long forecasts are summarised so a 90-day request cannot exhaust the window.
"""

from __future__ import annotations

from typing import Any

_WEATHER_KEEP = ("temperature_mean_c", "precipitation_mm", "humidity_mean_percent")

#: Beyond this many days a forecast is summarised rather than listed in full.
FORECAST_FULL_LIMIT = 14
#: When summarising, keep every Nth day plus the endpoints and extremes.
FORECAST_SAMPLE_EVERY = 7


def compact_weather(weather: Any) -> dict[str, float] | None:
    if not isinstance(weather, dict):
        return None
    kept = {k: weather[k] for k in _WEATHER_KEEP if weather.get(k) is not None}
    return kept or None


def compact_prediction(payload: dict[str, Any]) -> dict[str, Any]:
    """Shape a single-date prediction for the model.

    ``confidence`` is re-keyed to ``model_used`` because upstream returns a model
    identity string, not a probability -- presenting it as certainty would be
    wrong.
    """
    out: dict[str, Any] = {
        "region": payload.get("region"),
        "region_name": payload.get("region_name"),
        "date": payload.get("date"),
        "ndvi_score": _round_ndvi(payload.get("ndvi_score")),
        "bloom_status": payload.get("bloom_status"),
    }
    if payload.get("confidence") is not None:
        out["model_used"] = payload["confidence"]
    if (weather := compact_weather(payload.get("weather"))) is not None:
        out["weather"] = weather
    return out


def compact_forecast(payload: dict[str, Any]) -> dict[str, Any]:
    predictions = payload.get("predictions") or []
    days = [_compact_day(d) for d in predictions if isinstance(d, dict)]

    out: dict[str, Any] = {
        "region": payload.get("region"),
        "region_name": payload.get("region_name"),
        "forecast_start": payload.get("forecast_start"),
        "forecast_days": payload.get("forecast_days", len(days)),
        "model_used": payload.get("model_type"),
    }

    if len(days) <= FORECAST_FULL_LIMIT:
        out["predictions"] = days
    else:
        out["predictions"] = _sample(days)
        out["note"] = (
            f"{len(days)} days forecast; showing endpoints, extremes and every "
            f"{FORECAST_SAMPLE_EVERY}th day."
        )

    if days:
        scores = [d["ndvi_score"] for d in days if isinstance(d.get("ndvi_score"), int | float)]
        if scores:
            out["ndvi_range"] = {"min": min(scores), "max": max(scores)}
            out["trend"] = _trend(scores)
    return out


def _compact_day(day: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "date": day.get("date"),
        "ndvi_score": _round_ndvi(day.get("ndvi_score")),
        "bloom_status": day.get("bloom_status"),
    }
    if (weather := compact_weather(day.get("weather"))) is not None:
        out["weather"] = weather
    return out


def _sample(days: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keep_idx = {0, len(days) - 1}
    keep_idx.update(range(0, len(days), FORECAST_SAMPLE_EVERY))

    scored = [
        (i, d["ndvi_score"])
        for i, d in enumerate(days)
        if isinstance(d.get("ndvi_score"), int | float)
    ]
    if scored:
        keep_idx.add(max(scored, key=lambda p: p[1])[0])
        keep_idx.add(min(scored, key=lambda p: p[1])[0])

    return [days[i] for i in sorted(keep_idx)]


def _trend(scores: list[float]) -> str:
    if len(scores) < 2:
        return "flat"
    delta = scores[-1] - scores[0]
    if delta > 0.02:
        return "rising"
    if delta < -0.02:
        return "falling"
    return "flat"


def _round_ndvi(value: Any) -> Any:
    if isinstance(value, int | float):
        return round(float(value), 4)
    return value


__all__ = [
    "FORECAST_FULL_LIMIT",
    "FORECAST_SAMPLE_EVERY",
    "compact_forecast",
    "compact_prediction",
    "compact_weather",
]
