"""Compaction of upstream payloads before they enter the model context.

Three things happen here: weather is reduced to the fields that matter for bloom
reasoning, satellite image references are dropped (no multimodal output), and
long forecasts are summarised so a 90-day request cannot exhaust the window.
"""

from __future__ import annotations

from math import ceil
from typing import Any

_WEATHER_KEEP = ("temperature_mean_c", "precipitation_mm", "humidity_mean_percent")

#: Beyond this many days a forecast is summarised rather than listed in full.
FORECAST_FULL_LIMIT = 14
#: Summarised forecasts aim for about this many entries, whatever the horizon.
FORECAST_TARGET_SAMPLES = 14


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
        shown = len(out["predictions"])
        out["note"] = (
            f"{len(days)}-day forecast summarised to {shown} entries: endpoints, "
            f"extremes and local peaks."
        )

    if days:
        scores = [d["ndvi_score"] for d in days if _is_number(d.get("ndvi_score"))]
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
    """Thin a long forecast down to roughly TARGET_SAMPLES days.

    The stride scales with the horizon. A fixed stride produced a cliff at the
    boundary -- 14 days returned 14 entries and 15 days returned 3 -- and it
    kept only the global extremes, so a second bloom peak between samples
    vanished entirely.
    """
    stride = max(1, ceil(len(days) / FORECAST_TARGET_SAMPLES))
    keep_idx = {0, len(days) - 1}
    keep_idx.update(range(0, len(days), stride))

    scored = [(i, d["ndvi_score"]) for i, d in enumerate(days) if _is_number(d.get("ndvi_score"))]
    if scored:
        values = [v for _, v in scored]
        low, high = min(values), max(values)
        keep_idx.add(max(scored, key=lambda p: p[1])[0])
        keep_idx.add(min(scored, key=lambda p: p[1])[0])
        # Local peaks, not just the single global maximum: several regions
        # bloom twice in a 90-day window, and reporting one is worse than
        # reporting none.
        if high - low > 0.02:
            threshold = low + 0.6 * (high - low)
            for pos, (i, value) in enumerate(scored):
                if value < threshold:
                    continue
                before = scored[pos - 1][1] if pos else value
                after = scored[pos + 1][1] if pos + 1 < len(scored) else value
                if value >= before and value >= after:
                    keep_idx.add(i)

    return [days[i] for i in sorted(keep_idx)]


def _trend(scores: list[float]) -> str:
    """Describe the shape of the series, not merely its endpoints.

    Comparing first against last called a bloom-and-fade curve "flat", which
    contradicted the ndvi_range reported alongside it.
    """
    if len(scores) < 2:
        return "flat"

    low, high = min(scores), max(scores)
    peak = scores.index(high)
    trough = scores.index(low)
    interior = 0 < peak < len(scores) - 1

    if high - low > 0.02 and interior:
        return "peaks mid-range"
    if high - low > 0.02 and 0 < trough < len(scores) - 1:
        return "dips mid-range"

    delta = scores[-1] - scores[0]
    if delta > 0.02:
        return "rising"
    if delta < -0.02:
        return "falling"
    return "flat"


def _is_number(value: Any) -> bool:
    # bool is a subclass of int, so an upstream `true` would otherwise be
    # laundered into a perfect NDVI reading of 1.0.
    return isinstance(value, int | float) and not isinstance(value, bool)


def _round_ndvi(value: Any) -> Any:
    if _is_number(value):
        return round(float(value), 4)
    return None


__all__ = [
    "FORECAST_FULL_LIMIT",
    "FORECAST_TARGET_SAMPLES",
    "compact_forecast",
    "compact_prediction",
    "compact_weather",
]
