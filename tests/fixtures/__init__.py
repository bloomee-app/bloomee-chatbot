"""Recorded upstream payloads.

Shapes mirror the live NDVI API so unit tests stay deterministic and offline.
"""

from __future__ import annotations

from typing import Any

REGIONS_PAYLOAD: dict[str, Any] = {
    "total_regions": 8,
    "regions": [
        {
            "id": "bandung_floriculture",
            "name": "Bandung Floriculture",
            "description": "Lembang / Bandung highland flower farms and gardens",
            "simple_model_loaded": True,
            "full_model_loaded": True,
        },
        {
            "id": "usa_cherry_dc",
            "name": "USA Cherry Blossoms (Washington DC)",
            "description": "Cherry blossoms in Washington DC",
            "simple_model_loaded": True,
            "full_model_loaded": True,
        },
        {
            "id": "japan_cherry",
            "name": "Japan Cherry Blossoms",
            "description": "Cherry blossoms in Japan",
            "simple_model_loaded": True,
            "full_model_loaded": True,
        },
        {
            "id": "netherlands_tulips",
            "name": "Netherlands Tulips",
            "description": "Tulip fields in the Netherlands",
            "simple_model_loaded": True,
            "full_model_loaded": True,
        },
        {
            "id": "france_lavender",
            "name": "France Lavender",
            "description": "Lavender fields in Provence, France",
            "simple_model_loaded": True,
            "full_model_loaded": True,
        },
        {
            "id": "uk_bluebells",
            "name": "UK Bluebells",
            "description": "Bluebell forests in the UK",
            "simple_model_loaded": True,
            "full_model_loaded": True,
        },
        {
            "id": "california_poppies",
            "name": "California Poppies",
            "description": "California poppy fields",
            "simple_model_loaded": True,
            "full_model_loaded": True,
        },
        {
            "id": "texas_bluebonnets",
            "name": "Texas Bluebonnets",
            "description": "Texas bluebonnet fields",
            "simple_model_loaded": True,
            "full_model_loaded": True,
        },
    ],
}

REGION_IDS: list[str] = [r["id"] for r in REGIONS_PAYLOAD["regions"]]

WEATHER_PAYLOAD: dict[str, Any] = {
    "temperature_max_c": 36.5,
    "temperature_min_c": 26.4,
    "temperature_mean_c": 31.0,
    "humidity_max_percent": 92.0,
    "humidity_min_percent": 41.0,
    "humidity_mean_percent": 66.0,
    "precipitation_mm": 0.5,
    "rain_mm": 0.5,
    "snowfall_cm": 0.0,
    "sunshine_duration_s": 30015.5,
    "wind_speed_max_kmh": 12.2,
}

# Recorded from GET /predict/japan_cherry?date=2026-07-30.
# Note `confidence` is a model-identity string, not a probability.
PREDICT_PAYLOAD: dict[str, Any] = {
    "region": "japan_cherry",
    "region_name": "Japan Cherry Blossoms",
    "date": "2026-07-30",
    "ndvi_score": 0.3821,
    "bloom_status": "Early Bloom",
    "confidence": "Using full (37 features, 0 historical records)",
    "satellite_image_available": True,
    "satellite_image_date": "2026-07-27",
    "satellite_image_url": "/predict/japan_cherry/image?date=2026-07-27",
    "weather": WEATHER_PAYLOAD,
}


def forecast_payload(days: int = 7, *, start: str = "2026-07-30") -> dict[str, Any]:
    from datetime import date, timedelta

    base = date.fromisoformat(start)
    predictions = []
    for i in range(days):
        score = round(0.30 + i * 0.005, 4)
        predictions.append(
            {
                "date": (base + timedelta(days=i)).isoformat(),
                "ndvi_score": score,
                "bloom_status": "Early Bloom" if score >= 0.3 else "Pre-Bloom",
                "satellite_image_available": False,
                "satellite_image_date": None,
                "satellite_image_url": None,
                "weather": WEATHER_PAYLOAD,
            }
        )
    return {
        "region": "netherlands_tulips",
        "region_name": "Netherlands Tulips",
        "forecast_start": start,
        "forecast_days": days,
        "model_type": "full",
        "predictions": predictions,
    }


__all__ = [
    "PREDICT_PAYLOAD",
    "REGIONS_PAYLOAD",
    "REGION_IDS",
    "WEATHER_PAYLOAD",
    "forecast_payload",
]
