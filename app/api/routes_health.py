"""Liveness, readiness and metrics endpoints."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Literal

from fastapi import APIRouter, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.config import get_settings
from app.observability import READINESS, REGISTRY, get_logger

router = APIRouter()
log = get_logger(__name__)

_READY_CACHE_TTL = 5.0
_ready_cache: tuple[float, dict[str, Any]] | None = None
_ready_lock = asyncio.Lock()

Status = Literal["ok", "degraded", "down"]


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """Liveness only -- must return 200 whenever the process is alive."""
    return {"status": "ok", "version": get_settings().version}


async def _check_qdrant(request: Request) -> dict[str, Any]:
    store = getattr(request.app.state, "vector_store", None)
    if store is None:
        return {"ok": False, "detail": "vector store not initialised"}
    start = time.perf_counter()
    try:
        healthy = await store.healthcheck()
    except Exception as exc:
        return {"ok": False, "detail": type(exc).__name__}
    latency = round((time.perf_counter() - start) * 1000, 1)
    if not healthy:
        return {"ok": False, "detail": "collection unreachable", "latency_ms": latency}
    return {"ok": True, "latency_ms": latency}


async def _check_postgres(request: Request) -> dict[str, Any]:
    pool = getattr(request.app.state, "pg_pool", None)
    if pool is None:
        return {"ok": False, "detail": "checkpointer running in-memory"}
    start = time.perf_counter()
    try:
        async with pool.connection() as conn:
            await conn.execute("SELECT 1")
    except Exception as exc:
        return {"ok": False, "detail": type(exc).__name__}
    return {"ok": True, "latency_ms": round((time.perf_counter() - start) * 1000, 1)}


async def _check_ndvi(request: Request) -> dict[str, Any]:
    client = getattr(request.app.state, "ndvi_client", None)
    if client is None:
        return {"ok": False, "detail": "client not initialised"}
    start = time.perf_counter()
    try:
        healthy = await client.healthcheck()
    except Exception as exc:
        return {"ok": False, "detail": type(exc).__name__}
    latency = round((time.perf_counter() - start) * 1000, 1)
    return {"ok": healthy, "latency_ms": latency}


def _overall(checks: dict[str, dict[str, Any]]) -> Status:
    # Postgres alone being down is survivable (in-memory fallback); the service
    # only reports "down" when it cannot serve a coherent answer at all.
    if not checks["postgres"]["ok"] and not checks["qdrant"]["ok"] and not checks["ndvi_api"]["ok"]:
        return "down"
    if all(c["ok"] for c in checks.values()):
        return "ok"
    return "degraded"


@router.get("/readyz")
async def readyz(request: Request, response: Response) -> dict[str, Any]:
    global _ready_cache
    now = time.monotonic()
    async with _ready_lock:
        if _ready_cache is not None and now - _ready_cache[0] < _READY_CACHE_TTL:
            body = _ready_cache[1]
            response.status_code = 503 if body["status"] == "down" else 200
            return body

        qdrant, postgres, ndvi = await asyncio.gather(
            _check_qdrant(request), _check_postgres(request), _check_ndvi(request)
        )
        checks = {"qdrant": qdrant, "postgres": postgres, "ndvi_api": ndvi}
        for name, check in checks.items():
            READINESS.labels(dependency=name).set(1 if check["ok"] else 0)

        body = {"status": _overall(checks), "checks": checks}
        _ready_cache = (now, body)

    response.status_code = 503 if body["status"] == "down" else 200
    return body


@router.get("/metrics")
async def metrics() -> Response:
    if not get_settings().metrics_enabled:
        return Response(status_code=404)
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)


def reset_readiness_cache() -> None:
    """Test helper."""
    global _ready_cache
    _ready_cache = None
