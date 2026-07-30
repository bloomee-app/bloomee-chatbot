"""Health, readiness and error-envelope behaviour."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import routes_health
from app.errors import RateLimitedError, ThreadNotFoundError


class _StubStore:
    def __init__(self, healthy: bool) -> None:
        self._healthy = healthy

    async def healthcheck(self) -> bool:
        if isinstance(self._healthy, Exception):
            raise self._healthy
        return self._healthy


class _StubPool:
    def __init__(self, healthy: bool) -> None:
        self._healthy = healthy

    def connection(self) -> Any:
        healthy = self._healthy

        class _Ctx:
            async def __aenter__(self) -> Any:
                if not healthy:
                    raise ConnectionError("refused")
                return self

            async def __aexit__(self, *exc: object) -> None:
                return None

            async def execute(self, _sql: str) -> None:
                return None

        return _Ctx()


def _app(*, qdrant: bool = True, postgres: bool = True, ndvi: bool = True) -> FastAPI:
    routes_health.reset_readiness_cache()
    app = FastAPI()
    app.include_router(routes_health.router)
    app.state.vector_store = _StubStore(qdrant)
    app.state.pg_pool = _StubPool(postgres) if postgres is not None else None
    app.state.ndvi_client = _StubStore(ndvi)
    return app


def test_healthz_is_liveness_only() -> None:
    # Must return 200 even with every dependency broken.
    app = _app(qdrant=False, postgres=False, ndvi=False)
    with TestClient(app) as client:
        r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_readyz_ok_when_all_healthy() -> None:
    with TestClient(_app()) as client:
        r = client.get("/readyz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_readyz_degraded_when_qdrant_down_still_returns_200() -> None:
    with TestClient(_app(qdrant=False)) as client:
        r = client.get("/readyz")
    body = r.json()
    assert r.status_code == 200
    assert body["status"] == "degraded"
    assert body["checks"]["qdrant"]["ok"] is False
    assert body["checks"]["postgres"]["ok"] is True


def test_readyz_down_when_everything_is_down() -> None:
    with TestClient(_app(qdrant=False, postgres=False, ndvi=False)) as client:
        r = client.get("/readyz")
    assert r.status_code == 503
    assert r.json()["status"] == "down"


def test_readyz_result_is_cached() -> None:
    app = _app()
    with TestClient(app) as client:
        first = client.get("/readyz").json()
        app.state.vector_store = _StubStore(False)
        second = client.get("/readyz").json()
    assert first == second, "probe traffic must not amplify into dependency load"


def test_metrics_exposes_prometheus_text() -> None:
    with TestClient(_app()) as client:
        r = client.get("/metrics")
    assert r.status_code == 200
    assert "bloomee_turns_total" in r.text


@pytest.mark.parametrize(
    ("exc", "status", "code"),
    [
        (ThreadNotFoundError("nope"), 404, "thread_not_found"),
        (RateLimitedError("slow down", retry_after=7), 429, "rate_limited"),
    ],
)
def test_error_envelope_shape(exc: Exception, status: int, code: str) -> None:
    from app.errors import BloomeeError

    assert isinstance(exc, BloomeeError)
    assert exc.status_code == status
    body = exc.envelope("req-1")
    assert body["error"]["code"] == code
    assert body["error"]["request_id"] == "req-1"
    assert "message" in body["error"]
