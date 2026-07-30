"""HTTP client for the upstream NDVI forecasting API.

The upstream service requires no authentication and is treated as an untrusted,
possibly-slow dependency: bounded timeouts, bounded retries, and failures
converted into typed payloads rather than exceptions.
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from app.config import Settings
from app.errors import ToolErrorCode
from app.observability import UPSTREAM_ERRORS, get_logger

log = get_logger(__name__)

_RETRY_BACKOFF_SECONDS = (0.5, 1.5)
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


class NdviApiError(Exception):
    """Upstream failure carrying the tool-facing error code."""

    def __init__(self, code: ToolErrorCode, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail


class NdviClient:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=settings.ndvi_api_base_url.rstrip("/"),
            timeout=httpx.Timeout(
                settings.ndvi_api_timeout_seconds,
                connect=settings.ndvi_api_connect_timeout_seconds,
            ),
            headers={"Accept": "application/json"},
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def healthcheck(self) -> bool:
        try:
            response = await self._client.get("/health", timeout=5.0)
        except httpx.HTTPError:
            return False
        return response.status_code == 200

    async def _get(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        *,
        # ASYNC109: this is httpx's per-request timeout, not a cancellation
        # deadline -- httpx applies it to connect/read/write phases itself.
        timeout: float | None = None,  # noqa: ASYNC109
    ) -> Any:
        attempts = self._settings.ndvi_api_retries + 1
        last: NdviApiError | None = None
        request_timeout = (
            httpx.Timeout(timeout, connect=self._settings.ndvi_api_connect_timeout_seconds)
            if timeout is not None
            else httpx.USE_CLIENT_DEFAULT
        )

        for attempt in range(attempts):
            try:
                response = await self._client.get(path, params=params, timeout=request_timeout)
            except httpx.TimeoutException:
                UPSTREAM_ERRORS.labels(service="ndvi", status="timeout").inc()
                last = NdviApiError(
                    ToolErrorCode.UPSTREAM_TIMEOUT,
                    "The prediction service did not respond in time.",
                )
            except httpx.HTTPError:
                UPSTREAM_ERRORS.labels(service="ndvi", status="connect_error").inc()
                last = NdviApiError(
                    ToolErrorCode.UPSTREAM_UNAVAILABLE,
                    "The prediction service is unreachable.",
                )
            else:
                if response.status_code == 200:
                    return response.json()

                UPSTREAM_ERRORS.labels(service="ndvi", status=str(response.status_code)).inc()
                last = _error_for_status(response)
                # 4xx other than 429 is a client mistake -- retrying cannot help.
                if response.status_code not in _RETRYABLE_STATUS:
                    raise last

            if attempt < attempts - 1:
                await asyncio.sleep(_RETRY_BACKOFF_SECONDS[min(attempt, 1)])

        assert last is not None
        raise last

    async def list_regions(self) -> dict[str, Any]:
        result = await self._get("/regions")
        return dict(result)

    async def predict(
        self, region: str, *, date: str, use_simple_model: bool = False
    ) -> dict[str, Any]:
        result = await self._get(
            f"/predict/{region}",
            {"date": date, "use_simple_model": str(use_simple_model).lower()},
        )
        return dict(result)

    async def forecast(
        self, region: str, *, start_date: str, days: int, use_simple_model: bool = False
    ) -> dict[str, Any]:
        result = await self._get(
            f"/predict/{region}/forecast",
            {
                "start_date": start_date,
                "days": days,
                "use_simple_model": str(use_simple_model).lower(),
            },
            # Upstream cost grows with the horizon; a flat read timeout would fail
            # every request past roughly a fortnight.
            timeout=self._settings.forecast_timeout(days),
        )
        return dict(result)


def _error_for_status(response: httpx.Response) -> NdviApiError:
    status = response.status_code
    if status == 429:
        return NdviApiError(
            ToolErrorCode.RATE_LIMITED, "The prediction service is rate limiting requests."
        )
    if status == 404:
        return NdviApiError(
            ToolErrorCode.INVALID_REGION, "The prediction service has no data for that region."
        )
    if status == 422:
        return NdviApiError(
            ToolErrorCode.UPSTREAM_VALIDATION,
            "The prediction service rejected those parameters.",
        )
    if status == 400:
        return NdviApiError(
            ToolErrorCode.UPSTREAM_VALIDATION, "The prediction service rejected that request."
        )
    return NdviApiError(
        ToolErrorCode.UPSTREAM_UNAVAILABLE, "The prediction service is unavailable."
    )


__all__ = ["NdviApiError", "NdviClient"]
