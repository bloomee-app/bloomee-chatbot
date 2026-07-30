"""Region catalogue cache and validation.

Region codes are always checked against the live catalogue before a URL is built:
it keeps hallucinated codes off the wire and prevents model output from reaching
path construction.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any

from app.observability import REGIONS_CACHE_AGE, get_logger
from app.tools.ndvi_client import NdviApiError, NdviClient

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class Region:
    id: str
    name: str
    description: str
    simple_model_loaded: bool
    full_model_loaded: bool


class RegionCache:
    """In-process cache shared by the region tool and the argument validator."""

    def __init__(self, client: NdviClient, ttl_seconds: int) -> None:
        self._client = client
        self._ttl = ttl_seconds
        self._lock = asyncio.Lock()
        self._regions: list[Region] = []
        self._fetched_at: float | None = None

    @property
    def is_fresh(self) -> bool:
        return self._fetched_at is not None and (time.monotonic() - self._fetched_at) < self._ttl

    def _publish_age(self) -> None:
        if self._fetched_at is not None:
            REGIONS_CACHE_AGE.set(time.monotonic() - self._fetched_at)

    async def get(self, *, force: bool = False) -> list[Region]:
        if self.is_fresh and not force:
            self._publish_age()
            return self._regions

        async with self._lock:
            # Another coroutine may have refreshed while we waited.
            if self.is_fresh and not force:
                return self._regions
            payload = await self._client.list_regions()
            self._regions = _parse(payload)
            self._fetched_at = time.monotonic()
            self._publish_age()
            log.info(
                "region cache refreshed",
                extra={"event": "regions.refresh", "count": len(self._regions)},
            )
            return self._regions

    async def ids(self) -> list[str]:
        return [r.id for r in await self.get()]

    async def resolve(self, value: str) -> str | None:
        """Resolve a model-supplied region string to a catalogue id.

        Exact id match first, then case-insensitive, then an unambiguous
        substring match against id or display name. Ambiguity returns ``None``
        so the caller asks rather than guesses.
        """
        candidate = value.strip()
        if not candidate:
            return None

        regions = await self.get()
        by_id = {r.id: r for r in regions}
        if candidate in by_id:
            return candidate

        lowered = candidate.lower().replace(" ", "_")
        for region in regions:
            if region.id.lower() == lowered:
                return region.id

        needle = candidate.lower().strip()
        matches = {
            region.id
            for region in regions
            if needle in region.id.lower().replace("_", " ")
            or needle in region.id.lower()
            or needle in region.name.lower()
        }
        if len(matches) == 1:
            return matches.pop()
        return None


def _parse(payload: dict[str, Any]) -> list[Region]:
    raw = payload.get("regions") or []
    regions: list[Region] = []
    for item in raw:
        if not isinstance(item, dict) or "id" not in item:
            continue
        regions.append(
            Region(
                id=str(item["id"]),
                name=str(item.get("name", item["id"])),
                description=str(item.get("description", "")),
                simple_model_loaded=bool(item.get("simple_model_loaded", False)),
                full_model_loaded=bool(item.get("full_model_loaded", False)),
            )
        )
    return regions


async def safe_region_ids(cache: RegionCache) -> list[str]:
    """Region ids, or an empty list when the catalogue cannot be reached."""
    try:
        return await cache.ids()
    except NdviApiError:
        return []


__all__ = ["Region", "RegionCache", "safe_region_ids"]
