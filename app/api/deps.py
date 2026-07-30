"""Request dependencies: authentication and rate limiting."""

from __future__ import annotations

import hashlib
import hmac
import time
from dataclasses import dataclass, field

from fastapi import Request

from app.config import Settings, get_settings
from app.errors import InvalidApiKeyError, MissingApiKeyError, RateLimitedError
from app.observability import RATE_LIMITED


def _key_fingerprint(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:8]


def require_api_key(request: Request) -> str:
    """Return the caller's key fingerprint, or raise.

    Comparison is constant-time so a wrong key cannot be discovered by timing.
    """
    settings: Settings = get_settings()
    if not settings.auth_required:
        return "anonymous"

    supplied = request.headers.get("X-API-Key")
    if not supplied:
        raise MissingApiKeyError("An X-API-Key header is required.")

    # Compare bytes: compare_digest rejects non-ASCII str, and a raw 0xE9 in the
    # header would otherwise raise TypeError -> 500 with a traceback, on a path
    # that runs before rate limiting.
    supplied_bytes = supplied.encode("utf-8", "surrogateescape")
    for candidate in settings.api_key_set:
        if hmac.compare_digest(supplied_bytes, candidate.encode("utf-8")):
            return _key_fingerprint(supplied)
    raise InvalidApiKeyError("The supplied API key is not recognised.")


@dataclass
class _Bucket:
    tokens: float
    updated: float


@dataclass
class TokenBucketLimiter:
    """Token bucket keyed by API key, with a wider per-IP guard.

    The per-IP bucket exists so a leaked key cannot be used from one host to
    exhaust the whole allowance.
    """

    per_minute: int
    burst: int
    ip_multiplier: int = 3
    max_tracked: int = 10_000
    _keys: dict[str, _Bucket] = field(default_factory=dict)
    _ips: dict[str, _Bucket] = field(default_factory=dict)

    def _consume(self, store: dict[str, _Bucket], ident: str, capacity: float, rate: float) -> bool:
        now = time.monotonic()
        bucket = store.get(ident)
        if bucket is None:
            store[ident] = _Bucket(tokens=capacity - 1, updated=now)
            return True
        bucket.tokens = min(capacity, bucket.tokens + (now - bucket.updated) * rate)
        bucket.updated = now
        if bucket.tokens < 1:
            return False
        bucket.tokens -= 1
        return True

    def _evict_full(self, store: dict[str, _Bucket], capacity: float) -> None:
        """Drop buckets that have refilled completely.

        Without this the per-IP map grows for the process lifetime, which is an
        unauthenticated memory-exhaustion path.
        """
        if len(store) < self.max_tracked:
            return
        for ident in [i for i, b in store.items() if b.tokens >= capacity]:
            del store[ident]

    def check(self, key_id: str, client_ip: str) -> None:
        rate = self.per_minute / 60.0
        capacity = float(self.per_minute + self.burst)
        self._evict_full(self._keys, capacity)
        self._evict_full(self._ips, capacity * self.ip_multiplier)

        if not self._consume(self._keys, key_id, capacity, rate):
            RATE_LIMITED.labels(key_hash=key_id).inc()
            raise RateLimitedError("Rate limit exceeded.", retry_after=60)

        ip_capacity = capacity * self.ip_multiplier
        if not self._consume(self._ips, client_ip, ip_capacity, rate * self.ip_multiplier):
            RATE_LIMITED.labels(key_hash=key_id).inc()
            raise RateLimitedError("Rate limit exceeded for this address.", retry_after=60)

    def reset(self) -> None:
        self._keys.clear()
        self._ips.clear()


_limiter: TokenBucketLimiter | None = None


def get_limiter() -> TokenBucketLimiter:
    global _limiter
    if _limiter is None:
        settings = get_settings()
        _limiter = TokenBucketLimiter(
            per_minute=settings.rate_limit_per_minute, burst=settings.rate_limit_burst
        )
    return _limiter


def reset_limiter() -> None:
    """Test helper."""
    global _limiter
    _limiter = None


def enforce_rate_limit(request: Request, key_id: str) -> None:
    client_ip = request.client.host if request.client else "unknown"
    get_limiter().check(key_id, client_ip)


def request_id_of(request: Request) -> str:
    return str(getattr(request.state, "request_id", "unknown"))


__all__ = [
    "TokenBucketLimiter",
    "enforce_rate_limit",
    "get_limiter",
    "request_id_of",
    "require_api_key",
    "reset_limiter",
]
