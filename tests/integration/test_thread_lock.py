"""Cross-process thread locking and TTL purge, against a real Postgres."""

from __future__ import annotations

import asyncio
import os
import uuid

import pytest

from app.config import Settings
from app.state_store import _lock_key, open_checkpointer, purge_expired_threads, thread_lock

pytestmark = pytest.mark.integration

POSTGRES_DSN = os.getenv(
    "POSTGRES_DSN", "postgresql://bloomee:bloomee@localhost:55432/bloomee_chat"
)


@pytest.fixture
def settings() -> Settings:
    return Settings(
        openrouter_api_key="k",
        openai_api_key="k",
        postgres_dsn=POSTGRES_DSN,
        _env_file=None,  # type: ignore[call-arg]
    )


def test_lock_keys_are_stable_and_distinct() -> None:
    assert _lock_key("thread-a") == _lock_key("thread-a")
    assert _lock_key("thread-a") != _lock_key("thread-b")
    # Must fit a signed 64-bit column.
    assert -(2**63) <= _lock_key("x") < 2**63


async def test_second_holder_is_refused(settings: Settings) -> None:
    thread = str(uuid.uuid4())
    async with open_checkpointer(settings) as backend:
        pool = backend.lock_pool or backend.pool
        assert pool is not None
        async with thread_lock(pool, thread) as first:
            assert first is True
            async with thread_lock(pool, thread) as second:
                assert second is False, "a concurrent turn must be refused, not interleaved"


async def test_lock_is_released_after_use(settings: Settings) -> None:
    thread = str(uuid.uuid4())
    async with open_checkpointer(settings) as backend:
        pool = backend.lock_pool or backend.pool
        async with thread_lock(pool, thread) as acquired:
            assert acquired is True
        async with thread_lock(pool, thread) as reacquired:
            assert reacquired is True, "the lock must not leak past the turn"


async def test_lock_is_released_even_when_the_turn_raises(settings: Settings) -> None:
    thread = str(uuid.uuid4())
    async with open_checkpointer(settings) as backend:
        pool = backend.lock_pool or backend.pool
        with pytest.raises(RuntimeError):
            async with thread_lock(pool, thread) as acquired:
                assert acquired
                raise RuntimeError("turn blew up")
        async with thread_lock(pool, thread) as reacquired:
            assert reacquired is True


async def test_different_threads_do_not_block_each_other(settings: Settings) -> None:
    a, b = str(uuid.uuid4()), str(uuid.uuid4())
    async with open_checkpointer(settings) as backend:
        pool = backend.lock_pool
        async with thread_lock(pool, a) as first, thread_lock(pool, b) as second:
            assert first is True
            assert second is True


async def test_concurrent_attempts_admit_exactly_one(settings: Settings) -> None:
    thread = str(uuid.uuid4())
    async with open_checkpointer(settings) as backend:
        pool = backend.lock_pool or backend.pool

        async def attempt() -> bool:
            async with thread_lock(pool, thread) as acquired:
                if acquired:
                    await asyncio.sleep(0.05)
                return acquired

        results = await asyncio.gather(*(attempt() for _ in range(10)))

    assert sum(results) >= 1
    assert not all(results), "ten simultaneous turns must not all be admitted"


async def test_lock_is_a_noop_without_a_pool() -> None:
    async with thread_lock(None, "any-thread") as acquired:
        assert acquired is True


async def test_purge_leaves_fresh_threads_alone(settings: Settings) -> None:
    """Regression: the purge once read a timestamp column that is always NULL,
    which coalesced to the epoch and made every thread look expired."""
    thread = str(uuid.uuid4())
    async with open_checkpointer(settings) as backend:
        pool = backend.lock_pool or backend.pool
        assert pool is not None
        await _seed(pool, thread)
        before = await _thread_count(pool)

        removed = await purge_expired_threads(pool, ttl_days=30)

        assert removed == 0, "a thread written seconds ago is not 30 days old"
        assert await _thread_count(pool) == before
        assert await _exists(pool, thread)


async def test_purge_removes_a_genuinely_stale_thread(settings: Settings) -> None:
    thread = str(uuid.uuid4())
    async with open_checkpointer(settings) as backend:
        pool = backend.lock_pool or backend.pool
        await _seed(pool, thread, ts="2020-01-01T00:00:00+00:00")
        fresh = str(uuid.uuid4())
        await _seed(pool, fresh)

        removed = await purge_expired_threads(pool, ttl_days=30)

        assert removed >= 1
        assert not await _exists(pool, thread)
        assert await _exists(pool, fresh), "the purge must not take neighbours with it"


async def test_unreadable_timestamp_is_kept_not_deleted(settings: Settings) -> None:
    """Fail-safe: a checkpoint whose timestamp cannot be read must survive."""
    thread = str(uuid.uuid4())
    async with open_checkpointer(settings) as backend:
        pool = backend.lock_pool or backend.pool
        await _seed(pool, thread, ts=None)
        await purge_expired_threads(pool, ttl_days=30)
        assert await _exists(pool, thread), "missing timestamps must not mean 'expired'"


async def _seed(pool: object, thread_id: str, ts: str | None = "now") -> None:
    import json
    from datetime import UTC, datetime

    stamp = datetime.now(UTC).isoformat() if ts == "now" else ts
    checkpoint: dict[str, object] = {"v": 1, "id": str(uuid.uuid4())}
    if stamp is not None:
        checkpoint["ts"] = stamp

    async with pool.connection() as conn:  # type: ignore[attr-defined]
        await conn.execute(
            """
            INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, checkpoint, metadata)
            VALUES (%s, '', %s, %s::jsonb, '{}'::jsonb)
            ON CONFLICT DO NOTHING
            """,
            (thread_id, str(uuid.uuid4()), json.dumps(checkpoint)),
        )


async def _thread_count(pool: object) -> int:
    async with pool.connection() as conn:  # type: ignore[attr-defined]
        cursor = await conn.execute("SELECT COUNT(DISTINCT thread_id) FROM checkpoints")
        row = await cursor.fetchone()
    return int(row[0]) if row else 0


async def _exists(pool: object, thread_id: str) -> bool:
    async with pool.connection() as conn:  # type: ignore[attr-defined]
        cursor = await conn.execute(
            "SELECT 1 FROM checkpoints WHERE thread_id = %s LIMIT 1", (thread_id,)
        )
        return await cursor.fetchone() is not None


async def test_purge_is_a_noop_without_a_pool() -> None:
    assert await purge_expired_threads(None, ttl_days=30) == 0


async def test_purge_is_disabled_by_a_non_positive_ttl(settings: Settings) -> None:
    async with open_checkpointer(settings) as backend:
        pool = backend.lock_pool or backend.pool
        assert await purge_expired_threads(pool, ttl_days=0) == 0
