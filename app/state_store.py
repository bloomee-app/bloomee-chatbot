"""Conversation state persistence.

Postgres is the durable backend. If it is unreachable the service falls back to
in-memory state so answers still work; history simply stops being durable and
readiness reports degraded.
"""

from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from app.config import Settings
from app.observability import get_logger

log = get_logger(__name__)


@dataclass(slots=True)
class StateBackend:
    """Everything a turn needs to persist and serialise itself.

    ``pool`` and ``lock_pool`` are None when running in-memory. They are separate
    connection pools on purpose -- see the note in ``open_checkpointer``.
    """

    checkpointer: Any
    pool: Any = None
    lock_pool: Any = None

    @property
    def durable(self) -> bool:
        return self.pool is not None


@asynccontextmanager
async def open_checkpointer(settings: Settings) -> AsyncIterator[StateBackend]:
    """Yield the state backend, degrading to in-memory when Postgres is absent."""
    if not settings.postgres_dsn:
        from langgraph.checkpoint.memory import InMemorySaver

        log.warning(
            "no POSTGRES_DSN configured; conversation history will not be durable",
            extra={"event": "checkpointer.memory"},
        )
        yield StateBackend(InMemorySaver())
        return

    try:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        from psycopg_pool import AsyncConnectionPool
    except ImportError:  # pragma: no cover - dependency guard
        from langgraph.checkpoint.memory import InMemorySaver

        log.error("postgres checkpointer unavailable", extra={"event": "checkpointer.memory"})
        yield StateBackend(InMemorySaver())
        return

    pool: Any = None
    lock_pool: Any = None
    try:
        pool = AsyncConnectionPool(
            conninfo=settings.postgres_dsn,
            max_size=settings.postgres_pool_size,
            open=False,
            kwargs={"autocommit": True, "prepare_threshold": 0},
        )
        await pool.open(wait=True, timeout=10)

        # A separate pool for advisory locks. A lock is held for the whole turn,
        # so sharing the checkpointer's pool means N concurrent turns strand N
        # connections and checkpoint writes then block on an exhausted pool --
        # a self-deadlock rather than a graceful slowdown.
        lock_pool = AsyncConnectionPool(
            conninfo=settings.postgres_dsn,
            max_size=settings.postgres_lock_pool_size,
            open=False,
            kwargs={"autocommit": True, "prepare_threshold": 0},
        )
        await lock_pool.open(wait=True, timeout=10)

        checkpointer = AsyncPostgresSaver(pool)
        await checkpointer.setup()
    except Exception as exc:
        for candidate in (pool, lock_pool):
            if candidate is not None:
                await candidate.close()
        from langgraph.checkpoint.memory import InMemorySaver

        log.error(
            "postgres unreachable; falling back to in-memory state",
            extra={"event": "checkpointer.degraded", "detail": type(exc).__name__},
        )
        yield StateBackend(InMemorySaver())
        return

    try:
        yield StateBackend(checkpointer, pool, lock_pool)
    finally:
        await lock_pool.close()
        await pool.close()


def _lock_key(thread_id: str) -> int:
    """Stable signed 64-bit key for a Postgres advisory lock."""
    digest = hashlib.sha256(thread_id.encode()).digest()[:8]
    return int.from_bytes(digest, "big", signed=True)


@asynccontextmanager
async def thread_lock(pool: Any, thread_id: str) -> AsyncIterator[bool]:
    """Hold an exclusive lock on a thread for the duration of a turn.

    Yields False when the lock is already held, letting the caller reject the
    request rather than interleave two turns into one history.

    Uses a Postgres advisory lock rather than an in-process mutex so the
    guarantee survives running more than one replica. Without a pool there is
    nothing to coordinate through, so the lock is a no-op.
    """
    if pool is None:
        yield True
        return

    key = _lock_key(thread_id)
    async with pool.connection() as conn:
        cursor = await conn.execute("SELECT pg_try_advisory_lock(%s)", (key,))
        row = await cursor.fetchone()
        acquired = bool(row and row[0])
        if not acquired:
            yield False
            return
        try:
            yield True
        finally:
            await conn.execute("SELECT pg_advisory_unlock(%s)", (key,))


async def purge_expired_threads(pool: Any, ttl_days: int) -> int:
    """Delete threads whose newest checkpoint is older than the TTL.

    Returns the number of threads removed.
    """
    if pool is None or ttl_days <= 0:
        return 0

    async with pool.connection() as conn:
        # The checkpoint timestamp lives on the `checkpoint` payload, not on
        # `metadata`. An unreadable timestamp coalesces to NOW() so a schema
        # change makes this keep data rather than delete it -- the wrong default
        # here silently destroys every conversation on the first run.
        cursor = await conn.execute(
            """
            SELECT thread_id FROM checkpoints
            GROUP BY thread_id
            HAVING MAX(COALESCE((checkpoint->>'ts')::timestamptz, NOW()))
                   < NOW() - (%s || ' days')::interval
            """,
            (ttl_days,),
        )
        stale = [row[0] for row in await cursor.fetchall()]

        for thread_id in stale:
            for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                await conn.execute(
                    f"DELETE FROM {table} WHERE thread_id = %s",
                    (thread_id,),
                )

    if stale:
        log.info(
            "purged expired threads",
            extra={"event": "threads.purged", "count": len(stale), "ttl_days": ttl_days},
        )
    return len(stale)


async def get_thread_messages(graph: Any, thread_id: str) -> list[Any] | None:
    """Messages for a thread, or None when the thread has no state."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = await graph.aget_state(config)
    if snapshot is None or not snapshot.values:
        return None
    messages = snapshot.values.get("messages")
    return list(messages) if messages else None


async def delete_thread(graph: Any, checkpointer: Any, thread_id: str) -> None:
    """Remove all checkpointed state for a thread. Idempotent."""
    deleter = getattr(checkpointer, "adelete_thread", None)
    if deleter is not None:
        await deleter(thread_id)
        return
    sync_deleter = getattr(checkpointer, "delete_thread", None)
    if sync_deleter is not None:
        sync_deleter(thread_id)


__all__ = [
    "delete_thread",
    "get_thread_messages",
    "open_checkpointer",
    "purge_expired_threads",
    "thread_lock",
]
