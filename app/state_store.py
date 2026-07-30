"""Conversation state persistence.

Postgres is the durable backend. If it is unreachable the service falls back to
in-memory state so answers still work; history simply stops being durable and
readiness reports degraded.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from app.config import Settings
from app.observability import get_logger

log = get_logger(__name__)


@asynccontextmanager
async def open_checkpointer(settings: Settings) -> AsyncIterator[tuple[Any, Any]]:
    """Yield ``(checkpointer, pool)``. ``pool`` is None when running in-memory."""
    if not settings.postgres_dsn:
        from langgraph.checkpoint.memory import InMemorySaver

        log.warning(
            "no POSTGRES_DSN configured; conversation history will not be durable",
            extra={"event": "checkpointer.memory"},
        )
        yield InMemorySaver(), None
        return

    try:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        from psycopg_pool import AsyncConnectionPool
    except ImportError:  # pragma: no cover - dependency guard
        from langgraph.checkpoint.memory import InMemorySaver

        log.error("postgres checkpointer unavailable", extra={"event": "checkpointer.memory"})
        yield InMemorySaver(), None
        return

    pool: Any = None
    try:
        pool = AsyncConnectionPool(
            conninfo=settings.postgres_dsn,
            max_size=10,
            open=False,
            kwargs={"autocommit": True, "prepare_threshold": 0},
        )
        await pool.open(wait=True, timeout=10)
        checkpointer = AsyncPostgresSaver(pool)
        await checkpointer.setup()
    except Exception as exc:
        if pool is not None:
            await pool.close()
        from langgraph.checkpoint.memory import InMemorySaver

        log.error(
            "postgres unreachable; falling back to in-memory state",
            extra={"event": "checkpointer.degraded", "detail": type(exc).__name__},
        )
        yield InMemorySaver(), None
        return

    try:
        yield checkpointer, pool
    finally:
        await pool.close()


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


__all__ = ["delete_thread", "get_thread_messages", "open_checkpointer"]
