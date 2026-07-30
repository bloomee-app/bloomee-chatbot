"""Chat endpoints: SSE stream, single response, and the OpenAI-compatible shim."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.api.deps import enforce_rate_limit, request_id_of, require_api_key
from app.api.runner import TurnRunner
from app.api.schemas import ChatRequest, ChatResponse, OpenAIChatRequest
from app.api.sse import HEARTBEAT, HEARTBEAT_INTERVAL_SECONDS, Event, encode
from app.config import get_settings
from app.errors import (
    ApiErrorCode,
    BadRequestError,
    BloomeeError,
    InputTooLongError,
    ThreadBusyError,
    UpstreamLlmUnavailableError,
)
from app.observability import get_logger
from app.state_store import thread_lock

router = APIRouter()
log = get_logger(__name__)


def _validate(request: Request, body_message: str) -> tuple[str, str]:
    settings = get_settings()
    key_id = require_api_key(request)
    enforce_rate_limit(request, key_id)
    if len(body_message) > settings.max_input_chars:
        raise InputTooLongError(f"message exceeds the {settings.max_input_chars} character limit.")
    return key_id, request_id_of(request)


def _runner(request: Request) -> TurnRunner:
    return TurnRunner(request.app.state.graph, get_settings())


@router.post("/chat")
async def chat(request: Request, body: ChatRequest) -> object:
    _validate(request, body.message)
    if body.thread_id and not _is_uuid(body.thread_id):
        raise BadRequestError(
            "thread_id must be a UUID returned by a previous turn. "
            "Omit it to start a new conversation."
        )
    thread_id = body.thread_id or str(uuid.uuid4())
    runner = _runner(request)
    pool = getattr(request.app.state, "lock_pool", None)

    if not body.stream:
        async with thread_lock(pool, thread_id) as acquired:
            if not acquired:
                raise ThreadBusyError("Another turn is already running on this thread.")
            try:
                result = await runner.run(message=body.message, thread_id=thread_id)
            except BloomeeError:
                raise
            except Exception as exc:
                log.exception("turn failed", extra={"event": "turn.failed"})
                raise UpstreamLlmUnavailableError(
                    "The assistant is temporarily unavailable."
                ) from exc

        return ChatResponse(
            thread_id=result.thread_id,
            message_id=result.message_id,
            message=result.text,
            citations=result.citations,
            tool_calls=result.tool_calls,
            usage=result.usage or {},
            degraded=result.degraded,
        )

    return StreamingResponse(
        _sse(runner, body.message, thread_id, request_id_of(request), pool),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _sse(
    runner: TurnRunner, message: str, thread_id: str, request_id: str, pool: Any = None
) -> AsyncIterator[str]:
    """Serialise graph events, interleaving heartbeats during quiet periods."""
    queue: asyncio.Queue[tuple[Event, dict[str, Any]] | None] = asyncio.Queue()

    async def produce() -> None:
        try:
            async with thread_lock(pool, thread_id) as acquired:
                if not acquired:
                    await queue.put(
                        (
                            Event.ERROR,
                            {
                                "code": str(ApiErrorCode.THREAD_BUSY),
                                "message": "Another turn is already running on this thread.",
                                "request_id": request_id,
                            },
                        )
                    )
                    return
                async for event in runner.stream(message=message, thread_id=thread_id):
                    await queue.put(event)
        except Exception:
            log.exception("stream failed", extra={"event": "stream.failed"})
            await queue.put(
                (
                    Event.ERROR,
                    {
                        "code": str(ApiErrorCode.UPSTREAM_LLM_UNAVAILABLE),
                        "message": "The assistant is temporarily unavailable.",
                        "request_id": request_id,
                    },
                )
            )
        finally:
            await queue.put(None)

    task = asyncio.create_task(produce())
    try:
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=HEARTBEAT_INTERVAL_SECONDS)
            except TimeoutError:
                yield HEARTBEAT
                continue
            if item is None:
                break
            event, payload = item
            yield encode(event, payload)
    finally:
        # A client disconnect must cancel in-flight work rather than leaving it
        # running against a dead connection.
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@router.post("/chat/completions")
async def openai_compatible(request: Request, body: OpenAIChatRequest) -> object:
    """OpenAI-shaped shim.

    History comes from the thread, not the request body, so only the last user
    message is read. Tool selection stays server-owned: sampling params and
    client-supplied tools are ignored.
    """
    last_user = next(
        (m for m in reversed(body.messages) if m.role == "user"),
        None,
    )
    text = ""
    if last_user is not None:
        content = last_user.content
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            text = " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict)).strip()
    if not text:
        raise BadRequestError("No user message supplied.")

    _validate(request, text)

    thread_id = body.user if body.user and _is_uuid(body.user) else str(uuid.uuid4())
    settings = get_settings()
    runner = _runner(request)
    created = int(time.time())
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"

    pool = getattr(request.app.state, "lock_pool", None)

    if not body.stream:
        async with thread_lock(pool, thread_id) as acquired:
            if not acquired:
                raise ThreadBusyError("Another turn is already running on this thread.")
            result = await runner.run(message=text, thread_id=thread_id)
        return JSONResponse(
            {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": body.model or settings.llm_model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": result.text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": result.usage
                or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                # Citations have no home in the OpenAI schema.
                "x_bloomee_citations": result.citations,
                "x_bloomee_thread_id": thread_id,
            }
        )

    async def chunks() -> AsyncIterator[str]:
        # [DONE] is emitted from a finally: without it a mid-stream failure
        # leaves OpenAI-SDK clients hanging on a stream that never terminates.
        try:
            async with thread_lock(pool, thread_id) as acquired:
                if not acquired:
                    raise ThreadBusyError("Another turn is already running on this thread.")
                async for event, payload in runner.stream(message=text, thread_id=thread_id):
                    if event is not Event.MESSAGE_DELTA:
                        continue
                    frame = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": body.model or settings.llm_model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": payload["text"]},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(frame, ensure_ascii=False)}\n\n"
        except Exception:
            log.exception("shim stream failed", extra={"event": "stream.failed"})
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(chunks(), media_type="text/event-stream")


def _is_uuid(value: str) -> bool:
    try:
        uuid.UUID(value)
    except ValueError:
        return False
    return True
