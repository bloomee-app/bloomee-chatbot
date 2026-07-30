"""Thread inspection and deletion."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request, Response
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.api.deps import enforce_rate_limit, require_api_key
from app.api.schemas import ThreadMessage, ThreadResponse, ToolCallModel
from app.errors import ThreadNotFoundError
from app.state_store import delete_thread, get_thread_messages

router = APIRouter()


def _text(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            str(p.get("text", ""))
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        )
    return str(content)


@router.get("/threads/{thread_id}", response_model=ThreadResponse)
async def get_thread(thread_id: str, request: Request) -> ThreadResponse:
    enforce_rate_limit(request, require_api_key(request))
    messages = await get_thread_messages(request.app.state.graph, thread_id)
    if messages is None:
        raise ThreadNotFoundError(f"No thread with id '{thread_id}'.")

    rendered: list[ThreadMessage] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            rendered.append(ThreadMessage(role="user", content=_text(message)))
        elif isinstance(message, AIMessage):
            # Tool names and arguments only -- result payloads stay internal.
            calls = [
                ToolCallModel(name=str(c.get("name", "")), arguments=dict(c.get("args", {}) or {}))
                for c in (getattr(message, "tool_calls", None) or [])
            ]
            rendered.append(
                ThreadMessage(role="assistant", content=_text(message), tool_calls=calls)
            )
        elif isinstance(message, ToolMessage):
            continue

    return ThreadResponse(thread_id=thread_id, messages=rendered)


@router.delete("/threads/{thread_id}", status_code=204)
async def remove_thread(thread_id: str, request: Request) -> Response:
    enforce_rate_limit(request, require_api_key(request))
    await delete_thread(request.app.state.graph, request.app.state.checkpointer, thread_id)
    return Response(status_code=204)
