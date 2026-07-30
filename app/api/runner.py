"""Turn execution: drives the graph and yields SSE events.

Ordering is enforced here rather than left to the graph's emission order: answer
deltas are buffered until every tool call for the turn has finished, so a
tool-calling turn never leaks intermediate reasoning as answer text.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.api.sse import Event
from app.config import Settings
from app.messages import message_text
from app.observability import ACTIVE_STREAMS, TOKENS, TTFT, TURN_SECONDS, TURNS, get_logger

log = get_logger(__name__)


@dataclass
class TurnResult:
    thread_id: str
    message_id: str
    text: str = ""
    citations: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    degraded: list[str] = field(default_factory=list)


def _usage_of(message: Any) -> dict[str, int]:
    meta = getattr(message, "usage_metadata", None) or {}
    return {
        "prompt_tokens": int(meta.get("input_tokens", 0)),
        "completion_tokens": int(meta.get("output_tokens", 0)),
        "total_tokens": int(meta.get("total_tokens", 0)),
    }


class TurnRunner:
    def __init__(self, graph: Any, settings: Settings) -> None:
        self._graph = graph
        self._settings = settings

    def _config(self, thread_id: str) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": self._settings.agent_max_iterations * 2 + 6,
        }

    async def run(self, *, message: str, thread_id: str) -> TurnResult:
        started = time.perf_counter()
        result = TurnResult(thread_id=thread_id, message_id=str(uuid.uuid4()))

        state = await self._graph.ainvoke(
            {"messages": [HumanMessage(content=message)], "iterations": 0},
            config=self._config(thread_id),
        )

        result.citations = list(state.get("citations", []))
        result.degraded = list(state.get("degraded", []))
        result.tool_calls = _collect_tool_calls(state.get("messages", []))

        for msg in reversed(state.get("messages", [])):
            if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
                result.text = message_text(msg)
                result.usage = _usage_of(msg)
                break

        turn_type = "tool" if result.tool_calls else "conceptual"
        TURN_SECONDS.labels(turn_type=turn_type).observe(time.perf_counter() - started)
        TURNS.labels(outcome="degraded" if result.degraded else "ok").inc()
        _record_tokens(result.usage)
        return result

    async def stream(
        self, *, message: str, thread_id: str
    ) -> AsyncIterator[tuple[Event, dict[str, Any]]]:
        started = time.perf_counter()
        message_id = str(uuid.uuid4())
        ACTIVE_STREAMS.inc()

        yield Event.MESSAGE_START, {"thread_id": thread_id, "message_id": message_id}

        citations: list[dict[str, Any]] = []
        degraded: list[str] = []
        tool_started: dict[str, float] = {}
        pending_text: list[str] = []
        usage: dict[str, int] = {}
        first_token_at: float | None = None
        turn_type = "conceptual"

        try:
            async for kind, payload in self._graph.astream(
                {"messages": [HumanMessage(content=message)], "iterations": 0},
                config=self._config(thread_id),
                stream_mode=["updates"],
            ):
                if kind != "updates":
                    continue
                for node, update in payload.items():
                    # A node that returns no changes surfaces here as None.
                    if not update:
                        continue
                    if node == "retrieve":
                        citations = list(update.get("citations", []) or [])
                        degraded = list(update.get("degraded", []) or [])
                        continue

                    for msg in update.get("messages", []) or []:
                        if isinstance(msg, AIMessage):
                            if getattr(msg, "tool_calls", None):
                                turn_type = "tool"
                                for call in msg.tool_calls:
                                    name = str(call.get("name", "unknown"))
                                    tool_started[name] = time.perf_counter()
                                    yield (
                                        Event.TOOL_START,
                                        {
                                            "name": name,
                                            "arguments": dict(call.get("args", {}) or {}),
                                        },
                                    )
                            else:
                                if text := message_text(msg):
                                    pending_text.append(text)
                                    if first_token_at is None:
                                        first_token_at = time.perf_counter()
                                usage = _usage_of(msg) or usage
                        elif isinstance(msg, ToolMessage):
                            name = str(msg.name or "unknown")
                            elapsed = time.perf_counter() - tool_started.pop(
                                name, time.perf_counter()
                            )
                            ok = '"error"' not in str(msg.content)
                            frame: dict[str, Any] = {
                                "name": name,
                                "duration_ms": int(elapsed * 1000),
                                "ok": ok,
                            }
                            yield Event.TOOL_END, frame

            # Deltas are emitted only after every tool has settled, so a
            # tool-calling turn never streams intermediate reasoning as answer text.
            for chunk in pending_text:
                yield Event.MESSAGE_DELTA, {"text": chunk}

            yield Event.CITATIONS, {"citations": citations}
            yield (
                Event.DONE,
                {
                    "thread_id": thread_id,
                    "message_id": message_id,
                    "usage": usage
                    or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    "degraded": degraded,
                },
            )
            if first_token_at is not None:
                TTFT.labels(turn_type=turn_type).observe(first_token_at - started)
            TURN_SECONDS.labels(turn_type=turn_type).observe(time.perf_counter() - started)
            TURNS.labels(outcome="degraded" if degraded else "ok").inc()
            _record_tokens(usage)
        finally:
            ACTIVE_STREAMS.dec()


def _collect_tool_calls(messages: list[Any]) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, AIMessage):
            for call in getattr(msg, "tool_calls", None) or []:
                calls.append(
                    {
                        "name": str(call.get("name", "")),
                        "arguments": dict(call.get("args", {}) or {}),
                        "ok": True,
                    }
                )
        elif isinstance(msg, ToolMessage):
            name = str(msg.name or "")
            for call in reversed(calls):
                if call["name"] == name:
                    call["ok"] = '"error"' not in str(msg.content)
                    break
    return calls


def _record_tokens(usage: dict[str, int]) -> None:
    if usage.get("prompt_tokens"):
        TOKENS.labels(direction="input").inc(usage["prompt_tokens"])
    if usage.get("completion_tokens"):
        TOKENS.labels(direction="output").inc(usage["completion_tokens"])


__all__ = ["TurnResult", "TurnRunner"]
