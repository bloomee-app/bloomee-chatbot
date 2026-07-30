"""Turn execution: drives the graph and yields SSE events.

Ordering is enforced here rather than left to the graph's emission order: answer
deltas are buffered until every tool call for the turn has finished, so a
tool-calling turn never leaks intermediate reasoning as answer text.
"""

from __future__ import annotations

import json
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
    """Token usage, or an empty dict when the message carries none.

    Empty rather than zeros: a synthetic message with no usage_metadata must not
    clobber the real figures from the turn that produced them.
    """
    meta = getattr(message, "usage_metadata", None)
    if not meta:
        return {}
    return {
        "prompt_tokens": int(meta.get("input_tokens", 0)),
        "completion_tokens": int(meta.get("output_tokens", 0)),
        "total_tokens": int(meta.get("total_tokens", 0)),
    }


def _tool_failed(content: Any) -> bool:
    """Whether a tool result carries the typed error shape."""
    text = content if isinstance(content, str) else str(content)
    try:
        payload = json.loads(text)
    except (ValueError, TypeError):
        return False
    return isinstance(payload, dict) and "error" in payload


class TurnRunner:
    def __init__(self, graph: Any, settings: Settings) -> None:
        self._graph = graph
        self._settings = settings

    def _config(self, thread_id: str) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": self._settings.agent_max_iterations * 2 + 6,
        }

    async def _message_count(self, thread_id: str) -> int:
        """How many messages the thread held before this turn."""
        try:
            snapshot = await self._graph.aget_state(self._config(thread_id))
        except Exception:
            return 0
        if snapshot is None or not snapshot.values:
            return 0
        return len(snapshot.values.get("messages") or [])

    async def run(self, *, message: str, thread_id: str) -> TurnResult:
        started = time.perf_counter()
        result = TurnResult(thread_id=thread_id, message_id=str(uuid.uuid4()))

        # ainvoke returns the whole accumulated thread, so the messages this turn
        # produced have to be sliced off the end -- otherwise turn 3 reports the
        # tool calls from turns 1 and 2 as its own.
        prior = await self._message_count(thread_id)

        state = await self._graph.ainvoke(
            {"messages": [HumanMessage(content=message)], "iterations": 0},
            config=self._config(thread_id),
        )

        messages = list(state.get("messages", []))
        this_turn = messages[prior:] if prior < len(messages) else messages

        result.citations = list(state.get("citations", []))
        result.degraded = list(state.get("degraded", []))
        result.tool_calls = _collect_tool_calls(this_turn)

        for msg in reversed(this_turn):
            if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
                result.text = message_text(msg)
                result.usage = _usage_of(msg) or result.usage
                break
        if not result.usage:
            for msg in reversed(this_turn):
                if found := _usage_of(msg):
                    result.usage = found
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
        # Keyed by tool_call_id, not name: parallel calls to the same tool are
        # routine here, and keying by name makes them overwrite each other.
        tool_started: dict[str, tuple[str, float]] = {}
        usage: dict[str, int] = {}
        first_token_at: float | None = None
        turn_type = "conceptual"
        outcome = "ok"
        #: Token chunks are held only while a tool call is outstanding, so
        #: intermediate reasoning never reaches the client as answer text.
        tools_outstanding = 0
        buffered: list[str] = []

        try:
            async for kind, payload in self._graph.astream(
                {"messages": [HumanMessage(content=message)], "iterations": 0},
                config=self._config(thread_id),
                stream_mode=["updates", "messages"],
            ):
                if kind == "messages":
                    chunk, meta = payload
                    if meta.get("langgraph_node") != "agent":
                        continue
                    text = message_text(chunk)
                    if not text or getattr(chunk, "tool_call_chunks", None):
                        continue
                    if tools_outstanding:
                        buffered.append(text)
                        continue
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    yield Event.MESSAGE_DELTA, {"text": text}
                    continue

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
                                buffered.clear()  # was intermediate, not the answer
                                for call in msg.tool_calls:
                                    call_id = str(call.get("id", ""))
                                    name = str(call.get("name", "unknown"))
                                    tool_started[call_id] = (name, time.perf_counter())
                                    tools_outstanding += 1
                                    yield (
                                        Event.TOOL_START,
                                        {
                                            "tool_call_id": call_id,
                                            "name": name,
                                            "arguments": dict(call.get("args", {}) or {}),
                                        },
                                    )
                            elif found := _usage_of(msg):
                                usage = found
                        elif isinstance(msg, ToolMessage):
                            call_id = str(msg.tool_call_id)
                            name, began = tool_started.pop(
                                call_id, (str(msg.name or "unknown"), time.perf_counter())
                            )
                            tools_outstanding = max(0, tools_outstanding - 1)
                            yield (
                                Event.TOOL_END,
                                {
                                    "tool_call_id": call_id,
                                    "name": name,
                                    "duration_ms": int((time.perf_counter() - began) * 1000),
                                    "ok": not _tool_failed(msg.content),
                                },
                            )

            for chunk_text in buffered:  # answer text produced while tools were pending
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                yield Event.MESSAGE_DELTA, {"text": chunk_text}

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
        except BaseException:
            # Covers cancellation on client disconnect as well as failure.
            outcome = "error"
            raise
        finally:
            ACTIVE_STREAMS.dec()
            # Recorded here rather than on the success path: otherwise the
            # slowest turns -- the ones that failed or timed out -- are the exact
            # ones missing from the latency and error metrics.
            if first_token_at is not None:
                TTFT.labels(turn_type=turn_type).observe(first_token_at - started)
            TURN_SECONDS.labels(turn_type=turn_type).observe(time.perf_counter() - started)
            if outcome == "ok" and degraded:
                outcome = "degraded"
            TURNS.labels(outcome=outcome).inc()
            _record_tokens(usage)


def _collect_tool_calls(messages: list[Any]) -> list[dict[str, Any]]:
    """Tool calls with their outcomes, correlated by id.

    Matching a result to a request by tool *name* silently loses failures when
    the agent calls one tool twice in a step -- which is the ordinary case for
    comparing two regions.
    """
    calls: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}

    for msg in messages:
        if isinstance(msg, AIMessage):
            for call in getattr(msg, "tool_calls", None) or []:
                entry = {
                    "name": str(call.get("name", "")),
                    "arguments": dict(call.get("args", {}) or {}),
                    "ok": True,
                }
                calls.append(entry)
                if call_id := str(call.get("id", "")):
                    by_id[call_id] = entry
        elif isinstance(msg, ToolMessage):
            matched = by_id.get(str(msg.tool_call_id))
            if matched is not None:
                matched["ok"] = not _tool_failed(msg.content)
    return calls


def _record_tokens(usage: dict[str, int]) -> None:
    if usage.get("prompt_tokens"):
        TOKENS.labels(direction="input").inc(usage["prompt_tokens"])
    if usage.get("completion_tokens"):
        TOKENS.labels(direction="output").inc(usage["completion_tokens"])


__all__ = ["TurnResult", "TurnRunner"]
