"""Graph nodes: retrieve, agent, respond."""

from __future__ import annotations

import time
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable

from app.config import Settings
from app.graph.history import build_retrieval_query, window
from app.graph.prompts import build_system_message
from app.graph.state import ChatState
from app.messages import message_text
from app.observability import ITERATIONS_EXHAUSTED, LLM_DURATION, UPSTREAM_ERRORS, get_logger
from app.rag.render import build_citations, render_context
from app.rag.retriever import Retriever
from app.tools.registry import TOOL_NAMES

log = get_logger(__name__)

EXHAUSTED_NOTE = (
    "I could not complete that lookup. Please try again, or narrow the question to "
    "one region and date."
)


def make_retrieve_node(settings: Settings, retriever: Retriever) -> Any:
    """Retrieval runs unconditionally on every turn.

    It is a node rather than a tool precisely so the model cannot skip it.
    """

    async def retrieve(state: ChatState) -> dict[str, Any]:
        messages = list(state.get("messages", []))
        query = build_retrieval_query(messages)
        if not query:
            return {"context_block": "", "citations": [], "degraded": []}

        result = await retriever.retrieve(query)
        block = render_context(result.documents, max_tokens=settings.context_max_tokens)
        citations = [c.to_dict() for c in build_citations(result.documents)]

        log.info(
            "retrieval complete",
            extra={
                "event": "retrieval.done",
                "doc_ids": [d.metadata.get("doc_id") for d in result.documents],
                "degraded": result.degraded,
            },
        )
        return {"context_block": block, "citations": citations, "degraded": result.degraded}

    return retrieve


def make_agent_node(settings: Settings, llm: Runnable[list[BaseMessage], BaseMessage]) -> Any:
    async def agent(state: ChatState) -> dict[str, Any]:
        history = window(list(state.get("messages", [])), max_turns=settings.history_max_turns)
        system = SystemMessage(content=build_system_message(state.get("context_block", "")))

        started = time.perf_counter()
        try:
            reply = await llm.ainvoke([system, *history])
        except Exception as exc:
            UPSTREAM_ERRORS.labels(service="openrouter", status=type(exc).__name__).inc()
            raise
        finally:
            LLM_DURATION.observe(time.perf_counter() - started)

        return {"messages": [reply], "iterations": state.get("iterations", 0) + 1}

    return agent


#: Sent in place of a tool result the loop never got round to running. Phrased as
#: an error so the model cannot mistake it for data.
UNANSWERED_TOOL_RESULT = (
    '{"error": "not_executed", "detail": "The iteration budget was exhausted '
    'before this tool ran."}'
)


def make_respond_node(settings: Settings) -> Any:
    async def respond(state: ChatState) -> dict[str, Any]:
        messages = list(state.get("messages", []))
        last = messages[-1] if messages else None

        # Hitting the iteration ceiling must still yield a usable message rather
        # than an empty one or a raw error.
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            ITERATIONS_EXHAUSTED.inc()

            # Every requested call must be answered before the turn ends.
            # Leaving one unanswered persists a message sequence that
            # OpenAI-compatible endpoints reject outright, which would make the
            # thread permanently unusable on its next turn.
            closers: list[BaseMessage] = [
                ToolMessage(
                    content=UNANSWERED_TOOL_RESULT,
                    tool_call_id=str(call.get("id", "")),
                    name=str(call.get("name", "unknown")),
                )
                for call in last.tool_calls
            ]
            text = message_text(last)
            closers.append(AIMessage(content=f"{text} {EXHAUSTED_NOTE}".strip()))
            return {"messages": closers}
        return {}

    return respond


def make_router(settings: Settings) -> Any:
    def router(state: ChatState) -> str:
        messages = state.get("messages", [])
        last = messages[-1] if messages else None
        if not isinstance(last, AIMessage) or not getattr(last, "tool_calls", None):
            return "respond"
        if state.get("iterations", 0) >= settings.agent_max_iterations:
            return "respond"
        return "tools"

    return router


def correct_unknown_tool_calls(message: AIMessage) -> list[ToolMessage]:
    """Corrective results for calls to tools that do not exist.

    A small model occasionally invents a tool name; answering with the valid set
    lets the loop recover instead of raising.
    """
    corrections: list[ToolMessage] = []
    for call in getattr(message, "tool_calls", None) or []:
        name = str(call.get("name", ""))
        if name in TOOL_NAMES:
            continue
        corrections.append(
            ToolMessage(
                content=(
                    f"No tool named '{name}'. Available tools: {', '.join(sorted(TOOL_NAMES))}."
                ),
                tool_call_id=str(call.get("id", "")),
                name=name or "unknown",
            )
        )
    return corrections


__all__ = [
    "EXHAUSTED_NOTE",
    "correct_unknown_tool_calls",
    "make_agent_node",
    "make_respond_node",
    "make_retrieve_node",
    "make_router",
]
