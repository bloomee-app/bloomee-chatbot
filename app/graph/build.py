"""Graph assembly.

    retrieve → agent ⇄ tools → respond

Compiled once per process and reused; compiling per request would add latency
and churn the checkpointer for no benefit.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from app.config import Settings
from app.graph.nodes import (
    correct_unknown_tool_calls,
    make_agent_node,
    make_respond_node,
    make_retrieve_node,
    make_router,
)
from app.graph.state import ChatState
from app.llm import build_llm
from app.rag.retriever import Retriever
from app.tools.ndvi_client import NdviClient
from app.tools.regions import RegionCache
from app.tools.registry import TOOL_NAMES, build_tools


def build_graph(
    *,
    settings: Settings,
    retriever: Retriever,
    region_cache: RegionCache,
    ndvi_client: NdviClient,
    checkpointer: Any = None,
    llm: BaseChatModel | None = None,
    now_provider: Any = None,
) -> Any:
    now_provider = now_provider or (lambda: datetime.now(UTC))
    tools = build_tools(client=ndvi_client, region_cache=region_cache, now_provider=now_provider)
    assert {t.name for t in tools} == TOOL_NAMES

    model = llm or build_llm(settings)
    bound = model.bind_tools(tools)

    tool_node = ToolNode(tools)

    async def tools_with_correction(state: ChatState) -> dict[str, Any]:
        messages = list(state.get("messages", []))
        last = messages[-1] if messages else None

        if isinstance(last, AIMessage) and (corrections := correct_unknown_tool_calls(last)):
            known = [c for c in (last.tool_calls or []) if c.get("name") in TOOL_NAMES]
            if not known:
                return {"messages": corrections}
            trimmed = AIMessage(content=last.content, tool_calls=known, id=last.id)
            result = await tool_node.ainvoke({"messages": [*messages[:-1], trimmed]})
            return {"messages": [*corrections, *result["messages"]]}

        result = await tool_node.ainvoke(state)
        return {"messages": result["messages"]}

    builder: StateGraph[ChatState, None, ChatState, ChatState] = StateGraph(ChatState)
    builder.add_node("retrieve", make_retrieve_node(settings, retriever))
    builder.add_node("agent", make_agent_node(settings, bound))
    builder.add_node("tools", tools_with_correction)
    builder.add_node("respond", make_respond_node(settings))

    builder.set_entry_point("retrieve")
    builder.add_edge("retrieve", "agent")
    builder.add_conditional_edges(
        "agent", make_router(settings), {"tools": "tools", "respond": "respond"}
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("respond", END)

    return builder.compile(checkpointer=checkpointer)


__all__ = ["build_graph"]
