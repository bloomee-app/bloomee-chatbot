"""Graph behaviour: routing, retrieval placement, iteration bounds, corrections."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import httpx
import pytest
import respx
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.config import Settings
from app.graph.build import build_graph
from app.graph.nodes import EXHAUSTED_NOTE
from app.graph.prompts import SYSTEM_PROMPT
from app.tools.ndvi_client import NdviClient
from app.tools.regions import RegionCache
from app.tools.registry import TOOL_LIST_REGIONS, TOOL_PREDICT
from tests.conftest import FROZEN_NOW, FROZEN_TODAY
from tests.fakes import ScriptedChatModel, StubRetriever, tool_call
from tests.fixtures import PREDICT_PAYLOAD, REGIONS_PAYLOAD

BASE = "https://ndvi.test"


def _graph(
    settings: Settings,
    responses: list[AIMessage],
    retriever: StubRetriever | None = None,
) -> tuple[Any, ScriptedChatModel, StubRetriever]:
    model = ScriptedChatModel(responses=responses, calls=[])
    retriever = retriever or StubRetriever()
    client = NdviClient(settings)
    graph = build_graph(
        settings=settings,
        retriever=retriever,  # type: ignore[arg-type]
        region_cache=RegionCache(client, 900),
        ndvi_client=client,
        checkpointer=InMemorySaver(),
        llm=model,
        now_provider=lambda: FROZEN_NOW,
    )
    return graph, model, retriever


def _cfg(thread: str = "t1") -> dict[str, Any]:
    return {"configurable": {"thread_id": thread}}


def _mock_upstream() -> respx.Route:
    """Mock the upstream API, returning the predict route for call inspection."""
    respx.get(f"{BASE}/regions").mock(return_value=httpx.Response(200, json=REGIONS_PAYLOAD))
    return respx.get(f"{BASE}/predict/japan_cherry").mock(
        return_value=httpx.Response(200, json=PREDICT_PAYLOAD)
    )


# --- retrieval placement -------------------------------------------------


async def test_retrieval_runs_on_a_conceptual_turn(settings: Settings) -> None:
    graph, model, retriever = _graph(settings, [AIMessage(content="A dense bloom.")])
    await graph.ainvoke({"messages": [HumanMessage(content="what is a superbloom?")]}, _cfg())
    assert retriever.queries == ["what is a superbloom?"]


@respx.mock
async def test_retrieval_also_runs_on_a_pure_tool_turn(settings: Settings) -> None:
    # Retrieval is a node, not a tool: the model cannot skip it.
    _mock_upstream()
    graph, _, retriever = _graph(
        settings,
        [tool_call(TOOL_PREDICT, {"region": "japan_cherry"}), AIMessage(content="done")],
    )
    await graph.ainvoke({"messages": [HumanMessage(content="ndvi japan today")]}, _cfg())
    assert len(retriever.queries) == 1


async def test_context_is_injected_into_the_system_message(settings: Settings) -> None:
    graph, model, _ = _graph(settings, [AIMessage(content="ok")])
    await graph.ainvoke({"messages": [HumanMessage(content="q")]}, _cfg())

    system = model.last_system_message
    assert system.startswith(SYSTEM_PROMPT)
    assert "Reference passage 0" in system
    assert "[1]" in system


async def test_empty_retrieval_leaves_the_prompt_bare(settings: Settings) -> None:
    graph, model, _ = _graph(settings, [AIMessage(content="ok")], StubRetriever(documents=[]))
    await graph.ainvoke({"messages": [HumanMessage(content="q")]}, _cfg())
    assert model.last_system_message == SYSTEM_PROMPT


async def test_citations_are_produced(settings: Settings) -> None:
    graph, _, _ = _graph(settings, [AIMessage(content="ok")])
    state = await graph.ainvoke({"messages": [HumanMessage(content="q")]}, _cfg())
    assert len(state["citations"]) == 4
    assert state["citations"][0]["index"] == 1


async def test_degradation_is_surfaced(settings: Settings) -> None:
    graph, _, _ = _graph(settings, [AIMessage(content="ok")], StubRetriever(degraded=["rerank"]))
    state = await graph.ainvoke({"messages": [HumanMessage(content="q")]}, _cfg())
    assert state["degraded"] == ["rerank"]


# --- tool binding and routing -------------------------------------------


async def test_exactly_four_tools_are_bound(settings: Settings) -> None:
    _, model, _ = _graph(settings, [AIMessage(content="ok")])
    assert len(model.bound_tools) == 4


async def test_no_tool_calls_routes_straight_to_respond(settings: Settings) -> None:
    graph, model, _ = _graph(settings, [AIMessage(content="A dense bloom.")])
    state = await graph.ainvoke({"messages": [HumanMessage(content="q")]}, _cfg())
    assert len(model.calls) == 1
    assert state["messages"][-1].content == "A dense bloom."


@respx.mock
async def test_tool_call_then_answer(settings: Settings) -> None:
    _mock_upstream()
    graph, model, _ = _graph(
        settings,
        [
            tool_call(TOOL_PREDICT, {"region": "japan_cherry"}),
            AIMessage(content="japan_cherry, 2026-07-30, NDVI 0.38, Early Bloom."),
        ],
    )
    state = await graph.ainvoke({"messages": [HumanMessage(content="ndvi japan")]}, _cfg())

    assert len(model.calls) == 2
    tool_messages = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert "Early Bloom" in state["messages"][-1].content


@respx.mock
async def test_omitted_date_is_filled_by_the_tool(settings: Settings) -> None:
    route = _mock_upstream()
    graph, _, _ = _graph(
        settings,
        [tool_call(TOOL_PREDICT, {"region": "japan_cherry"}), AIMessage(content="done")],
    )
    await graph.ainvoke({"messages": [HumanMessage(content="ndvi japan")]}, _cfg())
    assert route.calls.last.request.url.params["date"] == FROZEN_TODAY


# --- iteration bound -----------------------------------------------------


@respx.mock
async def test_iteration_ceiling_terminates_a_runaway_loop(settings: Settings) -> None:
    _mock_upstream()
    bounded = settings.model_copy(update={"agent_max_iterations": 3})
    # A model that always asks for another tool call.
    graph, model, _ = _graph(
        bounded, [tool_call(TOOL_PREDICT, {"region": "japan_cherry"}, "c")] * 20
    )
    state = await graph.ainvoke({"messages": [HumanMessage(content="loop")]}, _cfg())

    assert len(model.calls) <= 3
    assert isinstance(state["messages"][-1], AIMessage)


@respx.mock
async def test_exhausted_loop_still_returns_a_usable_message(settings: Settings) -> None:
    _mock_upstream()
    bounded = settings.model_copy(update={"agent_max_iterations": 2})
    graph, _, _ = _graph(bounded, [tool_call(TOOL_PREDICT, {"region": "japan_cherry"})] * 10)
    state = await graph.ainvoke({"messages": [HumanMessage(content="loop")]}, _cfg())

    final = state["messages"][-1]
    assert final.content.strip(), "must never end on an empty message"
    assert EXHAUSTED_NOTE in final.content


# --- unknown tool correction --------------------------------------------


@respx.mock
async def test_unknown_tool_name_is_corrected_not_raised(settings: Settings) -> None:
    _mock_upstream()
    graph, _, _ = _graph(
        settings,
        [tool_call("search_the_web", {"q": "blooms"}), AIMessage(content="recovered")],
    )
    state = await graph.ainvoke({"messages": [HumanMessage(content="q")]}, _cfg())

    corrections = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert corrections
    assert "No tool named 'search_the_web'" in corrections[0].content
    assert TOOL_PREDICT in corrections[0].content
    assert state["messages"][-1].content == "recovered"


@respx.mock
async def test_mixed_valid_and_invalid_calls_still_run_the_valid_one(
    settings: Settings,
) -> None:
    _mock_upstream()
    mixed = AIMessage(
        content="",
        tool_calls=[
            {"name": TOOL_LIST_REGIONS, "args": {}, "id": "a", "type": "tool_call"},
            {"name": "nonsense", "args": {}, "id": "b", "type": "tool_call"},
        ],
    )
    graph, _, _ = _graph(settings, [mixed, AIMessage(content="ok")])
    state = await graph.ainvoke({"messages": [HumanMessage(content="q")]}, _cfg())

    names = {m.name for m in state["messages"] if isinstance(m, ToolMessage)}
    assert TOOL_LIST_REGIONS in names
    assert "nonsense" in names


# --- memory --------------------------------------------------------------


async def test_history_persists_across_turns(settings: Settings) -> None:
    graph, model, _ = _graph(settings, [AIMessage(content="first"), AIMessage(content="second")])
    await graph.ainvoke({"messages": [HumanMessage(content="turn one")]}, _cfg("mem"))
    await graph.ainvoke({"messages": [HumanMessage(content="turn two")]}, _cfg("mem"))

    second_call = model.calls[-1]
    texts = [str(m.content) for m in second_call]
    assert "turn one" in texts, "the earlier turn must be visible to the model"
    assert "first" in texts


async def test_threads_are_isolated(settings: Settings) -> None:
    graph, model, _ = _graph(settings, [AIMessage(content="a"), AIMessage(content="b")])
    await graph.ainvoke({"messages": [HumanMessage(content="thread one")]}, _cfg("t_a"))
    await graph.ainvoke({"messages": [HumanMessage(content="thread two")]}, _cfg("t_b"))

    assert "thread one" not in [str(m.content) for m in model.calls[-1]]


async def test_follow_up_query_includes_prior_context(settings: Settings) -> None:
    graph, _, retriever = _graph(settings, [AIMessage(content="a"), AIMessage(content="b")])
    await graph.ainvoke({"messages": [HumanMessage(content="what is a superbloom?")]}, _cfg("f"))
    await graph.ainvoke({"messages": [HumanMessage(content="how is it measured?")]}, _cfg("f"))

    assert "superbloom" in retriever.queries[-1]
    assert "measured" in retriever.queries[-1]


@pytest.fixture
def now() -> datetime:
    return FROZEN_NOW
