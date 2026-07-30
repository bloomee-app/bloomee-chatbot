"""Parity checklist.

Twelve behaviours that must survive refactoring. Each is either a deliberate
match with the application this service replaces, or a fix for a defect in it.
Failing one of these is a behavioural change, not a style change.
"""

from __future__ import annotations

import inspect

import httpx
import pytest
import respx
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.config import Settings
from app.graph.build import build_graph
from app.graph.prompts import SYSTEM_PROMPT
from app.rag.rerank import OpenRouterRerank
from app.tools.ndvi_client import NdviClient
from app.tools.regions import RegionCache
from app.tools.registry import (
    TOOL_CURRENT_TIME,
    TOOL_FORECAST,
    TOOL_LIST_REGIONS,
    TOOL_NAMES,
    TOOL_PREDICT,
    build_tools,
)
from tests.conftest import FROZEN_NOW
from tests.fakes import ScriptedChatModel, StubRetriever
from tests.fixtures import PREDICT_PAYLOAD, REGIONS_PAYLOAD

BASE = "https://ndvi.test"


def _tools(settings: Settings) -> dict[str, object]:
    client = NdviClient(settings)
    return {
        t.name: t
        for t in build_tools(
            client=client,
            region_cache=RegionCache(client, 900),
            now_provider=lambda: FROZEN_NOW,
        )
    }


# P1 -- retrieval runs on every turn, unconditionally
async def test_p1_retrieval_is_a_node_not_a_tool(settings: Settings) -> None:
    client = NdviClient(settings)
    retriever = StubRetriever()
    graph = build_graph(
        settings=settings,
        retriever=retriever,  # type: ignore[arg-type]
        region_cache=RegionCache(client, 900),
        ndvi_client=client,
        checkpointer=InMemorySaver(),
        llm=ScriptedChatModel(responses=[AIMessage(content="ok")], calls=[]),
        now_provider=lambda: FROZEN_NOW,
    )
    await graph.ainvoke(
        {"messages": [HumanMessage(content="q")]}, {"configurable": {"thread_id": "p1"}}
    )
    assert retriever.queries, "retrieval must run even when no tool is needed"
    assert not any(w in name for name in TOOL_NAMES for w in ("search", "retriev", "knowledge"))
    await client.aclose()


# P2 -- exactly four context segments reach the model
def test_p2_final_context_size_is_four(settings: Settings) -> None:
    assert settings.retrieval_top_n == 4


# P3 -- no score threshold is applied
def test_p3_no_score_threshold_exists() -> None:
    source = inspect.getsource(OpenRouterRerank)
    assert "score_threshold" not in source
    assert not hasattr(Settings, "score_threshold")


# P4 -- reranking is enabled with the expected model
def test_p4_reranking_defaults_on_with_the_expected_model(settings: Settings) -> None:
    assert settings.rerank_enabled is True
    assert settings.rerank_model == "nvidia/llama-nemotron-rerank-vl-1b-v2:free"


# P5 -- embeddings model
def test_p5_embedding_model(settings: Settings) -> None:
    assert settings.embedding_model == "text-embedding-3-small"
    assert settings.embedding_dimensions == 1536


# P6 -- the prompt keeps its behavioural contract
def test_p6_prompt_contract() -> None:
    assert SYSTEM_PROMPT.startswith("You are the Bloomee Agent.")
    assert "Never invent region codes or numbers. Never fabricate NDVI." in SYSTEM_PROMPT
    assert "No markdown, no emojis" in SYSTEM_PROMPT
    # The resolved conflict: the API verdict wins after a tool call.
    assert "report that value verbatim. It is authoritative" in SYSTEM_PROMPT
    assert "ONLY when no tool was called" in SYSTEM_PROMPT


# P7 -- exactly four tools, with these names
def test_p7_tool_set_is_fixed() -> None:
    assert {
        "current_time",
        "list_regions_regions_get",
        "predict_ndvi_predict__region__get",
        "forecast_ndvi_predict__region__forecast_get",
    } == TOOL_NAMES
    assert len(TOOL_NAMES) == 4


def test_p7_bound_tools_match_the_registry(settings: Settings) -> None:
    assert set(_tools(settings)) == TOOL_NAMES


# P8 -- current_time takes no arguments and returns UTC
async def test_p8_current_time_contract(settings: Settings) -> None:
    tool = _tools(settings)[TOOL_CURRENT_TIME]
    assert tool.args_schema.model_json_schema().get("properties", {}) == {}  # type: ignore[attr-defined]
    value = await tool.ainvoke({})  # type: ignore[attr-defined]
    assert value == FROZEN_NOW.strftime("%Y-%m-%d %H:%M:%S")


# P9 -- weather/image flags are not model-controllable
@respx.mock
async def test_p9_hidden_upstream_flags_are_not_exposed(settings: Settings) -> None:
    respx.get(f"{BASE}/regions").mock(return_value=httpx.Response(200, json=REGIONS_PAYLOAD))
    route = respx.get(f"{BASE}/predict/japan_cherry").mock(
        return_value=httpx.Response(200, json=PREDICT_PAYLOAD)
    )
    tools = _tools(settings)

    for name in (TOOL_PREDICT, TOOL_FORECAST):
        schema = tools[name].args_schema.model_json_schema()["properties"]  # type: ignore[attr-defined]
        assert "include_weather" not in schema
        assert "include_images" not in schema

    await tools[TOOL_PREDICT].ainvoke({"region": "japan_cherry"})  # type: ignore[attr-defined]
    params = route.calls.last.request.url.params
    assert "include_weather" not in params
    assert "include_images" not in params


# P10 -- the final answer is the agent's text, unmodified
async def test_p10_answer_is_passed_through_unmodified(settings: Settings) -> None:
    client = NdviClient(settings)
    text = "japan_cherry, 2026-07-30, NDVI 0.38, Early Bloom."
    graph = build_graph(
        settings=settings,
        retriever=StubRetriever(),  # type: ignore[arg-type]
        region_cache=RegionCache(client, 900),
        ndvi_client=client,
        checkpointer=InMemorySaver(),
        llm=ScriptedChatModel(responses=[AIMessage(content=text)], calls=[]),
        now_provider=lambda: FROZEN_NOW,
    )
    state = await graph.ainvoke(
        {"messages": [HumanMessage(content="q")]}, {"configurable": {"thread_id": "p10"}}
    )
    assert str(state["messages"][-1].content) == text
    await client.aclose()


# P11 -- citations are emitted
async def test_p11_citations_are_emitted(settings: Settings) -> None:
    client = NdviClient(settings)
    graph = build_graph(
        settings=settings,
        retriever=StubRetriever(),  # type: ignore[arg-type]
        region_cache=RegionCache(client, 900),
        ndvi_client=client,
        checkpointer=InMemorySaver(),
        llm=ScriptedChatModel(responses=[AIMessage(content="ok")], calls=[]),
        now_provider=lambda: FROZEN_NOW,
    )
    state = await graph.ainvoke(
        {"messages": [HumanMessage(content="q")]}, {"configurable": {"thread_id": "p11"}}
    )
    assert len(state["citations"]) == 4
    await client.aclose()


# P12 -- disabled features stay absent
def test_p12_disabled_features_are_absent() -> None:
    fields = set(Settings.model_fields)
    for absent in (
        "opening_statement",
        "suggested_questions",
        "speech_to_text",
        "text_to_speech",
        "file_upload",
        "moderation",
        "sensitive_word_avoidance",
    ):
        assert absent not in fields, f"{absent} was never part of the behaviour being matched"


def test_p12_no_file_upload_route(settings: Settings) -> None:
    from app.main import create_app

    # Read the schema directly rather than booting: lifespan would demand real
    # credentials, which this assertion does not need.
    paths = set(create_app(settings).openapi()["paths"])

    assert not any("upload" in p or "file" in p for p in paths)
    assert {"/v1/chat", "/v1/threads/{thread_id}"} <= paths


# --- the four resolved defects -------------------------------------------


@respx.mock
async def test_d1_missing_date_no_longer_reaches_upstream_as_a_422(
    settings: Settings,
) -> None:
    respx.get(f"{BASE}/regions").mock(return_value=httpx.Response(200, json=REGIONS_PAYLOAD))

    def handler(request: httpx.Request) -> httpx.Response:
        if not request.url.params.get("date"):
            return httpx.Response(422, json={"detail": "field required"})
        return httpx.Response(200, json=PREDICT_PAYLOAD)

    respx.get(f"{BASE}/predict/japan_cherry").mock(side_effect=handler)
    result = await _tools(settings)[TOOL_PREDICT].ainvoke({"region": "japan_cherry"})  # type: ignore[attr-defined]
    assert "error" not in result


@respx.mock
async def test_d2_api_bloom_status_is_reported_not_recomputed(settings: Settings) -> None:
    respx.get(f"{BASE}/regions").mock(return_value=httpx.Response(200, json=REGIONS_PAYLOAD))
    respx.get(f"{BASE}/predict/japan_cherry").mock(
        return_value=httpx.Response(200, json=PREDICT_PAYLOAD)
    )
    result = await _tools(settings)[TOOL_PREDICT].ainvoke({"region": "japan_cherry"})  # type: ignore[attr-defined]
    # NDVI 0.3821 is "Early Bloom" upstream but "bloom likely" by the prompt's
    # coarse heuristic; the tool must surface the upstream verdict.
    assert result["bloom_status"] == "Early Bloom"
    assert result["ndvi_score"] == 0.3821


async def test_d3_conversation_state_exists() -> None:
    from app.graph.state import ChatState

    assert "messages" in ChatState.__annotations__


@respx.mock
async def test_d4_confidence_is_rekeyed_as_model_used(settings: Settings) -> None:
    respx.get(f"{BASE}/regions").mock(return_value=httpx.Response(200, json=REGIONS_PAYLOAD))
    respx.get(f"{BASE}/predict/japan_cherry").mock(
        return_value=httpx.Response(200, json=PREDICT_PAYLOAD)
    )
    result = await _tools(settings)[TOOL_PREDICT].ainvoke({"region": "japan_cherry"})  # type: ignore[attr-defined]
    assert "confidence" not in result
    assert result["model_used"].startswith("Using full")
    assert "%" not in result["model_used"]


@pytest.mark.parametrize("name", sorted(TOOL_NAMES))
def test_every_tool_name_is_referenced_where_it_should_be(name: str) -> None:
    if name == TOOL_CURRENT_TIME:
        return
    assert name in SYSTEM_PROMPT
    assert name in {TOOL_LIST_REGIONS, TOOL_PREDICT, TOOL_FORECAST}
