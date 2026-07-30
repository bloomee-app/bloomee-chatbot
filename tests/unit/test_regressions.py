"""Regressions for defects found in review.

Each test names the failure it prevents. All of these passed a green suite before
the fix, so the assertions are written against observable behaviour rather than
against the implementation.
"""

from __future__ import annotations

import httpx
import pytest
import respx
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.api.runner import TurnRunner, _collect_tool_calls, _usage_of
from app.api.sse import Event
from app.config import Settings
from app.graph.build import build_graph
from app.rag.rerank import OpenRouterRerank
from app.tools.compact import FORECAST_FULL_LIMIT, compact_forecast
from app.tools.ndvi_client import NdviClient
from app.tools.regions import RegionCache
from app.tools.registry import TOOL_PREDICT
from tests.conftest import FROZEN_NOW
from tests.fakes import ScriptedChatModel, StubRetriever, tool_call
from tests.fixtures import PREDICT_PAYLOAD, REGIONS_PAYLOAD
from tests.unit.test_history import openai_violations

BASE = "https://ndvi.test"
RERANK_URL = "https://openrouter.ai/api/v1/rerank"


def _graph(settings: Settings, responses: list[AIMessage]) -> object:
    client = NdviClient(settings)
    return build_graph(
        settings=settings,
        retriever=StubRetriever(),  # type: ignore[arg-type]
        region_cache=RegionCache(client, 900),
        ndvi_client=client,
        checkpointer=InMemorySaver(),
        llm=ScriptedChatModel(responses=responses, calls=[]),
        now_provider=lambda: FROZEN_NOW,
    )


def _mock_upstream() -> None:
    respx.get(f"{BASE}/regions").mock(return_value=httpx.Response(200, json=REGIONS_PAYLOAD))
    respx.get(f"{BASE}/predict/japan_cherry").mock(
        return_value=httpx.Response(200, json=PREDICT_PAYLOAD)
    )


# --- exhausted iteration loop must not poison the thread ------------------


@respx.mock
async def test_exhaustion_leaves_a_valid_message_history(settings: Settings) -> None:
    """Previously the responder appended a note while leaving the model's
    tool_calls unanswered, which an OpenAI-compatible endpoint rejects outright
    -- bricking the thread for every subsequent turn."""
    _mock_upstream()
    bounded = settings.model_copy(update={"agent_max_iterations": 2})
    graph = _graph(
        bounded,
        [tool_call(TOOL_PREDICT, {"region": "japan_cherry"}, f"call_{i}") for i in range(10)],
    )
    state = await graph.ainvoke(  # type: ignore[attr-defined]
        {"messages": [HumanMessage(content="loop")]}, {"configurable": {"thread_id": "ex1"}}
    )

    assert not openai_violations(state["messages"]), "persisted history is unusable"


@respx.mock
async def test_thread_survives_a_turn_after_exhaustion(settings: Settings) -> None:
    _mock_upstream()
    bounded = settings.model_copy(update={"agent_max_iterations": 2})
    graph = _graph(
        bounded,
        [
            *[tool_call(TOOL_PREDICT, {"region": "japan_cherry"}, f"c{i}") for i in range(6)],
            AIMessage(content="recovered"),
        ],
    )
    cfg = {"configurable": {"thread_id": "ex2"}}
    await graph.ainvoke({"messages": [HumanMessage(content="loop")]}, cfg)  # type: ignore[attr-defined]
    state = await graph.ainvoke(  # type: ignore[attr-defined]
        {"messages": [HumanMessage(content="are you there?")]}, cfg
    )

    assert not openai_violations(state["messages"])
    assert isinstance(state["messages"][-1], AIMessage)


# --- reranker index handling ----------------------------------------------


@respx.mock
@pytest.mark.parametrize("bad_index", [-1, -2, 12, 999])
async def test_out_of_range_index_degrades(settings: Settings, bad_index: int) -> None:
    """Python accepts a negative index happily, so documents[-1] silently
    returned a document the reranker never chose -- reported as healthy."""
    docs = [Document(page_content=f"chunk {i}", metadata={"score": 1 - i / 100}) for i in range(12)]
    respx.post(RERANK_URL).mock(
        return_value=httpx.Response(200, json={"results": [{"index": bad_index}]})
    )
    result, degraded = await OpenRouterRerank(settings=settings).rerank_with_status(docs, "q")

    assert degraded is True
    assert [d.page_content for d in result] == [f"chunk {i}" for i in range(4)]


@respx.mock
async def test_duplicate_indices_degrade(settings: Settings) -> None:
    docs = [Document(page_content=f"chunk {i}", metadata={"score": 1 - i / 100}) for i in range(12)]
    respx.post(RERANK_URL).mock(
        return_value=httpx.Response(200, json={"results": [{"index": 0}] * 4})
    )
    result, degraded = await OpenRouterRerank(settings=settings).rerank_with_status(docs, "q")

    assert degraded is True
    assert len({d.page_content for d in result}) == 4, "context collapsed to one chunk"


@respx.mock
async def test_non_numeric_score_degrades_rather_than_raising(settings: Settings) -> None:
    """float() sat outside the try, so a string score escaped and 500ed the turn."""
    docs = [Document(page_content=f"chunk {i}", metadata={"score": 1.0}) for i in range(12)]
    respx.post(RERANK_URL).mock(
        return_value=httpx.Response(
            200, json={"results": [{"index": 0, "relevance_score": "high"}]}
        )
    )
    result, degraded = await OpenRouterRerank(settings=settings).rerank_with_status(docs, "q")

    assert degraded is True
    assert len(result) == 4


# --- tool-call correlation -------------------------------------------------


def test_parallel_same_tool_failures_are_not_lost() -> None:
    """Matching results to calls by tool name collapsed two parallel calls onto
    one entry, so an upstream failure was reported to the client as success."""
    messages = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "predict", "args": {"region": "a"}, "id": "1", "type": "tool_call"},
                {"name": "predict", "args": {"region": "b"}, "id": "2", "type": "tool_call"},
            ],
        ),
        ToolMessage(
            content='{"error": "upstream_timeout", "detail": "slow"}',
            tool_call_id="1",
            name="predict",
        ),
        ToolMessage(content='{"ndvi_score": 0.4}', tool_call_id="2", name="predict"),
    ]
    calls = _collect_tool_calls(messages)

    assert [c["ok"] for c in calls] == [False, True]
    assert calls[0]["arguments"]["region"] == "a"


def test_a_legitimate_error_substring_is_not_a_failure() -> None:
    messages = [
        AIMessage(
            content="", tool_calls=[{"name": "t", "args": {}, "id": "1", "type": "tool_call"}]
        ),
        ToolMessage(content='{"note": "no error was observed"}', tool_call_id="1", name="t"),
    ]
    assert _collect_tool_calls(messages)[0]["ok"] is True


@respx.mock
async def test_tool_calls_do_not_leak_across_turns(settings: Settings) -> None:
    """ainvoke returns the whole thread, so turn 2 reported turn 1's calls."""
    _mock_upstream()
    graph = _graph(
        settings,
        [
            tool_call(TOOL_PREDICT, {"region": "japan_cherry"}, "t1"),
            AIMessage(content="a1"),
            tool_call(TOOL_PREDICT, {"region": "japan_cherry"}, "t2"),
            AIMessage(content="a2"),
        ],
    )
    runner = TurnRunner(graph, settings)
    await runner.run(message="turn one", thread_id="ct")
    second = await runner.run(message="turn two", thread_id="ct")

    assert len(second.tool_calls) == 1


# --- usage accounting ------------------------------------------------------


def test_usage_is_empty_when_absent_so_it_cannot_clobber() -> None:
    """_usage_of always returned zeros, which are truthy, so the `or` fallback
    was dead and a synthetic message wiped the real token counts."""
    assert _usage_of(AIMessage(content="x")) == {}


def test_real_usage_survives_a_synthetic_trailing_message() -> None:
    real = AIMessage(content="answer")
    real.usage_metadata = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}  # type: ignore[assignment]
    assert _usage_of(real)["total_tokens"] == 120
    assert _usage_of(AIMessage(content="note")) == {}


# --- streaming -------------------------------------------------------------


async def test_answer_streams_incrementally(settings: Settings) -> None:
    """The stream buffered the whole answer and emitted one frame at the end,
    which satisfied the ordering assertion while providing no streaming."""
    graph = _graph(settings, [AIMessage(content="one two three four five six seven eight")])
    deltas = [
        p["text"]
        async for ev, p in TurnRunner(graph, settings).stream(message="q", thread_id="s1")
        if ev is Event.MESSAGE_DELTA
    ]

    assert len(deltas) > 1, "answer arrived as a single frame"
    assert "".join(deltas).strip()


@respx.mock
async def test_tool_events_still_precede_answer_text(settings: Settings) -> None:
    _mock_upstream()
    graph = _graph(
        settings,
        [tool_call(TOOL_PREDICT, {"region": "japan_cherry"}), AIMessage(content="the answer")],
    )
    order = [
        ev
        async for ev, _ in TurnRunner(graph, settings).stream(message="q", thread_id="s2")
        if ev in {Event.TOOL_START, Event.TOOL_END, Event.MESSAGE_DELTA}
    ]

    assert order.index(Event.TOOL_END) < order.index(Event.MESSAGE_DELTA)


@respx.mock
async def test_tool_frames_carry_a_correlation_id(settings: Settings) -> None:
    _mock_upstream()
    graph = _graph(
        settings, [tool_call(TOOL_PREDICT, {"region": "japan_cherry"}), AIMessage(content="x")]
    )
    frames = {
        ev: p
        async for ev, p in TurnRunner(graph, settings).stream(message="q", thread_id="s3")
        if ev in {Event.TOOL_START, Event.TOOL_END}
    }

    assert frames[Event.TOOL_START]["tool_call_id"]
    assert frames[Event.TOOL_END]["tool_call_id"] == frames[Event.TOOL_START]["tool_call_id"]


# --- forecast compaction ---------------------------------------------------


def _forecast(scores: list[float]) -> dict[str, object]:
    return {
        "region": "r",
        "region_name": "R",
        "forecast_start": "2026-07-30",
        "forecast_days": len(scores),
        "model_type": "full",
        "predictions": [
            {"date": f"d{i:02d}", "ndvi_score": s, "bloom_status": "x"}
            for i, s in enumerate(scores)
        ],
    }


def test_sampling_has_no_cliff_at_the_boundary() -> None:
    """15 days used to collapse to 3 entries while 14 returned all 14."""
    at_limit = compact_forecast(_forecast([0.3] * FORECAST_FULL_LIMIT))
    just_over = compact_forecast(_forecast([0.3] * (FORECAST_FULL_LIMIT + 1)))

    assert len(at_limit["predictions"]) == FORECAST_FULL_LIMIT  # type: ignore[arg-type]
    # One extra requested day must not cost most of the answer.
    assert len(just_over["predictions"]) >= FORECAST_FULL_LIMIT // 2  # type: ignore[arg-type]


def test_sample_size_stays_bounded_as_the_horizon_grows() -> None:
    counts = {n: len(compact_forecast(_forecast([0.3] * n))["predictions"]) for n in (30, 60, 90)}  # type: ignore[arg-type]
    assert all(c <= FORECAST_FULL_LIMIT + 4 for c in counts.values()), counts
    assert all(c >= 5 for c in counts.values()), counts


def test_long_forecast_keeps_endpoints_and_extremes() -> None:
    scores = [0.30] * 30
    scores[14] = 0.95
    result = compact_forecast(_forecast(scores))
    dates = {p["date"] for p in result["predictions"]}  # type: ignore[index]

    assert "d00" in dates and "d29" in dates
    assert "d14" in dates, "the peak was dropped"


def test_a_second_bloom_peak_is_retained() -> None:
    """Keeping only the global max hid a second bloom entirely."""
    scores = [0.30] * 30
    scores[3] = 0.80
    scores[17] = 0.79
    dates = {p["date"] for p in compact_forecast(_forecast(scores))["predictions"]}  # type: ignore[index]

    assert "d03" in dates
    assert "d17" in dates, "the second peak vanished"


def test_a_bloom_and_fade_curve_is_not_called_flat() -> None:
    scores = [0.30] * 30
    scores[14] = 0.95
    assert compact_forecast(_forecast(scores))["trend"] != "flat"


@pytest.mark.parametrize("bad", [True, False])
def test_boolean_ndvi_is_dropped_not_laundered(bad: bool) -> None:
    """bool subclasses int, so `true` became a perfect NDVI reading of 1.0."""
    result = compact_forecast(_forecast([bad, 0.3, 0.35]))  # type: ignore[list-item]
    assert result["predictions"][0]["ndvi_score"] is None  # type: ignore[index]
    assert result["ndvi_range"]["max"] <= 0.35  # type: ignore[index]
