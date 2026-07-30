"""Durable conversation state against a real Postgres.

The headline case is GC-07: a clarifying question asked on one turn is resolved
by the reply on the next. That requires history to survive between requests.
"""

from __future__ import annotations

import os
import uuid
from typing import Any

import httpx
import pytest
import respx
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.config import Settings
from app.graph.build import build_graph
from app.state_store import delete_thread, get_thread_messages, open_checkpointer
from app.tools.ndvi_client import NdviClient
from app.tools.regions import RegionCache
from app.tools.registry import TOOL_LIST_REGIONS, TOOL_PREDICT
from tests.conftest import FROZEN_NOW
from tests.fakes import ScriptedChatModel, StubRetriever, tool_call
from tests.fixtures import PREDICT_PAYLOAD, REGIONS_PAYLOAD

pytestmark = pytest.mark.integration

POSTGRES_DSN = os.getenv(
    "POSTGRES_DSN", "postgresql://bloomee:bloomee@localhost:55432/bloomee_chat"
)
BASE = "https://ndvi.test"


@pytest.fixture
def settings() -> Settings:
    return Settings(
        openrouter_api_key="k",
        openai_api_key="k",
        ndvi_api_base_url=BASE,
        postgres_dsn=POSTGRES_DSN,
        history_max_turns=8,
        _env_file=None,  # type: ignore[call-arg]
    )


def _mock_upstream() -> None:
    respx.get(f"{BASE}/regions").mock(return_value=httpx.Response(200, json=REGIONS_PAYLOAD))
    respx.get(f"{BASE}/predict/netherlands_tulips").mock(
        return_value=httpx.Response(200, json=PREDICT_PAYLOAD)
    )
    respx.get(f"{BASE}/predict/japan_cherry").mock(
        return_value=httpx.Response(200, json=PREDICT_PAYLOAD)
    )


def _cfg(thread: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread}}


async def test_postgres_checkpointer_is_used_when_reachable(settings: Settings) -> None:
    async with open_checkpointer(settings) as backend:
        checkpointer, pool = backend.checkpointer, backend.lock_pool or backend.pool
        assert pool is not None, "expected a live Postgres pool"
        assert type(checkpointer).__name__ == "AsyncPostgresSaver"


async def test_history_survives_between_graph_invocations(settings: Settings) -> None:
    thread = str(uuid.uuid4())
    client = NdviClient(settings)
    model = ScriptedChatModel(
        responses=[AIMessage(content="first reply"), AIMessage(content="second reply")],
        calls=[],
    )

    async with open_checkpointer(settings) as backend:
        checkpointer = backend.checkpointer
        graph = build_graph(
            settings=settings,
            retriever=StubRetriever(),  # type: ignore[arg-type]
            region_cache=RegionCache(client, 900),
            ndvi_client=client,
            checkpointer=checkpointer,
            llm=model,
            now_provider=lambda: FROZEN_NOW,
        )
        await graph.ainvoke({"messages": [HumanMessage(content="turn one")]}, _cfg(thread))
        await graph.ainvoke({"messages": [HumanMessage(content="turn two")]}, _cfg(thread))

        stored = await get_thread_messages(graph, thread)

    assert stored is not None
    texts = [str(m.content) for m in stored]
    assert texts[:2] == ["turn one", "first reply"]
    assert "turn two" in texts
    # The second model call must have seen the first exchange.
    assert "turn one" in [str(m.content) for m in model.calls[-1]]

    await client.aclose()


@respx.mock
async def test_clarifying_question_resolves_on_the_next_turn(settings: Settings) -> None:
    """The capability the previous implementation could not provide.

    Turn 1 asks which region; turn 2 answers "netherlands"; the agent must
    resolve that against history and issue a prediction.
    """
    _mock_upstream()
    thread = str(uuid.uuid4())
    client = NdviClient(settings)
    model = ScriptedChatModel(
        responses=[
            tool_call(TOOL_LIST_REGIONS, {}, "c1"),
            AIMessage(content="Which region? Options include japan_cherry, netherlands_tulips."),
            tool_call(TOOL_PREDICT, {"region": "netherlands_tulips"}, "c2"),
            AIMessage(content="netherlands_tulips, 2026-07-30, NDVI 0.38, Early Bloom."),
        ],
        calls=[],
    )

    async with open_checkpointer(settings) as backend:
        checkpointer = backend.checkpointer
        graph = build_graph(
            settings=settings,
            retriever=StubRetriever(),  # type: ignore[arg-type]
            region_cache=RegionCache(client, 900),
            ndvi_client=client,
            checkpointer=checkpointer,
            llm=model,
            now_provider=lambda: FROZEN_NOW,
        )

        first = await graph.ainvoke(
            {"messages": [HumanMessage(content="What's the NDVI right now?")]}, _cfg(thread)
        )
        assert "Which region?" in str(first["messages"][-1].content)

        second = await graph.ainvoke(
            {"messages": [HumanMessage(content="netherlands")]}, _cfg(thread)
        )

    # The follow-up turn must see the clarifying question it is answering.
    third_call_texts = [str(m.content) for m in model.calls[2]]
    assert any("Which region?" in t for t in third_call_texts)
    assert "netherlands" in third_call_texts

    assert "Early Bloom" in str(second["messages"][-1].content)
    await client.aclose()


@respx.mock
async def test_tool_pairs_stay_intact_across_a_long_thread(settings: Settings) -> None:
    _mock_upstream()
    thread = str(uuid.uuid4())
    client = NdviClient(settings)
    responses: list[AIMessage] = []
    for i in range(20):
        responses.append(tool_call(TOOL_PREDICT, {"region": "japan_cherry"}, f"c{i}"))
        responses.append(AIMessage(content=f"answer {i}"))

    async with open_checkpointer(settings) as backend:
        checkpointer = backend.checkpointer
        graph = build_graph(
            settings=settings,
            retriever=StubRetriever(),  # type: ignore[arg-type]
            region_cache=RegionCache(client, 900),
            ndvi_client=client,
            checkpointer=checkpointer,
            llm=ScriptedChatModel(responses=responses, calls=[]),
            now_provider=lambda: FROZEN_NOW,
        )
        for i in range(20):
            await graph.ainvoke({"messages": [HumanMessage(content=f"turn {i}")]}, _cfg(thread))
        stored = await get_thread_messages(graph, thread)

    assert stored is not None
    pending: set[str] = set()
    for message in stored:
        if isinstance(message, AIMessage) and message.tool_calls:
            pending.update(str(c["id"]) for c in message.tool_calls)
        elif isinstance(message, ToolMessage):
            assert str(message.tool_call_id) in pending, "orphaned tool result persisted"

    await client.aclose()


async def test_threads_are_isolated_in_storage(settings: Settings) -> None:
    a, b = str(uuid.uuid4()), str(uuid.uuid4())
    client = NdviClient(settings)

    async with open_checkpointer(settings) as backend:
        checkpointer = backend.checkpointer
        graph = build_graph(
            settings=settings,
            retriever=StubRetriever(),  # type: ignore[arg-type]
            region_cache=RegionCache(client, 900),
            ndvi_client=client,
            checkpointer=checkpointer,
            llm=ScriptedChatModel(responses=[AIMessage(content="ok")], calls=[]),
            now_provider=lambda: FROZEN_NOW,
        )
        await graph.ainvoke({"messages": [HumanMessage(content="secret a")]}, _cfg(a))
        await graph.ainvoke({"messages": [HumanMessage(content="secret b")]}, _cfg(b))

        stored_a = await get_thread_messages(graph, a)
        stored_b = await get_thread_messages(graph, b)

    assert stored_a is not None and stored_b is not None
    assert "secret b" not in [str(m.content) for m in stored_a]
    assert "secret a" not in [str(m.content) for m in stored_b]
    await client.aclose()


async def test_unknown_thread_has_no_state(settings: Settings) -> None:
    client = NdviClient(settings)
    async with open_checkpointer(settings) as backend:
        checkpointer = backend.checkpointer
        graph = build_graph(
            settings=settings,
            retriever=StubRetriever(),  # type: ignore[arg-type]
            region_cache=RegionCache(client, 900),
            ndvi_client=client,
            checkpointer=checkpointer,
            llm=ScriptedChatModel(responses=[AIMessage(content="ok")], calls=[]),
            now_provider=lambda: FROZEN_NOW,
        )
        assert await get_thread_messages(graph, str(uuid.uuid4())) is None
    await client.aclose()


async def test_delete_removes_state_and_is_idempotent(settings: Settings) -> None:
    thread = str(uuid.uuid4())
    client = NdviClient(settings)

    async with open_checkpointer(settings) as backend:
        checkpointer = backend.checkpointer
        graph = build_graph(
            settings=settings,
            retriever=StubRetriever(),  # type: ignore[arg-type]
            region_cache=RegionCache(client, 900),
            ndvi_client=client,
            checkpointer=checkpointer,
            llm=ScriptedChatModel(responses=[AIMessage(content="ok")], calls=[]),
            now_provider=lambda: FROZEN_NOW,
        )
        await graph.ainvoke({"messages": [HumanMessage(content="hello")]}, _cfg(thread))
        assert await get_thread_messages(graph, thread) is not None

        await delete_thread(graph, checkpointer, thread)
        assert await get_thread_messages(graph, thread) is None

        # Deleting again must not raise.
        await delete_thread(graph, checkpointer, thread)
        await delete_thread(graph, checkpointer, str(uuid.uuid4()))

    await client.aclose()


async def test_falls_back_to_memory_when_postgres_is_unreachable(settings: Settings) -> None:
    # Answers must keep working; only durability is lost.
    broken = settings.model_copy(
        update={"postgres_dsn": "postgresql://nobody:nobody@127.0.0.1:1/nothing"}
    )
    async with open_checkpointer(broken) as backend:
        checkpointer, pool = backend.checkpointer, backend.pool
        assert pool is None
        assert type(checkpointer).__name__ == "InMemorySaver"


async def test_no_dsn_configured_uses_memory(settings: Settings) -> None:
    async with open_checkpointer(settings.model_copy(update={"postgres_dsn": ""})) as backend:
        checkpointer, pool = backend.checkpointer, backend.pool
        assert pool is None
        assert type(checkpointer).__name__ == "InMemorySaver"
