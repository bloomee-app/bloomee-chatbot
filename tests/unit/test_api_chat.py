"""Chat endpoint: SSE ordering, non-streaming parity, auth and limits."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
import respx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.api import routes_chat, routes_threads
from app.api.deps import reset_limiter
from app.api.sse import Event
from app.config import Settings, get_settings, reset_settings_cache
from app.errors import ApiErrorCode, BloomeeError
from app.graph.build import build_graph
from app.main import create_app
from app.tools.ndvi_client import NdviClient
from app.tools.regions import RegionCache
from app.tools.registry import TOOL_PREDICT
from tests.conftest import FROZEN_NOW
from tests.fakes import ScriptedChatModel, StubRetriever, tool_call
from tests.fixtures import PREDICT_PAYLOAD, REGIONS_PAYLOAD

BASE = "https://ndvi.test"


def _build_app(settings: Settings, responses: list[AIMessage]) -> FastAPI:
    reset_limiter()
    reset_settings_cache()
    get_settings.cache_clear()

    app = FastAPI()

    @app.middleware("http")
    async def request_id(request: Any, call_next: Any) -> Any:
        request.state.request_id = "test-request"
        return await call_next(request)

    @app.exception_handler(BloomeeError)
    async def handler(request: Any, exc: BloomeeError) -> Any:
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=exc.status_code, content=exc.envelope("test-request"))

    app.include_router(routes_chat.router, prefix="/v1")
    app.include_router(routes_threads.router, prefix="/v1")

    client = NdviClient(settings)
    model = ScriptedChatModel(responses=responses, calls=[])
    checkpointer = InMemorySaver()
    app.state.checkpointer = checkpointer
    app.state.graph = build_graph(
        settings=settings,
        retriever=StubRetriever(),  # type: ignore[arg-type]
        region_cache=RegionCache(client, 900),
        ndvi_client=client,
        checkpointer=checkpointer,
        llm=model,
        now_provider=lambda: FROZEN_NOW,
    )
    app.state.model = model
    return app


def _events(text: str) -> list[tuple[str, dict[str, Any]]]:
    parsed: list[tuple[str, dict[str, Any]]] = []
    for block in text.split("\n\n"):
        if not block.strip() or block.startswith(":"):
            continue
        name = payload = None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[7:].strip()
            elif line.startswith("data: "):
                payload = json.loads(line[6:])
        if name is not None:
            parsed.append((name, payload or {}))
    return parsed


def _mock_upstream() -> None:
    respx.get(f"{BASE}/regions").mock(return_value=httpx.Response(200, json=REGIONS_PAYLOAD))
    respx.get(f"{BASE}/predict/japan_cherry").mock(
        return_value=httpx.Response(200, json=PREDICT_PAYLOAD)
    )


@pytest.fixture(autouse=True)
def _clean() -> Any:
    reset_settings_cache()
    reset_limiter()
    yield
    reset_settings_cache()
    reset_limiter()


# --- streaming ------------------------------------------------------------


def test_conceptual_turn_stream_ordering(settings: Settings, monkeypatch: Any) -> None:
    monkeypatch.setattr("app.config.get_settings", lambda: settings)
    monkeypatch.setattr("app.api.routes_chat.get_settings", lambda: settings)
    monkeypatch.setattr("app.api.deps.get_settings", lambda: settings)

    app = _build_app(settings, [AIMessage(content="A dense wildflower bloom.")])
    with TestClient(app) as client:
        response = client.post("/v1/chat", json={"message": "what is a superbloom?"})

    assert response.status_code == 200
    events = _events(response.text)
    names = [n for n, _ in events]

    assert names[0] == Event.MESSAGE_START
    assert names[-1] == Event.DONE
    assert names.count(Event.DONE) == 1
    assert Event.ERROR not in names
    assert names.index(Event.CITATIONS) > max(
        i for i, n in enumerate(names) if n == Event.MESSAGE_DELTA
    )


@respx.mock
def test_tool_turn_emits_tool_events_before_any_delta(settings: Settings, monkeypatch: Any) -> None:
    _mock_upstream()
    monkeypatch.setattr("app.api.routes_chat.get_settings", lambda: settings)
    monkeypatch.setattr("app.api.deps.get_settings", lambda: settings)

    app = _build_app(
        settings,
        [
            tool_call(TOOL_PREDICT, {"region": "japan_cherry"}),
            AIMessage(content="japan_cherry, 2026-07-30, NDVI 0.38, Early Bloom."),
        ],
    )
    with TestClient(app) as client:
        response = client.post("/v1/chat", json={"message": "ndvi japan today"})

    names = [n for n, _ in _events(response.text)]
    assert Event.TOOL_START in names
    assert Event.TOOL_END in names
    # Intermediate reasoning must never leak as answer text.
    assert names.index(Event.TOOL_END) < names.index(Event.MESSAGE_DELTA)
    assert names.index(Event.TOOL_START) < names.index(Event.TOOL_END)


@respx.mock
def test_tool_events_pair_up(settings: Settings, monkeypatch: Any) -> None:
    _mock_upstream()
    monkeypatch.setattr("app.api.routes_chat.get_settings", lambda: settings)
    monkeypatch.setattr("app.api.deps.get_settings", lambda: settings)

    app = _build_app(
        settings,
        [tool_call(TOOL_PREDICT, {"region": "japan_cherry"}), AIMessage(content="done")],
    )
    with TestClient(app) as client:
        events = _events(client.post("/v1/chat", json={"message": "x"}).text)

    starts = [p for n, p in events if n == Event.TOOL_START]
    ends = [p for n, p in events if n == Event.TOOL_END]
    assert len(starts) == len(ends) == 1
    assert starts[0]["name"] == TOOL_PREDICT
    assert ends[0]["ok"] is True
    assert ends[0]["duration_ms"] >= 0


def test_citations_frame_is_emitted_once(settings: Settings, monkeypatch: Any) -> None:
    monkeypatch.setattr("app.api.routes_chat.get_settings", lambda: settings)
    monkeypatch.setattr("app.api.deps.get_settings", lambda: settings)

    app = _build_app(settings, [AIMessage(content="answer")])
    with TestClient(app) as client:
        events = _events(client.post("/v1/chat", json={"message": "q"}).text)

    frames = [p for n, p in events if n == Event.CITATIONS]
    assert len(frames) == 1
    assert len(frames[0]["citations"]) == 4
    assert frames[0]["citations"][0]["index"] == 1


def test_done_frame_carries_thread_and_usage(settings: Settings, monkeypatch: Any) -> None:
    monkeypatch.setattr("app.api.routes_chat.get_settings", lambda: settings)
    monkeypatch.setattr("app.api.deps.get_settings", lambda: settings)

    app = _build_app(settings, [AIMessage(content="answer")])
    with TestClient(app) as client:
        events = _events(client.post("/v1/chat", json={"message": "q"}).text)

    done = next(p for n, p in events if n == Event.DONE)
    assert done["thread_id"]
    assert done["message_id"]
    assert "usage" in done
    assert done["degraded"] == []


def test_degradation_is_reported_in_the_done_frame(settings: Settings, monkeypatch: Any) -> None:
    monkeypatch.setattr("app.api.routes_chat.get_settings", lambda: settings)
    monkeypatch.setattr("app.api.deps.get_settings", lambda: settings)

    app = _build_app(settings, [AIMessage(content="answer")])
    app.state.graph = build_graph(
        settings=settings,
        retriever=StubRetriever(degraded=["rerank"]),  # type: ignore[arg-type]
        region_cache=RegionCache(NdviClient(settings), 900),
        ndvi_client=NdviClient(settings),
        checkpointer=InMemorySaver(),
        llm=ScriptedChatModel(responses=[AIMessage(content="answer")], calls=[]),
        now_provider=lambda: FROZEN_NOW,
    )
    with TestClient(app) as client:
        events = _events(client.post("/v1/chat", json={"message": "q"}).text)

    assert next(p for n, p in events if n == Event.DONE)["degraded"] == ["rerank"]


# --- non-streaming --------------------------------------------------------


def test_non_streaming_response_shape(settings: Settings, monkeypatch: Any) -> None:
    monkeypatch.setattr("app.api.routes_chat.get_settings", lambda: settings)
    monkeypatch.setattr("app.api.deps.get_settings", lambda: settings)

    app = _build_app(settings, [AIMessage(content="A dense wildflower bloom.")])
    with TestClient(app) as client:
        body = client.post("/v1/chat", json={"message": "q", "stream": False}).json()

    assert body["message"] == "A dense wildflower bloom."
    assert body["thread_id"] and body["message_id"]
    assert len(body["citations"]) == 4
    assert body["tool_calls"] == []
    assert body["degraded"] == []


@respx.mock
def test_streaming_and_non_streaming_agree(settings: Settings, monkeypatch: Any) -> None:
    _mock_upstream()
    monkeypatch.setattr("app.api.routes_chat.get_settings", lambda: settings)
    monkeypatch.setattr("app.api.deps.get_settings", lambda: settings)

    responses = [
        tool_call(TOOL_PREDICT, {"region": "japan_cherry"}),
        AIMessage(content="japan_cherry, NDVI 0.38, Early Bloom."),
    ]

    app_a = _build_app(settings, responses)
    with TestClient(app_a) as client:
        streamed = _events(client.post("/v1/chat", json={"message": "q"}).text)

    app_b = _build_app(settings, responses)
    with TestClient(app_b) as client:
        single = client.post("/v1/chat", json={"message": "q", "stream": False}).json()

    stream_citations = next(p for n, p in streamed if n == Event.CITATIONS)["citations"]
    stream_tools = [p["name"] for n, p in streamed if n == Event.TOOL_START]

    assert stream_citations == single["citations"]
    assert stream_tools == [c["name"] for c in single["tool_calls"]]


@respx.mock
def test_effective_tool_arguments_are_reported(settings: Settings, monkeypatch: Any) -> None:
    _mock_upstream()
    monkeypatch.setattr("app.api.routes_chat.get_settings", lambda: settings)
    monkeypatch.setattr("app.api.deps.get_settings", lambda: settings)

    app = _build_app(
        settings,
        [tool_call(TOOL_PREDICT, {"region": "japan_cherry"}), AIMessage(content="done")],
    )
    with TestClient(app) as client:
        body = client.post("/v1/chat", json={"message": "q", "stream": False}).json()

    assert body["tool_calls"][0]["name"] == TOOL_PREDICT
    assert body["tool_calls"][0]["arguments"]["region"] == "japan_cherry"


# --- threads --------------------------------------------------------------


def test_thread_continues_across_turns(settings: Settings, monkeypatch: Any) -> None:
    monkeypatch.setattr("app.api.routes_chat.get_settings", lambda: settings)
    monkeypatch.setattr("app.api.deps.get_settings", lambda: settings)

    app = _build_app(settings, [AIMessage(content="first"), AIMessage(content="second")])
    with TestClient(app) as client:
        first = client.post("/v1/chat", json={"message": "turn one", "stream": False}).json()
        thread_id = first["thread_id"]
        client.post(
            "/v1/chat",
            json={"message": "turn two", "thread_id": thread_id, "stream": False},
        )
        thread = client.get(f"/v1/threads/{thread_id}").json()

    users = [m["content"] for m in thread["messages"] if m["role"] == "user"]
    assert users == ["turn one", "turn two"]


def test_unknown_thread_returns_404(settings: Settings, monkeypatch: Any) -> None:
    monkeypatch.setattr("app.api.deps.get_settings", lambda: settings)
    app = _build_app(settings, [AIMessage(content="x")])
    with TestClient(app) as client:
        response = client.get("/v1/threads/11111111-2222-3333-4444-555555555555")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == ApiErrorCode.THREAD_NOT_FOUND


def test_thread_delete_is_idempotent(settings: Settings, monkeypatch: Any) -> None:
    monkeypatch.setattr("app.api.deps.get_settings", lambda: settings)
    app = _build_app(settings, [AIMessage(content="x")])
    with TestClient(app) as client:
        assert client.delete("/v1/threads/does-not-exist").status_code == 204
        assert client.delete("/v1/threads/does-not-exist").status_code == 204


# --- validation and auth --------------------------------------------------


def test_message_length_is_capped(settings: Settings, monkeypatch: Any) -> None:
    monkeypatch.setattr("app.api.routes_chat.get_settings", lambda: settings)
    monkeypatch.setattr("app.api.deps.get_settings", lambda: settings)

    app = _build_app(settings, [AIMessage(content="x")])
    with TestClient(app) as client:
        response = client.post("/v1/chat", json={"message": "x" * 5000, "stream": False})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == ApiErrorCode.INPUT_TOO_LONG


def test_malformed_body_is_rejected(settings: Settings, monkeypatch: Any) -> None:
    monkeypatch.setattr("app.api.deps.get_settings", lambda: settings)
    app = _build_app(settings, [AIMessage(content="x")])
    with TestClient(app) as client:
        assert client.post("/v1/chat", json={"message": 123}).status_code == 422


def test_missing_api_key_is_rejected_when_auth_is_on(settings: Settings, monkeypatch: Any) -> None:
    secured = settings.model_copy(update={"api_keys": "secret-key"})
    monkeypatch.setattr("app.api.routes_chat.get_settings", lambda: secured)
    monkeypatch.setattr("app.api.deps.get_settings", lambda: secured)

    app = _build_app(secured, [AIMessage(content="x")])
    with TestClient(app) as client:
        response = client.post("/v1/chat", json={"message": "q", "stream": False})

    assert response.status_code == 401
    assert response.json()["error"]["code"] == ApiErrorCode.MISSING_API_KEY


def test_wrong_api_key_is_rejected(settings: Settings, monkeypatch: Any) -> None:
    secured = settings.model_copy(update={"api_keys": "secret-key"})
    monkeypatch.setattr("app.api.routes_chat.get_settings", lambda: secured)
    monkeypatch.setattr("app.api.deps.get_settings", lambda: secured)

    app = _build_app(secured, [AIMessage(content="x")])
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat", json={"message": "q", "stream": False}, headers={"X-API-Key": "nope"}
        )
    assert response.status_code == 403


def test_valid_api_key_is_accepted(settings: Settings, monkeypatch: Any) -> None:
    secured = settings.model_copy(update={"api_keys": "secret-key,other-key"})
    monkeypatch.setattr("app.api.routes_chat.get_settings", lambda: secured)
    monkeypatch.setattr("app.api.deps.get_settings", lambda: secured)

    app = _build_app(secured, [AIMessage(content="ok")])
    with TestClient(app) as client:
        for key in ("secret-key", "other-key"):
            response = client.post(
                "/v1/chat",
                json={"message": "q", "stream": False},
                headers={"X-API-Key": key},
            )
            assert response.status_code == 200


def test_rate_limit_returns_429_with_retry_after(settings: Settings, monkeypatch: Any) -> None:
    limited = settings.model_copy(update={"rate_limit_per_minute": 2, "rate_limit_burst": 0})
    monkeypatch.setattr("app.api.routes_chat.get_settings", lambda: limited)
    monkeypatch.setattr("app.api.deps.get_settings", lambda: limited)

    app = _build_app(limited, [AIMessage(content="ok")])
    with TestClient(app) as client:
        statuses = [
            client.post("/v1/chat", json={"message": "q", "stream": False}).status_code
            for _ in range(5)
        ]

    assert 429 in statuses
    assert statuses.count(200) <= 2


# --- OpenAI-compatible shim -----------------------------------------------


def test_openai_shim_returns_completion_shape(settings: Settings, monkeypatch: Any) -> None:
    monkeypatch.setattr("app.api.routes_chat.get_settings", lambda: settings)
    monkeypatch.setattr("app.api.deps.get_settings", lambda: settings)

    app = _build_app(settings, [AIMessage(content="A dense bloom.")])
    with TestClient(app) as client:
        body = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "what is a superbloom?"}]},
        ).json()

    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"] == "A dense bloom."
    assert body["choices"][0]["finish_reason"] == "stop"
    assert "x_bloomee_citations" in body


def test_openai_shim_streams_chunks(settings: Settings, monkeypatch: Any) -> None:
    monkeypatch.setattr("app.api.routes_chat.get_settings", lambda: settings)
    monkeypatch.setattr("app.api.deps.get_settings", lambda: settings)

    app = _build_app(settings, [AIMessage(content="streamed")])
    with TestClient(app) as client:
        text = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "q"}], "stream": True},
        ).text

    assert "chat.completion.chunk" in text
    assert text.rstrip().endswith("data: [DONE]")


def test_app_factory_mounts_every_route(settings: Settings, monkeypatch: Any) -> None:
    monkeypatch.setattr("app.main.get_settings", lambda: settings)
    settings = settings.model_copy(update={"allow_anonymous": True})
    app = create_app(settings)
    with TestClient(app) as client:
        # Health endpoints are outside the OpenAPI document in some versions,
        # so probe them directly rather than introspecting the router.
        assert client.get("/healthz").status_code == 200
        assert client.get("/metrics").status_code == 200
        schema_paths = set(client.get("/openapi.json").json()["paths"])

    assert {"/v1/chat", "/v1/chat/completions", "/v1/threads/{thread_id}"} <= schema_paths
