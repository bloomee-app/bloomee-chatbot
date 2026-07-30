"""Reranking, and the degradation contract that keeps a turn alive."""

from __future__ import annotations

import httpx
import pytest
import respx
from langchain_core.documents import Document

from app.config import Settings
from app.rag.rerank import OpenRouterRerank

RERANK_URL = "https://openrouter.ai/api/v1/rerank"


def _docs(n: int = 12) -> list[Document]:
    return [
        Document(page_content=f"chunk {i}", metadata={"doc_id": f"d{i}", "score": 1.0 - i / 100})
        for i in range(n)
    ]


def _ok(order: list[int]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "results": [{"index": i, "relevance_score": 0.9 - n / 100} for n, i in enumerate(order)]
        },
    )


@pytest.fixture
def reranker(settings: Settings) -> OpenRouterRerank:
    return OpenRouterRerank(settings=settings)


@respx.mock
async def test_reorders_by_relevance(reranker: OpenRouterRerank) -> None:
    respx.post(RERANK_URL).mock(return_value=_ok([7, 2, 11, 0]))
    result = await reranker.acompress_documents(_docs(), "query")
    assert [d.page_content for d in result] == ["chunk 7", "chunk 2", "chunk 11", "chunk 0"]


@respx.mock
async def test_returns_exactly_top_n(reranker: OpenRouterRerank) -> None:
    respx.post(RERANK_URL).mock(return_value=_ok([3, 1, 4, 5, 9, 2]))
    result = await reranker.acompress_documents(_docs(), "query")
    assert len(result) == reranker.settings.retrieval_top_n == 4


@respx.mock
async def test_request_body_matches_the_api_contract(reranker: OpenRouterRerank) -> None:
    route = respx.post(RERANK_URL).mock(return_value=_ok([0, 1, 2, 3]))
    await reranker.acompress_documents(_docs(), "how do satellites see blooms?")

    import json

    body = json.loads(route.calls.last.request.content)
    assert body["model"] == reranker.settings.rerank_model
    assert body["query"] == "how do satellites see blooms?"
    assert body["top_n"] == 4
    assert len(body["documents"]) == 12
    assert all(isinstance(d, str) for d in body["documents"])
    assert route.calls.last.request.headers["authorization"].startswith("Bearer ")


@respx.mock
async def test_attaches_rerank_score(reranker: OpenRouterRerank) -> None:
    respx.post(RERANK_URL).mock(return_value=_ok([0, 1, 2, 3]))
    result = await reranker.acompress_documents(_docs(), "q")
    assert result[0].metadata["rerank_score"] == pytest.approx(0.9)


# --- degradation: the reranker must never raise --------------------------


@respx.mock
@pytest.mark.parametrize("status", [400, 401, 429, 500, 503])
async def test_http_error_degrades_to_vector_order(reranker: OpenRouterRerank, status: int) -> None:
    respx.post(RERANK_URL).mock(return_value=httpx.Response(status))
    docs = _docs()
    result, degraded = await reranker.rerank_with_status(docs, "q")

    assert degraded is True
    assert [d.page_content for d in result] == [f"chunk {i}" for i in range(4)]


@respx.mock
async def test_timeout_degrades(reranker: OpenRouterRerank) -> None:
    respx.post(RERANK_URL).mock(side_effect=httpx.ReadTimeout("slow"))
    result, degraded = await reranker.rerank_with_status(_docs(), "q")
    assert degraded is True
    assert len(result) == 4


@respx.mock
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"results": "nonsense"},
        {"results": [{"no_index": 1}]},
        {"results": [{"index": 999}]},
        {"results": [{"index": -50}]},
    ],
)
async def test_malformed_response_degrades(
    reranker: OpenRouterRerank, payload: dict[str, object]
) -> None:
    respx.post(RERANK_URL).mock(return_value=httpx.Response(200, json=payload))
    result, degraded = await reranker.rerank_with_status(_docs(), "q")
    assert degraded is True
    assert len(result) == 4


@respx.mock
async def test_out_of_range_index_never_misattributes_context(
    reranker: OpenRouterRerank,
) -> None:
    # A bad index means the whole mapping is untrustworthy: better to fall back
    # than to cite the wrong document.
    respx.post(RERANK_URL).mock(
        return_value=httpx.Response(200, json={"results": [{"index": 0}, {"index": 4242}]})
    )
    result, degraded = await reranker.rerank_with_status(_docs(), "q")
    assert degraded is True
    assert [d.page_content for d in result] == [f"chunk {i}" for i in range(4)]


@respx.mock
async def test_falls_back_to_secondary_model(settings: Settings) -> None:
    reranker = OpenRouterRerank(settings=settings)
    route = respx.post(RERANK_URL).mock(side_effect=[httpx.Response(404), _ok([5, 6, 7, 8])])
    result, degraded = await reranker.rerank_with_status(_docs(), "q")

    assert degraded is False, "a working fallback is not a degraded turn"
    assert [d.page_content for d in result] == ["chunk 5", "chunk 6", "chunk 7", "chunk 8"]
    assert route.call_count == 2


async def test_disabled_reranker_skips_the_call(settings: Settings) -> None:
    reranker = OpenRouterRerank(settings=settings.model_copy(update={"rerank_enabled": False}))
    with respx.mock:
        route = respx.post(RERANK_URL)
        result, degraded = await reranker.rerank_with_status(_docs(), "q")
    assert route.call_count == 0
    assert degraded is False
    assert len(result) == 4


async def test_empty_candidate_set(reranker: OpenRouterRerank) -> None:
    assert await reranker.acompress_documents([], "q") == []


@respx.mock
async def test_long_documents_are_truncated_before_sending(
    reranker: OpenRouterRerank,
) -> None:
    import json

    route = respx.post(RERANK_URL).mock(return_value=_ok([0]))
    await reranker.acompress_documents([Document(page_content="x" * 50_000)], "q")
    body = json.loads(route.calls.last.request.content)
    assert len(body["documents"][0]) <= 4000
