"""Retrieval: embed, vector search, rerank.

Degradation is the point of the try/except blocks here. Retrieval returning
nothing is a survivable outcome -- tool-based questions still work fully.
"""

from __future__ import annotations

import time

import httpx
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from app.config import Settings
from app.observability import RETRIEVAL_SECONDS, UPSTREAM_ERRORS, get_logger
from app.rag.rerank import OpenRouterRerank
from app.rag.store import VectorStore

log = get_logger(__name__)


class RetrievalResult:
    __slots__ = ("degraded", "documents")

    def __init__(self, documents: list[Document], degraded: list[str]) -> None:
        self.documents = documents
        self.degraded = degraded


def build_embeddings(settings: Settings) -> OpenAIEmbeddings:
    kwargs: dict[str, object] = {
        "model": settings.embedding_model,
        "api_key": settings.openai_api_key,
        "dimensions": settings.embedding_dimensions,
    }
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    return OpenAIEmbeddings(**kwargs)


class Retriever:
    def __init__(
        self,
        settings: Settings,
        store: VectorStore,
        embeddings: OpenAIEmbeddings | None = None,
        reranker: OpenRouterRerank | None = None,
    ) -> None:
        self._settings = settings
        self._store = store
        self._embeddings = embeddings or build_embeddings(settings)
        self._reranker = reranker or OpenRouterRerank(settings=settings)

    async def retrieve(self, query: str) -> RetrievalResult:
        degraded: list[str] = []

        started = time.perf_counter()
        try:
            vector = await self._embeddings.aembed_query(query)
        except Exception as exc:
            UPSTREAM_ERRORS.labels(service="openai", status=type(exc).__name__).inc()
            log.warning("embedding failed", extra={"event": "retrieval.embed_failed"})
            return RetrievalResult([], ["vector_store"])
        RETRIEVAL_SECONDS.labels(stage="embed").observe(time.perf_counter() - started)

        started = time.perf_counter()
        try:
            points = await self._store.search(vector, self._settings.retrieval_candidate_k)
        except Exception as exc:
            UPSTREAM_ERRORS.labels(service="qdrant", status=type(exc).__name__).inc()
            log.warning("vector search failed", extra={"event": "retrieval.search_failed"})
            return RetrievalResult([], ["vector_store"])
        RETRIEVAL_SECONDS.labels(stage="search").observe(time.perf_counter() - started)

        candidates = [
            Document(
                page_content=str((p.payload or {}).get("text", "")),
                metadata={**(p.payload or {}), "score": p.score},
            )
            for p in points
            if (p.payload or {}).get("text")
        ]
        if not candidates:
            return RetrievalResult([], degraded)

        started = time.perf_counter()
        documents, rerank_degraded = await self._reranker.rerank_with_status(candidates, query)
        RETRIEVAL_SECONDS.labels(stage="rerank").observe(time.perf_counter() - started)
        if rerank_degraded:
            degraded.append("rerank")

        return RetrievalResult(documents, degraded)


async def probe_openrouter(settings: Settings) -> bool:
    """Best-effort check that the configured rerank model is reachable."""
    try:
        async with httpx.AsyncClient(
            base_url=settings.openrouter_base_url.rstrip("/"), timeout=10
        ) as client:
            response = await client.post(
                "/rerank",
                json={
                    "model": settings.rerank_model,
                    "query": "ping",
                    "documents": ["ping"],
                    "top_n": 1,
                },
                headers={"Authorization": f"Bearer {settings.openrouter_api_key}"},
            )
    except httpx.HTTPError:
        return False
    return response.status_code == 200


__all__ = ["RetrievalResult", "Retriever", "build_embeddings", "probe_openrouter"]
