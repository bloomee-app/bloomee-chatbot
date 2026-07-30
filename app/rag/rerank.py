"""Reranking via OpenRouter.

LangChain ships no OpenRouter reranker, so this is a small BaseDocumentCompressor
over ``POST /api/v1/rerank``.

The contract that matters: this compressor never raises. A rerank outage degrades
retrieval quality to plain vector order; it must not fail the turn.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx
from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document
from pydantic import ConfigDict

from app.config import Settings
from app.observability import RERANK_FAILURES, UPSTREAM_ERRORS, get_logger

log = get_logger(__name__)

#: Chunks are ~1000 characters; this is a guard, not a routine path.
_MAX_DOC_CHARS = 4000


class OpenRouterRerank(BaseDocumentCompressor):
    """Reorder candidates by relevance, falling back to vector order on failure."""

    settings: Settings
    client: httpx.AsyncClient | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> Sequence[Document]:
        raise NotImplementedError("use acompress_documents; this service is async-only")

    async def acompress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> Sequence[Document]:
        ranked, _ = await self.rerank_with_status(documents, query)
        return ranked

    async def rerank_with_status(
        self, documents: Sequence[Document], query: str
    ) -> tuple[list[Document], bool]:
        """Rerank, also reporting whether the result is a degraded fallback.

        The caller surfaces that flag to the client, so it is returned
        explicitly rather than inferred from metrics.
        """
        top_n = self.settings.retrieval_top_n
        if not documents:
            return [], False
        if not self.settings.rerank_enabled:
            return list(documents)[:top_n], False

        ordered = await self._rerank(list(documents), query, self.settings.rerank_model)
        if ordered is not None:
            return ordered, False

        fallback = self.settings.rerank_fallback_model
        if fallback and fallback != self.settings.rerank_model:
            ordered = await self._rerank(list(documents), query, fallback)
            if ordered is not None:
                log.warning(
                    "primary reranker unavailable, used fallback",
                    extra={"event": "rerank.fallback", "model": fallback},
                )
                return ordered, False

        RERANK_FAILURES.inc()
        log.warning(
            "rerank degraded to vector order",
            extra={"event": "rerank.degraded", "candidates": len(documents)},
        )
        return list(documents)[:top_n], True

    async def _rerank(
        self, documents: list[Document], query: str, model: str
    ) -> list[Document] | None:
        """Return reranked documents, or None when the call could not be used."""
        body = {
            "model": model,
            "query": query,
            "documents": [d.page_content[:_MAX_DOC_CHARS] for d in documents],
            "top_n": self.settings.retrieval_top_n,
        }
        try:
            payload = await self._post(body)
            results = payload["results"]
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            UPSTREAM_ERRORS.labels(service="openrouter_rerank", status=type(exc).__name__).inc()
            return None

        ordered: list[Document] = []
        seen: set[int] = set()
        for entry in results:
            try:
                index = int(entry["index"])
                score = entry.get("relevance_score")
                # Explicit bounds check: Python would happily accept a negative
                # index and return a document the reranker never chose, and a
                # repeated index would collapse the context to one chunk. Either
                # means the mapping is untrustworthy, so discard the whole
                # response rather than return misattributed context.
                if not 0 <= index < len(documents) or index in seen:
                    return None
                seen.add(index)
                doc = documents[index]
                scored = Document(page_content=doc.page_content, metadata=dict(doc.metadata))
                if score is not None:
                    # Inside the try on purpose: a non-numeric score from the
                    # provider must degrade, not escape and fail the turn.
                    scored.metadata["rerank_score"] = float(score)
            except (KeyError, TypeError, ValueError):
                return None
            ordered.append(scored)

        return ordered[: self.settings.retrieval_top_n] if ordered else None

    async def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        client = self.client
        if client is None:
            async with httpx.AsyncClient(
                base_url=self.settings.openrouter_base_url.rstrip("/"),
                timeout=self.settings.rerank_timeout_seconds,
            ) as owned:
                response = await owned.post("/rerank", json=body, headers=self._headers())
        else:
            response = await client.post(
                "/rerank",
                json=body,
                headers=self._headers(),
                timeout=self.settings.rerank_timeout_seconds,
            )
        response.raise_for_status()
        result: dict[str, Any] = response.json()
        return result

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.settings.openrouter_api_key}",
            "HTTP-Referer": "https://bloomee.earth",
            "X-Title": "Bloomee Chatbot",
        }


__all__ = ["OpenRouterRerank"]
