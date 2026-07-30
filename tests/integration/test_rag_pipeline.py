"""End-to-end RAG storage behaviour against a real Qdrant.

Embeddings are stubbed deterministically so these tests need no OpenAI key and
stay fast; what is being exercised is the store, the idempotency logic and the
retrieval path, not the embedding provider.
"""

from __future__ import annotations

import hashlib
import os

import pytest
from qdrant_client import AsyncQdrantClient

from app.config import Settings
from app.rag.rerank import OpenRouterRerank
from app.rag.retriever import Retriever
from app.rag.store import EmbeddingMismatchError, VectorStore
from ingest.load import LoadedDocument, LoadedPage
from ingest.upsert import ingest_document

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
DIMS = 64


class StubEmbeddings:
    """Deterministic pseudo-embeddings: same text always yields the same vector."""

    def __init__(self) -> None:
        self.calls = 0

    def _vec(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()
        raw = [digest[i % len(digest)] / 255.0 for i in range(DIMS)]
        norm = sum(v * v for v in raw) ** 0.5 or 1.0
        return [v / norm for v in raw]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vec(t) for t in texts]

    async def aembed_query(self, text: str) -> list[float]:
        return self._vec(text)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def settings(request: pytest.FixtureRequest) -> Settings:
    unique = f"itest_{request.node.name[:40].replace('[', '_').replace(']', '')}"
    return Settings(
        openrouter_api_key="k",
        openai_api_key="k",
        qdrant_url=QDRANT_URL,
        qdrant_collection=unique,
        embedding_dimensions=DIMS,
        rerank_enabled=False,
        retrieval_candidate_k=12,
        retrieval_top_n=4,
        _env_file=None,  # type: ignore[call-arg]
    )


@pytest.fixture
async def store(settings: Settings):  # type: ignore[no-untyped-def]
    s = VectorStore(settings, AsyncQdrantClient(url=settings.qdrant_url))
    await s.create(recreate=True)
    yield s
    await s.client.delete_collection(settings.qdrant_collection)
    await s.aclose()


def _doc(doc_id: str = "doc_a", body: str = "superblooms are visible from space") -> LoadedDocument:
    text = (body + " ") * 60
    return LoadedDocument(
        doc_id=doc_id,
        source=f"{doc_id}.pdf",
        title=doc_id,
        pages=[LoadedPage(page=1, text=text), LoadedPage(page=2, text=text)],
        doc_hash="sha256:" + hashlib.sha256(text.encode()).hexdigest(),
    )


async def test_ingest_then_retrieve(store: VectorStore, settings: Settings) -> None:
    embeddings = StubEmbeddings()
    report = await ingest_document(_doc(), store=store, embeddings=embeddings, settings=settings)
    assert report.action == "inserted"
    assert report.chunks > 0
    assert await store.count() == report.chunks

    retriever = Retriever(
        settings, store, embeddings=embeddings, reranker=OpenRouterRerank(settings=settings)
    )
    result = await retriever.retrieve("superblooms visible from space")

    assert result.documents, "expected retrieval hits"
    assert len(result.documents) <= settings.retrieval_top_n
    assert all(d.metadata["doc_id"] == "doc_a" for d in result.documents)
    assert all(d.page_content for d in result.documents)


async def test_reingest_is_idempotent(store: VectorStore, settings: Settings) -> None:
    embeddings = StubEmbeddings()
    doc = _doc()

    first = await ingest_document(doc, store=store, embeddings=embeddings, settings=settings)
    count_after_first = await store.count()
    calls_after_first = embeddings.calls

    second = await ingest_document(doc, store=store, embeddings=embeddings, settings=settings)

    assert first.action == "inserted"
    assert second.action == "skipped"
    assert await store.count() == count_after_first
    assert embeddings.calls == calls_after_first, "an unchanged document must not re-embed"


async def test_changed_document_replaces_only_its_own_points(
    store: VectorStore, settings: Settings
) -> None:
    embeddings = StubEmbeddings()
    await ingest_document(_doc("doc_a"), store=store, embeddings=embeddings, settings=settings)
    await ingest_document(_doc("doc_b"), store=store, embeddings=embeddings, settings=settings)
    baseline_b = await store.doc_hashes("doc_b")

    changed = _doc("doc_a", body="completely different wording about tulip fields")
    report = await ingest_document(changed, store=store, embeddings=embeddings, settings=settings)

    assert report.action == "updated"
    assert await store.doc_hashes("doc_a") == {changed.doc_hash}
    assert await store.doc_hashes("doc_b") == baseline_b, "untouched document must be unchanged"


async def test_dry_run_writes_nothing(store: VectorStore, settings: Settings) -> None:
    embeddings = StubEmbeddings()
    report = await ingest_document(
        _doc(), store=store, embeddings=embeddings, settings=settings, dry_run=True
    )
    assert report.chunks > 0
    assert report.embedding_tokens > 0
    assert await store.count() == 0
    assert embeddings.calls == 0


async def test_metadata_point_is_excluded_from_search(
    store: VectorStore, settings: Settings
) -> None:
    embeddings = StubEmbeddings()
    await ingest_document(_doc(), store=store, embeddings=embeddings, settings=settings)
    await store.write_metadata(document_count=1)

    retriever = Retriever(settings, store, embeddings=embeddings)
    result = await retriever.retrieve("superblooms")

    assert result.documents
    assert all("__collection_meta__" not in d.metadata for d in result.documents)


async def test_embedding_model_mismatch_refuses_to_serve(
    store: VectorStore, settings: Settings
) -> None:
    # Serving through a mismatch degrades retrieval silently, which is worse
    # than refusing to start.
    await store.write_metadata()
    mismatched = VectorStore(
        settings.model_copy(update={"embedding_model": "text-embedding-3-large"}),
        store.client,
    )
    with pytest.raises(EmbeddingMismatchError, match=r"re-ingest|EMBEDDING_MODEL"):
        await mismatched.ensure_ready()


async def test_matching_embedding_model_passes(store: VectorStore, settings: Settings) -> None:
    await store.write_metadata()
    await store.ensure_ready()


async def test_retrieval_survives_a_missing_collection(settings: Settings) -> None:
    absent = settings.model_copy(update={"qdrant_collection": "does_not_exist_at_all"})
    store = VectorStore(absent, AsyncQdrantClient(url=absent.qdrant_url))
    await store.ensure_ready()  # logs and continues

    retriever = Retriever(absent, store, embeddings=StubEmbeddings())
    result = await retriever.retrieve("anything")

    assert result.documents == []
    assert "vector_store" in result.degraded
    await store.aclose()


async def test_candidate_pool_is_larger_than_final_selection(
    store: VectorStore, settings: Settings
) -> None:
    embeddings = StubEmbeddings()
    for i in range(6):
        await ingest_document(
            _doc(f"doc_{i}", body=f"distinct bloom topic number {i}"),
            store=store,
            embeddings=embeddings,
            settings=settings,
        )
    assert await store.count() > settings.retrieval_candidate_k

    retriever = Retriever(settings, store, embeddings=embeddings)
    result = await retriever.retrieve("bloom topic")
    assert len(result.documents) == settings.retrieval_top_n
