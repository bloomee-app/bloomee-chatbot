"""Idempotent upsert into Qdrant.

A document whose cleaned content hash is unchanged is skipped entirely -- no
embedding calls, no writes. That keeps re-ingestion cheap and, more importantly,
deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_openai import OpenAIEmbeddings
from qdrant_client import models

from app.config import Settings
from app.observability import get_logger
from app.rag.store import VectorStore
from ingest.chunk import Chunk, chunk_document, point_id
from ingest.load import LoadedDocument

log = get_logger(__name__)


@dataclass(slots=True)
class DocumentReport:
    doc_id: str
    source: str
    pages: int
    chunks: int
    action: str  # "inserted" | "updated" | "skipped"
    embedding_tokens: int = 0


@dataclass(slots=True)
class IngestReport:
    documents: list[DocumentReport]
    total_points: int

    @property
    def total_chunks(self) -> int:
        return sum(d.chunks for d in self.documents)

    @property
    def skipped(self) -> int:
        return sum(1 for d in self.documents if d.action == "skipped")


def _estimate_tokens(chunks: list[Chunk]) -> int:
    return sum(len(c.text) for c in chunks) // 4


async def ingest_document(
    doc: LoadedDocument,
    *,
    store: VectorStore,
    embeddings: OpenAIEmbeddings,
    settings: Settings,
    dry_run: bool = False,
) -> DocumentReport:
    chunks = chunk_document(doc)
    report = DocumentReport(
        doc_id=doc.doc_id,
        source=doc.source,
        pages=len(doc.pages),
        chunks=len(chunks),
        action="inserted",
    )

    if not chunks:
        report.action = "skipped"
        return report

    existing = await store.doc_hashes(doc.doc_id) if not dry_run else set()
    if existing and existing == {doc.doc_hash}:
        report.action = "skipped"
        return report
    if existing:
        report.action = "updated"

    report.embedding_tokens = _estimate_tokens(chunks)
    if dry_run:
        return report

    if existing:
        await store.delete_doc(doc.doc_id)

    vectors: list[list[float]] = []
    batch = settings.embedding_batch_size
    for start in range(0, len(chunks), batch):
        window = chunks[start : start + batch]
        vectors.extend(await embeddings.aembed_documents([c.text for c in window]))

    await store.upsert(
        [
            models.PointStruct(id=point_id(c.chunk_id), vector=v, payload=c.metadata)
            for c, v in zip(chunks, vectors, strict=True)
        ]
    )
    log.info(
        "document ingested",
        extra={
            "event": "ingest.document",
            "doc_id": doc.doc_id,
            "chunks": len(chunks),
            "action": report.action,
        },
    )
    return report


__all__ = ["DocumentReport", "IngestReport", "ingest_document"]
