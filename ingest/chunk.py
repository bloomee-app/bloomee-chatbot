"""Chunking and chunk metadata.

Chunking runs per page so a chunk never spans two pages and the ``page`` metadata
stays truthful for citations.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ingest.load import LoadedDocument

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any]


def build_splitter(
    chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP
) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
        length_function=len,
    )


def chunk_document(
    doc: LoadedDocument,
    *,
    splitter: RecursiveCharacterTextSplitter | None = None,
    ingested_at: datetime | None = None,
) -> list[Chunk]:
    splitter = splitter or build_splitter()
    stamp = (ingested_at or datetime.now(UTC)).isoformat()

    chunks: list[Chunk] = []
    index = 0
    for page in doc.pages:
        for piece in splitter.split_text(page.text):
            text = piece.strip()
            if not text:
                continue
            page_part = page.page if page.page is not None else 0
            chunk_id = f"{doc.doc_id}:{page_part}:{index}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    text=text,
                    metadata={
                        "text": text,
                        "doc_id": doc.doc_id,
                        "source": doc.source,
                        "title": doc.title,
                        "page": page.page,
                        "chunk_index": index,
                        "chunk_id": chunk_id,
                        "content_hash": "sha256:"
                        + hashlib.sha256(text.encode("utf-8")).hexdigest(),
                        "doc_hash": doc.doc_hash,
                        "ingested_at": stamp,
                        "char_count": len(text),
                    },
                )
            )
            index += 1
    return chunks


def point_id(chunk_id: str) -> str:
    """Deterministic UUID-shaped id so re-running is a storage-level no-op."""
    import uuid

    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"bloomee://chunk/{chunk_id}"))


__all__ = [
    "CHUNK_OVERLAP",
    "CHUNK_SIZE",
    "SEPARATORS",
    "Chunk",
    "build_splitter",
    "chunk_document",
    "point_id",
]
