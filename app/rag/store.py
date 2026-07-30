"""Qdrant collection management and vector search."""

from __future__ import annotations

from typing import Any

from qdrant_client import AsyncQdrantClient, models

from app.config import Settings
from app.observability import get_logger

log = get_logger(__name__)

#: Reserved point id holding collection provenance (see EmbeddingMismatchError).
META_POINT_ID = 0
META_MARKER = "__collection_meta__"


class EmbeddingMismatchError(RuntimeError):
    """The collection was built with a different embedding model.

    Serving through a mismatch degrades retrieval silently rather than erroring,
    which is far worse than refusing to start.
    """


class VectorStore:
    def __init__(self, settings: Settings, client: AsyncQdrantClient | None = None) -> None:
        self._settings = settings
        self._owns_client = client is None
        self._client = client or AsyncQdrantClient(
            url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=10
        )
        self._collection = settings.qdrant_collection

    @property
    def client(self) -> AsyncQdrantClient:
        return self._client

    @property
    def collection(self) -> str:
        return self._collection

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.close()

    async def exists(self) -> bool:
        return bool(await self._client.collection_exists(self._collection))

    async def healthcheck(self) -> bool:
        try:
            return await self.exists()
        except Exception:
            return False

    async def create(self, *, recreate: bool = False) -> None:
        if recreate and await self.exists():
            await self._client.delete_collection(self._collection)
        if await self.exists():
            return

        await self._client.create_collection(
            collection_name=self._collection,
            vectors_config=models.VectorParams(
                size=self._settings.embedding_dimensions, distance=models.Distance.COSINE
            ),
            on_disk_payload=True,
        )
        for field, schema in (
            ("doc_id", models.PayloadSchemaType.KEYWORD),
            ("page", models.PayloadSchemaType.INTEGER),
        ):
            await self._client.create_payload_index(
                collection_name=self._collection, field_name=field, field_schema=schema
            )
        log.info("collection created", extra={"event": "qdrant.create", "name": self._collection})

    async def write_metadata(self, **extra: Any) -> None:
        payload = {
            META_MARKER: True,
            "embedding_model": self._settings.embedding_model,
            "embedding_dimensions": self._settings.embedding_dimensions,
            **extra,
        }
        await self._client.upsert(
            collection_name=self._collection,
            points=[
                models.PointStruct(
                    id=META_POINT_ID,
                    vector=[0.0] * self._settings.embedding_dimensions,
                    payload=payload,
                )
            ],
        )

    async def read_metadata(self) -> dict[str, Any] | None:
        records = await self._client.retrieve(
            collection_name=self._collection, ids=[META_POINT_ID], with_payload=True
        )
        if not records:
            return None
        payload = records[0].payload or {}
        return dict(payload) if payload.get(META_MARKER) else None

    async def ensure_ready(self) -> None:
        """Verify the collection is usable, or start degraded.

        A missing collection is survivable -- tool questions still work and
        retrieval yields no context. An embedding mismatch is not.
        """
        try:
            if not await self.exists():
                log.error(
                    "knowledge collection missing; retrieval will return nothing",
                    extra={"event": "qdrant.missing", "name": self._collection},
                )
                return
            meta = await self.read_metadata()
        except EmbeddingMismatchError:
            raise
        except Exception as exc:
            log.error(
                "vector store unreachable; starting degraded",
                extra={"event": "qdrant.unreachable", "detail": type(exc).__name__},
            )
            return

        if meta is None:
            return
        stored = meta.get("embedding_model")
        if stored and stored != self._settings.embedding_model:
            raise EmbeddingMismatchError(
                f"collection '{self._collection}' was built with embedding model "
                f"'{stored}' but the service is configured for "
                f"'{self._settings.embedding_model}'. Re-ingest with --recreate "
                f"or set EMBEDDING_MODEL back."
            )

    async def search(self, vector: list[float], limit: int) -> list[models.ScoredPoint]:
        response = await self._client.query_points(
            collection_name=self._collection,
            query=vector,
            limit=limit,
            with_payload=True,
            query_filter=models.Filter(
                must_not=[
                    models.FieldCondition(key=META_MARKER, match=models.MatchValue(value=True))
                ]
            ),
        )
        return list(response.points)

    async def upsert(self, points: list[models.PointStruct]) -> None:
        if points:
            await self._client.upsert(collection_name=self._collection, points=points)

    async def delete_doc(self, doc_id: str) -> None:
        await self._client.delete(
            collection_name=self._collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
                    ]
                )
            ),
        )

    async def doc_hashes(self, doc_id: str) -> set[str]:
        """Content hashes currently stored for a document."""
        hashes: set[str] = set()
        offset: Any = None
        while True:
            records, offset = await self._client.scroll(
                collection_name=self._collection,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
                    ]
                ),
                limit=256,
                offset=offset,
                with_payload=["doc_hash"],
                with_vectors=False,
            )
            for record in records:
                if (payload := record.payload) and (h := payload.get("doc_hash")):
                    hashes.add(str(h))
            if offset is None:
                break
        return hashes

    async def count(self) -> int:
        result = await self._client.count(collection_name=self._collection, exact=True)
        return int(result.count)


__all__ = ["META_MARKER", "META_POINT_ID", "EmbeddingMismatchError", "VectorStore"]
