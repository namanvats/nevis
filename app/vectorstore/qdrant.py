from collections.abc import Sequence
from enum import StrEnum
from typing import Self
from uuid import UUID, uuid5

from qdrant_client import AsyncQdrantClient, models

from app.config import Settings
from app.vectorstore.base import ChunkHit, ChunkVector, VectorStoreConfigError


class PayloadField(StrEnum):
    TENANT_ID = "tenant_id"
    CLIENT_ID = "client_id"
    DOCUMENT_ID = "document_id"
    CHUNK_INDEX = "chunk_index"
    CHUNK_START = "chunk_start"
    CHUNK_END = "chunk_end"
    EMBEDDING_MODEL = "embedding_model"


def point_id(document_id: UUID, chunk_index: int) -> str:
    """Deterministic, so writing the same chunk twice overwrites instead of duplicating."""
    return str(uuid5(document_id, str(chunk_index)))


def _matches(field: PayloadField, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=field, match=models.MatchValue(value=value))


class QdrantVectorStore:
    """One shared collection, partitioned by the ``tenant_id`` payload field."""

    def __init__(
        self, client: AsyncQdrantClient, *, collection: str, dimensions: int, embedding_model: str
    ) -> None:
        self._client = client
        self._collection = collection
        self._dimensions = dimensions
        self._embedding_model = embedding_model

    @classmethod
    def from_settings(cls, settings: Settings, client: AsyncQdrantClient | None = None) -> Self:
        return cls(
            client
            or AsyncQdrantClient(url=settings.qdrant_url, timeout=settings.qdrant_timeout_seconds),
            collection=settings.qdrant_collection,
            dimensions=settings.embedding_dimensions,
            embedding_model=settings.embedding_model,
        )

    async def prepare(self, *, recreate: bool = False) -> None:
        if recreate:
            await self._client.delete_collection(self._collection)
        if await self._client.collection_exists(self._collection):
            await self._check_dimensions()
        else:
            await self._client.create_collection(
                self._collection,
                vectors_config=models.VectorParams(
                    size=self._dimensions, distance=models.Distance.COSINE
                ),
            )
        # Creating an index that exists is a no-op, so this also repairs a half-finished setup.
        # is_tenant co-locates each tenant's vectors on disk.
        await self._client.create_payload_index(
            self._collection,
            PayloadField.TENANT_ID,
            models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True),
        )
        for field in (PayloadField.DOCUMENT_ID, PayloadField.EMBEDDING_MODEL):
            await self._client.create_payload_index(
                self._collection, field, models.PayloadSchemaType.KEYWORD
            )

    async def _check_dimensions(self) -> None:
        info = await self._client.get_collection(self._collection)
        vectors = info.config.params.vectors
        size = vectors.size if isinstance(vectors, models.VectorParams) else None
        if size != self._dimensions:
            raise VectorStoreConfigError(
                f"Qdrant collection '{self._collection}' stores vectors of size {size}, but "
                f"EMBEDDING_DIMENSIONS is {self._dimensions}. Fix the setting, or rebuild the "
                "index with: python -m scripts.reindex --recreate"
            )

    async def replace_document(
        self, tenant_id: str, client_id: UUID, document_id: UUID, chunks: Sequence[ChunkVector]
    ) -> None:
        await self._client.delete(
            self._collection,
            points_selector=models.Filter(
                must=[
                    _matches(PayloadField.TENANT_ID, tenant_id),
                    _matches(PayloadField.DOCUMENT_ID, str(document_id)),
                ]
            ),
        )
        await self._client.upsert(
            self._collection,
            points=[
                models.PointStruct(
                    id=point_id(document_id, chunk.index),
                    vector=chunk.vector,
                    payload={
                        PayloadField.TENANT_ID: tenant_id,
                        PayloadField.CLIENT_ID: str(client_id),
                        PayloadField.DOCUMENT_ID: str(document_id),
                        PayloadField.CHUNK_INDEX: chunk.index,
                        PayloadField.CHUNK_START: chunk.start,
                        PayloadField.CHUNK_END: chunk.end,
                        PayloadField.EMBEDDING_MODEL: self._embedding_model,
                    },
                )
                for chunk in chunks
            ],
        )

    async def search(
        self, tenant_id: str, vector: Sequence[float], *, limit: int, min_score: float
    ) -> list[ChunkHit]:
        # Grouped by document, so a long document with many matching chunks takes one place in
        # the limit instead of crowding out other documents.
        response = await self._client.query_points_groups(
            self._collection,
            group_by=PayloadField.DOCUMENT_ID,
            group_size=1,
            query=list(vector),
            # Applied by Qdrant while it walks the index, not to the top-K afterwards.
            query_filter=models.Filter(
                must=[
                    _matches(PayloadField.TENANT_ID, tenant_id),
                    # Vectors of different models are not comparable, even at equal dimensions.
                    _matches(PayloadField.EMBEDDING_MODEL, self._embedding_model),
                ]
            ),
            limit=limit,
            score_threshold=min_score,
            with_payload=True,
        )
        return [
            ChunkHit(
                tenant_id=point.payload[PayloadField.TENANT_ID],
                document_id=UUID(point.payload[PayloadField.DOCUMENT_ID]),
                start=point.payload[PayloadField.CHUNK_START],
                end=point.payload[PayloadField.CHUNK_END],
                score=point.score,
            )
            for group in response.groups
            for point in group.hits
        ]

    async def ping(self) -> None:
        await self._client.get_collection(self._collection)

    async def close(self) -> None:
        await self._client.close()
