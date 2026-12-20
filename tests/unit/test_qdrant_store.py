"""Runs the real adapter against Qdrant's in-process mode."""

from collections.abc import AsyncIterator
from uuid import UUID, uuid4

import pytest
from qdrant_client import AsyncQdrantClient

from app.vectorstore.base import ChunkVector, VectorStoreConfigError
from app.vectorstore.qdrant import QdrantVectorStore, point_id

COLLECTION = "chunks"
QUERY = [1.0, 0.0]


@pytest.fixture
async def client() -> AsyncIterator[AsyncQdrantClient]:
    client = AsyncQdrantClient(":memory:")
    yield client
    await client.close()


def make_store(
    client: AsyncQdrantClient, *, dimensions: int = 2, model: str = "model-1"
) -> QdrantVectorStore:
    return QdrantVectorStore(
        client, collection=COLLECTION, dimensions=dimensions, embedding_model=model
    )


@pytest.fixture
async def store(client: AsyncQdrantClient) -> QdrantVectorStore:
    store = make_store(client)
    await store.prepare()
    return store


def chunk(index: int, vector: list[float]) -> ChunkVector:
    return ChunkVector(index=index, start=index * 10, end=index * 10 + 10, vector=vector)


async def add(
    store: QdrantVectorStore, tenant: str, *vectors: list[float], document_id: UUID | None = None
) -> UUID:
    document_id = document_id or uuid4()
    chunks = [chunk(index, vector) for index, vector in enumerate(vectors)]
    await store.replace_document(tenant, uuid4(), document_id, chunks)
    return document_id


async def test_search_returns_only_the_tenants_chunks(store: QdrantVectorStore) -> None:
    mine = await add(store, "tenant-a", [1.0, 0.2])
    await add(store, "tenant-b", [1.0, 0.0])
    hits = await store.search("tenant-a", QUERY, limit=10, min_score=0.0)
    assert [(hit.tenant_id, hit.document_id) for hit in hits] == [("tenant-a", mine)]
    assert await store.search("tenant-c", QUERY, limit=10, min_score=0.0) == []


async def test_small_tenant_is_not_starved_by_better_foreign_matches(
    store: QdrantVectorStore,
) -> None:
    await add(store, "large", *[[1.0, 0.0]] * 50)
    mine = await add(store, "small", [1.0, 0.5])
    hits = await store.search("small", QUERY, limit=1, min_score=0.0)
    assert [hit.document_id for hit in hits] == [mine]


async def test_min_score_and_limit(store: QdrantVectorStore) -> None:
    for vector in ([1.0, 0.0], [1.0, 0.1], [0.0, 1.0]):
        await add(store, "tenant-a", vector)
    assert len(await store.search("tenant-a", QUERY, limit=10, min_score=0.5)) == 2
    assert len(await store.search("tenant-a", QUERY, limit=1, min_score=0.5)) == 1


async def test_long_document_does_not_crowd_out_others(store: QdrantVectorStore) -> None:
    long = await add(store, "tenant-a", [1.0, 0.3], *[[1.0, 0.0]] * 50)
    short = await add(store, "tenant-a", [1.0, 0.5])
    hits = await store.search("tenant-a", QUERY, limit=2, min_score=0.0)
    assert [hit.document_id for hit in hits] == [long, short]
    assert hits[0].start > 0  # its best chunk, not its first


async def test_replacing_a_document_removes_its_old_chunks(
    store: QdrantVectorStore, client: AsyncQdrantClient
) -> None:
    document_id = await add(store, "tenant-a", [1.0, 0.0], [1.0, 0.1], [1.0, 0.2])
    await add(store, "tenant-a", [1.0, 0.0], document_id=document_id)
    assert (await client.count(COLLECTION)).count == 1


async def test_payload_and_deterministic_ids(
    store: QdrantVectorStore, client: AsyncQdrantClient
) -> None:
    document_id = await add(store, "tenant-a", [1.0, 0.0])
    [point] = await client.retrieve(COLLECTION, [point_id(document_id, 0)])
    assert point.payload is not None
    assert point.payload["tenant_id"] == "tenant-a"
    assert point.payload["document_id"] == str(document_id)
    assert point.payload["embedding_model"] == "model-1"
    assert point.payload["chunk_index"] == 0


async def test_vectors_of_another_model_are_ignored(
    store: QdrantVectorStore, client: AsyncQdrantClient
) -> None:
    await add(store, "tenant-a", [1.0, 0.0])
    other = make_store(client, model="model-2")
    assert await other.search("tenant-a", QUERY, limit=10, min_score=0.0) == []


async def test_dimension_mismatch_fails_fast_until_recreated(
    store: QdrantVectorStore, client: AsyncQdrantClient
) -> None:
    other = make_store(client, dimensions=3)
    with pytest.raises(VectorStoreConfigError, match="size 2, but EMBEDDING_DIMENSIONS is 3"):
        await other.prepare()
    await other.prepare(recreate=True)
    await other.prepare()


async def test_prepare_keeps_existing_data(store: QdrantVectorStore) -> None:
    await add(store, "tenant-a", [1.0, 0.0])
    await store.prepare()
    assert len(await store.search("tenant-a", QUERY, limit=10, min_score=0.0)) == 1
