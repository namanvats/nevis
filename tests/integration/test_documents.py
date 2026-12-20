import asyncio
from datetime import datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import text

from app.db.session import create_engine
from tests.integration.conftest import Stack, StackFactory, add_client, add_document, search

pytestmark = pytest.mark.integration


async def test_create(stack: Stack) -> None:
    client = await add_client(stack.a)
    document = await add_document(stack.a, client["id"], " Bill ", "  Utility bill\n")
    assert document["client_id"] == client["id"]
    assert document["title"] == "Bill"
    assert document["content"] == "  Utility bill\n"  # stored verbatim
    assert document["summary"] == stack.llm.answer
    assert document["indexing_status"] == "indexed"
    assert datetime.fromisoformat(document["created_at"]).utcoffset() == timedelta(0)


async def test_chunks_are_embedded_in_one_request_with_the_title(
    make_stack: StackFactory,
) -> None:
    stack = await make_stack(chunk_size=50, chunk_overlap=10)
    client = await add_client(stack.a)
    await add_document(stack.a, client["id"], "Lease", "One sentence here. " * 20)
    [texts] = stack.llm.embed_calls
    assert len(texts) > 1
    assert all(chunk.startswith("Lease\n\n") for chunk in texts)


@pytest.mark.parametrize(
    "change", [{"content": " \n "}, {"content": "a\x00b"}, {"title": " "}, {"content": None}]
)
async def test_invalid_input(stack: Stack, change: dict) -> None:
    client = await add_client(stack.a)
    response = await stack.a.post(
        f"/clients/{client['id']}/documents", json={"title": "T", "content": "C"} | change
    )
    assert response.status_code == 422


async def test_content_limit_rejects_instead_of_truncating(make_stack: StackFactory) -> None:
    stack = await make_stack(max_document_chars=20)
    client = await add_client(stack.a)
    url = f"/clients/{client['id']}/documents"
    accepted = await stack.a.post(url, json={"title": "T", "content": "x" * 20})
    assert accepted.status_code == 201
    rejected = await stack.a.post(url, json={"title": "T", "content": "x" * 21})
    assert rejected.status_code == 422
    assert rejected.json()["error"]["message"] == "content must not exceed 20 characters"


async def test_unknown_client(stack: Stack) -> None:
    body = {"title": "T", "content": "C"}
    assert (await stack.a.post(f"/clients/{uuid4()}/documents", json=body)).status_code == 404
    assert (await stack.a.post("/clients/nope/documents", json=body)).status_code == 422


async def test_indexing_failure_keeps_the_document_and_reindex_recovers_it(stack: Stack) -> None:
    client = await add_client(stack.a)
    stack.llm.embed_error = RuntimeError("provider down")
    document = await add_document(stack.a, client["id"], "Bill", "A utility bill")
    assert document["indexing_status"] == "failed"
    assert document["summary"] == stack.llm.answer

    stack.llm.embed_error = None
    assert await search(stack.a, "address proof", type="document") == []
    report = await stack.services.documents.reindex(everything=False)
    assert (report.indexed, report.failed) == (1, 0)
    [result] = await search(stack.a, "address proof", type="document")
    assert result["document"]["id"] == document["id"]


async def test_summary_failure_is_not_fatal_and_is_retried(stack: Stack) -> None:
    client = await add_client(stack.a)
    stack.llm.complete_error = RuntimeError("provider down")
    document = await add_document(stack.a, client["id"], "Bill", "A utility bill")
    assert document["summary"] is None
    assert document["indexing_status"] == "indexed"

    stack.llm.complete_error = None
    await stack.services.documents.reindex(everything=False)
    [result] = await search(stack.a, "address proof", type="document")
    assert result["document"]["summary"] == stack.llm.answer


async def test_summaries_can_be_disabled(make_stack: StackFactory) -> None:
    stack = await make_stack(summary_enabled=False)
    client = await add_client(stack.a)
    document = await add_document(stack.a, client["id"], "Bill", "A utility bill")
    assert document["summary"] is None
    assert stack.llm.prompts == []


async def test_full_reindex_rebuilds_a_wiped_index_and_keeps_tenants(
    make_stack: StackFactory,
) -> None:
    # A batch size of 1 also exercises paging.
    stack = await make_stack(reindex_batch_size=1)
    owners = {}
    for http, tenant in ((stack.a, "tenant-a"), (stack.b, "tenant-b")):
        client = await add_client(http)
        for number in range(3):
            document = await add_document(http, client["id"], f"Doc {number}", "A utility bill")
            owners[document["id"]] = tenant

    collection = stack.settings.qdrant_collection
    before, _ = await stack.qdrant.scroll(collection)
    await stack.qdrant.delete(collection, points_selector=[point.id for point in before])
    assert await search(stack.a, "address proof", type="document") == []

    report = await stack.services.documents.reindex(everything=True)
    assert (report.indexed, report.failed) == (6, 0)
    after, _ = await stack.qdrant.scroll(collection)
    assert {p.payload["document_id"]: p.payload["tenant_id"] for p in after} == owners
    assert {p.id for p in after} == {p.id for p in before}


async def test_interrupted_full_reindex_is_resumed_by_a_plain_one(stack: Stack) -> None:
    client = await add_client(stack.a)
    await add_document(stack.a, client["id"], "Bill", "A utility bill")
    stack.llm.embed_error = RuntimeError("provider down")
    assert (await stack.services.documents.reindex(everything=True)).failed == 1
    stack.llm.embed_error = None
    assert (await stack.services.documents.reindex(everything=False)).indexed == 1


async def test_database_refuses_a_document_under_another_tenants_client(stack: Stack) -> None:
    client = await add_client(stack.a)
    engine = create_engine(stack.settings)
    with pytest.raises(Exception, match="fk_documents_tenant_id_client_id"):
        async with engine.begin() as connection:
            await connection.execute(
                text(
                    "INSERT INTO documents (id, tenant_id, client_id, title, content, "
                    "indexing_status) VALUES (gen_random_uuid(), 'tenant-b', :client, 't', 'c', "
                    "'pending')"
                ),
                {"client": client["id"]},
            )
    await engine.dispose()


async def _execute(stack: Stack, statement: str, document_id: str) -> None:
    engine = create_engine(stack.settings)
    async with engine.begin() as connection:
        await connection.execute(text(statement), {"id": document_id})
    await engine.dispose()


async def test_running_app_indexes_a_failed_document_by_itself(make_stack: StackFactory) -> None:
    stack = await make_stack(reindex_interval_seconds=1)
    client = await add_client(stack.a)
    stack.llm.embed_error = RuntimeError("provider down")
    await add_document(stack.a, client["id"], "Bill", "A utility bill")
    stack.llm.embed_error = None
    async with asyncio.timeout(10):
        while not await search(stack.a, "address proof", type="document"):  # noqa: ASYNC110 (polls the API)
            await asyncio.sleep(0.1)


async def test_background_pass_leaves_recent_pending_documents_alone(stack: Stack) -> None:
    client = await add_client(stack.a)
    document = await add_document(stack.a, client["id"], "Bill", "A utility bill")
    await _execute(
        stack, "UPDATE documents SET indexing_status = 'pending' WHERE id = :id", document["id"]
    )
    assert (await stack.services.documents.retry_unindexed()).indexed == 0

    await _execute(
        stack,
        "UPDATE documents SET created_at = now() - interval '1 hour' WHERE id = :id",
        document["id"],
    )
    assert (await stack.services.documents.retry_unindexed()).indexed == 1


async def test_background_pass_does_not_retry_summaries_alone(stack: Stack) -> None:
    client = await add_client(stack.a)
    stack.llm.complete_error = RuntimeError("provider down")
    await add_document(stack.a, client["id"], "Bill", "A utility bill")
    stack.llm.prompts.clear()
    report = await stack.services.documents.retry_unindexed()
    assert (report.indexed, report.failed) == (0, 0)
    assert stack.llm.prompts == []
