import httpx
import pytest

from app.vectorstore.base import ChunkHit
from tests.integration.conftest import Stack, add_client, add_document, search

pytestmark = pytest.mark.integration

EXAMPLE_QUERIES = ["NevisWealth", "address proof", "utility bill", "john", "Jon Do", "retired"]


async def _add_john_with_bill(http: httpx.AsyncClient) -> tuple[dict, dict]:
    client = await add_client(http, description="Retired")
    return client, await add_document(http, client["id"], "Bill", "A utility bill for John")


@pytest.mark.parametrize("q", EXAMPLE_QUERIES)
async def test_other_tenant_sees_nothing(stack: Stack, q: str) -> None:
    await _add_john_with_bill(stack.a)
    assert await search(stack.a, q) != []
    assert await search(stack.b, q) == []


@pytest.mark.parametrize("q", EXAMPLE_QUERIES)
async def test_same_data_in_two_tenants_stays_separate(stack: Stack, q: str) -> None:
    owned = {}
    for http in (stack.a, stack.b):
        client, document = await _add_john_with_bill(http)
        owned[http] = {client["id"], document["id"]}
    for http, ids in owned.items():
        results = await search(http, q)
        assert results
        assert {result[result["type"]]["id"] for result in results} <= ids


async def test_small_tenant_is_not_starved(stack: Stack) -> None:
    large = await add_client(stack.a)
    for number in range(stack.settings.search_top_k_chunks + 5):
        await add_document(stack.a, large["id"], f"{number}", "address proof")
    _, document = await _add_john_with_bill(stack.b)
    [result] = await search(stack.b, "address proof", type="document")
    assert result["document"]["id"] == document["id"]


async def test_foreign_client_looks_nonexistent(stack: Stack) -> None:
    client = await add_client(stack.a)
    url = f"/clients/{client['id']}"
    missing = "/clients/00000000-0000-0000-0000-000000000000"
    body = {"title": "T", "content": "C"}

    foreign_get = await stack.b.get(url)
    assert foreign_get.status_code == 404
    assert foreign_get.json() == (await stack.b.get(missing)).json()
    foreign_post = await stack.b.post(f"{url}/documents", json=body)
    assert foreign_post.status_code == 404
    assert foreign_post.json() == (await stack.b.post(f"{missing}/documents", json=body)).json()


async def test_tenant_in_body_or_query_is_ignored(stack: Stack) -> None:
    client = await add_client(stack.a, tenant_id="tenant-b")
    await add_document(stack.a, client["id"], "Bill", "A utility bill")
    assert await search(stack.b, "NevisWealth") == []
    assert await search(stack.b, "NevisWealth", tenant_id="tenant-a") == []
    assert len(await search(stack.a, "NevisWealth", tenant_id="tenant-b")) == 1


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": ""}, {"X-API-Key": "wrong"}])
async def test_every_endpoint_requires_a_valid_key(stack: Stack, headers: dict) -> None:
    client_id = (await add_client(stack.a))["id"]
    requests = [
        ("POST", "/clients", {"first_name": "a", "last_name": "b", "email": "a@example.com"}),
        ("GET", f"/clients/{client_id}", None),
        ("POST", f"/clients/{client_id}/documents", {"title": "t", "content": "c"}),
        ("GET", "/search?q=john", None),
    ]
    for method, url, body in requests:
        response = await stack.anonymous.request(method, url, json=body, headers=headers)
        assert response.status_code == 401, url
        assert response.json()["error"]["code"] == "unauthorized"


async def test_hits_leaked_by_a_faulty_store_are_dropped(
    stack: Stack, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Simulates a broken Qdrant filter, with both an honest and a mislabelled payload."""
    _, document = await _add_john_with_bill(stack.a)

    for claimed_tenant in ("tenant-a", "tenant-b"):

        async def leak(*_: object, tenant: str = claimed_tenant, **__: object) -> list[ChunkHit]:
            return [ChunkHit(tenant, document["id"], 0, 5, 0.9)]

        monkeypatch.setattr(stack.services.search._vector_store, "search", leak)
        caplog.clear()
        assert await search(stack.b, "address proof") == []
        assert any(record.levelname == "ERROR" for record in caplog.records)
