import pytest

from tests.integration.conftest import Stack, StackFactory, add_client, add_document, search

pytestmark = pytest.mark.integration


async def test_nevis_wealth_finds_the_client_by_email_domain(stack: Stack) -> None:
    """Assignment example 1."""
    client = await add_client(stack.a)
    await add_client(stack.a, first_name="Maria", last_name="Rossi", email="maria@example.com")
    assert await search(stack.a, "NevisWealth") == [
        {"type": "client", "score": 0.9, "matched_fields": ["email"], "client": client}
    ]


async def test_address_proof_finds_the_utility_bill(stack: Stack) -> None:
    """Assignment example 2."""
    client = await add_client(stack.a)
    bill = await add_document(stack.a, client["id"], "March", "A utility bill for 12 Harbour St")
    await add_document(stack.a, client["id"], "Review", "Quarterly portfolio performance")
    [result] = await search(stack.a, "address proof")
    assert result["type"] == "document"
    assert 0 < result["score"] <= 1
    assert result["snippet"] == bill["content"]
    assert result["document"] == {
        key: bill[key] for key in ("id", "client_id", "title", "summary", "created_at")
    }
    assert result["client"] == {
        key: client[key] for key in ("id", "first_name", "last_name", "email")
    }


@pytest.mark.parametrize(
    ("q", "score", "fields"),
    [
        ("john.doe@neviswealth.com", 1.0, ["email"]),
        ("JOHN", 1.0, ["first_name", "full_name", "email"]),
        ("  john doe  ", 1.0, ["full_name"]),
        ("retired", 0.72, ["description"]),
    ],
)
async def test_client_scoring(stack: Stack, q: str, score: float, fields: list[str]) -> None:
    await add_client(stack.a, description="Retired entrepreneur")
    [result] = await search(stack.a, q, type="client")
    assert result["score"] == pytest.approx(score)
    assert set(fields) <= set(result["matched_fields"])


async def test_typos_match_below_substring_score(stack: Stack) -> None:
    await add_client(stack.a, first_name="Katherine", last_name="Smith", email="ks@example.com")
    [result] = await search(stack.a, "Kathrine", type="client")
    assert "first_name" in result["matched_fields"]
    assert 0.3 <= result["score"] < 0.9


async def test_trigram_threshold_is_configurable(make_stack: StackFactory) -> None:
    stack = await make_stack(search_min_trigram_score=0.95)
    await add_client(stack.a, first_name="Katherine", last_name="Smith", email="ks@example.com")
    assert await search(stack.a, "Kathrine", type="client") == []


@pytest.mark.parametrize("q", ["%", "_", "%%%", "\\", "'", '"', "'; DROP TABLE clients; --"])
async def test_special_characters_match_literally(stack: Stack, q: str) -> None:
    await add_client(stack.a)
    assert await search(stack.a, q, type="client") == []
    marked = await add_client(stack.a, email="other@example.com", description=f"has {q} inside")
    [result] = await search(stack.a, q, type="client")
    assert result["client"]["id"] == marked["id"]


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"q": ""},
        {"q": "   "},
        {"q": "x" * 257},
        {"q": "a\x00b"},
        {"q": "x", "limit": 0},
        {"q": "x", "limit": 51},
        {"q": "x", "limit": "many"},
        {"q": "x", "type": "tenant"},
    ],
)
async def test_invalid_parameters(stack: Stack, params: dict) -> None:
    response = await stack.a.get("/search", params=params)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


async def test_boundary_parameters_are_accepted(stack: Stack) -> None:
    assert await search(stack.a, " " + "x" * 256 + " ", limit=50) == []


async def test_type_filter_and_limit(stack: Stack) -> None:
    for number in range(3):
        client = await add_client(
            stack.a, email=f"c{number}@example.com", description="Sent a utility bill"
        )
        await add_document(stack.a, client["id"], "Bill", "A utility bill")
    everything = await search(stack.a, "utility bill")
    assert [result["type"] for result in everything].count("client") == 3
    assert [result["type"] for result in everything].count("document") == 3
    scores = [result["score"] for result in everything]
    assert scores == sorted(scores, reverse=True)
    assert await search(stack.a, "utility bill", limit=2) == everything[:2]
    clients = await search(stack.a, "utility bill", type="client")
    assert {result["type"] for result in clients} == {"client"}
    documents = await search(stack.a, "utility bill", type="document")
    assert {result["type"] for result in documents} == {"document"}


async def test_client_only_search_does_not_call_the_model(stack: Stack) -> None:
    await search(stack.a, "anything", type="client")
    assert stack.llm.embed_calls == []


async def test_chunks_of_one_document_collapse_into_one_result(make_stack: StackFactory) -> None:
    stack = await make_stack(chunk_size=60, chunk_overlap=10)
    client = await add_client(stack.a)
    content = "Utility bill, page one.\n\n" + "Unrelated filler text about nothing. " * 5
    await add_document(stack.a, client["id"], "Utility bill", content)
    [result] = await search(stack.a, "address proof", type="document")
    assert "Utility bill" in result["snippet"]
    assert result["snippet"] in content


async def test_limit_above_top_k_can_still_be_filled(make_stack: StackFactory) -> None:
    stack = await make_stack(search_top_k_chunks=1)
    client = await add_client(stack.a)
    for number in range(3):
        await add_document(stack.a, client["id"], f"Bill {number}", "A utility bill")
    assert len(await search(stack.a, "address proof", type="document", limit=3)) == 3


async def test_vector_failure_still_returns_clients(stack: Stack) -> None:
    client = await add_client(stack.a)
    stack.llm.embed_error = RuntimeError("provider down")
    [result] = await search(stack.a, "NevisWealth")
    assert result["client"]["id"] == client["id"]


async def test_query_expansion_widens_the_search(make_stack: StackFactory) -> None:
    stack = await make_stack(search_query_expansion=True, summary_enabled=False)
    client = await add_client(stack.a)
    await add_document(stack.a, client["id"], "Flat", "Tenancy agreement")
    stack.llm.answer = "tenancy agreement\nlease"
    [result] = await search(stack.a, "where someone lives", type="document")
    assert result["document"]["title"] == "Flat"

    stack.llm.complete_error = RuntimeError("provider down")
    assert await search(stack.a, "where someone lives", type="document") == []
    assert len(await search(stack.a, "tenancy", type="document")) == 1


async def test_health(stack: Stack) -> None:
    response = await stack.anonymous.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "postgres": "ok", "qdrant": "ok"}
    await stack.qdrant.delete_collection(stack.settings.qdrant_collection)
    degraded = (await stack.anonymous.get("/health")).json()
    assert degraded == {"status": "degraded", "postgres": "ok", "qdrant": "unavailable"}


async def test_unexpected_errors_use_the_uniform_body(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def explode(*_: object) -> None:
        raise RuntimeError("internal detail")

    monkeypatch.setattr(stack.services.clients, "get", explode)
    response = await stack.a.get("/clients/00000000-0000-0000-0000-000000000000")
    assert response.status_code == 500
    assert response.json()["error"] == {
        "code": "internal_error",
        "message": "Internal server error",
    }


async def _reranking_stack(make_stack: StackFactory) -> Stack:
    stack = await make_stack(reranker_enabled=True, reranker_model="fake-reranker")
    client = await add_client(stack.a)
    await add_document(stack.a, client["id"], "Flat", "Tenancy agreement")
    await add_document(stack.a, client["id"], "Bill", "A utility bill")
    await add_document(stack.a, client["id"], "Review", "Quarterly performance")
    return stack


async def test_reranker_decides_what_is_returned_and_in_what_order(
    make_stack: StackFactory,
) -> None:
    stack = await _reranking_stack(make_stack)
    # The tenancy agreement shares no words with the query, so vector similarity alone drops it.
    stack.llm.relevance = {"Tenancy": 0.9, "utility": 0.4, "Quarterly": 0.01}
    results = await search(stack.a, "address proof", type="document")
    assert [(r["document"]["title"], r["score"]) for r in results] == [("Flat", 0.9), ("Bill", 0.4)]


async def test_reranker_failure_falls_back_to_vector_ranking(make_stack: StackFactory) -> None:
    stack = await _reranking_stack(make_stack)
    stack.llm.rerank_error = RuntimeError("provider down")
    [result] = await search(stack.a, "address proof", type="document")
    assert result["document"]["title"] == "Bill"


async def test_reranker_only_sees_the_callers_documents(make_stack: StackFactory) -> None:
    stack = await _reranking_stack(make_stack)
    other = await add_client(stack.b)
    await add_document(stack.b, other["id"], "Private", "Tenant B secret")
    stack.llm.relevance = {"secret": 0.9}
    assert await search(stack.a, "secret", type="document") == []
    [texts] = stack.llm.rerank_calls
    assert len(texts) == 3
    assert not any("secret" in text for text in texts)


async def test_reranker_is_not_called_when_disabled(stack: Stack) -> None:
    client = await add_client(stack.a)
    await add_document(stack.a, client["id"], "Bill", "A utility bill")
    await search(stack.a, "address proof")
    assert stack.llm.rerank_calls == []
