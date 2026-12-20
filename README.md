# Nevis Wealth Search API

A REST service for wealth advisors to search **clients** and their **documents**.

- **Clients** are matched by name, email and description: `NevisWealth` finds `john.doe@neviswealth.com`.
- **Documents** are matched by meaning: `address proof` finds a utility bill.
- Each document gets a short **LLM summary**.
- **Tenants are isolated:** you only ever see your own tenant's data.

Python 3.12 · FastAPI · PostgreSQL · Qdrant · OpenRouter (through the OpenAI SDK)

## Quick start

You need Docker and an [OpenRouter](https://openrouter.ai) API key.

```bash
cp .env.example .env                 # then set OPENROUTER_API_KEY
docker compose up -d --build --wait
curl http://localhost:8000/health
```

- API: <http://localhost:8000>, Swagger: <http://localhost:8000/docs>
- Demo API keys: `demo-key-a` (tenant A) and `demo-key-b` (tenant B)
- Optional sample data: `docker compose exec api python -m scripts.seed`
- Stop: `docker compose down` (add `-v` to delete the data too)

## How it works

```mermaid
%%{init: {"themeVariables": {"fontFamily": "arial"}}}%%
flowchart TD
    U["Advisor / API client"] --> A["FastAPI service<br/>routers, services<br/>chunking"]
    A --> P[("PostgreSQL<br/>source of truth")]
    A --> Q[("Qdrant<br/>chunk vector index")]
    A --> O["OpenRouter<br/>embeddings<br/>summaries<br/>reranking"]
    classDef service fill:#3b3486,stroke:#7f77dd,color:#fff
    classDef store fill:#21503f,stroke:#5dcaa5,color:#fff
    classDef external fill:#444,stroke:#999,color:#fff
    class A service
    class P,Q store
    class O external
```

### Adding a document

```mermaid
%%{init: {"themeVariables": {"fontFamily": "arial"}}}%%
flowchart LR
    V["Validate<br/>check client"] --> S["Save document<br/>status: pending"]
    S --> C["Chunk + embed<br/>one batched call"]
    C --> X["Upsert vectors<br/>Qdrant"]
    X --> M["Summarise<br/>optional"]
    M --> D["Save result<br/>status: indexed"]
    C -. "if indexing fails" .-> F["status: failed<br/>request still<br/>returns 201"]
    F -. "background indexer, every 15 s" .-> C
    classDef service fill:#3b3486,stroke:#7f77dd,color:#fff
    classDef store fill:#21503f,stroke:#5dcaa5,color:#fff
    classDef optional fill:#444,stroke:#999,color:#fff
    class V,C service
    class S,X,D store
    class M,F optional
```

The background indexer runs inside the API. It retries `failed` documents, and `pending` ones that
were interrupted. So documents added during a model outage become searchable by themselves.

### Searching

```mermaid
%%{init: {"themeVariables": {"fontFamily": "arial"}}}%%
flowchart TD
    R["GET /search<br/>validate<br/>q, limit, type"] --> C["Search clients<br/>substring + trigram"]
    R --> E["Embed query<br/>OpenRouter"]
    C --> S["Score fields<br/>exact, substring<br/>fuzzy"]
    E --> V["Vector search<br/>best chunk<br/>per document"]
    V --> H["Load documents<br/>from PostgreSQL"]
    H --> K["Rerank<br/>optional"]
    S --> M["Merge + rank<br/>sort by score<br/>apply limit"]
    K --> M
    classDef service fill:#3b3486,stroke:#7f77dd,color:#fff
    classDef store fill:#21503f,stroke:#5dcaa5,color:#fff
    classDef external fill:#444,stroke:#999,color:#fff
    class R,S,M service
    class C,V,H store
    class E,K external
```

## Try it

**1. Create a client** (returns 201 with an `id`)

```bash
curl -X POST http://localhost:8000/clients -H 'X-API-Key: demo-key-a' -H 'Content-Type: application/json' \
  -d '{"first_name":"John","last_name":"Doe","email":"john.doe@neviswealth.com","description":"Retired entrepreneur with a conservative portfolio."}'
```

**2. Add a document** (returns 201 with `indexing_status: "indexed"` and a `summary`)

```bash
CLIENT_ID=paste-the-id-here
curl -X POST http://localhost:8000/clients/$CLIENT_ID/documents -H 'X-API-Key: demo-key-a' -H 'Content-Type: application/json' \
  -d '{"title":"Electricity statement March","content":"Utility bill from Northern Power Ltd. Account holder John Doe, 12 Harbour Street, Edinburgh EH6 7AB. Electricity supplied 1 to 31 March 2026. Amount due 84.20 GBP by 15 April 2026."}'
```

**3. Find a client by email domain**

```bash
curl -H 'X-API-Key: demo-key-a' 'http://localhost:8000/search?q=NevisWealth&type=client'
```

```json
[
  {
    "type": "client",
    "score": 0.9,
    "matched_fields": [
      "email"
    ],
    "client": {
      "id": "848c3523-f992-4182-8b42-e6ab7d171405",
      "first_name": "John",
      "last_name": "Doe",
      "email": "john.doe@neviswealth.com",
      "description": "Retired entrepreneur with a conservative portfolio.",
      "social_links": [],
      "created_at": "2026-12-20T13:49:05.332558Z"
    }
  }
]
```

**4. Find a document by meaning** (the text never says "address proof")

```bash
curl -H 'X-API-Key: demo-key-a' 'http://localhost:8000/search?q=address%20proof&type=document'
```

```json
[
  {
    "type": "document",
    "score": 0.11144446,
    "snippet": "Utility bill from Northern Power Ltd. Account holder John Doe, 12 Harbour Street, Edinburgh EH6 7AB. Electricity supplied 1 to 31 March 2026. Amount due 84.20 GBP by 15 April 2026.",
    "document": {
      "id": "7650e637-b9ca-4c8a-b40b-a4e42d9033b4",
      "client_id": "848c3523-f992-4182-8b42-e6ab7d171405",
      "title": "Electricity statement March",
      "summary": "This is a utility bill from Northern Power Ltd for the electricity account of John Doe.\n\n- Electricity supplied: 1 to 31 March 2026.\n- Amount due: 84.20 GBP.\n- Payment due by: 15 April 2026.\n- Account holder address: 12 Harbour Street, Edinburgh EH6 7AB.",
      "created_at": "2026-12-20T13:49:18.633345Z"
    },
    "client": {
      "id": "848c3523-f992-4182-8b42-e6ab7d171405",
      "first_name": "John",
      "last_name": "Doe",
      "email": "john.doe@neviswealth.com"
    }
  }
]
```

Without `type`, both kinds come back in one list, best score first.

## Tenant isolation

The tenant comes **only** from the API key, never from the request.

| Call, with John belonging to tenant A | Result |
|---|---|
| `curl -H 'X-API-Key: demo-key-b' 'http://localhost:8000/search?q=NevisWealth'` | `[]` |
| `curl -H 'X-API-Key: demo-key-b' http://localhost:8000/clients/$CLIENT_ID` | 404, as if the client did not exist |
| `curl -H 'X-API-Key: wrong' 'http://localhost:8000/search?q=john'` | 401 |

Every SQL query filters by tenant. Qdrant filters by tenant during the vector search, so other
tenants' data is never scored. A database constraint blocks documents under another tenant's client.

## API

| Endpoint | Result |
|---|---|
| `POST /clients` | 201, or 409 for an email the tenant already has |
| `GET /clients/{id}` | 200 or 404 |
| `POST /clients/{id}/documents` | 201 or 404 |
| `GET /search?q=&limit=&type=` | 200; `type` is `client` or `document` |
| `GET /health` | 200, no key needed |

Invalid input returns 422. Errors look like `{"error": {"code": "...", "message": "..."}}`.
Full reference: Swagger or [docs/openapi.json](docs/openapi.json).

## Configuration

All settings are in `.env`; [.env.example](.env.example) has working values. Apply changes with
`docker compose up -d`.

| Setting | Default | Meaning |
|---|---|---|
| `OPENROUTER_API_KEY`, `OPENROUTER_BASE_URL` | | Model provider (any OpenAI-compatible URL) |
| `CHAT_MODEL`, `CHAT_REASONING_EFFORT` | | Summaries and query expansion |
| `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS` | | Must match each other |
| `LLM_TIMEOUT_SECONDS`, `LLM_MAX_RETRIES` | 30, 2 | Per model call |
| `RERANKER_ENABLED` | false (true in the example) | Rerank document results with a second model |
| `RERANKER_MODEL`, `RERANKER_MIN_SCORE` | none, 0.05 | Reranker and the lowest relevance returned |
| `SUMMARY_ENABLED` | true | Summarise new documents |
| `SEARCH_MIN_VECTOR_SCORE` | 0.25 in the example | Lowest similarity returned; depends on the model |
| `SEARCH_QUERY_EXPANSION` | false | Also search related terms: finds more, slower, noisier |
| `SEARCH_MIN_TRIGRAM_SCORE` | 0.3 | Typo tolerance for clients |
| `SEARCH_TOP_K_CHUNKS` | 30 | Most documents fetched per search |
| `SEARCH_DEFAULT_LIMIT`, `SEARCH_MAX_LIMIT`, `SEARCH_QUERY_MAX_CHARS` | 10, 50, 256 | Request limits |
| `MAX_DOCUMENT_CHARS` | 64000 | Longer documents are rejected, never cut |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | 800, 100 | Characters |
| `REINDEX_INTERVAL_SECONDS` | 15 | Background indexer; 0 turns it off |
| `REINDEX_PENDING_AFTER_SECONDS` | 300 | When a `pending` document counts as interrupted |
| `REINDEX_BATCH_SIZE` | 100 | Documents loaded at a time |
| `TENANT_API_KEYS` | | JSON map of API key to tenant |
| `DATABASE_URL`, `QDRANT_URL`, `QDRANT_COLLECTION`, `QDRANT_TIMEOUT_SECONDS`, `LOG_LEVEL` | | Infrastructure |

After changing the embedding model or its dimensions, rebuild the index:

```bash
docker compose run --rm api python -m scripts.reindex --recreate
```

## Tests

```bash
uv run pytest                   # unit tests, no network
docker compose up -d db
uv run pytest -m integration    # real PostgreSQL, fake models
uv run pytest -m live_llm       # real models, needs the key in .env
```

For a longer manual test, this loads two tenants, three clients and seven documents into the
running API, then runs 17 searches against them:

```bash
uv run python -m manual_tests.run_scenario                 # load the data, then search
uv run python -m manual_tests.run_scenario --search-only   # search again, add nothing
```

To send the same data by hand, import
[the Postman collection](manual_tests/nevis.postman_collection.json) instead. Use one or the
other on an empty database (`docker compose down -v` empties it and deletes all local data).

To run the API without Docker: `docker compose up -d db qdrant`, `uv run alembic upgrade head`,
then `uv run uvicorn --factory app.main:create_app --reload`.

## Assumptions

- Documents arrive as clean, extracted text and are not edited.
- An API key identifies a tenant, not a user.
- An email is unique per tenant, ignoring case.

## Design decisions and tradeoffs

- **PostgreSQL + Qdrant:** Qdrant is a rebuildable index that scales on its own, at the cost of a
  second system to keep in step.
- **Indexing inside the request:** simple and searchable at once, but the caller waits for the models.
- **Background indexer inside the API:** no queue to run; suited to a single API instance.
- **Optional reranker:** more accurate than a similarity threshold, for one more model call per
  search. If it fails, documents are ranked by vector similarity.
- **Summaries at upload time:** paid once, and search stays fast.
- **One ranked list:** client and document scores are different measures, so the order between the
  two types is approximate.

## Known limitations

- Score thresholds were checked on a few samples only: tune them on real data.
- Without the reranker, a short bill can be missed for "address proof", and name searches can
  return weakly related documents.
- The reranker only sees each document's best passage by vector similarity.
- A document that always fails is retried every interval, without backoff.
- A missing summary alone is not retried automatically: run `python -m scripts.reindex`.
- If the model provider is down, search returns clients only.

## Scale and next steps

- **Now:** one node, designed for about a million chunks (not load tested).
- **10x:** a queue with workers for indexing, and cached query embeddings.
- **100x:** a Qdrant cluster and database replicas.
- **Before production:** JWT/SSO login, per-document permissions, row-level security, rate limits
  and pagination.
