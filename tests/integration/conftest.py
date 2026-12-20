"""Real PostgreSQL, in-process Qdrant, fake models."""

import asyncio
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import asyncpg
import httpx
import pytest
from alembic import command
from alembic.config import Config
from qdrant_client import AsyncQdrantClient
from sqlalchemy import make_url, text

from app.config import Settings
from app.constants import API_KEY_HEADER
from app.db.session import create_engine
from app.main import create_app
from app.services.container import Services
from app.vectorstore.qdrant import QdrantVectorStore
from tests.fakes import FakeLLM, make_settings

ALEMBIC_INI = Path(__file__).parents[2] / "alembic.ini"
TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+asyncpg://nevis:nevis@localhost:5432/nevis_test"
)


@dataclass
class Stack:
    """One running app and the fakes behind it."""

    a: httpx.AsyncClient
    b: httpx.AsyncClient
    anonymous: httpx.AsyncClient
    llm: FakeLLM
    qdrant: AsyncQdrantClient
    services: Services
    settings: Settings


StackFactory = Callable[..., Awaitable[Stack]]


async def _create_database() -> None:
    url = make_url(TEST_DATABASE_URL)
    # Tables are truncated between tests, so refuse anything that could be a real database.
    assert url.database and url.database.endswith("_test")
    admin_url = url.set(drivername="postgresql", database="postgres")
    connection = await asyncpg.connect(admin_url.render_as_string(hide_password=False))
    try:
        await connection.execute(f'CREATE DATABASE "{url.database}"')
    except asyncpg.DuplicateDatabaseError:
        pass
    finally:
        await connection.close()


@pytest.fixture(scope="session")
def database_url() -> str:
    asyncio.run(_create_database())
    config = Config(ALEMBIC_INI)
    config.attributes["settings"] = make_settings(database_url=TEST_DATABASE_URL)
    command.upgrade(config, "head")
    return TEST_DATABASE_URL


@pytest.fixture
async def clean_database(database_url: str) -> str:
    engine = create_engine(make_settings(database_url=database_url))
    async with engine.begin() as connection:
        await connection.execute(text("TRUNCATE clients, documents"))
    await engine.dispose()
    return database_url


@asynccontextmanager
async def _open_stack(database_url: str, **overrides: object) -> AsyncIterator[Stack]:
    settings = make_settings(database_url=database_url, **overrides)
    llm = FakeLLM()
    qdrant = AsyncQdrantClient(":memory:")
    app = create_app(
        settings, llm=llm, vector_store=QdrantVectorStore.from_settings(settings, qdrant)
    )

    def http_client(api_key: str | None) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            # Assert on the 500 body rather than have the exception re-raised into the test.
            transport=httpx.ASGITransport(app, raise_app_exceptions=False),
            base_url="http://test",
            headers={API_KEY_HEADER: api_key} if api_key else {},
        )

    async with (
        app.router.lifespan_context(app),
        http_client("key-a") as a,
        http_client("key-b") as b,
        http_client(None) as anonymous,
    ):
        yield Stack(a, b, anonymous, llm, qdrant, app.state.services, settings)


@pytest.fixture
async def make_stack(clean_database: str) -> AsyncIterator[StackFactory]:
    """Start an app with custom settings."""
    async with AsyncExitStack() as exit_stack:

        async def factory(**overrides: object) -> Stack:
            return await exit_stack.enter_async_context(_open_stack(clean_database, **overrides))

        yield factory


@pytest.fixture
async def stack(make_stack: StackFactory) -> Stack:
    return await make_stack()


async def add_client(http: httpx.AsyncClient, **overrides: object) -> dict:
    body = {"first_name": "John", "last_name": "Doe", "email": "john.doe@neviswealth.com"}
    response = await http.post("/clients", json=body | overrides)
    assert response.status_code == 201, response.text
    return response.json()


async def add_document(http: httpx.AsyncClient, client_id: str, title: str, content: str) -> dict:
    response = await http.post(
        f"/clients/{client_id}/documents", json={"title": title, "content": content}
    )
    assert response.status_code == 201, response.text
    return response.json()


async def search(http: httpx.AsyncClient, q: str, **params: object) -> list[dict]:
    response = await http.get("/search", params={"q": q, **params})
    assert response.status_code == 200, response.text
    return response.json()
