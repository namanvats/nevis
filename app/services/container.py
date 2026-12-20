"""Wires adapters into services. Shared by the API, the scripts and the tests."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from app.config import Settings
from app.db.session import create_engine, create_session_factory
from app.llm.base import LLMClient
from app.llm.client import OpenAICompatibleClient
from app.services.client_service import ClientService
from app.services.document_service import DocumentService
from app.services.health_service import HealthService
from app.services.search_service import SearchService
from app.vectorstore.base import VectorStore
from app.vectorstore.qdrant import QdrantVectorStore


@dataclass(frozen=True)
class Services:
    clients: ClientService
    documents: DocumentService
    search: SearchService
    health: HealthService


@asynccontextmanager
async def open_services(
    settings: Settings,
    *,
    llm: LLMClient | None = None,
    vector_store: VectorStore | None = None,
    recreate_index: bool = False,
) -> AsyncIterator[Services]:
    """Open all connections, check the vector index, and close everything on exit."""
    engine = create_engine(settings)
    session_factory = create_session_factory(engine)
    llm = llm or OpenAICompatibleClient(settings)
    vector_store = vector_store or QdrantVectorStore.from_settings(settings)
    try:
        await vector_store.prepare(recreate=recreate_index)
        yield Services(
            clients=ClientService(session_factory),
            documents=DocumentService(settings, session_factory, llm, vector_store),
            search=SearchService(settings, session_factory, llm, vector_store),
            health=HealthService(session_factory, vector_store),
        )
    finally:
        await vector_store.close()
        await llm.close()
        await engine.dispose()
