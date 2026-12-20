from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import clients, documents, health, search
from app.config import Settings, get_settings
from app.constants import API_TITLE, API_VERSION
from app.errors import register_exception_handlers
from app.llm.base import LLMClient
from app.logging import configure_logging
from app.services.background_indexer import background_indexer
from app.services.container import open_services
from app.vectorstore.base import VectorStore


def create_app(
    settings: Settings | None = None,
    *,
    llm: LLMClient | None = None,
    vector_store: VectorStore | None = None,
) -> FastAPI:
    """Build the app. Arguments replace the configured defaults in tests."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Read here, not in create_app, so the OpenAPI document can be exported without an .env.
        app.state.settings = settings or get_settings()
        configure_logging(app.state.settings.log_level)
        async with open_services(
            app.state.settings, llm=llm, vector_store=vector_store
        ) as services:
            app.state.services = services
            async with background_indexer(
                services.documents, app.state.settings.reindex_interval_seconds
            ):
                yield

    app = FastAPI(title=API_TITLE, version=API_VERSION, lifespan=lifespan)
    register_exception_handlers(app)
    for module in (clients, documents, search, health):
        app.include_router(module.router)
    return app
