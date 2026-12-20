"""Opt-in check of both assignment examples against the provider configured in .env."""

import pytest
from pydantic import SecretStr
from qdrant_client import AsyncQdrantClient

from app.config import get_settings
from app.schemas.client import ClientCreate
from app.schemas.document import DocumentCreate
from app.services.container import open_services
from app.vectorstore.qdrant import QdrantVectorStore

pytestmark = pytest.mark.live_llm


async def test_assignment_examples(clean_database: str) -> None:
    settings = get_settings().model_copy(update={"database_url": SecretStr(clean_database)})
    store = QdrantVectorStore.from_settings(settings, AsyncQdrantClient(":memory:"))
    async with open_services(settings, vector_store=store) as services:
        client = await services.clients.create(
            "tenant-a",
            ClientCreate(first_name="John", last_name="Doe", email="john.doe@neviswealth.com"),
        )
        for title, content in (
            ("March statement", "Utility bill for electricity at 12 Harbour Street, Edinburgh."),
            ("Review", "The portfolio returned 2.1% against a benchmark of 1.8%."),
        ):
            document = await services.documents.create(
                "tenant-a", client.id, DocumentCreate(title=title, content=content)
            )
            assert document.indexing_status == "indexed"
            assert (document.summary is not None) == settings.summary_enabled

        # A real embedding model also matches documents weakly, so the client is first, not alone.
        by_email = await services.search.search("tenant-a", "NevisWealth")
        assert by_email[0].type == "client"
        assert by_email[0].client.id == client.id
        by_meaning = await services.search.search("tenant-a", "address proof")
        assert by_meaning[0].type == "document"
        assert by_meaning[0].document.title == "March statement"
