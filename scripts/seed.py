"""Load the example clients and documents from seed_data.json. Safe to run repeatedly."""

import asyncio
import json
import logging
from pathlib import Path

from app.config import get_settings
from app.errors import ConflictError
from app.logging import configure_logging
from app.schemas.client import ClientCreate
from app.schemas.document import DocumentCreate
from app.services.container import Services, open_services

SEED_DATA_PATH = Path(__file__).with_name("seed_data.json")

logger = logging.getLogger(__name__)


async def seed_tenant(services: Services, tenant_id: str, entries: list[dict]) -> None:
    for entry in entries:
        data = ClientCreate.model_validate(entry["client"])
        try:
            client = await services.clients.create(tenant_id, data)
        except ConflictError:
            logger.info("%s: %s already exists, skipped", tenant_id, data.email)
            continue
        for item in entry["documents"]:
            document = await services.documents.create(
                tenant_id, client.id, DocumentCreate.model_validate(item)
            )
            logger.info("%s: '%s' %s", tenant_id, document.title, document.indexing_status)


async def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    seed_data: dict[str, list[dict]] = json.loads(SEED_DATA_PATH.read_text())
    async with open_services(settings) as services:
        for tenant_id, entries in seed_data.items():
            await seed_tenant(services, tenant_id, entries)


if __name__ == "__main__":
    asyncio.run(main())
