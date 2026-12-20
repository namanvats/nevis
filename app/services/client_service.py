from uuid import UUID

from app.db.models import ClientRow
from app.db.session import SessionFactory
from app.errors import NotFoundError
from app.repositories.clients import ClientRepository
from app.schemas.client import Client, ClientCreate


class ClientService:
    def __init__(self, session_factory: SessionFactory) -> None:
        self._session_factory = session_factory

    async def create(self, tenant_id: str, data: ClientCreate) -> Client:
        client = ClientRow(tenant_id=tenant_id, **data.model_dump())
        async with self._session_factory.begin() as session:
            await ClientRepository(session).add(client)
        return Client.model_validate(client)

    async def get(self, tenant_id: str, client_id: UUID) -> Client:
        async with self._session_factory() as session:
            client = await ClientRepository(session).get(tenant_id, client_id)
        if client is None:
            raise NotFoundError("Client not found")
        return Client.model_validate(client)
