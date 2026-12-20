from http import HTTPStatus
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Path

from app.api.dependencies import ServicesDep, TenantDep
from app.api.responses import error_responses
from app.schemas.client import Client, ClientCreate

router = APIRouter(prefix="/clients", tags=["clients"])

ClientId = Annotated[UUID, Path(alias="id")]


@router.post("", status_code=HTTPStatus.CREATED, responses=error_responses(HTTPStatus.CONFLICT))
async def create_client(body: ClientCreate, tenant_id: TenantDep, services: ServicesDep) -> Client:
    """Create a client. Emails are unique per tenant, ignoring case."""
    return await services.clients.create(tenant_id, body)


@router.get("/{id}", responses=error_responses(HTTPStatus.NOT_FOUND))
async def get_client(client_id: ClientId, tenant_id: TenantDep, services: ServicesDep) -> Client:
    return await services.clients.get(tenant_id, client_id)
