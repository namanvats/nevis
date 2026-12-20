from http import HTTPStatus

from fastapi import APIRouter

from app.api.clients import ClientId
from app.api.dependencies import ServicesDep, TenantDep
from app.api.responses import error_responses
from app.schemas.document import Document, DocumentCreate

router = APIRouter(prefix="/clients/{id}/documents", tags=["documents"])


@router.post("", status_code=HTTPStatus.CREATED, responses=error_responses(HTTPStatus.NOT_FOUND))
async def create_document(
    client_id: ClientId, body: DocumentCreate, tenant_id: TenantDep, services: ServicesDep
) -> Document:
    """Add a document to a client, index it for semantic search and summarise it.

    The document is kept even if indexing fails; check `indexing_status`.
    """
    return await services.documents.create(tenant_id, client_id, body)
