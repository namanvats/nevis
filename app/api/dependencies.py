from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import APIKeyHeader

from app.auth import resolve_tenant
from app.constants import API_KEY_HEADER
from app.errors import UnauthorizedError
from app.services.container import Services

_api_key_header = APIKeyHeader(name=API_KEY_HEADER, auto_error=False)


def get_services(request: Request) -> Services:
    return request.app.state.services


def get_tenant(request: Request, api_key: Annotated[str | None, Depends(_api_key_header)]) -> str:
    """The only source of a tenant id. Nothing in the request body or query can influence it."""
    tenant_id = resolve_tenant(api_key or "", request.app.state.settings.tenant_api_keys)
    if tenant_id is None:
        raise UnauthorizedError(f"Missing or invalid {API_KEY_HEADER} header")
    return tenant_id


ServicesDep = Annotated[Services, Depends(get_services)]
TenantDep = Annotated[str, Depends(get_tenant)]
