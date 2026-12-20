from typing import Annotated

from fastapi import APIRouter, Query

from app.api.dependencies import ServicesDep, TenantDep
from app.api.responses import error_responses
from app.schemas.search import ResultType, SearchResult
from app.schemas.text import Text

router = APIRouter(tags=["search"])


@router.get("/search", responses=error_responses())
async def search(
    tenant_id: TenantDep,
    services: ServicesDep,
    q: Annotated[Text, Query(description="Search text")],
    limit: Annotated[
        int | None,
        Query(
            ge=1,
            description="Maximum number of results, up to `SEARCH_MAX_LIMIT`. "
            "Defaults to `SEARCH_DEFAULT_LIMIT`.",
        ),
    ] = None,
    result_type: Annotated[
        ResultType | None, Query(alias="type", description="Return only this kind of result.")
    ] = None,
) -> list[SearchResult]:
    """Search clients by name, email and description, and documents by meaning.

    Results are one list, best score first.
    """
    return await services.search.search(tenant_id, q, limit=limit, result_type=result_type)
