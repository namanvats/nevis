from fastapi import APIRouter

from app.api.dependencies import ServicesDep
from app.schemas.health import Health

router = APIRouter(tags=["health"])


@router.get("/health")
async def health(services: ServicesDep) -> Health:
    """Report dependency status. Always 200 while the API itself is up."""
    return await services.health.check()
