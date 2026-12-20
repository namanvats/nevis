import asyncio
import logging
from collections.abc import Awaitable

from sqlalchemy import select

from app.db.session import SessionFactory
from app.schemas.health import ComponentStatus, Health, ServiceStatus
from app.vectorstore.base import VectorStore

logger = logging.getLogger(__name__)


class HealthService:
    def __init__(self, session_factory: SessionFactory, vector_store: VectorStore) -> None:
        self._session_factory = session_factory
        self._vector_store = vector_store

    async def check(self) -> Health:
        postgres, qdrant = await asyncio.gather(
            self._status("postgres", self._ping_postgres()),
            self._status("qdrant", self._vector_store.ping()),
        )
        healthy = postgres == qdrant == ComponentStatus.OK
        return Health(
            status=ServiceStatus.OK if healthy else ServiceStatus.DEGRADED,
            postgres=postgres,
            qdrant=qdrant,
        )

    async def _ping_postgres(self) -> None:
        async with self._session_factory() as session:
            await session.execute(select(1))

    @staticmethod
    async def _status(name: str, ping: Awaitable[None]) -> ComponentStatus:
        try:
            await ping
        except Exception:
            logger.warning("Health check failed for %s", name, exc_info=True)
            return ComponentStatus.UNAVAILABLE
        return ComponentStatus.OK
