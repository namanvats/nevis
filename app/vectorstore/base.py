from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID


class VectorStoreConfigError(Exception):
    """The existing index is incompatible with the current configuration."""


@dataclass(frozen=True)
class ChunkVector:
    """One embedded chunk. Offsets locate its text in the document stored in PostgreSQL."""

    index: int
    start: int
    end: int
    vector: list[float]


@dataclass(frozen=True)
class ChunkHit:
    tenant_id: str
    document_id: UUID
    start: int
    end: int
    score: float


class VectorStore(Protocol):
    async def prepare(self, *, recreate: bool = False) -> None:
        """Create the index if needed. With ``recreate``, drop any existing one first."""
        ...

    async def replace_document(
        self, tenant_id: str, client_id: UUID, document_id: UUID, chunks: Sequence[ChunkVector]
    ) -> None:
        """Make ``chunks`` the only indexed chunks of the document."""
        ...

    async def search(
        self, tenant_id: str, vector: Sequence[float], *, limit: int, min_score: float
    ) -> list[ChunkHit]:
        """Return the best chunk of each of the tenant's ``limit`` closest documents.

        Other tenants' chunks are never scored.
        """
        ...

    async def ping(self) -> None:
        """Raise if the store is unreachable."""
        ...

    async def close(self) -> None: ...
