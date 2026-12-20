from collections.abc import Collection, Sequence
from datetime import timedelta
from uuid import UUID

from sqlalchemy import func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from app.db.models import DocumentRow
from app.schemas.document import IndexingStatus


class DocumentRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def add(self, document: DocumentRow) -> None:
        self._session.add(document)
        await self._session.flush()

    async def get_many_with_clients(
        self, tenant_id: str, document_ids: Collection[UUID]
    ) -> Sequence[DocumentRow]:
        statement = (
            select(DocumentRow)
            .where(DocumentRow.tenant_id == tenant_id, DocumentRow.id.in_(document_ids))
            .options(joinedload(DocumentRow.client))
        )
        return (await self._session.scalars(statement)).all()

    async def set_processing_result(
        self, tenant_id: str, document_id: UUID, status: IndexingStatus, summary: str | None
    ) -> None:
        await self._session.execute(
            update(DocumentRow)
            .where(DocumentRow.tenant_id == tenant_id, DocumentRow.id == document_id)
            .values(indexing_status=status, summary=summary)
        )

    async def mark_all_pending(self, tenant_id: str) -> None:
        await self._session.execute(
            update(DocumentRow)
            .where(DocumentRow.tenant_id == tenant_id)
            .values(indexing_status=IndexingStatus.PENDING)
        )

    async def list_incomplete(
        self,
        tenant_id: str,
        *,
        include_unsummarised: bool,
        pending_for: timedelta | None,
        after: UUID | None,
        limit: int,
    ) -> Sequence[DocumentRow]:
        """Return one page of documents that still need work, ordered by id.

        With ``pending_for``, pending documents younger than that are left out: the request that
        created them may still be working on them.
        """
        incomplete = DocumentRow.indexing_status != IndexingStatus.INDEXED
        if include_unsummarised:
            incomplete = or_(incomplete, DocumentRow.summary.is_(None))
        statement = (
            select(DocumentRow)
            .where(DocumentRow.tenant_id == tenant_id, incomplete)
            .order_by(DocumentRow.id)
            .limit(limit)
        )
        if pending_for is not None:
            statement = statement.where(
                or_(
                    DocumentRow.indexing_status != IndexingStatus.PENDING,
                    DocumentRow.created_at < func.now() - pending_for,
                )
            )
        if after is not None:
            statement = statement.where(DocumentRow.id > after)
        return (await self._session.scalars(statement)).all()

    async def list_tenant_ids(self) -> Sequence[str]:
        """Return the tenants that own documents. Reads ids only, for tenant-by-tenant reindexing.

        Comes from the data rather than TENANT_API_KEYS, so revoking a tenant's key does not
        silently drop its documents from a rebuilt index.
        """
        statement = select(DocumentRow.tenant_id).distinct().order_by(DocumentRow.tenant_id)
        return (await self._session.scalars(statement)).all()
