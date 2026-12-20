import logging
from dataclasses import dataclass
from datetime import timedelta
from uuid import UUID

from app.config import Settings
from app.db.models import DocumentRow
from app.db.session import SessionFactory
from app.errors import InvalidInputError, NotFoundError
from app.llm.base import LLMClient
from app.llm.summarizer import summarize
from app.repositories.clients import ClientRepository
from app.repositories.documents import DocumentRepository
from app.schemas.document import Document, DocumentCreate, IndexingStatus
from app.services.chunking import chunk_text, with_title
from app.vectorstore.base import ChunkVector, VectorStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReindexReport:
    indexed: int = 0
    failed: int = 0


class DocumentService:
    def __init__(
        self,
        settings: Settings,
        session_factory: SessionFactory,
        llm: LLMClient,
        vector_store: VectorStore,
    ) -> None:
        self._settings = settings
        self._session_factory = session_factory
        self._llm = llm
        self._vector_store = vector_store

    async def create(self, tenant_id: str, client_id: UUID, data: DocumentCreate) -> Document:
        max_chars = self._settings.max_document_chars
        if len(data.content) > max_chars:
            raise InvalidInputError(f"content must not exceed {max_chars} characters")

        document = DocumentRow(tenant_id=tenant_id, client_id=client_id, **data.model_dump())
        async with self._session_factory.begin() as session:
            if await ClientRepository(session).get(tenant_id, client_id) is None:
                raise NotFoundError("Client not found")
            await DocumentRepository(session).add(document)

        await self._process(document)
        return Document.model_validate(document)

    async def reindex(self, *, everything: bool) -> ReindexReport:
        """Finish incomplete documents or, with ``everything``, rebuild the whole index."""
        if everything:
            # Persisted up front, so an interrupted rebuild is resumed by a plain reindex.
            async with self._session_factory.begin() as session:
                repository = DocumentRepository(session)
                for tenant_id in await repository.list_tenant_ids():
                    await repository.mark_all_pending(tenant_id)
        return await self._process_incomplete(
            include_unsummarised=self._settings.summary_enabled, pending_for=None
        )

    async def retry_unindexed(self) -> ReindexReport:
        """One pass of the background indexer.

        Documents that only lack a summary are left to the reindex script, so that a summary which
        always fails is not paid for every few seconds.
        """
        return await self._process_incomplete(
            include_unsummarised=False,
            pending_for=timedelta(seconds=self._settings.reindex_pending_after_seconds),
        )

    async def _process_incomplete(
        self, *, include_unsummarised: bool, pending_for: timedelta | None
    ) -> ReindexReport:
        async with self._session_factory() as session:
            tenant_ids = await DocumentRepository(session).list_tenant_ids()

        indexed = failed = 0
        for tenant_id in tenant_ids:
            last_id: UUID | None = None
            while True:
                async with self._session_factory() as session:
                    documents = await DocumentRepository(session).list_incomplete(
                        tenant_id,
                        include_unsummarised=include_unsummarised,
                        pending_for=pending_for,
                        after=last_id,
                        limit=self._settings.reindex_batch_size,
                    )
                if not documents:
                    break
                for document in documents:
                    await self._process(document)
                    if document.indexing_status == IndexingStatus.INDEXED:
                        indexed += 1
                    else:
                        failed += 1
                last_id = documents[-1].id
        return ReindexReport(indexed, failed)

    async def _process(self, document: DocumentRow) -> None:
        """Do whatever indexing and summarising is still missing, and record the outcome.

        Runs outside any transaction: model calls take seconds and must not pin a connection.
        """
        if document.indexing_status != IndexingStatus.INDEXED:
            document.indexing_status = await self._index(document)
        if document.summary is None and self._settings.summary_enabled:
            document.summary = await self._summarize(document)

        async with self._session_factory.begin() as session:
            await DocumentRepository(session).set_processing_result(
                document.tenant_id, document.id, document.indexing_status, document.summary
            )

    async def _index(self, document: DocumentRow) -> IndexingStatus:
        # The document is already committed, so no failure here may fail the request: the client
        # would retry and create a duplicate. Hence the deliberately broad except.
        try:
            chunks = chunk_text(
                document.content,
                size=self._settings.chunk_size,
                overlap=self._settings.chunk_overlap,
            )
            vectors = await self._llm.embed(
                [with_title(document.title, chunk.text) for chunk in chunks]
            )
            await self._vector_store.replace_document(
                document.tenant_id,
                document.client_id,
                document.id,
                [
                    ChunkVector(chunk.index, chunk.start, chunk.end, vector)
                    for chunk, vector in zip(chunks, vectors, strict=True)
                ],
            )
        except Exception:
            logger.exception("Indexing failed for document %s", document.id)
            return IndexingStatus.FAILED
        return IndexingStatus.INDEXED

    async def _summarize(self, document: DocumentRow) -> str | None:
        try:
            return await summarize(self._llm, document.title, document.content)
        except Exception:  # optional feature, same reasoning as in _index
            logger.exception("Summarising failed for document %s", document.id)
            return None
