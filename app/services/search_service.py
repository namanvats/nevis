import asyncio
import logging
from uuid import UUID

from app.config import Settings
from app.constants import MAX_SCORE, MIN_COSINE_SIMILARITY, MIN_SCORE
from app.db.session import SessionFactory
from app.errors import InvalidInputError
from app.llm.base import LLMClient
from app.llm.query_expansion import expand_query
from app.repositories.clients import ClientRepository
from app.repositories.documents import DocumentRepository
from app.schemas.client import Client
from app.schemas.search import (
    ClientRef,
    ClientResult,
    DocumentHit,
    DocumentResult,
    ResultType,
    SearchResult,
)
from app.services.chunking import with_title
from app.vectorstore.base import ChunkHit, VectorStore

logger = logging.getLogger(__name__)


def normalise_score(score: float) -> float:
    """Clamp a cosine similarity, which can be negative or exceed 1 by a rounding error."""
    return min(max(score, MIN_SCORE), MAX_SCORE)


def best_hit_per_document(hits: list[ChunkHit]) -> dict[UUID, ChunkHit]:
    """Collapse chunks to their document, keeping the highest-scoring chunk."""
    best: dict[UUID, ChunkHit] = {}
    for hit in hits:
        current = best.get(hit.document_id)
        if current is None or hit.score > current.score:
            best[hit.document_id] = hit
    return best


class SearchService:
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

    async def search(
        self,
        tenant_id: str,
        query: str,
        *,
        limit: int | None = None,
        result_type: ResultType | None = None,
    ) -> list[SearchResult]:
        query = self._validate_query(query)
        limit = self._validate_limit(limit)

        lanes = []
        if result_type in (None, ResultType.CLIENT):
            lanes.append(self._search_clients(tenant_id, query, limit))
        if result_type in (None, ResultType.DOCUMENT):
            lanes.append(self._search_documents(tenant_id, query, limit))
        results = [result for lane in await asyncio.gather(*lanes) for result in lane]

        # Stable sort: on equal scores clients stay ahead of documents.
        results.sort(key=lambda result: result.score, reverse=True)
        return results[:limit]

    def _validate_query(self, query: str) -> str:
        query = query.strip()
        max_chars = self._settings.search_query_max_chars
        if not query:
            raise InvalidInputError("q must not be blank")
        if len(query) > max_chars:
            raise InvalidInputError(f"q must not exceed {max_chars} characters")
        return query

    def _validate_limit(self, limit: int | None) -> int:
        if limit is None:
            return self._settings.search_default_limit
        if limit > self._settings.search_max_limit:
            raise InvalidInputError(f"limit must not exceed {self._settings.search_max_limit}")
        return limit

    async def _search_clients(self, tenant_id: str, query: str, limit: int) -> list[ClientResult]:
        async with self._session_factory() as session:
            matches = await ClientRepository(session).search(
                tenant_id,
                query.lower(),
                min_similarity=self._settings.search_min_trigram_score,
                limit=limit,
            )
        return [
            ClientResult(
                score=match.score,
                matched_fields=match.matched_fields,
                client=Client.model_validate(match.client),
            )
            for match in matches
        ]

    async def _search_documents(
        self, tenant_id: str, query: str, limit: int
    ) -> list[DocumentResult]:
        try:
            hits = await self._find_chunks(tenant_id, query, limit)
        except Exception:
            # Any provider or Qdrant problem degrades search to client results only.
            logger.warning("Vector search failed, returning clients only", exc_info=True)
            return []

        best_hits = best_hit_per_document(self._drop_foreign_hits(tenant_id, hits))
        if not best_hits:
            return []
        async with self._session_factory() as session:
            documents = await DocumentRepository(session).get_many_with_clients(
                tenant_id, best_hits.keys()
            )
        if len(documents) < len(best_hits):
            missing = best_hits.keys() - {document.id for document in documents}
            logger.error("Dropped vector hits without a document in this tenant: %s", missing)

        results = [
            DocumentResult(
                score=normalise_score(hit.score),
                snippet=document.content[hit.start : hit.end],
                document=DocumentHit.model_validate(document),
                client=ClientRef.model_validate(document.client),
            )
            for document in documents
            for hit in [best_hits[document.id]]
        ]
        if self._settings.reranker_enabled and results:
            return await self._rerank(query, results)
        return results

    async def _rerank(self, query: str, results: list[DocumentResult]) -> list[DocumentResult]:
        """Replace vector scores with the reranker's and drop what it finds irrelevant.

        Only documents already loaded for this tenant are sent to the model.
        """
        try:
            scores = await self._llm.rerank(
                query, [with_title(r.document.title, r.snippet) for r in results]
            )
        except Exception:
            logger.warning("Reranking failed, ranking by vector similarity", exc_info=True)
            minimum = self._settings.search_min_vector_score
            return [result for result in results if result.score >= minimum]
        rescored = (
            result.model_copy(update={"score": normalise_score(score)})
            for result, score in zip(results, scores, strict=True)
        )
        return [r for r in rescored if r.score >= self._settings.reranker_min_score]

    async def _find_chunks(self, tenant_id: str, query: str, limit: int) -> list[ChunkHit]:
        queries = [query]
        if self._settings.search_query_expansion:
            queries += await self._related_terms(query)
        vectors = await self._llm.embed(queries)

        # With a reranker, take the closest candidates whatever their score and let it judge them.
        min_score = (
            MIN_COSINE_SIMILARITY
            if self._settings.reranker_enabled
            else self._settings.search_min_vector_score
        )
        # Fewer chunks than results requested could never fill the page.
        top_k = max(self._settings.search_top_k_chunks, limit)
        hits_per_query = await asyncio.gather(
            *(
                self._vector_store.search(
                    tenant_id,
                    vector,
                    limit=top_k,
                    min_score=min_score,
                )
                for vector in vectors
            )
        )
        return [hit for hits in hits_per_query for hit in hits]

    async def _related_terms(self, query: str) -> list[str]:
        try:
            return await expand_query(self._llm, query)
        except Exception:
            logger.warning("Query expansion failed, using the original query", exc_info=True)
            return []

    @staticmethod
    def _drop_foreign_hits(tenant_id: str, hits: list[ChunkHit]) -> list[ChunkHit]:
        """Defence in depth: the store already filters by tenant, so this should drop nothing."""
        own_hits = [hit for hit in hits if hit.tenant_id == tenant_id]
        if len(own_hits) < len(hits):
            logger.error("Vector store returned %d foreign hits", len(hits) - len(own_hits))
        return own_hits
