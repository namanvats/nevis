from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import ColumnElement, and_, bindparam, case, func, literal, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.constants import (
    DESCRIPTION_FIELD_WEIGHT,
    EXACT_MATCH_SCORE,
    IDENTITY_FIELD_WEIGHT,
    SUBSTRING_MATCH_SCORE,
)
from app.db.models import CLIENT_EMAIL_UNIQUE_INDEX, ClientRow
from app.errors import ConflictError
from app.schemas.search import ClientField

LIKE_ESCAPE = "\\"

# Must stay identical to the expressions in the trigram index, or PostgreSQL cannot use it.
SEARCHABLE_FIELDS: dict[ClientField, tuple[ColumnElement[str], float]] = {
    ClientField.FIRST_NAME: (func.lower(ClientRow.first_name), IDENTITY_FIELD_WEIGHT),
    ClientField.LAST_NAME: (func.lower(ClientRow.last_name), IDENTITY_FIELD_WEIGHT),
    ClientField.FULL_NAME: (
        func.lower(ClientRow.first_name + " " + ClientRow.last_name),
        IDENTITY_FIELD_WEIGHT,
    ),
    ClientField.EMAIL: (func.lower(ClientRow.email), IDENTITY_FIELD_WEIGHT),
    ClientField.DESCRIPTION: (func.lower(ClientRow.description), DESCRIPTION_FIELD_WEIGHT),
}


@dataclass(frozen=True)
class ClientMatch:
    client: ClientRow
    score: float
    matched_fields: list[ClientField]


def escape_like(value: str) -> str:
    """Make LIKE wildcards in user input match literally."""
    for special in (LIKE_ESCAPE, "%", "_"):  # the escape character itself must go first
        value = value.replace(special, LIKE_ESCAPE + special)
    return value


class ClientRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def add(self, client: ClientRow) -> None:
        self._session.add(client)
        try:
            await self._session.flush()
        except IntegrityError as exc:
            # Relying on the index rather than a prior SELECT keeps concurrent requests safe.
            if CLIENT_EMAIL_UNIQUE_INDEX in str(exc.orig):
                raise ConflictError("A client with this email already exists") from exc
            raise

    async def get(self, tenant_id: str, client_id: UUID) -> ClientRow | None:
        statement = select(ClientRow).where(
            ClientRow.tenant_id == tenant_id, ClientRow.id == client_id
        )
        return await self._session.scalar(statement)

    async def search(
        self, tenant_id: str, query: str, *, min_similarity: float, limit: int
    ) -> Sequence[ClientMatch]:
        """Return the best matches for an already lower-cased query."""
        # The index-backed %> operator takes its threshold from this transaction-local setting.
        await self._session.execute(
            select(func.set_config("pg_trgm.word_similarity_threshold", str(min_similarity), True))
        )

        needle = bindparam("needle", query)
        pattern = bindparam("pattern", f"%{escape_like(query)}%")
        conditions: list[ColumnElement[bool]] = []
        scores: list[ColumnElement[float]] = []
        for field, weight in SEARCHABLE_FIELDS.values():
            is_substring = field.like(pattern, escape=LIKE_ESCAPE)
            is_similar = field.op("%>", is_comparison=True)(needle)
            conditions.append(or_(is_substring, is_similar))
            scores.append(
                case(
                    (field == needle, literal(EXACT_MATCH_SCORE)),
                    (is_substring, literal(SUBSTRING_MATCH_SCORE)),
                    (is_similar, func.word_similarity(needle, field)),
                )
                * weight
            )

        # GREATEST skips NULLs, i.e. fields that did not match.
        score = func.greatest(*scores)
        statement = (
            select(ClientRow, score, *conditions)
            .where(and_(ClientRow.tenant_id == tenant_id, or_(*conditions)))
            .order_by(score.desc(), ClientRow.created_at.desc(), ClientRow.id)
            .limit(limit)
        )
        rows = await self._session.execute(statement)
        return [
            ClientMatch(
                client=client,
                score=best_score,
                matched_fields=[
                    name for name, hit in zip(SEARCHABLE_FIELDS, matched, strict=True) if hit
                ],
            )
            for client, best_score, *matched in rows
        ]
