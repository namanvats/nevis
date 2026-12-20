from datetime import datetime
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.text import NonBlankText, VerbatimText


class IndexingStatus(StrEnum):
    PENDING = "pending"
    INDEXED = "indexed"
    FAILED = "failed"


class DocumentCreate(BaseModel):
    title: NonBlankText
    content: VerbatimText = Field(
        description="Non-blank text. Longer than `MAX_DOCUMENT_CHARS` is rejected with 422, "
        "never truncated."
    )


class Document(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    client_id: UUID
    title: str
    content: str
    created_at: datetime
    summary: str | None = Field(description="Null when summaries are disabled or failed.")
    indexing_status: IndexingStatus = Field(
        description="`failed` documents are stored but not searchable until reindexed."
    )
