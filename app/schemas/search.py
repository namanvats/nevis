from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.constants import MAX_SCORE, MIN_SCORE
from app.schemas.client import Client

Score = Annotated[float, Field(ge=MIN_SCORE, le=MAX_SCORE)]


class ResultType(StrEnum):
    CLIENT = "client"
    DOCUMENT = "document"


class ClientField(StrEnum):
    FIRST_NAME = "first_name"
    LAST_NAME = "last_name"
    FULL_NAME = "full_name"
    EMAIL = "email"
    DESCRIPTION = "description"


class DocumentHit(BaseModel):
    """A document without its full content; the matching part is in the result's snippet."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    client_id: UUID
    title: str
    summary: str | None
    created_at: datetime


class ClientRef(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    first_name: str
    last_name: str
    email: str


class ClientResult(BaseModel):
    type: Literal[ResultType.CLIENT] = ResultType.CLIENT
    score: Score
    matched_fields: list[ClientField]
    client: Client


class DocumentResult(BaseModel):
    type: Literal[ResultType.DOCUMENT] = ResultType.DOCUMENT
    score: Score
    snippet: str = Field(description="The complete best-matching chunk of the document.")
    document: DocumentHit
    client: ClientRef


SearchResult = Annotated[ClientResult | DocumentResult, Field(discriminator="type")]
