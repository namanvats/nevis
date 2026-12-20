from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from app.schemas.text import NonBlankText, Text


class ClientCreate(BaseModel):
    first_name: NonBlankText
    last_name: NonBlankText
    email: EmailStr
    description: Text | None = None
    social_links: list[Text] = Field(default_factory=list)


class Client(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    first_name: str
    last_name: str
    email: str = Field(json_schema_extra={"format": "email"})
    description: str | None
    social_links: list[str]
    created_at: datetime
