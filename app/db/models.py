from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    ARRAY,
    DateTime,
    Enum,
    ForeignKeyConstraint,
    Index,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.schemas.document import IndexingStatus

CLIENT_EMAIL_UNIQUE_INDEX = "uq_clients_tenant_id_lower_email"


class Base(DeclarativeBase):
    type_annotation_map = {str: Text, datetime: DateTime(timezone=True)}  # noqa: RUF012


class ClientRow(Base):
    __tablename__ = "clients"
    __table_args__ = (
        # Target of the composite foreign key on documents.
        UniqueConstraint("tenant_id", "id", name="uq_clients_tenant_id_id"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    tenant_id: Mapped[str]
    first_name: Mapped[str]
    last_name: Mapped[str]
    email: Mapped[str]
    description: Mapped[str | None]
    social_links: Mapped[list[str]] = mapped_column(ARRAY(Text))
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


Index(CLIENT_EMAIL_UNIQUE_INDEX, ClientRow.tenant_id, func.lower(ClientRow.email), unique=True)

# GIN can use any subset of its columns, so one index serves every searchable field.
Index(
    "ix_clients_search_trgm",
    text("lower(first_name) gin_trgm_ops"),
    text("lower(last_name) gin_trgm_ops"),
    text("lower(first_name || ' ' || last_name) gin_trgm_ops"),
    text("lower(email) gin_trgm_ops"),
    text("lower(description) gin_trgm_ops"),
    postgresql_using="gin",
    _table=ClientRow.__table__,
)


class DocumentRow(Base):
    __tablename__ = "documents"
    __table_args__ = (
        # Including tenant_id makes a document under another tenant's client impossible to store.
        ForeignKeyConstraint(
            ["tenant_id", "client_id"],
            ["clients.tenant_id", "clients.id"],
            name="fk_documents_tenant_id_client_id",
        ),
        Index("ix_documents_tenant_id_client_id", "tenant_id", "client_id"),
        Index("ix_documents_tenant_id_id", "tenant_id", "id"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    tenant_id: Mapped[str]
    client_id: Mapped[UUID]
    title: Mapped[str]
    content: Mapped[str]
    summary: Mapped[str | None]
    indexing_status: Mapped[IndexingStatus] = mapped_column(
        Enum(
            IndexingStatus,
            native_enum=False,
            create_constraint=True,
            name="indexing_status",
            values_callable=lambda statuses: [status.value for status in statuses],
        ),
        default=IndexingStatus.PENDING,
    )
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())

    client: Mapped[ClientRow] = relationship(lazy="raise", viewonly=True)
