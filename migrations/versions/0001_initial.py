"""Create clients and documents.

Revision ID: 0001
Revises:
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")

    op.create_table(
        "clients",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("tenant_id", sa.Text(), nullable=False),
        sa.Column("first_name", sa.Text(), nullable=False),
        sa.Column("last_name", sa.Text(), nullable=False),
        sa.Column("email", sa.Text(), nullable=False),
        sa.Column("description", sa.Text()),
        sa.Column("social_links", sa.ARRAY(sa.Text()), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        # Doubles as the index for the tenant filter, which is its leading column.
        sa.UniqueConstraint("tenant_id", "id", name="uq_clients_tenant_id_id"),
    )
    op.create_index(
        "uq_clients_tenant_id_lower_email",
        "clients",
        ["tenant_id", sa.text("lower(email)")],
        unique=True,
    )
    # GIN can use any subset of its columns, so one index serves every searchable field.
    op.execute(
        """
        CREATE INDEX ix_clients_search_trgm ON clients USING gin (
            lower(first_name) gin_trgm_ops,
            lower(last_name) gin_trgm_ops,
            lower(first_name || ' ' || last_name) gin_trgm_ops,
            lower(email) gin_trgm_ops,
            lower(description) gin_trgm_ops
        )
        """
    )

    op.create_table(
        "documents",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("tenant_id", sa.Text(), nullable=False),
        sa.Column("client_id", sa.Uuid(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("summary", sa.Text()),
        sa.Column(
            "indexing_status",
            sa.Enum(
                "pending",
                "indexed",
                "failed",
                name="indexing_status",
                native_enum=False,
                create_constraint=True,
            ),
            nullable=False,
        ),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id", "client_id"],
            ["clients.tenant_id", "clients.id"],
            name="fk_documents_tenant_id_client_id",
        ),
    )
    op.create_index("ix_documents_tenant_id_client_id", "documents", ["tenant_id", "client_id"])
    op.create_index("ix_documents_tenant_id_id", "documents", ["tenant_id", "id"])


def downgrade() -> None:
    op.drop_table("documents")
    op.drop_table("clients")
