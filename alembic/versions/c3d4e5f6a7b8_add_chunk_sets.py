"""add chunk_sets table and chunks.chunk_set column

Revision ID: c3d4e5f6a7b8
Revises: b2c3d4e5f6a7
Create Date: 2026-11-26 16:20:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c3d4e5f6a7b8"
down_revision: str | Sequence[str] | None = "b2c3d4e5f6a7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create chunk_sets table, seed default set, and add chunks.chunk_set."""
    op.create_table(
        "chunk_sets",
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("chunk_size", sa.Integer(), nullable=False),
        sa.Column("overlap", sa.Integer(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("name"),
    )
    op.execute(
        sa.text(
            "INSERT INTO chunk_sets (name, chunk_size, overlap) "
            "VALUES ('default', 1200, 150) ON CONFLICT (name) DO NOTHING"
        )
    )

    op.add_column(
        "chunks",
        sa.Column(
            "chunk_set",
            sa.Text(),
            server_default="default",
            nullable=False,
        ),
    )
    op.drop_constraint("uq_chunks_document_page_index", "chunks", type_="unique")
    op.create_unique_constraint(
        "uq_chunks_document_set_page_index",
        "chunks",
        ["document_id", "chunk_set", "page_number", "chunk_index"],
    )
    op.create_index("ix_chunks_chunk_set", "chunks", ["chunk_set"], unique=False)


def downgrade() -> None:
    """Remove chunks.chunk_set and drop chunk_sets table."""
    op.drop_index("ix_chunks_chunk_set", table_name="chunks")
    op.drop_constraint("uq_chunks_document_set_page_index", "chunks", type_="unique")
    op.create_unique_constraint(
        "uq_chunks_document_page_index",
        "chunks",
        ["document_id", "page_number", "chunk_index"],
    )
    op.drop_column("chunks", "chunk_set")
    op.drop_table("chunk_sets")
