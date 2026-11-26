"""add chunk fts columns

Revision ID: a1b2c3d4e5f6
Revises: c78eb7e274b9
Create Date: 2026-11-26 14:42:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op
from app.retrieval.tokenize import tokenize_for_fts

# revision identifiers, used by Alembic.
revision: str = "a1b2c3d4e5f6"
down_revision: str | Sequence[str] | None = "c78eb7e274b9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add fts_text and generated fts tsvector column with GIN index, and backfill."""
    op.add_column(
        "chunks",
        sa.Column("fts_text", sa.Text(), server_default="", nullable=False),
    )

    conn = op.get_bind()
    rows = conn.execute(sa.text("SELECT id, text FROM chunks")).fetchall()
    update_stmt = sa.text("UPDATE chunks SET fts_text = :fts_text WHERE id = :id")
    batch_size = 500
    for i in range(0, len(rows), batch_size):
        batch = [
            {"id": row.id, "fts_text": tokenize_for_fts(row.text)}
            for row in rows[i : i + batch_size]
        ]
        conn.execute(update_stmt, batch)

    op.add_column(
        "chunks",
        sa.Column(
            "fts",
            postgresql.TSVECTOR(),
            sa.Computed("to_tsvector('simple', fts_text)", persisted=True),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_chunks_fts_gin",
        "chunks",
        ["fts"],
        unique=False,
        postgresql_using="gin",
    )


def downgrade() -> None:
    """Remove fts GIN index, fts column, and fts_text column."""
    op.drop_index(
        "ix_chunks_fts_gin",
        table_name="chunks",
        postgresql_using="gin",
    )
    op.drop_column("chunks", "fts")
    op.drop_column("chunks", "fts_text")
