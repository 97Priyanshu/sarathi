"""add feedback table and query_logs observability columns

Revision ID: b2c3d4e5f6a7
Revises: a1b2c3d4e5f6
Create Date: 2026-11-26 16:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "b2c3d4e5f6a7"
down_revision: str | Sequence[str] | None = "a1b2c3d4e5f6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add observability columns to query_logs and create the feedback table."""
    op.add_column(
        "query_logs",
        sa.Column(
            "retrieved_scores",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default="{}",
            nullable=False,
        ),
    )
    op.add_column(
        "query_logs",
        sa.Column(
            "models",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default="{}",
            nullable=False,
        ),
    )
    op.add_column(
        "query_logs",
        sa.Column(
            "token_counts",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default="{}",
            nullable=False,
        ),
    )
    op.add_column(
        "query_logs",
        sa.Column("estimated_cost_usd", sa.Float(), nullable=True),
    )

    op.create_table(
        "feedback",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("query_log_id", sa.UUID(), nullable=False),
        sa.Column("rating", sa.String(length=16), nullable=False),
        sa.Column("comment", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["query_log_id"], ["query_logs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_feedback_query_log_id", "feedback", ["query_log_id"], unique=False)
    op.create_index("ix_feedback_rating", "feedback", ["rating"], unique=False)


def downgrade() -> None:
    """Drop feedback table and observability columns from query_logs."""
    op.drop_index("ix_feedback_rating", table_name="feedback")
    op.drop_index("ix_feedback_query_log_id", table_name="feedback")
    op.drop_table("feedback")

    op.drop_column("query_logs", "estimated_cost_usd")
    op.drop_column("query_logs", "token_counts")
    op.drop_column("query_logs", "models")
    op.drop_column("query_logs", "retrieved_scores")
