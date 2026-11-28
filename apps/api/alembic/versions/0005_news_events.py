"""news_events and extraction status on event_clusters

Revision ID: 0005
Revises: 0004
Create Date: 2026-11-28
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "event_clusters", sa.Column("extracted_at", sa.DateTime(timezone=True), nullable=True)
    )
    op.add_column("event_clusters", sa.Column("prompt_version", sa.String(16), nullable=True))
    op.create_table(
        "news_events",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("cluster_id", sa.BigInteger(), nullable=False),
        sa.Column("company_id", sa.Integer(), nullable=False),
        sa.Column("event_type", sa.String(32), nullable=False),
        sa.Column("sentiment", sa.Numeric(4, 3), nullable=False),
        sa.Column("relevance", sa.Numeric(4, 3), nullable=False),
        sa.Column("confidence", sa.Numeric(4, 3), nullable=False),
        sa.Column("magnitude", sa.String(8), nullable=False),
        sa.Column("is_new_information", sa.Boolean(), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("rationale", sa.Text(), nullable=False),
        sa.Column("model", sa.String(64), nullable=False),
        sa.Column("prompt_version", sa.String(16), nullable=False),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("effective_trade_date", sa.Date(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("id", name="pk_news_events"),
        sa.ForeignKeyConstraint(
            ["cluster_id"],
            ["event_clusters.id"],
            name="fk_news_events_cluster_id_event_clusters",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["company_id"], ["companies.id"], name="fk_news_events_company_id_companies"
        ),
        sa.UniqueConstraint("cluster_id", "company_id", name="uq_news_events_cluster_company"),
    )
    op.create_index(
        "ix_news_events_company_date", "news_events", ["company_id", "effective_trade_date"]
    )


def downgrade() -> None:
    op.drop_table("news_events")
    op.drop_column("event_clusters", "prompt_version")
    op.drop_column("event_clusters", "extracted_at")
