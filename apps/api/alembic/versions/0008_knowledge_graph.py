"""knowledge graph: graph_entities, graph_edges, graph_extractions (DESIGN.md §8.2)

Revision ID: 0008
Revises: 0007
Create Date: 2026-11-29
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0008"
down_revision: str | None = "0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
    op.create_table(
        "graph_entities",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("normalized_name", sa.String(255), nullable=False),
        sa.Column("type", sa.String(16), nullable=False),
        sa.Column("company_id", sa.Integer(), nullable=True),
        sa.Column("aliases", postgresql.ARRAY(sa.Text()), server_default="{}", nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.ForeignKeyConstraint(
            ["company_id"], ["companies.id"], name="fk_graph_entities_company_id_companies"
        ),
        sa.PrimaryKeyConstraint("id", name="pk_graph_entities"),
        sa.UniqueConstraint("type", "normalized_name", name="uq_graph_entities_type_name"),
    )
    op.create_index(
        "ix_graph_entities_name_trgm",
        "graph_entities",
        ["normalized_name"],
        postgresql_using="gin",
        postgresql_ops={"normalized_name": "gin_trgm_ops"},
    )
    op.create_index("ix_graph_entities_company", "graph_entities", ["company_id"])

    op.create_table(
        "graph_edges",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("source_id", sa.BigInteger(), nullable=False),
        sa.Column("target_id", sa.BigInteger(), nullable=False),
        sa.Column("relation", sa.String(24), nullable=False),
        sa.Column("chunk_id", sa.BigInteger(), nullable=False),
        sa.Column("evidence", sa.Text(), nullable=False),
        sa.Column("confidence", sa.Numeric(4, 3), nullable=False),
        sa.Column("model", sa.String(64), nullable=False),
        sa.Column("prompt_version", sa.String(16), nullable=False),
        sa.Column("extracted_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("source_id <> target_id", name=op.f("ck_graph_edges_not_self")),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["graph_entities.id"],
            name="fk_graph_edges_source_id_graph_entities",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["target_id"],
            ["graph_entities.id"],
            name="fk_graph_edges_target_id_graph_entities",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["chunk_id"], ["chunks.id"], name="fk_graph_edges_chunk_id_chunks", ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name="pk_graph_edges"),
        sa.UniqueConstraint(
            "source_id", "target_id", "relation", "chunk_id", name="uq_graph_edges_key"
        ),
    )
    op.create_index("ix_graph_edges_source", "graph_edges", ["source_id", "relation"])
    op.create_index("ix_graph_edges_target", "graph_edges", ["target_id", "relation"])
    op.create_index("ix_graph_edges_chunk", "graph_edges", ["chunk_id"])

    op.create_table(
        "graph_extractions",
        sa.Column("chunk_id", sa.BigInteger(), nullable=False),
        sa.Column("model", sa.String(64), nullable=False),
        sa.Column("prompt_version", sa.String(16), nullable=False),
        sa.Column("entity_count", sa.Integer(), nullable=False),
        sa.Column("edge_count", sa.Integer(), nullable=False),
        sa.Column("extracted_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["chunk_id"],
            ["chunks.id"],
            name="fk_graph_extractions_chunk_id_chunks",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("chunk_id", name="pk_graph_extractions"),
    )


def downgrade() -> None:
    op.drop_table("graph_extractions")
    op.drop_table("graph_edges")
    op.drop_table("graph_entities")
