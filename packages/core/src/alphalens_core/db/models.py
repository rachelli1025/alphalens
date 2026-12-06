"""Tables: companies, filings, sections, chunks, financial facts, conversations,
messages, news articles, event clusters, news events, daily prices, LLM calls and eval
runs. See docs/DESIGN.md §10."""

import uuid
from datetime import date, datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Computed,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from alphalens_core.db.base import Base, TimestampMixin

EMBEDDING_DIM = 1024  # voyage-finance-2


class Company(TimestampMixin, Base):
    __tablename__ = "companies"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ticker: Mapped[str] = mapped_column(String(16), unique=True, nullable=False)
    cik: Mapped[str] = mapped_column(String(10), unique=True, nullable=False)  # zero-padded
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    sector: Mapped[str | None] = mapped_column(String(64))
    industry: Mapped[str | None] = mapped_column(String(128))
    in_universe: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    filings: Mapped[list["Filing"]] = relationship(back_populates="company")


class Filing(TimestampMixin, Base):
    __tablename__ = "filings"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    company_id: Mapped[int] = mapped_column(ForeignKey("companies.id"), nullable=False)
    accession_no: Mapped[str] = mapped_column(String(25), unique=True, nullable=False)
    form_type: Mapped[str] = mapped_column(String(16), nullable=False)
    filed_at: Mapped[date] = mapped_column(Date, nullable=False)
    period_of_report: Mapped[date | None] = mapped_column(Date)
    fiscal_year: Mapped[int | None] = mapped_column(Integer)
    fiscal_period: Mapped[str | None] = mapped_column(String(4))  # FY, Q1..Q4
    url: Mapped[str] = mapped_column(Text, nullable=False)
    # pending -> downloaded -> parsed -> embedded | failed
    status: Mapped[str] = mapped_column(String(16), default="pending", nullable=False)

    company: Mapped[Company] = relationship(back_populates="filings")
    sections: Mapped[list["FilingSection"]] = relationship(back_populates="filing")

    __table_args__ = (Index("ix_filings_company_filed", "company_id", "filed_at"),)


class FilingSection(Base):
    __tablename__ = "filing_sections"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    filing_id: Mapped[int] = mapped_column(
        ForeignKey("filings.id", ondelete="CASCADE"), nullable=False
    )
    item_code: Mapped[str] = mapped_column(String(8), nullable=False)  # "1", "1A", "7"
    title: Mapped[str | None] = mapped_column(Text)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int | None] = mapped_column(Integer)

    filing: Mapped[Filing] = relationship(back_populates="sections")
    chunks: Mapped[list["Chunk"]] = relationship(back_populates="section")

    __table_args__ = (UniqueConstraint("filing_id", "item_code"),)


class Chunk(TimestampMixin, Base):
    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    section_id: Mapped[int] = mapped_column(
        ForeignKey("filing_sections.id", ondelete="CASCADE"), nullable=False
    )
    company_id: Mapped[int] = mapped_column(ForeignKey("companies.id"), nullable=False)
    chunk_idx: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    context_header: Mapped[str] = mapped_column(Text, nullable=False, default="")
    is_table: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    token_count: Mapped[int | None] = mapped_column(Integer)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM))
    # BM25 side of hybrid search; maintained by Postgres.
    tsv: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('english', context_header || ' ' || content)", persisted=True),
    )

    # Denormalized for fast filtering before vector search (DESIGN.md §8).
    form_type: Mapped[str] = mapped_column(String(16), nullable=False)
    fiscal_year: Mapped[int | None] = mapped_column(Integer)
    filed_at: Mapped[date] = mapped_column(Date, nullable=False)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    section: Mapped[FilingSection] = relationship(back_populates="chunks")

    __table_args__ = (
        UniqueConstraint("section_id", "chunk_idx"),
        Index("ix_chunks_filter", "company_id", "fiscal_year", "form_type"),
        Index(
            "ix_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index("ix_chunks_tsv", "tsv", postgresql_using="gin"),
    )


class FinancialFact(TimestampMixin, Base):
    """One standardized metric value from SEC XBRL company facts (DESIGN.md §7.2).

    Long format: one row per (company, metric, period, filing). The same number is
    reported again as a comparative in later filings and may be restated, so the
    filing (accession_no) is part of the key; v_financials picks the latest filed.
    """

    __tablename__ = "financial_facts"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    company_id: Mapped[int] = mapped_column(ForeignKey("companies.id"), nullable=False)
    concept: Mapped[str] = mapped_column(String(64), nullable=False)  # standardized, e.g. revenue
    source_tag: Mapped[str] = mapped_column(String(128), nullable=False)  # e.g. us-gaap:Revenues
    value: Mapped[float] = mapped_column(Numeric(24, 4), nullable=False)
    unit: Mapped[str] = mapped_column(String(16), nullable=False)  # USD, USD/shares, shares
    period_start: Mapped[date | None] = mapped_column(Date)  # NULL for point-in-time values
    period_end: Mapped[date] = mapped_column(Date, nullable=False)
    # Fiscal labels of the period itself (not of the filing that reported it); NULL when
    # no filing in the data reports this period as its current period.
    fiscal_year: Mapped[int | None] = mapped_column(Integer)
    fiscal_period: Mapped[str | None] = mapped_column(String(4))  # FY, Q1, Q2, Q3
    form_type: Mapped[str] = mapped_column(String(16), nullable=False)
    filed_at: Mapped[date] = mapped_column(Date, nullable=False)
    accession_no: Mapped[str] = mapped_column(String(25), nullable=False)

    __table_args__ = (
        UniqueConstraint(
            "company_id",
            "concept",
            "period_start",
            "period_end",
            "accession_no",
            name="uq_financial_facts_natural_key",
            postgresql_nulls_not_distinct=True,  # point-in-time rows have no period_start
        ),
        Index("ix_financial_facts_lookup", "company_id", "concept", "fiscal_year"),
    )


class Conversation(TimestampMixin, Base):
    """A research chat (DESIGN.md §10). The id is a random UUID: with no user accounts
    yet, an unguessable id is what keeps one conversation from being found by number."""

    __tablename__ = "conversations"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[str | None] = mapped_column(String(64))  # NULL until auth (F6)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    messages: Mapped[list["Message"]] = relationship(
        back_populates="conversation", order_by="Message.id", cascade="all, delete-orphan"
    )

    __table_args__ = (Index("ix_conversations_updated_at", "updated_at"),)


class Message(TimestampMixin, Base):
    """One turn. content is JSON: {"text": ...} for user turns; for assistant turns the
    full API result (answer, parts, sources, tool_calls, cost), so the UI can redraw it."""

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    role: Mapped[str] = mapped_column(String(16), nullable=False)  # user | assistant
    content: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)

    conversation: Mapped[Conversation] = relationship(back_populates="messages")

    __table_args__ = (
        CheckConstraint("role IN ('user', 'assistant')", name="role"),
        Index("ix_messages_conversation_id", "conversation_id", "id"),
    )


class EventCluster(TimestampMixin, Base):
    """Articles that report the same story (DESIGN.md §7.3). Filled in by clustering."""

    __tablename__ = "event_clusters"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    canonical_article_id: Mapped[int | None] = mapped_column(BigInteger)  # earliest article
    article_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    # Set once the cluster went through LLM extraction, even if it produced no events
    # (no tracked company involved), so it is not sent again.
    extracted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    prompt_version: Mapped[str | None] = mapped_column(String(16))


class NewsArticle(TimestampMixin, Base):
    """One news article from a provider, stored once per normalised URL.

    `tickers` (not in the original §10 sketch) lists the companies the provider links the
    article to. The same article comes back for each company it mentions; the URL hash
    keeps one row and the tickers are merged. Clustering compares articles per ticker.
    """

    __tablename__ = "news_articles"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    provider: Mapped[str] = mapped_column(String(32), nullable=False)  # finnhub
    provider_id: Mapped[str | None] = mapped_column(String(64))
    source: Mapped[str] = mapped_column(String(128), nullable=False)  # publisher
    url: Mapped[str] = mapped_column(Text, nullable=False)
    url_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)  # sha256
    title: Mapped[str] = mapped_column(Text, nullable=False)
    summary: Mapped[str | None] = mapped_column(Text)
    body: Mapped[str | None] = mapped_column(Text)  # providers on the free tier give none
    category: Mapped[str | None] = mapped_column(String(64))
    tickers: Mapped[list[str]] = mapped_column(ARRAY(String(16)), nullable=False)
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    fetched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM))
    cluster_id: Mapped[int | None] = mapped_column(
        ForeignKey("event_clusters.id", ondelete="SET NULL")
    )

    __table_args__ = (
        Index("ix_news_articles_tickers", "tickers", postgresql_using="gin"),
        Index("ix_news_articles_published_at", "published_at"),
        Index("ix_news_articles_cluster_id", "cluster_id"),
    )


class NewsEvent(TimestampMixin, Base):
    """What one story means for one company (DESIGN.md §7.3), from LLM extraction.

    One row per (cluster, company). Sentiment and relevance are per company (the
    §7.3 sketch had one sentiment per event): one story can be good for one company
    and bad for another.
    """

    __tablename__ = "news_events"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    cluster_id: Mapped[int] = mapped_column(
        ForeignKey("event_clusters.id", ondelete="CASCADE"), nullable=False
    )
    company_id: Mapped[int] = mapped_column(ForeignKey("companies.id"), nullable=False)
    event_type: Mapped[str] = mapped_column(String(32), nullable=False)
    sentiment: Mapped[float] = mapped_column(Numeric(4, 3), nullable=False)  # -1 .. 1
    relevance: Mapped[float] = mapped_column(Numeric(4, 3), nullable=False)  # 0 .. 1
    confidence: Mapped[float] = mapped_column(Numeric(4, 3), nullable=False)  # 0 .. 1
    magnitude: Mapped[str] = mapped_column(String(8), nullable=False)  # low | medium | high
    is_new_information: Mapped[bool] = mapped_column(Boolean, nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(String(64), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(16), nullable=False)
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    # First trading session that could react: after the 16:00 ET close -> next weekday.
    effective_trade_date: Mapped[date] = mapped_column(Date, nullable=False)

    __table_args__ = (
        UniqueConstraint("cluster_id", "company_id", name="uq_news_events_cluster_company"),
        Index("ix_news_events_company_date", "company_id", "effective_trade_date"),
    )


class PriceDaily(Base):
    """One trading day for one symbol (DESIGN.md §10).

    Keyed by symbol, not company_id as first sketched: the SPY benchmark is not a company.
    """

    __tablename__ = "prices_daily"

    symbol: Mapped[str] = mapped_column(String(16), primary_key=True)
    date: Mapped[date] = mapped_column(Date, primary_key=True)
    open: Mapped[float] = mapped_column(Numeric(14, 4), nullable=False)
    high: Mapped[float] = mapped_column(Numeric(14, 4), nullable=False)
    low: Mapped[float] = mapped_column(Numeric(14, 4), nullable=False)
    close: Mapped[float] = mapped_column(Numeric(14, 4), nullable=False)
    adj_close: Mapped[float] = mapped_column(Numeric(14, 4), nullable=False)
    volume: Mapped[int] = mapped_column(BigInteger, nullable=False)
    div_cash: Mapped[float] = mapped_column(Numeric(14, 4), nullable=False, default=0)
    split_factor: Mapped[float] = mapped_column(Numeric(10, 4), nullable=False, default=1)
    fetched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (Index("ix_prices_daily_date", "date"),)


class LlmCall(Base):
    """One Claude API call: what it was for, tokens, list-price cost, latency, outcome.

    Written in batches by alphalens_core.telemetry; the Admin page and cost questions
    ("what did extraction cost this week?") read it.
    """

    __tablename__ = "llm_calls"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    purpose: Mapped[str] = mapped_column(String(32), nullable=False)  # agent, extraction, ...
    model: Mapped[str] = mapped_column(String(64), nullable=False)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cache_write_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cache_read_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    batch: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    cost_usd: Mapped[float | None] = mapped_column(Numeric(12, 6))  # None: unknown model price
    latency_ms: Mapped[int | None] = mapped_column(Integer)  # None for batch results
    ok: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    error: Mapped[str | None] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (Index("ix_llm_calls_created_at", "created_at"),)


class EvalRun(Base):
    """One run of an eval suite, so scores can be tracked over time (DESIGN.md §13)."""

    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    suite: Mapped[str] = mapped_column(String(32), nullable=False)  # retrieval, agent, extraction
    git_sha: Mapped[str | None] = mapped_column(String(40))
    model: Mapped[str | None] = mapped_column(String(64))  # system under test, if any
    dataset: Mapped[str] = mapped_column(String(200), nullable=False)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    cost_usd: Mapped[float | None] = mapped_column(Numeric(10, 4))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (Index("ix_eval_runs_suite_created_at", "suite", "created_at"),)


# ---------- knowledge graph (DESIGN.md §8.2) ----------


class GraphEntity(TimestampMixin, Base):
    """A company, product, regulator or geography named in a filing.

    `normalized_name` (lowercase, no punctuation or legal suffixes) is what extraction
    output is matched on, so "NVIDIA Corporation" and "Nvidia" become one entity.
    `company_id` links entities that are tracked companies to `companies`.
    """

    __tablename__ = "graph_entities"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)  # display name
    normalized_name: Mapped[str] = mapped_column(String(255), nullable=False)
    type: Mapped[str] = mapped_column(String(16), nullable=False)  # company | product | ...
    company_id: Mapped[int | None] = mapped_column(ForeignKey("companies.id"))
    aliases: Mapped[list[str]] = mapped_column(
        ARRAY(Text), nullable=False, default=list, server_default="{}"
    )

    __table_args__ = (
        UniqueConstraint("type", "normalized_name", name="uq_graph_entities_type_name"),
        # Fuzzy name lookup for search_graph ("Taiwan Semi" -> Taiwan Semiconductor).
        Index(
            "ix_graph_entities_name_trgm",
            "normalized_name",
            postgresql_using="gin",
            postgresql_ops={"normalized_name": "gin_trgm_ops"},
        ),
        Index("ix_graph_entities_company", "company_id"),
    )


class GraphEdge(Base):
    """One relation stated in one chunk: source -relation-> target, with the quote.

    The same relation stated in two chunks is two rows, so every edge can be cited
    and its support counted. Re-extraction upserts on the unique key.
    """

    __tablename__ = "graph_edges"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    source_id: Mapped[int] = mapped_column(
        ForeignKey("graph_entities.id", ondelete="CASCADE"), nullable=False
    )
    target_id: Mapped[int] = mapped_column(
        ForeignKey("graph_entities.id", ondelete="CASCADE"), nullable=False
    )
    relation: Mapped[str] = mapped_column(String(24), nullable=False)  # supplier_of, ...
    chunk_id: Mapped[int] = mapped_column(
        ForeignKey("chunks.id", ondelete="CASCADE"), nullable=False
    )
    evidence: Mapped[str] = mapped_column(Text, nullable=False)  # quote from the chunk
    confidence: Mapped[float] = mapped_column(Numeric(4, 3), nullable=False)  # 0 .. 1
    model: Mapped[str] = mapped_column(String(64), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(16), nullable=False)
    extracted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        UniqueConstraint(
            "source_id", "target_id", "relation", "chunk_id", name="uq_graph_edges_key"
        ),
        CheckConstraint("source_id <> target_id", name="not_self"),
        Index("ix_graph_edges_source", "source_id", "relation"),
        Index("ix_graph_edges_target", "target_id", "relation"),
        Index("ix_graph_edges_chunk", "chunk_id"),
    )


class GraphExtraction(Base):
    """Which chunks graph extraction has processed, including ones with no relations
    (otherwise those would be sent to the model again on every run)."""

    __tablename__ = "graph_extractions"

    chunk_id: Mapped[int] = mapped_column(
        ForeignKey("chunks.id", ondelete="CASCADE"), primary_key=True
    )
    model: Mapped[str] = mapped_column(String(64), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(16), nullable=False)
    entity_count: Mapped[int] = mapped_column(Integer, nullable=False)
    edge_count: Mapped[int] = mapped_column(Integer, nullable=False)
    extracted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
