"""Research agent tools (DESIGN.md §9.1): definitions sent to Claude and their implementations.

search_filings and search_news_events return `search_result` blocks with citations
enabled, so the final answer cites exact passages (filing text, or the original news
headline and summary) just like /api/ask. query_financials runs model-written SQL through
the guard; rejections and database errors come back as error results the model can fix.
"""

import json
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from sqlalchemy import case, func, select
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from alphalens_core.agent.sql_guard import SqlRejected, run_query
from alphalens_core.db.models import Company, EventCluster, NewsArticle, NewsEvent
from alphalens_core.embeddings import Embedder
from alphalens_core.news.extraction import EVENT_TYPES
from alphalens_core.reranking import Reranker
from alphalens_core.retrieval import RetrievedChunk, rerank_search

MAX_RESULT_ROWS_SHOWN = 100  # rows sent back to the model; more would only cost tokens
MAX_NEWS_EVENTS = 20
DEFAULT_NEWS_DAYS = 30
NEWS_FORM_TYPE = "NEWS"  # marks news sources among citations (filings use 10-K etc.)

V_FINANCIALS_SCHEMA = """\
View v_financials: one row per company and fiscal period.
  ticker TEXT, fiscal_year INT, fiscal_period TEXT ('FY', 'Q1', 'Q2', 'Q3'; Q4 is not \
available), period_end DATE,
  revenue, cost_of_revenue, gross_profit, rd_expense, sga_expense, operating_income,
  interest_expense, income_tax, net_income, operating_cash_flow, capex,
  depreciation_amortization, share_repurchases, dividends_paid   -- USD over the period
  cash, current_assets, total_assets, current_liabilities, total_liabilities,
  long_term_debt, inventory, stockholders_equity                 -- USD at period_end
  eps_basic, eps_diluted                                         -- USD per share
  diluted_shares                                                 -- shares
Amounts are in whole US dollars (divide by 1e9 for billions). NULL means not reported \
(banks have no gross_profit or inventory).
fiscal_year is each company's own fiscal year: NVDA and WMT end in January, MSFT in \
June, AAPL in September, most others in December. Compare companies by period_end when \
calendar alignment matters."""

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "search_filings",
        "description": (
            "Search the text of SEC 10-K filings (risk factors, business description, "
            "MD&A, legal proceedings, notes). Use for qualitative questions: what a company "
            "says, why something changed, risks, strategy. Returns passages you can cite."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What to look for, phrased as a search query.",
                },
                "tickers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Restrict to these companies. Omit to search all.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "search_news_events",
        "description": (
            "Search news events about the tracked companies: what happened recently, "
            "deals, lawsuits, regulation, executive changes, product launches, analyst "
            "ratings, earnings news. Each event was extracted from free news feeds by a "
            "model and comes with an event type and a sentiment from -1 to 1 for the "
            "company. Returns the most significant events in the date range (by "
            "sentiment strength, relevance, confidence and magnitude), listed by date, "
            "with the original headline and summary you can cite. Narrow the dates to see "
            "more of a period. Opinion pieces and stock-move commentary are left out "
            "unless include_opinion is true."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "tickers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Restrict to these companies. Omit for all.",
                },
                "start_date": {
                    "type": "string",
                    "description": "YYYY-MM-DD, inclusive. Default: 30 days before today.",
                },
                "end_date": {"type": "string", "description": "YYYY-MM-DD, inclusive."},
                "event_types": {
                    "type": "array",
                    "items": {"type": "string", "enum": EVENT_TYPES},
                    "description": "Only these event types.",
                },
                "sentiment": {
                    "type": "string",
                    "enum": ["any", "positive", "negative"],
                    "description": "Only events good (or bad) for the company.",
                },
                "include_opinion": {
                    "type": "boolean",
                    "description": "Also return opinion and commentary pieces.",
                },
            },
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "query_financials",
        "description": (
            "Run one read-only PostgreSQL SELECT over reported financial statement data "
            "(from SEC XBRL). Use for numbers: revenue, margins, growth, comparisons, "
            "rankings. Only the view below exists; results are capped at 500 rows.\n\n"
            + V_FINANCIALS_SCHEMA
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "sql": {"type": "string", "description": "A single SELECT statement."},
            },
            "required": ["sql"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


@dataclass
class ToolContext:
    """Per-run state: database access plus every chunk returned so far, so citations in
    the final answer can be mapped back to chunks."""

    session: Session
    embedder: Embedder
    reranker: Reranker
    chunks: dict[int, RetrievedChunk] = field(default_factory=dict)
    sql_queries: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ToolOutput:
    content: list[dict[str, Any]] | str
    is_error: bool = False
    summary: str = ""  # one line for logs and the UI's tool status
    sql: str | None = None  # query_financials: the statement actually executed


def chunk_source(chunk: RetrievedChunk) -> str:
    return f"{chunk.url}#chunk-{chunk.chunk_id}"


def chunk_id_from_source(source: str) -> int | None:
    """Key into ToolContext.chunks: chunk ids as they are, news event ids negated."""
    m = re.search(r"#(chunk|event)-(\d+)$", source)
    if not m:
        return None
    return int(m.group(2)) if m.group(1) == "chunk" else -int(m.group(2))


def _search_filings(ctx: ToolContext, query: str, tickers: list[str] | None = None) -> ToolOutput:
    chunks = rerank_search(ctx.session, ctx.embedder, ctx.reranker, query, tickers=tickers, k=8)
    if not chunks:
        return ToolOutput("No matching passages.", summary=f"search '{query}': 0 passages")
    for c in chunks:
        ctx.chunks[c.chunk_id] = c
    blocks = [
        {
            "type": "search_result",
            "source": chunk_source(c),
            "title": c.context_header,
            "content": [{"type": "text", "text": c.content}],
            "citations": {"enabled": True},
        }
        for c in chunks
    ]
    companies = sorted({c.ticker for c in chunks})
    return ToolOutput(blocks, summary=f"search '{query}': {len(chunks)} passages from {companies}")


def _significance():  # type: ignore[no-untyped-def]
    """|sentiment| x relevance x confidence x magnitude weight (as in the daily score)."""
    weight = case(
        (NewsEvent.magnitude == "high", 3.0), (NewsEvent.magnitude == "medium", 2.0), else_=1.0
    )
    return func.abs(NewsEvent.sentiment) * NewsEvent.relevance * NewsEvent.confidence * weight


def _search_news(
    ctx: ToolContext,
    tickers: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    event_types: list[str] | None = None,
    sentiment: str = "any",
    include_opinion: bool = False,
) -> ToolOutput:
    try:
        end = date.fromisoformat(end_date) if end_date else date.today()
        start = date.fromisoformat(start_date) if start_date else end - timedelta(DEFAULT_NEWS_DAYS)
    except ValueError:
        return ToolOutput("Dates must be YYYY-MM-DD.", is_error=True, summary="bad dates")

    query = (
        select(NewsEvent, Company.ticker, NewsArticle.title, NewsArticle.summary,
               NewsArticle.url, NewsArticle.source)
        .join(Company, Company.id == NewsEvent.company_id)
        .join(EventCluster, EventCluster.id == NewsEvent.cluster_id)
        .join(NewsArticle, NewsArticle.id == EventCluster.canonical_article_id)
        .where(
            NewsEvent.effective_trade_date >= start,
            NewsEvent.effective_trade_date <= end,
            NewsEvent.relevance >= 0.5,  # leave out passing mentions and stock lists
        )
        # Most significant first, so a busy day cannot crowd out the rest of the range.
        .order_by(_significance().desc(), NewsEvent.published_at.desc())
        .limit(MAX_NEWS_EVENTS)
    )  # fmt: skip
    if tickers:
        query = query.where(Company.ticker.in_([t.upper() for t in tickers]))
    if event_types:
        query = query.where(NewsEvent.event_type.in_(event_types))
    if not include_opinion:
        query = query.where(NewsEvent.is_new_information.is_(True))
    if sentiment == "positive":
        query = query.where(NewsEvent.sentiment > 0.15)
    elif sentiment == "negative":
        query = query.where(NewsEvent.sentiment < -0.15)
    rows = sorted(ctx.session.execute(query).all(), key=lambda r: r[0].published_at)
    label = f"news {', '.join(tickers or ['all'])} {start}..{end}"
    if not rows:
        return ToolOutput(
            f"No news events from {start} to {end} match. News coverage starts in late "
            "October 2026.",
            summary=f"{label}: 0 events",
        )

    blocks = []
    for event, ticker, title, summary, url, source in rows:
        header = (
            f"[{ticker} | news | {event.published_at:%Y-%m-%d} | {source} | {event.event_type}"
            f" | sentiment {float(event.sentiment):+.2f}]"
        )
        ctx.chunks[-event.id] = RetrievedChunk(
            chunk_id=-event.id,
            content=f"{title}\n\n{summary or ''}".strip(),
            context_header=header,
            ticker=ticker,
            form_type=NEWS_FORM_TYPE,
            fiscal_year=None,
            item_code=event.event_type,
            section_title=title,
            accession_no="",
            url=url,
            score=0.0,
            vec_rank=None,
            kw_rank=None,
        )
        content = [{"type": "text", "text": title}]
        if summary:
            content.append({"type": "text", "text": summary})
        blocks.append(
            {
                "type": "search_result",
                "source": f"{url}#event-{event.id}",
                "title": header,
                "content": content,
                "citations": {"enabled": True},
            }
        )
    return ToolOutput(blocks, summary=f"{label}: {len(rows)} events")


def _query_financials(ctx: ToolContext, sql: str) -> ToolOutput:
    try:
        result = run_query(ctx.session, sql)
    except SqlRejected as exc:
        return ToolOutput(f"Query rejected: {exc}", is_error=True, summary="SQL rejected")
    except DBAPIError as exc:
        message = str(exc.orig).splitlines()[0] if exc.orig else str(exc)
        return ToolOutput(f"Database error: {message}", is_error=True, summary="SQL error")
    ctx.sql_queries.append(result.sql)
    shown = result.rows[:MAX_RESULT_ROWS_SHOWN]
    payload = {
        "sql": result.sql,
        "columns": result.columns,
        "rows": shown,
        "row_count": len(result.rows),
        "note": "rows truncated" if len(result.rows) > len(shown) or result.truncated else "",
    }
    return ToolOutput(
        json.dumps(payload, default=str),
        summary=f"SQL: {len(result.rows)} rows",
        sql=result.sql,
    )


def run_tool(ctx: ToolContext, name: str, tool_input: dict[str, Any]) -> ToolOutput:
    if name == "search_filings":
        return _search_filings(ctx, tool_input["query"], tool_input.get("tickers") or None)
    if name == "query_financials":
        return _query_financials(ctx, tool_input["sql"])
    if name == "search_news_events":
        return _search_news(
            ctx,
            tickers=tool_input.get("tickers") or None,
            start_date=tool_input.get("start_date"),
            end_date=tool_input.get("end_date"),
            event_types=tool_input.get("event_types") or None,
            sentiment=tool_input.get("sentiment", "any"),
            include_opinion=bool(tool_input.get("include_opinion", False)),
        )
    return ToolOutput(f"Unknown tool {name!r}", is_error=True, summary=f"unknown tool {name}")
