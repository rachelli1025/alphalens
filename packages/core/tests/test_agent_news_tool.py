from collections.abc import Iterator
from datetime import UTC, date, datetime

import pytest
from sqlalchemy import Engine, delete, select
from sqlalchemy.orm import Session

from alphalens_core.agent.tools import (
    TOOL_DEFINITIONS,
    ToolContext,
    chunk_id_from_source,
    run_tool,
)
from alphalens_core.db.models import Company, EventCluster, NewsArticle, NewsEvent


def test_sources_map_to_chunk_and_event_keys() -> None:
    assert chunk_id_from_source("https://sec.gov/x.htm#chunk-42") == 42
    assert chunk_id_from_source("https://news.example/a#event-7") == -7  # negated: no clash
    assert chunk_id_from_source("https://news.example/a") is None


def test_news_tool_is_offered() -> None:
    tool = next(t for t in TOOL_DEFINITIONS if t["name"] == "search_news_events")
    assert "lawsuit" in tool["input_schema"]["properties"]["event_types"]["items"]["enum"]


# ---- against a real Postgres (CI) ----

URL = "https://test.alphalens/news-tool/1"


@pytest.fixture
def session(pg_engine: Engine) -> Iterator[Session]:
    with Session(pg_engine) as s:
        yield s
        clusters = list(s.scalars(select(NewsArticle.cluster_id).where(NewsArticle.url == URL)))
        s.execute(delete(NewsArticle).where(NewsArticle.url == URL))
        s.execute(delete(EventCluster).where(EventCluster.id.in_(clusters)))
        s.commit()


def _seed(s: Session) -> int:
    company = s.scalar(select(Company).where(Company.ticker == "ZZNW"))
    if company is None:
        company = Company(ticker="ZZNW", cik="0000999001", name="News Test Co")
        s.add(company)
        s.flush()
    published = datetime(2026, 11, 10, 14, tzinfo=UTC)
    cluster = EventCluster(first_seen_at=published, article_count=1)
    s.add(cluster)
    s.flush()
    article = NewsArticle(
        provider="test", source="Reuters", url=URL, url_hash="news-tool-1",
        title="ZZNW sued over patents", summary="A rival filed suit.", tickers=["ZZNW"],
        published_at=published, cluster_id=cluster.id,
    )  # fmt: skip
    s.add(article)
    s.flush()
    cluster.canonical_article_id = article.id
    common = dict(
        cluster_id=cluster.id, company_id=company.id, relevance=0.9, confidence=0.8,
        magnitude="medium", summary="s", rationale="r", model="m", prompt_version="v1",
        published_at=published, effective_trade_date=date(2026, 11, 10),
    )  # fmt: skip
    event = NewsEvent(event_type="lawsuit", sentiment=-0.5, is_new_information=True, **common)
    s.add(event)
    s.commit()
    return event.id


def test_search_news_events_returns_citable_events(session: Session) -> None:
    event_id = _seed(session)
    ctx = ToolContext(session=session, embedder=None, reranker=None)  # type: ignore[arg-type]
    args = {"tickers": ["zznw"], "start_date": "2026-11-01", "end_date": "2026-11-30"}

    out = run_tool(ctx, "search_news_events", args)
    assert not out.is_error and "1 events" in out.summary
    block = out.content[0]  # type: ignore[index]
    assert block["source"] == f"{URL}#event-{event_id}"
    assert block["content"][0]["text"] == "ZZNW sued over patents"  # original headline
    assert "lawsuit" in block["title"] and "-0.50" in block["title"]
    assert ctx.chunks[-event_id].form_type == "NEWS"

    positive = run_tool(ctx, "search_news_events", {**args, "sentiment": "positive"})
    assert "0 events" in positive.summary
    bad = run_tool(ctx, "search_news_events", {"start_date": "last week"})
    assert bad.is_error
