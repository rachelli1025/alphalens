from collections.abc import Iterator
from datetime import UTC, date, datetime

import pytest
from sqlalchemy import Engine, delete, select
from sqlalchemy.orm import Session

from alphalens_core.db.models import NewsArticle
from alphalens_core.ingest.news import ingest_news, normalize_url, url_hash
from alphalens_core.news.finnhub import RawArticle


def test_normalize_url_drops_tracking_fragment_and_case() -> None:
    assert (
        normalize_url("HTTPS://Example.COM/News/a/?utm_source=x&id=7&fbclid=y#top")
        == "https://example.com/News/a?id=7"
    )
    assert url_hash("https://example.com/a?utm_medium=m") == url_hash("https://EXAMPLE.com/a/")


def _article(url: str, related: list[str]) -> RawArticle:
    return RawArticle(
        provider_id="1",
        url=url,
        title="t",
        summary=None,
        source="Reuters",
        category="company",
        related=related,
        published_at=datetime(2025, 11, 28, tzinfo=UTC),
    )


class FakeSource:
    def __init__(self, by_ticker: dict[str, list[RawArticle]]) -> None:
        self.by_ticker = by_ticker

    def company_news(self, ticker: str, start: date, end: date) -> list[RawArticle]:
        return self.by_ticker[ticker]


# ---- against a real Postgres (CI) ----

PREFIX = "https://test.alphalens/"


@pytest.fixture
def session(pg_engine: Engine) -> Iterator[Session]:
    with Session(pg_engine) as s:
        yield s
        s.execute(delete(NewsArticle).where(NewsArticle.url.like(f"{PREFIX}%")))
        s.commit()


def test_reingest_inserts_nothing_and_merges_tickers(session: Session) -> None:
    shared = _article(f"{PREFIX}shared?utm_source=feed", ["AAPL"])
    source = FakeSource(
        {
            "AAPL": [shared, _article(f"{PREFIX}apple-only", [])],
            # The same story under another URL spelling, fetched for Microsoft.
            "MSFT": [_article(f"{PREFIX}shared/", ["MSFT"])],
        }
    )
    day = date(2025, 11, 28)

    assert ingest_news(session, source, "aapl", day, day).inserted == 2
    assert ingest_news(session, source, "AAPL", day, day).inserted == 0
    msft = ingest_news(session, source, "MSFT", day, day)
    assert (msft.fetched, msft.inserted) == (1, 0)

    rows = session.execute(
        select(NewsArticle.url, NewsArticle.tickers)
        .where(NewsArticle.url.like(f"{PREFIX}%"))
        .order_by(NewsArticle.url)
    ).all()
    assert rows == [
        (f"{PREFIX}apple-only", ["AAPL"]),
        (f"{PREFIX}shared?utm_source=feed", ["AAPL", "MSFT"]),
    ]
