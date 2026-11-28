"""Provider news -> news_articles (DESIGN.md §7.3, first step: fetch and URL dedup).

Idempotent: articles are keyed by the SHA-256 of their normalised URL. Re-fetching a
window inserts only new articles; an article seen again for another company gets that
ticker merged into `tickers`.
"""

import hashlib
import logging
from dataclasses import dataclass
from datetime import date
from typing import Any, Protocol
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from sqlalchemy import literal_column
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from alphalens_core.db.models import NewsArticle
from alphalens_core.news.finnhub import RawArticle

log = logging.getLogger(__name__)

TRACKING_PARAMS = ("utm_", "fbclid", "gclid", "mc_cid", "mc_eid", "guccounter", "ref", "cmpid")


class NewsSource(Protocol):
    def company_news(self, ticker: str, start: date, end: date) -> list[RawArticle]: ...


@dataclass(frozen=True)
class NewsResult:
    ticker: str
    fetched: int
    inserted: int  # new rows; the rest were already stored


def normalize_url(url: str) -> str:
    """Same article, same string: lower-case scheme and host, no fragment, no tracking
    parameters, no trailing slash."""
    parts = urlsplit(url.strip())
    query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.lower().startswith(TRACKING_PARAMS)
    ]
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, urlencode(query), ""))


def url_hash(url: str) -> str:
    return hashlib.sha256(normalize_url(url).encode()).hexdigest()


# Union of the stored and incoming tickers, sorted, without duplicates.
_MERGE_TICKERS = literal_column(
    "ARRAY(SELECT DISTINCT t FROM unnest(news_articles.tickers || excluded.tickers) AS t"
    " ORDER BY t)"
)


def store_articles(
    session: Session, articles: list[RawArticle], ticker: str, provider: str = "finnhub"
) -> int:
    """Upsert articles; returns how many were new."""
    rows: dict[str, dict[str, Any]] = {}  # url_hash -> row; one row per hash per statement
    for a in articles:
        h = url_hash(a.url)
        tickers = sorted({ticker.upper(), *a.related})
        if h in rows:
            rows[h]["tickers"] = sorted(set(rows[h]["tickers"]) | set(tickers))
            continue
        rows[h] = {
            "provider": provider,
            "provider_id": a.provider_id or None,
            "source": a.source[:128],
            "url": a.url,
            "url_hash": h,
            "title": a.title,
            "summary": a.summary,
            "category": (a.category or None) and a.category[:64],
            "tickers": tickers,
            "published_at": a.published_at,
        }
    if not rows:
        return 0
    stmt = insert(NewsArticle).values(list(rows.values()))
    stmt = stmt.on_conflict_do_update(
        index_elements=["url_hash"], set_={"tickers": _MERGE_TICKERS}
    ).returning(literal_column("(xmax = 0)"))  # true for inserted rows, false for updated
    inserted = sum(1 for (is_new,) in session.execute(stmt) if is_new)
    session.commit()
    return inserted


def ingest_news(
    session: Session, source: NewsSource, ticker: str, start: date, end: date
) -> NewsResult:
    ticker = ticker.upper()
    articles = source.company_news(ticker, start, end)
    inserted = store_articles(session, articles, ticker)
    log.info("%s %s..%s: %d fetched, %d new", ticker, start, end, len(articles), inserted)
    return NewsResult(ticker=ticker, fetched=len(articles), inserted=inserted)
