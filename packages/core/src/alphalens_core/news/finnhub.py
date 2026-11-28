"""Finnhub company news client (DESIGN.md §5).

GET /company-news?symbol=AAPL&from=YYYY-MM-DD&to=YYYY-MM-DD returns articles that
mention the company. Free tier: 60 calls per minute, about a year of history.

One call returns at most about 250 articles, newest first, and silently drops the rest:
a busy week for Apple lost its first days. So ranges are fetched in windows, and a
window that comes back (nearly) full is split in half and fetched again, down to a
single day.

A single day cannot be split further (the API takes dates, not times). Nvidia often
has more than 250 articles a day, so a backfill loses its earliest articles on those
days. Live ingestion does not: every few minutes it fetches today, and each call
returns the newest 250, more than arrive between two runs.

The key goes in the X-Finnhub-Token header, not the URL, so it never shows up in logs.
"""

import logging
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from types import TracebackType
from typing import Any, Self

import httpx

BASE_URL = "https://finnhub.io/api/v1"
RETRY_STATUSES = {429, 500, 502, 503, 504}
WINDOW_DAYS = 7  # first try one call per week per company
SATURATED = 240  # this many results means the response was probably truncated

log = logging.getLogger(__name__)


class FinnhubError(RuntimeError):
    pass


@dataclass(frozen=True)
class RawArticle:
    provider_id: str
    url: str
    title: str
    summary: str | None
    source: str  # publisher, e.g. "Reuters"
    category: str | None
    related: list[str]  # tickers Finnhub links the article to
    published_at: datetime


def parse_article(item: dict[str, Any]) -> RawArticle | None:
    """One API item -> RawArticle; None when it lacks a URL, headline or time."""
    url, title, ts = item.get("url"), (item.get("headline") or "").strip(), item.get("datetime")
    if not url or not title or not ts:
        return None
    related = [t.strip().upper() for t in (item.get("related") or "").split(",") if t.strip()]
    return RawArticle(
        provider_id=str(item.get("id", "")),
        url=url,
        title=title,
        summary=(item.get("summary") or "").strip() or None,
        source=(item.get("source") or "").strip() or "unknown",
        category=item.get("category") or None,
        related=related,
        published_at=datetime.fromtimestamp(int(ts), tz=UTC),
    )


def windows(start: date, end: date, days: int = WINDOW_DAYS) -> list[tuple[date, date]]:
    """Split [start, end] (inclusive) into consecutive windows of at most `days` days."""
    out = []
    cur = start
    while cur <= end:
        stop = min(cur + timedelta(days=days - 1), end)
        out.append((cur, stop))
        cur = stop + timedelta(days=1)
    return out


class FinnhubClient:
    def __init__(
        self,
        api_key: str,
        *,
        min_interval_s: float = 1.05,  # 60 calls/min
        max_retries: int = 3,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise FinnhubError("FINNHUB_API_KEY is not set")
        self._http = httpx.Client(
            base_url=BASE_URL,
            headers={"X-Finnhub-Token": api_key},
            timeout=30.0,
            transport=transport,
        )
        self._min_interval = min_interval_s
        self._max_retries = max_retries
        self._last_request = 0.0

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._http.close()

    def _get(self, path: str, params: dict[str, str]) -> Any:
        for attempt in range(self._max_retries + 1):
            wait = self._min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()
            resp = self._http.get(path, params=params)
            if resp.status_code not in RETRY_STATUSES or attempt == self._max_retries:
                break
            time.sleep(2**attempt * 5)  # 429 means the per-minute budget is used up
        if resp.status_code != 200:
            raise FinnhubError(f"GET {path} {params.get('symbol', '')} -> HTTP {resp.status_code}")
        return resp.json()

    def _window(self, ticker: str, lo: date, hi: date) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = (
            self._get(
                "/company-news", {"symbol": ticker, "from": lo.isoformat(), "to": hi.isoformat()}
            )
            or []
        )
        if len(items) < SATURATED:
            return items
        if lo == hi:
            log.warning(
                "finnhub %s %s: %d articles in one day, some may be missing", ticker, lo, len(items)
            )
            return items
        mid = lo + (hi - lo) // 2
        return self._window(ticker, lo, mid) + self._window(ticker, mid + timedelta(days=1), hi)

    def company_news(self, ticker: str, start: date, end: date) -> list[RawArticle]:
        """Articles about `ticker` published from `start` to `end` (inclusive, UTC dates)."""
        articles: dict[str, RawArticle] = {}
        for lo, hi in windows(start, end):
            for item in self._window(ticker.upper(), lo, hi):
                a = parse_article(item)
                if a is not None:
                    articles.setdefault(a.url, a)
        log.info("finnhub %s %s..%s: %d articles", ticker, start, end, len(articles))
        return list(articles.values())
