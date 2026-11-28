"""Tiingo end-of-day prices client (DESIGN.md §5).

GET /tiingo/daily/{symbol}/prices?startDate=&endDate= returns one row per trading
day: raw open/high/low/close/volume, split- and dividend-adjusted values, and the
dividend and split on that day. Free tier: about 1,000 requests a day and 50 an hour,
so one request per symbol covers the whole range.

The token goes in the Authorization header, not the URL, so it never shows up in logs.
"""

import logging
import time
from dataclasses import dataclass
from datetime import date
from types import TracebackType
from typing import Any, Self

import httpx

BASE_URL = "https://api.tiingo.com"
RETRY_STATUSES = {429, 500, 502, 503, 504}

log = logging.getLogger(__name__)


class TiingoError(RuntimeError):
    pass


@dataclass(frozen=True)
class DailyBar:
    date: date
    open: float
    high: float
    low: float
    close: float
    adj_close: float  # for returns: adjusted for splits and dividends
    volume: int
    div_cash: float
    split_factor: float


def parse_bar(row: dict[str, Any]) -> DailyBar:
    return DailyBar(
        date=date.fromisoformat(row["date"][:10]),
        open=row["open"],
        high=row["high"],
        low=row["low"],
        close=row["close"],
        adj_close=row["adjClose"],
        volume=int(row["volume"]),
        div_cash=row.get("divCash") or 0.0,
        split_factor=row.get("splitFactor") or 1.0,
    )


class TiingoClient:
    def __init__(
        self,
        api_key: str,
        *,
        max_retries: int = 3,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise TiingoError("TIINGO_API_KEY is not set")
        self._http = httpx.Client(
            base_url=BASE_URL,
            headers={"Authorization": f"Token {api_key}", "Content-Type": "application/json"},
            timeout=30.0,
            transport=transport,
        )
        self._max_retries = max_retries

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._http.close()

    def daily(self, symbol: str, start: date, end: date) -> list[DailyBar]:
        """Trading days from `start` to `end` (inclusive), oldest first."""
        path = f"/tiingo/daily/{symbol.lower()}/prices"
        params = {"startDate": start.isoformat(), "endDate": end.isoformat()}
        for attempt in range(self._max_retries + 1):
            resp = self._http.get(path, params=params)
            if resp.status_code not in RETRY_STATUSES or attempt == self._max_retries:
                break
            time.sleep(2**attempt * 5)
        if resp.status_code == 404:
            raise TiingoError(f"unknown symbol {symbol}")
        if resp.status_code != 200:
            raise TiingoError(f"GET {path} -> HTTP {resp.status_code}")
        bars = [parse_bar(r) for r in resp.json()]
        log.info("tiingo %s %s..%s: %d bars", symbol, start, end, len(bars))
        return bars
