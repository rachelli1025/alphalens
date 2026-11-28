from collections.abc import Iterator
from datetime import date

import httpx
import pytest
from sqlalchemy import Engine, delete, select
from sqlalchemy.orm import Session

from alphalens_core.db.models import PriceDaily
from alphalens_core.ingest.prices import ingest_prices
from alphalens_core.prices.tiingo import DailyBar, TiingoClient, TiingoError

ROW = {
    "date": "2025-11-28T00:00:00.000Z",
    "open": 230.0,
    "high": 233.5,
    "low": 229.1,
    "close": 232.0,
    "volume": 41_000_000,
    "adjClose": 231.5,
    "adjHigh": 233.0,
    "adjLow": 228.6,
    "adjOpen": 229.5,
    "adjVolume": 41_000_000,
    "divCash": 0.0,
    "splitFactor": 1.0,
}


def test_daily_parses_bars_and_sends_the_token_in_a_header() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json=[ROW])

    with TiingoClient("tok", transport=httpx.MockTransport(handler)) as c:
        bars = c.daily("AAPL", date(2025, 11, 1), date(2025, 11, 28))

    assert bars == [
        DailyBar(date(2025, 11, 28), 230.0, 233.5, 229.1, 232.0, 231.5, 41_000_000, 0.0, 1.0)
    ]
    assert seen[0].url.path == "/tiingo/daily/aapl/prices"
    assert seen[0].url.params["startDate"] == "2025-11-01"
    assert seen[0].headers["Authorization"] == "Token tok"
    assert "token" not in seen[0].url.params


def test_errors() -> None:
    with pytest.raises(TiingoError, match="TIINGO_API_KEY"):
        TiingoClient("")
    transport = httpx.MockTransport(lambda req: httpx.Response(404))
    with TiingoClient("t", transport=transport) as c, pytest.raises(TiingoError, match="unknown"):
        c.daily("NOPE", date(2025, 1, 1), date(2025, 1, 2))


class FakeSource:
    def __init__(self, close: float) -> None:
        self.close = close

    def daily(self, symbol: str, start: date, end: date) -> list[DailyBar]:
        return [DailyBar(date(2025, 11, 28), 1, 2, 0.5, self.close, self.close, 10, 0, 1)]


# ---- against a real Postgres (CI) ----


@pytest.fixture
def session(pg_engine: Engine) -> Iterator[Session]:
    with Session(pg_engine) as s:
        yield s
        s.execute(delete(PriceDaily).where(PriceDaily.symbol == "ZZTEST"))
        s.commit()


def test_refetch_overwrites_adjusted_prices(session: Session) -> None:
    day = date(2025, 11, 28)
    ingest_prices(session, FakeSource(close=10.0), "zztest", day, day)
    r = ingest_prices(session, FakeSource(close=9.5), "ZZTEST", day, day)  # after a dividend
    assert (r.bars, r.first, r.last) == (1, day, day)
    stored = (
        session.execute(select(PriceDaily.adj_close).where(PriceDaily.symbol == "ZZTEST"))
        .scalars()
        .all()
    )
    assert [float(v) for v in stored] == [9.5]
