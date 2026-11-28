"""Tiingo daily bars -> prices_daily. Idempotent: upsert on (symbol, date).

Adjusted closes change for past dates whenever a split or dividend happens, so a
re-fetch overwrites stored rows instead of skipping them.
"""

import logging
from dataclasses import asdict, dataclass
from datetime import date
from typing import Protocol

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from alphalens_core.db.models import PriceDaily
from alphalens_core.prices.tiingo import DailyBar

log = logging.getLogger(__name__)

BENCHMARK = "SPY"  # market model for abnormal returns (DESIGN.md §7.4)
BATCH = 1000


class PriceSource(Protocol):
    def daily(self, symbol: str, start: date, end: date) -> list[DailyBar]: ...


@dataclass(frozen=True)
class PricesResult:
    symbol: str
    bars: int
    first: date | None
    last: date | None


def ingest_prices(
    session: Session, source: PriceSource, symbol: str, start: date, end: date
) -> PricesResult:
    symbol = symbol.upper()
    bars = source.daily(symbol, start, end)
    rows = [{"symbol": symbol, **asdict(b)} for b in bars]
    update_cols = [c for c in rows[0] if c not in ("symbol", "date")] if rows else []
    for i in range(0, len(rows), BATCH):
        stmt = insert(PriceDaily).values(rows[i : i + BATCH])
        stmt = stmt.on_conflict_do_update(
            index_elements=["symbol", "date"],
            set_={c: stmt.excluded[c] for c in update_cols},
        )
        session.execute(stmt)
    session.commit()
    first, last = (bars[0].date, bars[-1].date) if bars else (None, None)
    log.info("%s: %d bars %s..%s", symbol, len(bars), first, last)
    return PricesResult(symbol, len(bars), first, last)
