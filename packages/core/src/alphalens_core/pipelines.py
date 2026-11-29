"""Task bodies for the Airflow DAGs (airflow/dags/). Kept in core so they run and are tested
without Airflow (ADR 0004); the DAG files only decide when, in what order and with what
retries these run.

Each per-ticker function is idempotent: re-running after a success skips or upserts, so
Airflow retries and manual re-runs are safe. Results are small dicts because they travel
through XCom, which should carry identifiers and counts, not data (DESIGN.md §6.3).
"""

import logging
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from alphalens_core.config import get_settings
from alphalens_core.db.models import Company
from alphalens_core.db.session import get_sync_sessionmaker
from alphalens_core.embeddings import VoyageEmbedder
from alphalens_core.ingest import ingest_latest_filing
from alphalens_core.ingest.financials import ingest_financials
from alphalens_core.sec import EdgarClient

log = logging.getLogger(__name__)


class PipelineError(RuntimeError):
    pass


def universe_tickers(session: Session) -> list[str]:
    """Companies the daily pipelines maintain (companies.in_universe)."""
    rows = session.scalars(
        select(Company.ticker).where(Company.in_universe.is_(True)).order_by(Company.ticker)
    )
    return list(rows)


def load_universe() -> list[str]:
    with get_sync_sessionmaker()() as session:
        return universe_tickers(session)


def refresh_filing(ticker: str, form_type: str = "10-K") -> dict[str, Any]:
    """Ingest the latest filing of one company; a no-op if it is already embedded."""
    s = get_settings()
    with (
        EdgarClient(s.sec_user_agent) as edgar,
        VoyageEmbedder(s.voyage_api_key, s.embedding_model) as embedder,
        get_sync_sessionmaker()() as session,
    ):
        r = ingest_latest_filing(session, edgar, embedder, ticker, form_type=form_type)
        return {
            "ticker": r.ticker,
            "accession_no": r.accession_no,
            "new": not r.skipped,
            "chunks": r.chunks,
            "voyage_tokens": embedder.total_tokens,
        }


def refresh_financials(ticker: str) -> dict[str, Any]:
    """Upsert all XBRL facts of one company."""
    s = get_settings()
    with EdgarClient(s.sec_user_agent) as edgar, get_sync_sessionmaker()() as session:
        r = ingest_financials(session, edgar, ticker)
        return {"ticker": r.ticker, "facts": r.facts, "labelled": r.labelled}


def flush_telemetry() -> None:
    """Write this task's Claude call records (also done at process exit)."""
    from alphalens_core import telemetry

    telemetry.flush()


def summarize(expected: list[str], results: list[dict[str, Any] | None]) -> dict[str, Any]:
    """Validation step: fail the run if any ticker produced no result.

    Mapped tasks that failed after all retries hand back nothing, so comparing the
    tickers we got results for with the tickers we expected finds them.
    """
    done = {r["ticker"] for r in results if r}
    missing = sorted(set(expected) - done)
    summary = {
        "expected": len(expected),
        "succeeded": len(done),
        "missing": missing,
        "new_filings": sorted(r["ticker"] for r in results if r and r.get("new")),
    }
    log.info("pipeline summary: %s", summary)
    if missing:
        raise PipelineError(f"no result for {missing}")
    return summary


# ---------- news (news_ingest, news_backfill) ----------

LIVE_NEWS_DAYS = 2  # today and yesterday: covers the UTC date boundary and late items
LIVE_EXTRACT_DAYS = 3  # live runs extract only recent clusters; backfills use batches
LIVE_EXTRACT_LIMIT = 1500  # cost guard: about $0.40 a run at Haiku prices


def refresh_news(ticker: str, start: str | None = None, end: str | None = None) -> dict[str, Any]:
    """Fetch one company's news; by default the last LIVE_NEWS_DAYS days."""
    from datetime import UTC, date, datetime, timedelta

    from alphalens_core.ingest.news import ingest_news
    from alphalens_core.news.finnhub import FinnhubClient

    today = datetime.now(UTC).date()
    lo = date.fromisoformat(start) if start else today - timedelta(days=LIVE_NEWS_DAYS - 1)
    hi = date.fromisoformat(end) if end else today
    s = get_settings()
    with FinnhubClient(s.finnhub_api_key) as finnhub, get_sync_sessionmaker()() as session:
        r = ingest_news(session, finnhub, ticker, lo, hi)
        return {"ticker": r.ticker, "fetched": r.fetched, "new": r.inserted}


def cluster_news() -> dict[str, Any]:
    """Embed new articles and assign them to event clusters."""
    from alphalens_core.news.clustering import cluster_articles, embed_articles

    s = get_settings()
    with (
        VoyageEmbedder(s.voyage_api_key, s.embedding_model) as embedder,
        get_sync_sessionmaker()() as session,
    ):
        embedded = embed_articles(session, embedder)
        r = cluster_articles(session)
        return {
            "embedded": embedded,
            "voyage_tokens": embedder.total_tokens,
            "clustered": r.articles,
            "new_clusters": r.new_clusters,
        }


def extract_recent_news() -> dict[str, Any]:
    """LLM extraction for recent pending clusters, newest first, capped per run."""
    from datetime import UTC, datetime, timedelta

    import anthropic

    from alphalens_core.news.extraction import extract_pending

    s = get_settings()
    client = anthropic.Anthropic(api_key=s.anthropic_api_key or None)
    since = datetime.now(UTC) - timedelta(days=LIVE_EXTRACT_DAYS)
    with get_sync_sessionmaker()() as session:
        r = extract_pending(
            session, client, s.extraction_model, limit=LIVE_EXTRACT_LIMIT, since=since
        )
        flush_telemetry()
        return {
            "clusters": r.clusters,
            "events": r.events,
            "failed": r.failed,
            "cost_usd": r.cost_usd,
        }


def submit_extraction_batch() -> dict[str, Any]:
    """Send all pending clusters to the Message Batches API (half price)."""
    import anthropic

    from alphalens_core.news.extraction import submit_batch

    s = get_settings()
    client = anthropic.Anthropic(api_key=s.anthropic_api_key or None)
    with get_sync_sessionmaker()() as session:
        batch_id, n = submit_batch(session, client, s.extraction_model)
        return {"batch_id": batch_id, "requests": n}


def extraction_batch_ended(batch_id: str) -> bool:
    import anthropic

    from alphalens_core.news.extraction import batch_ended

    if not batch_id:  # nothing was submitted
        return True
    client = anthropic.Anthropic(api_key=get_settings().anthropic_api_key or None)
    return batch_ended(client, batch_id)


def ingest_extraction_batch(batch_id: str) -> dict[str, Any]:
    import anthropic

    from alphalens_core.news.extraction import ingest_batch

    if not batch_id:
        return {"clusters": 0, "events": 0, "failed": 0, "cost_usd": 0.0}
    s = get_settings()
    client = anthropic.Anthropic(api_key=s.anthropic_api_key or None)
    with get_sync_sessionmaker()() as session:
        r = ingest_batch(session, client, batch_id)
        flush_telemetry()
        return {
            "clusters": r.clusters,
            "events": r.events,
            "failed": r.failed,
            "cost_usd": r.cost_usd,
        }


# ---------- prices (prices_eod) ----------

LIVE_PRICE_DAYS = 10  # re-fetch recent days: late corrections and new adjustments


def load_price_symbols() -> list[str]:
    from alphalens_core.ingest.prices import BENCHMARK

    return [*load_universe(), BENCHMARK]


def refresh_prices(symbol: str) -> dict[str, Any]:
    from datetime import UTC, datetime, timedelta

    from alphalens_core.ingest.prices import ingest_prices
    from alphalens_core.prices.tiingo import TiingoClient

    end = datetime.now(UTC).date()
    start = end - timedelta(days=LIVE_PRICE_DAYS)
    s = get_settings()
    with TiingoClient(s.tiingo_api_key) as tiingo, get_sync_sessionmaker()() as session:
        r = ingest_prices(session, tiingo, symbol, start, end)
        return {"ticker": r.symbol, "bars": r.bars, "last": r.last.isoformat() if r.last else None}


def check_prices(expected: list[str], results: list[dict[str, Any] | None]) -> dict[str, Any]:
    """Validation: every symbol fetched, and all end on the same latest trading day (a
    symbol stuck on an older date means its feed is stale)."""
    summary = summarize(expected, results)
    last = {r["ticker"]: r["last"] for r in results if r}
    latest = max((d for d in last.values() if d), default=None)
    stale = sorted(t for t, d in last.items() if d != latest)
    summary.update(latest=latest, stale=stale)
    if stale:
        raise PipelineError(f"prices not updated to {latest} for {stale}")
    return summary
