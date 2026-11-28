"""Company news, twice a day (DESIGN.md §6.2, §7.3).

get_universe -> fetch_news (one mapped task per ticker) -> cluster -> extract -> validate

12:00 and 18:00 New York, every day. The signal is daily, so a 5-minute schedule
would only keep the databases awake. Two runs, not one: Finnhub returns the newest
~250 articles per company and day, and Nvidia can exceed that in a day.

Extraction is capped per run (LIVE_EXTRACT_LIMIT) and only looks at the last few days,
so it never picks up clusters a backfill batch is extracting.
"""

from datetime import timedelta
from typing import Any

import pendulum
from airflow.sdk import Asset, dag, task

NEWS_EVENTS = Asset("alphalens://postgres/news_events")

DEFAULT_ARGS = {
    "retries": 3,
    "retry_delay": timedelta(minutes=2),
    "retry_exponential_backoff": True,
}


@dag(
    dag_id="news_ingest",
    schedule="0 12,18 * * *",
    start_date=pendulum.datetime(2026, 11, 1, tz="America/New_York"),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    dagrun_timeout=timedelta(hours=1),
    tags=["news", "ingest", "llm"],
    doc_md=__doc__,
)
def news_ingest() -> None:
    @task
    def get_universe() -> list[str]:
        from alphalens_core.pipelines import load_universe

        return load_universe()

    # One at a time: each task has its own client and throttle, and Finnhub's limit
    # (60 calls a minute) is per account.
    @task(max_active_tis_per_dagrun=1)
    def fetch_news(ticker: str) -> dict[str, Any]:
        from alphalens_core.pipelines import refresh_news

        return refresh_news(ticker)

    # all_done: cluster and extract whatever arrived even if one ticker failed;
    # validate reports the failure at the end.
    @task(trigger_rule="all_done")
    def cluster(fetched: list[dict[str, Any] | None]) -> dict[str, Any]:
        from alphalens_core.pipelines import cluster_news

        return cluster_news()

    @task(trigger_rule="all_done", outlets=[NEWS_EVENTS])
    def extract(clustered: dict[str, Any] | None) -> dict[str, Any]:
        from alphalens_core.pipelines import extract_recent_news

        return extract_recent_news()

    @task(trigger_rule="all_done")
    def validate(
        expected: list[str],
        fetched: list[dict[str, Any] | None],
        extracted: dict[str, Any] | None,
    ) -> dict[str, Any]:
        from alphalens_core.pipelines import PipelineError, summarize

        summary = summarize(expected, list(fetched))
        if extracted is None:
            raise PipelineError("extraction did not finish")
        summary["extracted"] = extracted
        return summary

    tickers = get_universe()
    fetched = fetch_news.expand(ticker=tickers)
    validate(tickers, fetched, extract(cluster(fetched)))


news_ingest()
