"""Historical news for a date range, extracted through the Message Batches API.

get_universe -> fetch_history (mapped per ticker) -> cluster -> submit_batch
    -> wait_for_batch (sensor, reschedule mode) -> ingest_results -> validate

Manual only: trigger with params {"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}.
The batch costs half of live calls and usually finishes within an hour (at most 24).
The sensor runs in reschedule mode: between checks it gives its worker slot back
instead of sleeping in it (DESIGN.md §6.3 asks for a deferrable wait; reschedule
gives the same slot behaviour without a custom trigger).
"""

from datetime import timedelta
from typing import Any

import pendulum
from airflow.sdk import Param, dag, task

DEFAULT_ARGS = {
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
    "retry_exponential_backoff": True,
}


@dag(
    dag_id="news_backfill",
    schedule=None,
    start_date=pendulum.datetime(2026, 11, 1, tz="America/New_York"),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    params={
        "start": Param("2026-01-01", type="string", format="date"),
        "end": Param("2026-01-31", type="string", format="date"),
    },
    tags=["news", "backfill", "llm"],
    doc_md=__doc__,
)
def news_backfill() -> None:
    @task
    def get_universe() -> list[str]:
        from alphalens_core.pipelines import load_universe

        return load_universe()

    @task(max_active_tis_per_dagrun=1)
    def fetch_history(ticker: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        from alphalens_core.pipelines import refresh_news

        assert params is not None
        return refresh_news(ticker, params["start"], params["end"])

    @task(trigger_rule="all_done")
    def cluster(fetched: list[dict[str, Any] | None]) -> dict[str, Any]:
        from alphalens_core.pipelines import cluster_news

        return cluster_news()

    @task
    def submit_batch(clustered: dict[str, Any]) -> dict[str, Any]:
        from alphalens_core.pipelines import submit_extraction_batch

        return submit_extraction_batch()

    @task.sensor(poke_interval=300, timeout=26 * 3600, mode="reschedule")
    def wait_for_batch(submitted: dict[str, Any]) -> bool:
        from alphalens_core.pipelines import extraction_batch_ended

        return extraction_batch_ended(submitted["batch_id"])

    @task
    def ingest_results(submitted: dict[str, Any]) -> dict[str, Any]:
        from alphalens_core.pipelines import ingest_extraction_batch

        return ingest_extraction_batch(submitted["batch_id"])

    @task(trigger_rule="all_done")
    def validate(
        expected: list[str], fetched: list[dict[str, Any] | None], results: dict[str, Any] | None
    ) -> dict[str, Any]:
        from alphalens_core.pipelines import PipelineError, summarize

        summary = summarize(expected, list(fetched))
        if results is None:
            raise PipelineError("batch results were not ingested")
        summary["extracted"] = results
        return summary

    tickers = get_universe()
    fetched = fetch_history.expand(ticker=tickers)
    submitted = submit_batch(cluster(fetched))
    waited = wait_for_batch(submitted)
    results = ingest_results(submitted)
    waited >> results
    validate(tickers, fetched, results)


news_backfill()
