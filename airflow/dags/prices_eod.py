"""Daily prices after the close (DESIGN.md §6.2).

get_symbols -> fetch_prices (one mapped task per symbol) -> validate

Weekdays 17:30 New York. Each run re-fetches the last 10 days: one request per symbol
either way, and it picks up late corrections and split/dividend adjustments. Validate
fails the run if any symbol is missing or ends on an older date than the others.
"""

from datetime import timedelta
from typing import Any

import pendulum
from airflow.sdk import Asset, dag, task

PRICES_DAILY = Asset("alphalens://postgres/prices_daily")

DEFAULT_ARGS = {
    "retries": 3,
    "retry_delay": timedelta(minutes=5),
    "retry_exponential_backoff": True,
}


@dag(
    dag_id="prices_eod",
    schedule="30 17 * * 1-5",
    start_date=pendulum.datetime(2026, 11, 1, tz="America/New_York"),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    tags=["prices", "ingest"],
    doc_md=__doc__,
)
def prices_eod() -> None:
    @task
    def get_symbols() -> list[str]:
        from alphalens_core.pipelines import load_price_symbols

        return load_price_symbols()

    @task(max_active_tis_per_dagrun=2)
    def fetch_prices(symbol: str) -> dict[str, Any]:
        from alphalens_core.pipelines import refresh_prices

        return refresh_prices(symbol)

    @task(trigger_rule="all_done", outlets=[PRICES_DAILY])
    def validate(expected: list[str], results: list[dict[str, Any] | None]) -> dict[str, Any]:
        from alphalens_core.pipelines import check_prices

        return check_prices(expected, list(results))

    symbols = get_symbols()
    validate(symbols, fetch_prices.expand(symbol=symbols))


prices_eod()
