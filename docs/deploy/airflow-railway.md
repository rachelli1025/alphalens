# Deploying Airflow on Railway

One Railway service runs `airflow standalone` (API server + scheduler + DAG processor +
triggerer, LocalExecutor) from `airflow/Dockerfile`; a second, Railway Postgres, holds
Airflow's metadata. The DAGs read and write the app database on Neon.

Why the metadata database is not on Neon: the scheduler writes a heartbeat every few
seconds, which would keep Neon's compute awake all month. The app database is only
touched by DAG runs (news twice a day, prices once), so Neon can scale to zero between
them.

## 1. Metadata database

Railway project -> **+ New** -> **Database** -> **PostgreSQL**. Rename it `airflow-db`.

## 2. Airflow service

**+ New** -> **GitHub Repo** -> the alphalens repo. Rename it `airflow`.

Settings:
- **Build** -> custom start command: `/opt/alphalens/start.sh`
- **Networking** -> **Generate Domain**, target port **8080** (Airflow UI and API)
- **Deploy** -> healthcheck path: `/api/v2/monitor/health`
- **Source** -> auto deploy on `main`, **Wait for CI** on; watch paths `airflow/**` and
  `packages/core/**` (the API and web changes do not need a new Airflow image)

Variables:

| Name | Value |
|---|---|
| `RAILWAY_DOCKERFILE_PATH` | `airflow/Dockerfile` |
| `AIRFLOW__DATABASE__SQL_ALCHEMY_CONN` | `postgresql+psycopg2://${{airflow-db.PGUSER}}:${{airflow-db.PGPASSWORD}}@${{airflow-db.PGHOST}}:${{airflow-db.PGPORT}}/${{airflow-db.PGDATABASE}}` |
| `AIRFLOW__CORE__EXECUTOR` | `LocalExecutor` |
| `AIRFLOW__CORE__LOAD_EXAMPLES` | `false` |
| `AIRFLOW__CORE__DEFAULT_TIMEZONE` | `America/New_York` |
| `AIRFLOW__CORE__PARALLELISM` | `4` |
| `AIRFLOW__API__WORKERS` | `1` |
| `AIRFLOW__API_AUTH__JWT_SECRET` | a long random string |
| `AIRFLOW_ADMIN_PASSWORD` | a long random string, letters and digits only |
| `DATABASE_URL` | same value as the API service (Neon) |
| `ANTHROPIC_API_KEY`, `VOYAGE_API_KEY`, `SEC_USER_AGENT` | same as the API service |
| `FINNHUB_API_KEY`, `TIINGO_API_KEY` | from `.env` |

`PARALLELISM=4` and one API worker keep memory near 1 GB; the DAGs never need more
than a few tasks at once.

## 3. First run

Open the generated domain and log in as `admin`. All DAGs start paused (Airflow's
default for new DAGs): unpause `prices_eod` and `news_ingest`, then trigger each once
by hand and check that `validate` succeeds. `sec_filings_daily` and
`xbrl_financials_daily` can be unpaused after that.

## Cost

Usage-based: memory dominates (roughly 1 GB for Airflow, little for its Postgres) and
CPU is mostly idle between runs. Check the service's **Metrics** tab after a few days
against current prices on railway.com/pricing. To stop all spending, remove the two
services; the app database on Neon keeps every result.
