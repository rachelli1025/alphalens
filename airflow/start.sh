#!/usr/bin/env bash
# Production entrypoint (Railway): one container runs the API server, scheduler,
# DAG processor and triggerer via `airflow standalone`, with LocalExecutor and a
# Postgres metadata database. Enough for four small DAGs; split the components into
# separate services if the workload grows.
set -euo pipefail

: "${AIRFLOW__DATABASE__SQL_ALCHEMY_CONN:?point it at the Airflow metadata Postgres}"
: "${AIRFLOW_ADMIN_PASSWORD:?set a password for the admin user}"

# Simple auth manager with one admin whose password comes from the environment, so it
# survives redeploys (standalone would otherwise generate a new one each time).
# Use letters and digits only: the value is written into JSON as is.
export AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_USERS="admin:admin"
export AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_PASSWORDS_FILE=/opt/airflow/simple_auth_passwords.json
printf '{"admin": "%s"}' "$AIRFLOW_ADMIN_PASSWORD" > "$AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_PASSWORDS_FILE"

airflow db migrate
exec airflow standalone
