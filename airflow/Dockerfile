# Build context: repo root (see infra/docker-compose.yml and docs/deploy/airflow-railway.md)
FROM apache/airflow:3.3.2-python3.12
COPY --chown=airflow:root packages/core /opt/alphalens/packages/core
RUN pip install --no-cache-dir /opt/alphalens/packages/core
# Baked in for deployment; docker-compose mounts the local folder over it for development.
COPY --chown=airflow:root airflow/dags /opt/airflow/dags
COPY --chown=airflow:root --chmod=755 airflow/start.sh /opt/alphalens/start.sh
