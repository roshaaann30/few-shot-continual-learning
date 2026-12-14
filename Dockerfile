# syntax=docker/dockerfile:1.7
# CPU image (Linux uses CPU PyTorch wheels, see pyproject [tool.uv.sources]).
FROM python:3.12-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 \
    FSCL_DATA_DIR=/data FSCL_ARTIFACTS_DIR=/artifacts FSCL_JSON_LOGS=1
WORKDIR /app
# Dependencies first (cached layer), then the project itself.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra postgres
COPY src ./src
COPY configs ./configs
COPY migrations ./migrations
COPY alembic.ini ./
COPY results ./results
RUN uv sync --frozen --no-dev --extra postgres \
    && useradd --create-home --uid 10001 fscl \
    && mkdir -p /data /artifacts && chown -R fscl /data /artifacts /app
USER fscl
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health').status != 200)"
CMD ["sh", "-c", "alembic upgrade head && fscl db ingest && fscl api --host 0.0.0.0 --port 8000"]
