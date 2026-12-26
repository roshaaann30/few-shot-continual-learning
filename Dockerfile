# syntax=docker/dockerfile:1.7
# CPU image (Linux resolves CPU PyTorch wheels, see pyproject [tool.uv.sources]).
# Multi-stage: the builder resolves the locked environment with uv; the runtime stage
# carries only the virtualenv, the application files and the public ImageNet ResNet-18
# weights (downloaded at build time so /predict works offline). No datasets, no trained
# checkpoints and no secrets are baked in; prototype models persist in the /artifacts volume.

FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra postgres
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --extra postgres
# Pretrained ImageNet weights for the prediction backbone (public torchvision weights).
ENV FSCL_HUB_DIR=/opt/fscl-hub
RUN /opt/venv/bin/python -c "from fscl.models.backbones import build_backbone; build_backbone('resnet18_imagenet')"

FROM python:3.12-slim AS runtime
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    FSCL_DATA_DIR=/data FSCL_ARTIFACTS_DIR=/artifacts FSCL_HUB_DIR=/opt/fscl-hub \
    FSCL_JSON_LOGS=1 FSCL_DEVICE=cpu FSCL_DISABLE_MLFLOW=1
RUN useradd --create-home --uid 10001 fscl \
    && mkdir -p /data /artifacts && chown fscl /data /artifacts
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/fscl-hub /opt/fscl-hub
COPY configs ./configs
COPY migrations ./migrations
COPY alembic.ini ./
# Committed run records (ingested into the DB at start) and the prediction calibration.
COPY results/runs ./results/runs
COPY results/calibration ./results/calibration
USER fscl
EXPOSE 8000
VOLUME ["/artifacts"]
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health').status != 200)"
CMD ["sh", "-c", "alembic upgrade head && fscl db ingest && exec fscl api --host 0.0.0.0 --port 8000"]
