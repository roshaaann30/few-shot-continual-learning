"""FastAPI backend: datasets, jobs, runs, comparisons, history, models and prediction.

Security model
--------------
* No endpoint accepts a filesystem path. Datasets are addressed by registry name,
  experiments by the *name* of a vetted YAML file in ``configs/`` (``^[a-z0-9_]+$``),
  model checkpoints by an id that must resolve inside the artifacts directory.
* Mutating and compute-bearing endpoints (every POST) require ``X-API-Key`` when
  ``FSCL_API_KEY`` is set; the key is compared in constant time.
* Uploads are size-limited and decoded only after format and integrity checks.
* At most one experiment job is queued or running at a time (the GPU is a single shared
  resource). The API only queues jobs; ``fscl worker`` runs them (``fscl.worker``).
"""

from __future__ import annotations

import hmac
import logging
import os
import re
from pathlib import Path
from typing import Annotated, Any

import yaml
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from fscl import __version__
from fscl.data.registry import REGISTRY, DatasetError, load_dataset
from fscl.db.models import DatasetRow, JobRow, MetricRow, ModelVersionRow, RunRow, StageRow
from fscl.db.session import init_db, session_scope
from fscl.utils import artifacts_dir
from fscl.worker import JOB_KINDS, configs_dir, reap_stale_jobs, start_embedded_worker

log = logging.getLogger(__name__)
CONFIG_NAME = re.compile(r"^[a-z0-9_]{1,64}$")


def get_session() -> Any:
    with session_scope() as s:
        yield s


DB = Annotated[Session, Depends(get_session)]


def _config_kind(path: Path) -> str | None:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    return raw.get("kind") if isinstance(raw, dict) else None


def require_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    expected = os.environ.get("FSCL_API_KEY")
    if expected and not hmac.compare_digest((x_api_key or "").encode(), expected.encode()):
        raise HTTPException(401, "invalid or missing API key")


class JobRequest(BaseModel):
    config: str = Field(..., description="name of a YAML file in configs/ (without .yaml)")


class ModelRequest(BaseModel):
    name: str = Field(..., pattern=r"^[a-z0-9_\-]{1,64}$")
    run_id: str
    checkpoint_id: str = Field(..., max_length=256)
    description: str = Field("", max_length=512)


def create_app() -> FastAPI:
    init_db()
    if n := reap_stale_jobs():
        log.warning("marked %d job(s) of lost workers as failed", n)
    if os.environ.get("FSCL_EMBEDDED_WORKER") == "1":
        start_embedded_worker()
    app = FastAPI(title="FSCL — Few-Shot & Continual Learning API", version=__version__)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    from fscl.api.predict import build_router

    app.include_router(build_router(require_key), tags=["prediction"])

    # ------------------------------------------------------------------ datasets
    @app.get("/datasets")
    def list_datasets(db: DB) -> list[dict[str, Any]]:
        rows = {r.name: r for r in db.scalars(select(DatasetRow))}
        return [
            {
                "name": n,
                "description": spec.description,
                "license": spec.license,
                "registered_fingerprint": rows[n].fingerprint if n in rows else None,
            }
            for n, spec in REGISTRY.items()
        ]

    @app.post("/datasets/{name}/register", dependencies=[Depends(require_key)])
    def register_dataset(name: str, db: DB) -> dict[str, Any]:
        if name not in REGISTRY:
            raise HTTPException(404, f"unknown dataset {name!r}")
        try:
            ds = load_dataset(name)
        except DatasetError as exc:
            raise HTTPException(409, str(exc)) from exc
        fp = ds.fingerprint()
        row = db.scalar(
            select(DatasetRow).where(DatasetRow.name == name, DatasetRow.fingerprint == fp)
        )
        if row is None:
            stats = ds.statistics()
            row = DatasetRow(
                name=name,
                fingerprint=fp,
                n_images=len(ds.records),
                n_classes=len(ds.classes),
                license=ds.license,
                statistics=stats,
            )
            db.add(row)
            db.flush()
        return {"name": name, "fingerprint": fp, "id": row.id, "statistics": row.statistics}

    # ------------------------------------------------------------------ experiments
    @app.get("/experiments/configs")
    def list_configs() -> list[str]:
        """Names of the configs that can run as jobs (tuning configs cannot)."""
        return sorted(
            p.stem
            for p in configs_dir().glob("*.yaml")
            if CONFIG_NAME.match(p.stem) and _config_kind(p) in JOB_KINDS
        )

    @app.post("/experiments", status_code=202, dependencies=[Depends(require_key)])
    def start_experiment(req: JobRequest, db: DB) -> dict[str, Any]:
        if not CONFIG_NAME.match(req.config):
            raise HTTPException(422, "config must match ^[a-z0-9_]{1,64}$")
        path = configs_dir() / f"{req.config}.yaml"
        if not path.is_file():
            raise HTTPException(404, f"no such config: {req.config}")
        from fscl.config import load_config

        try:
            cfg = load_config(path)
        except Exception as exc:
            raise HTTPException(422, f"invalid config: {exc}") from exc
        if cfg.kind not in JOB_KINDS:
            raise HTTPException(422, f"config kind {cfg.kind!r} cannot run as a job; use fscl run")
        if db.scalar(
            select(func.count()).select_from(JobRow).where(JobRow.status.in_(["queued", "running"]))
        ):
            raise HTTPException(409, "another experiment is queued or running")
        job = JobRow(config_name=req.config, active=1)
        db.add(job)
        try:
            db.flush()  # the check above is a fast path; the unique constraint is the guarantee
        except IntegrityError as exc:  # lost a race with a concurrent request
            db.rollback()
            raise HTTPException(409, "another experiment is queued or running") from exc
        job_id = job.id
        db.commit()
        return {"job_id": job_id, "status": "queued"}

    @app.get("/jobs/{job_id}")
    def job_status(job_id: int, db: DB) -> dict[str, Any]:
        job = db.get(JobRow, job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        return {
            "job_id": job.id,
            "config": job.config_name,
            "status": job.status,
            "run_id": job.run_id,
            "error": job.error,
            "worker_id": job.worker_id,
            "heartbeat_at": job.heartbeat_at.isoformat() if job.heartbeat_at else None,
        }

    # ------------------------------------------------------------------ runs & metrics
    @app.get("/runs")
    def list_runs(
        db: DB, kind: str | None = None, limit: Annotated[int, Query(ge=1, le=500)] = 100
    ) -> list[dict[str, Any]]:
        q = select(RunRow).order_by(RunRow.started_at.desc()).limit(limit)
        if kind:
            q = q.where(RunRow.kind == kind)
        return [
            {
                "run_id": r.run_id,
                "kind": r.kind,
                "name": r.name,
                "dataset": r.dataset,
                "status": r.status,
                "started_at": r.started_at,
            }
            for r in db.scalars(q)
        ]

    def _get_run(db: Session, run_id: str) -> RunRow:
        run = db.get(RunRow, run_id)
        if run is None:
            raise HTTPException(404, "run not found")
        return run

    @app.get("/runs/{run_id}")
    def get_run(run_id: str, db: DB) -> dict[str, Any]:
        r = _get_run(db, run_id)
        return {
            "run_id": r.run_id,
            "kind": r.kind,
            "name": r.name,
            "dataset": r.dataset,
            "dataset_fingerprint": r.dataset_fingerprint,
            "status": r.status,
            "started_at": r.started_at,
            "finished_at": r.finished_at,
            "git_commit": r.git_commit,
            "seeds": r.seeds,
            "config": r.config,
            "environment": r.environment,
        }

    @app.get("/runs/{run_id}/metrics")
    def run_metrics(run_id: str, db: DB, method: str | None = None) -> list[dict[str, Any]]:
        _get_run(db, run_id)
        q = select(MetricRow).where(MetricRow.run_id == run_id)
        if method:
            q = q.where(MetricRow.method == method)
        return [
            {
                "method": m.method,
                "setting": m.setting,
                "key": m.key,
                "value": m.value,
                "ci95": m.ci95,
                "std": m.std,
                "n": m.n,
            }
            for m in db.scalars(q)
        ]

    @app.get("/runs/{run_id}/history")
    def learning_history(
        run_id: str, db: DB, method: str, seed: int | None = None
    ) -> list[dict[str, Any]]:
        _get_run(db, run_id)
        q = select(StageRow).where(StageRow.run_id == run_id, StageRow.method == method)
        if seed is not None:
            q = q.where(StageRow.seed == seed)
        rows = db.scalars(q.order_by(StageRow.seed, StageRow.stage)).all()
        if not rows:
            raise HTTPException(404, "no learning history for this run/method")
        return [
            {
                "seed": s.seed,
                "stage": s.stage,
                "strategy": s.strategy,
                "task_accuracies": s.task_accuracies,
                "adapt_seconds": s.adapt_seconds,
            }
            for s in rows
        ]

    @app.get("/runs/{run_id}/forgetting")
    def forgetting(run_id: str, db: DB) -> dict[str, dict[str, float]]:
        run = _get_run(db, run_id)
        if run.kind != "continual":
            raise HTTPException(400, "forgetting is defined for continual runs only")
        keys = ("forgetting", "bwt", "final_acc", "avg_incremental_acc", "fwt_probe")
        out: dict[str, dict[str, float]] = {}
        for m in db.scalars(
            select(MetricRow).where(MetricRow.run_id == run_id, MetricRow.key.in_(keys))
        ):
            out.setdefault(m.method, {})[m.key] = m.value
        return out

    @app.get("/compare")
    def compare(
        db: DB, key: str = "acc", setting: str | None = None, kind: str | None = None
    ) -> list[dict[str, Any]]:
        q = select(MetricRow, RunRow.kind).join(RunRow).where(MetricRow.key == key)
        if setting:
            q = q.where(MetricRow.setting == setting)
        if kind:
            q = q.where(RunRow.kind == kind)
        rows = db.execute(q.order_by(MetricRow.value.desc())).all()
        return [
            {
                "run_id": m.run_id,
                "kind": k,
                "method": m.method,
                "setting": m.setting,
                "value": m.value,
                "ci95": m.ci95,
            }
            for m, k in rows
        ]

    # ------------------------------------------------------------------ model versions
    @app.get("/models")
    def list_models(db: DB) -> list[dict[str, Any]]:
        rows = db.scalars(
            select(ModelVersionRow).order_by(ModelVersionRow.name, ModelVersionRow.version)
        )
        return [
            {
                "name": r.name,
                "version": r.version,
                "run_id": r.run_id,
                "checkpoint_id": r.checkpoint_id,
                "description": r.description,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ]

    @app.post("/models", status_code=201, dependencies=[Depends(require_key)])
    def register_model(req: ModelRequest, db: DB) -> dict[str, Any]:
        root = artifacts_dir().resolve()
        target = (root / req.checkpoint_id).resolve()
        if root not in target.parents or not target.is_file():
            raise HTTPException(422, "checkpoint_id must name an existing file in artifacts/")
        _get_run(db, req.run_id)
        latest = (
            db.scalar(
                select(func.max(ModelVersionRow.version)).where(ModelVersionRow.name == req.name)
            )
            or 0
        )
        row = ModelVersionRow(
            name=req.name,
            version=latest + 1,
            run_id=req.run_id,
            checkpoint_id=target.relative_to(root).as_posix(),
            description=req.description,
        )
        db.add(row)
        db.flush()
        return {"name": row.name, "version": row.version}

    @app.get("/models/{name}/{version}")
    def get_model(name: str, version: int, db: DB) -> dict[str, Any]:
        row = db.scalar(
            select(ModelVersionRow).where(
                ModelVersionRow.name == name, ModelVersionRow.version == version
            )
        )
        if row is None:
            raise HTTPException(404, "model version not found")
        metrics = (
            []
            if row.run_id is None
            else [
                {"method": m.method, "setting": m.setting, "key": m.key, "value": m.value}
                for m in db.scalars(select(MetricRow).where(MetricRow.run_id == row.run_id))
            ]
        )
        return {
            "name": row.name,
            "version": row.version,
            "run_id": row.run_id,
            "checkpoint_id": row.checkpoint_id,
            "description": row.description,
            "run_metrics": metrics,
        }

    return app
