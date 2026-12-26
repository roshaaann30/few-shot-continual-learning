"""Engine/session management and idempotent ingestion of JSON run records."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import Any

from sqlalchemy import Engine, create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from fscl.db.models import Base, MetricRow, RunRow, StageRow
from fscl.tracking import load_records

log = logging.getLogger(__name__)


def database_url() -> str:
    return os.environ.get("FSCL_DATABASE_URL", "sqlite:///fscl.db")


@lru_cache(maxsize=4)
def _engine(url: str) -> Engine:
    kwargs: dict[str, Any] = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_engine(url, **kwargs)


def engine() -> Engine:
    return _engine(database_url())


def init_db() -> None:
    """Create tables directly (dev/test). Production schemas are managed by Alembic."""
    Base.metadata.create_all(engine())


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional scope: commit on success, roll back on any exception."""
    session = sessionmaker(engine(), expire_on_commit=False)()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _metric_rows(rec: dict[str, Any]) -> list[MetricRow]:
    rows: list[MetricRow] = []
    m = rec.get("metrics", {})
    if rec["kind"] == "fewshot":
        for bb, settings in m.items():
            for setting, methods in settings.items():
                for method, v in methods.items():
                    rows.append(
                        MetricRow(
                            method=method,
                            setting=f"{bb}/{setting}",
                            key="acc",
                            value=v["mean"],
                            ci95=_num(v.get("ci95")),
                            std=_num(v.get("std")),
                            n=v.get("n"),
                        )
                    )
    elif rec["kind"] == "continual":
        for method, keys in m.items():
            if method.startswith("_"):
                continue
            for key, v in keys.items():
                rows.append(
                    MetricRow(
                        method=method,
                        setting="all",
                        key=key,
                        value=v["mean"],
                        ci95=_num(v.get("ci95")),
                        std=_num(v.get("std")),
                        n=v.get("n"),
                    )
                )
    else:
        for key, v in m.items():
            if isinstance(v, int | float):
                rows.append(MetricRow(method=rec["kind"], setting="all", key=key, value=float(v)))
    # Undefined metrics are NaN in memory and null in a JSON record; neither is a value.
    return [r for r in rows if _num(r.value) is not None]


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, int | float) and v == v else None


def _stage_rows(rec: dict[str, Any]) -> list[StageRow]:
    rows: list[StageRow] = []
    if rec["kind"] != "continual":
        return rows
    for seed, methods in rec.get("details", {}).get("per_seed", {}).items():
        for method, res in methods.items():
            for stage, row in enumerate(res["R"]):
                rows.append(
                    StageRow(
                        method=method,
                        seed=int(seed),
                        stage=stage,
                        strategy=res["strategies"][stage],
                        task_accuracies=[x for x in row if x is not None and x == x],
                        adapt_seconds=float(res["adapt_seconds"][stage]),
                    )
                )
    return rows


def ingest_record(session: Session, rec: dict[str, Any]) -> None:
    """Insert or replace one run record (idempotent by ``run_id``)."""
    existing = session.get(RunRow, rec["run_id"])
    if existing is not None:
        session.delete(existing)  # ORM cascade removes its metrics and stages
        session.flush()
    run = RunRow(
        run_id=rec["run_id"],
        kind=rec["kind"],
        name=rec["name"],
        dataset=rec["dataset"],
        dataset_fingerprint=rec["dataset_fingerprint"],
        status=rec["status"],
        started_at=rec["started_at"],
        finished_at=rec.get("finished_at"),
        git_commit=rec.get("git_commit"),
        config=rec["config"],
        environment=rec["environment"],
        seeds=rec["seeds"],
    )
    run.metrics = _metric_rows(rec)
    run.stages = _stage_rows(rec)
    session.add(run)


def ingest_results() -> int:
    records = load_records()
    with session_scope() as s:
        for rec in records:
            ingest_record(s, rec)
    return len(records)


def run_exists(session: Session, run_id: str) -> bool:
    return session.scalar(select(RunRow.run_id).where(RunRow.run_id == run_id)) is not None
