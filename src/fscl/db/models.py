"""Relational schema for experiment metadata (PostgreSQL in deployment, SQLite locally).

Why a database at all: the API answers cross-run queries (compare methods across runs,
learning history per stage, model version lineage) that are awkward over JSON files and
need integrity constraints (one metric value per run/method/setting/key, unique model
versions). Large artefacts (checkpoints, features) stay on disk; the DB stores ids only.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, ClassVar

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    type_annotation_map: ClassVar[dict[Any, Any]] = {dict[str, Any]: JSON, list[Any]: JSON}


class DatasetRow(Base):
    __tablename__ = "datasets"
    __table_args__ = (UniqueConstraint("name", "fingerprint", name="uq_dataset_version"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(64), index=True)
    fingerprint: Mapped[str] = mapped_column(String(32))
    n_images: Mapped[int] = mapped_column(Integer)
    n_classes: Mapped[int] = mapped_column(Integer)
    license: Mapped[str] = mapped_column(String(128))
    statistics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    registered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class RunRow(Base):
    __tablename__ = "runs"
    __table_args__ = (Index("ix_runs_kind_started", "kind", "started_at"),)

    run_id: Mapped[str] = mapped_column(String(160), primary_key=True)
    kind: Mapped[str] = mapped_column(String(32))
    name: Mapped[str] = mapped_column(String(128))
    dataset: Mapped[str] = mapped_column(String(64))
    dataset_fingerprint: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16))
    started_at: Mapped[str] = mapped_column(String(40))
    finished_at: Mapped[str | None] = mapped_column(String(40), nullable=True)
    git_commit: Mapped[str | None] = mapped_column(String(64), nullable=True)
    config: Mapped[dict[str, Any]] = mapped_column(JSON)
    environment: Mapped[dict[str, Any]] = mapped_column(JSON)
    seeds: Mapped[list[Any]] = mapped_column(JSON)

    metrics: Mapped[list[MetricRow]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )
    stages: Mapped[list[StageRow]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )


class MetricRow(Base):
    """One aggregated value: e.g. (fewshot run, method=protonet_meta, setting=
    resnet18_imagenet/5w5s, key=acc) or (continual run, method=replay, setting=all,
    key=forgetting)."""

    __tablename__ = "metrics"
    __table_args__ = (
        UniqueConstraint("run_id", "method", "setting", "key", name="uq_metric"),
        Index("ix_metrics_lookup", "method", "setting", "key"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.run_id", ondelete="CASCADE"))
    method: Mapped[str] = mapped_column(String(64))
    setting: Mapped[str] = mapped_column(String(96))
    key: Mapped[str] = mapped_column(String(64))
    value: Mapped[float] = mapped_column(Float)
    ci95: Mapped[float | None] = mapped_column(Float, nullable=True)
    std: Mapped[float | None] = mapped_column(Float, nullable=True)
    n: Mapped[int | None] = mapped_column(Integer, nullable=True)

    run: Mapped[RunRow] = relationship(back_populates="metrics")


class StageRow(Base):
    """Continual-learning history: accuracies on every seen task after each stage."""

    __tablename__ = "continual_stages"
    __table_args__ = (UniqueConstraint("run_id", "method", "seed", "stage", name="uq_stage"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.run_id", ondelete="CASCADE"), index=True)
    method: Mapped[str] = mapped_column(String(64))
    seed: Mapped[int] = mapped_column(Integer)
    stage: Mapped[int] = mapped_column(Integer)
    strategy: Mapped[str] = mapped_column(String(32))
    task_accuracies: Mapped[list[Any]] = mapped_column(JSON)
    adapt_seconds: Mapped[float] = mapped_column(Float)

    run: Mapped[RunRow] = relationship(back_populates="stages")


class ModelVersionRow(Base):
    __tablename__ = "model_versions"
    __table_args__ = (UniqueConstraint("name", "version", name="uq_model_version"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(64), index=True)
    version: Mapped[int] = mapped_column(Integer)
    run_id: Mapped[str | None] = mapped_column(
        ForeignKey("runs.run_id", ondelete="SET NULL"), nullable=True
    )
    checkpoint_id: Mapped[str] = mapped_column(String(256))  # relative to artifacts dir
    description: Mapped[str] = mapped_column(String(512), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class JobRow(Base):
    __tablename__ = "jobs"
    __table_args__ = (UniqueConstraint("active", name="uq_jobs_active"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    config_name: Mapped[str] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)
    # 1 while queued/running, NULL once finished or failed. The unique constraint admits any
    # number of NULLs but a single 1, so the database itself guarantees at most one active
    # job, even when requests race (ENGINEERING_DECISIONS D20).
    active: Mapped[int | None] = mapped_column(Integer, nullable=True)
    run_id: Mapped[str | None] = mapped_column(String(160), nullable=True)
    error: Mapped[str | None] = mapped_column(String(2000), nullable=True)
    # Set by the worker that claimed the job; heartbeat_at is refreshed while it runs, and a
    # stale heartbeat marks the worker as lost (fscl.worker).
    worker_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, onupdate=_now
    )
