"""Experiment job worker (``fscl worker``): runs jobs that the API only queues.

Protocol (all state lives in the ``jobs`` table, so the API and any number of workers can
be separate processes or containers):

* **Queue.** ``POST /experiments`` inserts a ``queued`` row holding the single active slot
  (``jobs.active = 1``, unique; ENGINEERING_DECISIONS D20). The API never runs jobs itself.
* **Claim.** A worker claims the oldest queued job with a conditional update
  (``... SET status='running' WHERE id=:id AND status='queued'``); only the worker whose
  update changes a row owns the job, so two workers can never run the same job.
* **Heartbeat.** While running, a thread updates ``heartbeat_at`` every
  ``FSCL_WORKER_HEARTBEAT`` seconds (default 15).
* **Reaping.** A running job whose heartbeat is older than ``FSCL_WORKER_STALE`` seconds
  (default 120) belongs to a worker that died; any worker (and the API on startup) marks it
  ``failed`` with ``worker lost`` and frees the slot. Restarting the API no longer touches
  queued or healthily running jobs.
"""

from __future__ import annotations

import logging
import os
import socket
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import select, update

from fscl.db.models import JobRow
from fscl.db.session import ingest_record, init_db, session_scope
from fscl.tracking import record_as_json

log = logging.getLogger(__name__)


def configs_dir() -> Path:
    return Path(os.environ.get("FSCL_CONFIGS_DIR", "configs"))


# Config kinds that ``run_config`` can execute as a job. Tuning is run with ``fscl run``.
JOB_KINDS = frozenset({"fewshot", "continual", "ssl"})


def heartbeat_seconds() -> float:
    return float(os.environ.get("FSCL_WORKER_HEARTBEAT", "15"))


def stale_seconds() -> float:
    return float(os.environ.get("FSCL_WORKER_STALE", "120"))


def _now() -> datetime:
    return datetime.now(UTC)


def _aware(ts: datetime | None) -> datetime | None:
    """SQLite returns naive datetimes; treat them as UTC."""
    if ts is None or ts.tzinfo is not None:
        return ts
    return ts.replace(tzinfo=UTC)


def new_worker_id() -> str:
    return f"{socket.gethostname()[:40]}-{os.getpid()}-{uuid.uuid4().hex[:6]}"


def reap_stale_jobs(now: datetime | None = None) -> int:
    """Fail running jobs whose worker stopped sending heartbeats; return how many."""
    now = now or _now()
    limit = now - timedelta(seconds=stale_seconds())
    with session_scope() as s:
        running = s.scalars(select(JobRow).where(JobRow.status == "running")).all()
        n = 0
        for job in running:
            beat = _aware(job.heartbeat_at)
            if beat is None or beat < limit:
                job.status, job.active = "failed", None
                since = beat.isoformat() if beat else "start"
                job.error = f"worker lost: no heartbeat since {since}"
                n += 1
        return n


def claim_next(worker_id: str) -> tuple[int, str] | None:
    """Atomically take the oldest queued job; ``None`` if there is none (or we lost a race)."""
    with session_scope() as s:
        job = s.scalars(
            select(JobRow).where(JobRow.status == "queued").order_by(JobRow.id).limit(1)
        ).first()
        if job is None:
            return None
        job_id, name = job.id, job.config_name
        res = s.execute(
            update(JobRow)
            .where(JobRow.id == job_id, JobRow.status == "queued")
            .values(status="running", worker_id=worker_id, heartbeat_at=_now())
        )
        if res.rowcount != 1:  # type: ignore[attr-defined]
            return None
    return job_id, name


def _beat(job_id: int, stop: threading.Event) -> None:
    while not stop.wait(heartbeat_seconds()):
        try:
            with session_scope() as s:
                s.execute(
                    update(JobRow)
                    .where(JobRow.id == job_id, JobRow.status == "running")
                    .values(heartbeat_at=_now())
                )
        except Exception:  # a missed beat is not fatal; staleness needs several
            log.exception("heartbeat for job %s failed", job_id)


def run_config(path: Path) -> Any:
    """Run one experiment config and return its run record."""
    from fscl.config import ContinualConfig, FewShotConfig, SSLConfig, load_config

    cfg = load_config(path)
    if isinstance(cfg, FewShotConfig):
        from fscl.experiments.fewshot import run_fewshot

        return run_fewshot(cfg)
    if isinstance(cfg, ContinualConfig):
        from fscl.experiments.continual import run_continual

        return run_continual(cfg)
    if isinstance(cfg, SSLConfig):
        from fscl.experiments.ssl import run_ssl

        return run_ssl(cfg)
    raise ValueError(f"{path}: config kind {cfg.kind!r} cannot run as a job")


def execute(job_id: int, config_name: str) -> str:
    """Run a claimed job with heartbeats; record the outcome. Returns the final status."""
    stop = threading.Event()
    beat = threading.Thread(target=_beat, args=(job_id, stop), daemon=True)
    beat.start()
    try:
        rec = run_config(configs_dir() / f"{config_name}.yaml")
        with session_scope() as s:
            ingest_record(s, record_as_json(rec))
            job = s.get(JobRow, job_id)
            assert job is not None
            job.status, job.run_id, job.active = "finished", rec.run_id, None
        return "finished"
    except Exception as exc:  # every failure is reported through the job row
        log.exception("job %s failed", job_id)
        with session_scope() as s:
            job = s.get(JobRow, job_id)
            assert job is not None
            job.status, job.error, job.active = "failed", repr(exc)[:2000], None
        return "failed"
    finally:
        stop.set()
        beat.join(timeout=5)


def run_once(worker_id: str | None = None) -> int | None:
    """Reap stale jobs, then claim and run one job. Returns its id, or None if idle."""
    reap_stale_jobs()
    claimed = claim_next(worker_id or new_worker_id())
    if claimed is None:
        return None
    job_id, name = claimed
    log.info("job %s (%s) started", job_id, name)
    status = execute(job_id, name)
    log.info("job %s %s", job_id, status)
    return job_id


def run_forever(poll_seconds: float = 2.0, stop: threading.Event | None = None) -> None:
    init_db()
    worker_id = new_worker_id()
    log.info("worker %s polling every %.1fs", worker_id, poll_seconds)
    stop = stop or threading.Event()
    while not stop.is_set():
        if run_once(worker_id) is None:
            stop.wait(poll_seconds)


def start_embedded_worker() -> threading.Thread:
    """Worker thread inside the API process (``FSCL_EMBEDDED_WORKER=1``; single-host dev)."""
    t = threading.Thread(target=run_forever, name="fscl-embedded-worker", daemon=True)
    t.start()
    return t


def wait_for(job_id: int, timeout: float = 60.0) -> str:
    """Poll a job until it leaves queued/running (tests, scripts)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with session_scope() as s:
            job = s.get(JobRow, job_id)
            if job is not None and job.status not in ("queued", "running"):
                return job.status
        time.sleep(0.1)
    raise TimeoutError(f"job {job_id} still active after {timeout}s")
