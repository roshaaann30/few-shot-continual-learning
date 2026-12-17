"""Experiment tracking: a JSON run record (source of truth) mirrored to MLflow.

Every run stores: id, kind, algorithm, dataset + fingerprint, split ids, seed(s), full
config, hyperparameters, metrics, timings, checkpoint paths, software and hardware info and
a UTC timestamp. JSON records live in ``results/runs`` (small, versioned in Git, consumed
by the API and the figure generator). MLflow (local file store, ``./mlruns``) provides the
browsable UI; it is optional at runtime and never the only copy of a result.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fscl.utils import data_dir, environment_info, long_path

log = logging.getLogger(__name__)


def results_dir() -> Path:
    return Path(os.environ.get("FSCL_RESULTS_DIR", "results"))


def mlruns_dir() -> Path:
    """MLflow file store. Outside the repo by default (deep paths break on Windows)."""
    return Path(os.environ.get("FSCL_MLRUNS_DIR", data_dir() / "mlruns"))


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return None


@dataclass
class RunRecord:
    kind: str
    name: str
    config: dict[str, Any]
    dataset: str
    dataset_fingerprint: str
    split_ids: list[str]
    seeds: list[int]
    metrics: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    checkpoints: list[str] = field(default_factory=list)
    environment: dict[str, Any] = field(default_factory=environment_info)
    git_commit: str | None = field(default_factory=_git_commit)
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    finished_at: str | None = None
    status: str = "running"
    run_id: str = ""

    def __post_init__(self) -> None:
        if not self.run_id:
            cfg_hash = hashlib.sha256(
                json.dumps(self.config, sort_keys=True, default=str).encode()
            ).hexdigest()[:8]
            stamp = self.started_at[:19].replace(":", "").replace("-", "")
            self.run_id = f"{self.name}-{stamp}-{cfg_hash[:6]}"


class Tracker:
    def __init__(self, record: RunRecord, use_mlflow: bool = True) -> None:
        self.record = record
        self.use_mlflow = use_mlflow and os.environ.get("FSCL_DISABLE_MLFLOW", "0") != "1"
        self._mlflow: Any = None

    def __enter__(self) -> Tracker:
        if self.use_mlflow:
            try:
                import mlflow

                mlflow.set_tracking_uri(
                    os.environ.get("MLFLOW_TRACKING_URI", mlruns_dir().resolve().as_uri())
                )
                mlflow.set_experiment(f"fscl-{self.record.kind}")
                mlflow.start_run(run_name=self.record.run_id)
                mlflow.log_params(_flatten(self.record.config))
                mlflow.set_tags(
                    {
                        "dataset": self.record.dataset,
                        "dataset_fingerprint": self.record.dataset_fingerprint,
                        "git_commit": self.record.git_commit or "unknown",
                    }
                )
                self._mlflow = mlflow
            except Exception as exc:  # tracking must never break an experiment
                log.warning("MLflow disabled: %s", exc)
                self._mlflow = None
        return self

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        if self._mlflow is not None:
            clean = {
                mlflow_metric_name(k): float(v)
                for k, v in metrics.items()
                if isinstance(v, int | float) and v == v
            }
            try:
                self._mlflow.log_metrics(clean, step=step)
            except Exception as exc:  # tracking must never break an experiment
                log.warning("MLflow metric logging failed (%s); results are unaffected", exc)

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        rec = self.record
        rec.status = "failed" if exc_type else "finished"
        rec.finished_at = datetime.now(UTC).isoformat()
        if exc_type:
            rec.details["error"] = repr(exc)
        path = save_record(rec)
        if self._mlflow is not None:
            try:  # the JSON record above is authoritative; MLflow is a convenience mirror
                self.log_metrics(_flatten(rec.metrics))
                self._mlflow.log_artifact(str(long_path(path)))
            except Exception as err:  # never fail a completed, saved run on the mirror
                log.warning("MLflow mirror of %s failed: %r", rec.run_id, err)
            self._mlflow.end_run(status="FAILED" if exc_type else "FINISHED")
        log.info("run %s %s -> %s", rec.run_id, rec.status, path)


_METRIC_NAME_OK = re.compile(r"[^A-Za-z0-9_\-. /]")


def mlflow_metric_name(name: str) -> str:
    """MLflow accepts only alphanumerics, ``_ - . /`` and spaces in metric names; the
    cross-domain setting keys (``neu_cls:5w1s``) contain ``:``, which becomes ``/``."""
    return _METRIC_NAME_OK.sub("_", name.replace(":", "/"))


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        elif isinstance(v, list | tuple):
            out[key] = json.dumps(v)[:250]
        else:
            out[key] = v
    return out


def record_as_json(rec: RunRecord) -> dict[str, Any]:
    """Plain-JSON view of a record (NumPy arrays -> lists, NaN -> null)."""
    return _sanitize(json.loads(json.dumps(asdict(rec), default=_json_default)))


def _sanitize(o: Any) -> Any:
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return None
    if isinstance(o, dict):
        return {k: _sanitize(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_sanitize(v) for v in o]
    return o


def save_record(rec: RunRecord) -> Path:
    path = results_dir() / "runs" / f"{rec.run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    long_path(path).write_text(json.dumps(record_as_json(rec), indent=1))
    return path


def _json_default(o: Any) -> Any:
    import numpy as np

    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.floating | np.integer):
        return o.item()
    if isinstance(o, Path):
        return o.as_posix()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def load_records(kind: str | None = None) -> list[dict[str, Any]]:
    folder = results_dir() / "runs"
    if not folder.exists():
        return []
    recs = [json.loads(long_path(p).read_text()) for p in sorted(folder.glob("*.json"))]
    return [r for r in recs if kind is None or r["kind"] == kind]
