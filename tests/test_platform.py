"""Config validation, checkpoints, tracking, database ingestion and API endpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from pydantic import ValidationError

from fscl.config import ContinualConfig, FewShotConfig, load_config
from fscl.experiments.common import CheckpointError, load_checkpoint, save_checkpoint
from fscl.tracking import RunRecord, Tracker, load_records
from tests.conftest import TinyTop, write_image_tree

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------- config
def test_all_shipped_configs_validate():
    paths = sorted((REPO / "configs").glob("*.yaml"))
    assert paths
    for p in paths:
        load_config(p)


def test_config_rejects_invalid_values(tmp_path: Path):
    with pytest.raises(ValidationError):
        FewShotConfig(name="x", backbones=["resnet50"], methods=["protonet_frozen"])
    with pytest.raises(ValidationError):
        FewShotConfig(name="x", backbones=["resnet18_imagenet"], methods=["magic"])
    with pytest.raises(ValidationError):
        FewShotConfig(name="x", backbones=["resnet18_imagenet"], methods=["maml"], n_way=[1])
    with pytest.raises(ValidationError, match="extra"):
        FewShotConfig(name="x", backbones=["resnet18_imagenet"], methods=["maml"], typo=1)
    with pytest.raises(ValidationError, match="tunable"):
        ContinualConfig(name="x", backbone="vits16_dino")
    with pytest.raises(ValidationError, match="neu_cls"):
        ContinualConfig(name="x", protocol="neu_cil")
    bad = tmp_path / "bad.yaml"
    bad.write_text("kind: nonsense\nname: x\n")
    with pytest.raises(ValueError, match="unknown kind"):
        load_config(bad)
    bad.write_text("- a list\n")
    with pytest.raises(ValueError, match="mapping"):
        load_config(bad)


# ---------------------------------------------------------------------- checkpoints
def test_checkpoint_roundtrip_and_failures(tmp_path: Path):
    a, b = TinyTop(), TinyTop()
    path = save_checkpoint(tmp_path / "ck" / "m.pt", a, {"seed": 3})
    meta = load_checkpoint(path, b)
    assert meta == {"seed": 3}
    assert all(
        torch.equal(x, y)
        for x, y in zip(a.state_dict().values(), b.state_dict().values(), strict=True)
    )
    with pytest.raises(CheckpointError, match="not found"):
        load_checkpoint(tmp_path / "missing.pt", b)
    with pytest.raises(CheckpointError, match="does not match"):
        load_checkpoint(path, TinyTop(dim_in=5))
    torch.save({"format": 999, "state_dict": {}}, tmp_path / "old.pt")
    with pytest.raises(CheckpointError, match="incompatible"):
        load_checkpoint(tmp_path / "old.pt", b)
    assert not list((tmp_path / "ck").glob("*.tmp"))  # atomic write leaves no temp file


# ---------------------------------------------------------------------- tracking
def _record(kind: str = "continual") -> RunRecord:
    rec = RunRecord(
        kind=kind,
        name="unit",
        config={"a": 1},
        dataset="mvtec_ad",
        dataset_fingerprint="fp",
        split_ids=["s"],
        seeds=[0, 1],
    )
    R = np.array([[0.9, np.nan], [0.7, 0.8]])
    rec.metrics = {
        "replay": {
            "final_acc": {"mean": 0.75, "ci95": 0.1, "std": 0.05, "n": 2},
            "forgetting": {"mean": 0.2, "ci95": None, "std": 0.0, "n": 2},
        },
        "_paired_tests": {},
    }
    rec.details = {
        "per_seed": {
            "0": {
                "replay": {"R": R, "strategies": ["replay", "replay"], "adapt_seconds": [0.1, 0.2]}
            }
        }
    }
    return rec


def test_tracker_writes_record_and_marks_failures():
    with Tracker(_record(), use_mlflow=False) as t:
        t.log_metrics({"x": 1.0})
    recs = load_records("continual")
    assert len(recs) == 1 and recs[0]["status"] == "finished"
    assert recs[0]["details"]["per_seed"]["0"]["replay"]["R"][0][1] is None  # NaN -> null
    assert recs[0]["environment"]["torch"] == torch.__version__
    with pytest.raises(RuntimeError), Tracker(_record("fewshot"), use_mlflow=False):
        raise RuntimeError("boom")
    failed = load_records("fewshot")
    assert failed[0]["status"] == "failed" and "boom" in failed[0]["details"]["error"]


# ---------------------------------------------------------------------- database + API
@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from fscl.api.app import create_app

    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    (cfg_dir / "tiny_continual.yaml").write_text(
        "kind: continual\nname: tiny\ndataset: mvtec_ad\nseeds: [0]\n"
    )
    monkeypatch.setenv("FSCL_CONFIGS_DIR", str(cfg_dir))
    with Tracker(_record(), use_mlflow=False):
        pass
    from fscl.db.session import ingest_results, init_db

    init_db()
    assert ingest_results() == 1
    assert ingest_results() == 1  # idempotent
    return TestClient(create_app())


def test_api_runs_metrics_history_forgetting(client: TestClient):
    assert client.get("/health").json()["status"] == "ok"
    runs = client.get("/runs").json()
    assert len(runs) == 1
    rid = runs[0]["run_id"]
    assert client.get(f"/runs/{rid}").json()["seeds"] == [0, 1]
    metrics = client.get(f"/runs/{rid}/metrics").json()
    assert {(m["method"], m["key"]) for m in metrics} == {
        ("replay", "final_acc"),
        ("replay", "forgetting"),
    }
    hist = client.get(f"/runs/{rid}/history", params={"method": "replay"}).json()
    assert [h["stage"] for h in hist] == [0, 1]
    assert hist[0]["task_accuracies"] == [0.9]
    assert client.get(f"/runs/{rid}/forgetting").json()["replay"]["forgetting"] == 0.2
    cmp_ = client.get("/compare", params={"key": "final_acc"}).json()
    assert cmp_[0]["method"] == "replay"
    assert client.get("/runs/nope").status_code == 404
    assert client.get(f"/runs/{rid}/history", params={"method": "ewc"}).status_code == 404


def test_api_rejects_paths_and_unknown_configs(client: TestClient):
    assert client.post("/experiments", json={"config": "../../etc/passwd"}).status_code == 422
    assert client.post("/experiments", json={"config": "missing"}).status_code == 404
    assert client.post("/datasets/../x/register").status_code == 404
    assert client.post("/datasets/imagenet/register").status_code == 404
    assert "tiny_continual" in client.get("/experiments/configs").json()


def test_api_dataset_registration(client: TestClient, tmp_path: Path):
    assert client.post("/datasets/neu_cls/register").status_code == 409  # not downloaded
    write_image_tree(
        tmp_path / "data" / "raw" / "neu_cls" / "images",
        {"crazing": 3, "patches": 3},
        grouped=False,
    )
    r = client.post("/datasets/neu_cls/register").json()
    assert r["statistics"]["classes"] == 2
    again = client.post("/datasets/neu_cls/register").json()
    assert again["id"] == r["id"]  # same version is not duplicated
    listed = {d["name"]: d for d in client.get("/datasets").json()}
    assert listed["neu_cls"]["registered_fingerprint"] == r["fingerprint"]


def test_api_model_versioning(client: TestClient, tmp_path: Path):
    rid = client.get("/runs").json()[0]["run_id"]
    ck = tmp_path / "artifacts" / "fewshot" / "m.pt"
    ck.parent.mkdir(parents=True)
    ck.write_bytes(b"x")
    body = {"name": "protonet", "run_id": rid, "checkpoint_id": "fewshot/m.pt"}
    assert client.post("/models", json=body).json()["version"] == 1
    assert client.post("/models", json=body).json()["version"] == 2
    escape = {**body, "checkpoint_id": "../../secrets.txt"}
    assert client.post("/models", json=escape).status_code == 422
    model = client.get("/models/protonet/2").json()
    assert model["run_id"] == rid and model["run_metrics"]
    assert client.get("/models/protonet/9").status_code == 404


def test_api_key_enforced_when_configured(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FSCL_API_KEY", "secret")
    assert client.post("/datasets/neu_cls/register").status_code == 401
    ok = client.post("/datasets/neu_cls/register", headers={"X-API-Key": "secret"})
    assert ok.status_code == 409  # authorised; dataset simply not present


def test_job_lifecycle_reports_failure(client: TestClient):
    """A launched job whose dataset is missing must end as 'failed' with the error."""
    import time

    r = client.post("/experiments", json={"config": "tiny_continual"})
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    deadline = time.monotonic() + 120  # generous: the job thread imports torch, slow under load
    while time.monotonic() < deadline:
        status = client.get(f"/jobs/{job_id}").json()
        if status["status"] in ("finished", "failed"):
            break
        time.sleep(0.1)
    assert status["status"] == "failed"
    assert "not found" in status["error"]
    assert json.dumps(status)


def test_second_experiment_rejected_while_one_is_active(client: TestClient):
    """Only one queued/running job at a time: the GPU is a single shared resource."""
    from fscl.db.models import JobRow
    from fscl.db.session import session_scope

    with session_scope() as db:
        db.add(JobRow(config_name="tiny_continual", status="running"))
    r = client.post("/experiments", json={"config": "tiny_continual"})
    assert r.status_code == 409
    assert "queued or running" in r.json()["detail"]


def _hold_jobs(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Replace the job body with one that stays active until released (no GPU work)."""
    import threading

    import fscl.api.app as api

    release = threading.Event()
    monkeypatch.setattr(api, "_run_job", lambda job_id, path: release.wait(30))
    return release


def test_restart_fails_interrupted_jobs_and_unblocks_submissions(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    """Regression: a crash mid-job used to leave it 'running' and block the API forever."""
    from fscl.api.app import create_app
    from fscl.db.models import JobRow
    from fscl.db.session import session_scope

    with session_scope() as db:
        db.add(JobRow(config_name="tiny_continual", status="running", active=1))
        db.add(JobRow(config_name="tiny_continual", status="queued", active=None))
    assert client.post("/experiments", json={"config": "tiny_continual"}).status_code == 409

    restarted = TestClient(create_app())  # a new server process starting up
    for job_id in (1, 2):
        job = restarted.get(f"/jobs/{job_id}").json()
        assert job["status"] == "failed"
        assert job["error"] == "interrupted: server restarted"
    release = _hold_jobs(monkeypatch)
    try:
        assert restarted.post("/experiments", json={"config": "tiny_continual"}).status_code == 202
    finally:
        release.set()


def test_concurrent_submissions_admit_exactly_one(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    """Regression: simultaneous POSTs all passed the 'nothing active' check and all ran."""
    from concurrent.futures import ThreadPoolExecutor

    release = _hold_jobs(monkeypatch)
    try:
        with ThreadPoolExecutor(10) as pool:
            codes = list(
                pool.map(
                    lambda _: (
                        client.post("/experiments", json={"config": "tiny_continual"}).status_code
                    ),
                    range(10),
                )
            )
        assert sorted(codes) == [202] + [409] * 9
    finally:
        release.set()


def test_database_rejects_a_second_active_job(client: TestClient):
    """The guarantee holds below the API: two active rows violate the unique constraint."""
    from sqlalchemy.exc import IntegrityError

    from fscl.db.models import JobRow
    from fscl.db.session import session_scope

    with session_scope() as db:
        db.add(JobRow(config_name="a", status="finished", active=None))
        db.add(JobRow(config_name="b", status="failed", active=None))  # NULLs never collide
        db.add(JobRow(config_name="c", status="running", active=1))
    with pytest.raises(IntegrityError), session_scope() as db:
        db.add(JobRow(config_name="d", status="queued", active=1))


def test_report_orders_mixed_and_within_product_settings():
    from fscl.viz.report import setting_order

    keys = ["wc4w5s", "10w1s", "5w10s", "wc4w1s", "5w1s"]
    assert sorted(keys, key=setting_order) == ["5w1s", "5w10s", "10w1s", "wc4w1s", "wc4w5s"]
    with pytest.raises(ValueError, match="unrecognised"):
        setting_order("5way")


def test_long_path_allows_writes_beyond_max_path(tmp_path: Path) -> None:
    """Deep checkouts on Windows exceed MAX_PATH; writes must still succeed."""
    from fscl.utils import long_path

    deep = tmp_path.joinpath(*(["d" * 40] * 6)) / ("f" * 60 + ".json")
    assert len(str(deep.resolve())) > 260
    long_path(deep.parent).mkdir(parents=True)
    long_path(deep).write_text("ok", encoding="utf-8")
    assert long_path(deep).read_text(encoding="utf-8") == "ok"
    short = tmp_path / "a.json"
    assert long_path(short) == short  # short paths are untouched
