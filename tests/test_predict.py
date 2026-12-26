"""Prediction API and inference core (CPU, fixed random-init ResNet-18: no downloads)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from fscl.experiments.calibrate import ece, fit_temperature
from fscl.inference import InputError, decode_upload, reset_engine, validate_labels


def png(color: tuple[int, int, int], size: int = 64, seed: int = 0, fmt: str = "PNG") -> bytes:
    rng = np.random.default_rng(seed)
    arr = np.clip(np.array(color) + rng.normal(0, 8, (size, size, 3)), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


RED, BLUE, GREEN = (220, 30, 30), (30, 30, 220), (30, 200, 30)


@pytest.fixture
def api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("FSCL_PREDICT_BACKBONE", "resnet18_random")
    monkeypatch.setenv("FSCL_DEVICE", "cpu")
    monkeypatch.setenv("FSCL_CALIBRATION", str(tmp_path / "no_calibration.json"))
    monkeypatch.setenv("FSCL_CONFIGS_DIR", str(tmp_path / "configs"))
    reset_engine()
    from fscl.api.app import create_app

    yield TestClient(create_app())
    reset_engine()


def _support() -> tuple[list[tuple[str, tuple[str, bytes, str]]], dict[str, list[str]]]:
    files, labels = [], []
    for cls, color in (("red", RED), ("blue", BLUE), ("green", GREEN)):
        for k in range(2):
            files.append(("files", (f"{cls}{k}.png", png(color, seed=k), "image/png")))
            labels.append(cls)
    return files, {"labels": labels, "name": "colours"}


def _model(api: TestClient) -> dict[str, Any]:
    files, data = _support()
    r = api.post("/prototype-models", files=files, data=data)
    assert r.status_code == 201, r.text
    return r.json()


def test_build_model_and_predict_schema(api: TestClient):
    m = _model(api)
    assert len(m["model_id"]) == 16 and m["classes"] == ["blue", "green", "red"]
    assert m["support_counts"] == {"blue": 2, "green": 2, "red": 2}
    r = api.post(
        "/predict",
        files={"file": ("q.png", png(RED, seed=9), "image/png")},
        data={"model_id": m["model_id"]},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == {
        "model_id",
        "backbone",
        "device",
        "predictions",
        "calibration",
        "timing_ms",
    }
    assert body["device"] == "cpu" and body["backbone"] == "resnet18_random"
    (pred,) = body["predictions"]
    assert pred["predicted_class"] == "red"
    assert pred["scores"][0]["class"] == "red"
    sims = [s["cosine_similarity"] for s in pred["scores"]]
    assert sims == sorted(sims, reverse=True) and all(-1.0 <= v <= 1.0 for v in sims)
    # uncalibrated server: raw cosine is never presented as a probability
    assert all(s["probability"] is None for s in pred["scores"])
    assert body["calibration"]["calibrated"] is False
    assert body["timing_ms"]["total"] >= body["timing_ms"]["inference"] > 0
    assert api.get(f"/prototype-models/{m['model_id']}").json()["name"] == "colours"
    assert [x["model_id"] for x in api.get("/prototype-models").json()] == [m["model_id"]]


def test_support_set_is_validated_before_any_image_is_decoded(
    api: TestClient, monkeypatch: pytest.MonkeyPatch
):
    """Regression: every upload was decoded before a bad label count was rejected."""
    import fscl.api.predict as predict

    decoded: list[int] = []
    monkeypatch.setattr(predict, "decode_upload", lambda *a, **k: decoded.append(1))
    files, _ = _support()
    r = api.post("/prototype-models", files=files, data={"labels": ["red"]})
    assert r.status_code == 422
    assert decoded == []


def test_model_persists_across_server_restarts(api: TestClient):
    m = _model(api)
    reset_engine()  # a new process: the engine cache is empty, the file remains
    r = api.post(
        "/predict",
        files={"file": ("q.png", png(BLUE, seed=5), "image/png")},
        data={"model_id": m["model_id"]},
    )
    assert r.status_code == 200 and r.json()["predictions"][0]["predicted_class"] == "blue"


def test_episodic_prediction_with_several_queries(api: TestClient):
    files, data = _support()
    req = [("support_files", f[1]) for f in files] + [
        ("query_files", ("a.jpg", png(GREEN, seed=7, fmt="JPEG"), "image/jpeg")),
        ("query_files", ("b.png", png(RED, seed=8), "image/png")),
    ]
    r = api.post("/predict/episodic", files=req, data={"support_labels": data["labels"]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model_id"] is None
    assert [p["predicted_class"] for p in body["predictions"]] == ["green", "red"]


def test_calibrated_probabilities(api: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cal = tmp_path / "cal.json"
    cal.write_text(
        json.dumps(
            {
                "temperature": 0.05,
                "n_way": 3,
                "k_shots": [2],
                "ece_before": 0.3,
                "ece_after": 0.02,
                "fitted_on": "test",
            }
        )
    )
    monkeypatch.setenv("FSCL_CALIBRATION", str(cal))
    reset_engine()
    m = _model(api)
    r = api.post(
        "/predict",
        files={"file": ("q.png", png(RED, seed=3), "image/png")},
        data={"model_id": m["model_id"]},
    )
    body = r.json()
    probs = [s["probability"] for s in body["predictions"][0]["scores"]]
    assert abs(sum(probs) - 1.0) < 1e-4 and probs == sorted(probs, reverse=True)
    assert body["calibration"]["calibrated"] is True
    assert body["calibration"]["matches_fitted_episode_size"] is True


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        (b"", 400),  # empty
        (b"this is not an image" * 10, 415),  # wrong format
        (png(RED)[:120], 400),  # truncated / corrupt PNG
        (png(RED, size=8), 400),  # below the minimum side length
    ],
)
def test_invalid_uploads_rejected(api: TestClient, payload: bytes, status: int):
    m = _model(api)
    r = api.post(
        "/predict",
        files={"file": ("q.png", payload, "image/png")},
        data={"model_id": m["model_id"]},
    )
    assert r.status_code == status, r.text


def test_disallowed_format_rejected(api: TestClient):
    buf = io.BytesIO()
    Image.new("RGB", (32, 32)).save(buf, format="GIF")
    m = _model(api)
    r = api.post(
        "/predict",
        files={"file": ("q.gif", buf.getvalue(), "image/gif")},
        data={"model_id": m["model_id"]},
    )
    assert r.status_code == 415


def test_oversized_upload_rejected(api: TestClient, monkeypatch: pytest.MonkeyPatch):
    m = _model(api)
    monkeypatch.setenv("FSCL_MAX_UPLOAD_BYTES", "1000")
    r = api.post(
        "/predict",
        files={"file": ("q.png", png(RED, size=128), "image/png")},
        data={"model_id": m["model_id"]},
    )
    assert r.status_code == 413


def test_missing_and_malformed_model_ids(api: TestClient):
    q = {"file": ("q.png", png(RED), "image/png")}
    assert api.post("/predict", files=q, data={"model_id": "0" * 16}).status_code == 404
    assert api.post("/predict", files=q, data={"model_id": "../../etc"}).status_code == 422
    assert api.get("/prototype-models/" + "f" * 16).status_code == 404


@pytest.mark.parametrize(
    "labels",
    [
        ["red"] * 6,  # one class
        ["red", "blue"],  # count mismatch
        ["red", "blue", "green", "red", "blue", "bad<label>"],  # illegal characters
    ],
)
def test_invalid_support_sets_rejected(api: TestClient, labels: list[str]):
    files, _ = _support()
    r = api.post("/prototype-models", files=files, data={"labels": labels})
    assert r.status_code == 422, r.text


def test_prediction_endpoints_require_key_when_configured(
    api: TestClient, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("FSCL_API_KEY", "s3cret")
    files, data = _support()
    assert api.post("/prototype-models", files=files, data=data).status_code == 401
    r = api.post("/prototype-models", files=files, data=data, headers={"X-API-Key": "s3cret"})
    assert r.status_code == 201
    assert api.get("/predict/info").status_code == 200  # reads stay open


def test_info_reports_device_and_limits(api: TestClient):
    info = api.get("/predict/info").json()
    assert info["device"] == "cpu" and info["loaded"] is False  # lazy: health stays cheap
    assert "PNG" in info["limits"]["formats"]


def test_decode_matches_training_preprocessing(tmp_path: Path):
    from fscl.data.images import _decode

    data = png(RED, size=50)
    (tmp_path / "x.png").write_bytes(data)
    assert np.array_equal(decode_upload(data, 224), _decode(tmp_path / "x.png", 224))


def test_validate_labels_and_input_error_status():
    assert validate_labels(["b", "a", "a"], 3) == ["a", "b"]
    with pytest.raises(InputError) as e:
        validate_labels(["a"], 2)
    assert e.value.status == 422


def test_temperature_fit_reduces_ece_on_overconfident_logits():
    g = torch.Generator().manual_seed(0)
    y = torch.randint(0, 5, (2000,), generator=g)
    logits = torch.randn(2000, 5, generator=g)
    logits[torch.arange(2000), y] += 1.0
    logits *= 6  # badly over-confident
    t = fit_temperature(logits, y)
    assert t > 1.5
    assert ece(torch.softmax(logits / t, 1), y) < ece(torch.softmax(logits, 1), y)
