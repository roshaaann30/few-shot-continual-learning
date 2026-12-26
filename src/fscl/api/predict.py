"""Prediction endpoints: prototype models built from uploaded support images, and inference.

* ``POST /prototype-models``  support images + labels -> a stored prototype model (id).
* ``POST /predict``           one query image + ``model_id`` -> prediction.
* ``POST /predict/episodic``  support images + labels + query images in one request.
* ``GET  /predict/info``      backbone, device, calibration and upload limits.

Every POST requires ``X-API-Key`` when ``FSCL_API_KEY`` is set. Uploads are validated
(:func:`fscl.inference.decode_upload`) before any model work: 400 empty/corrupt/bad
dimensions, 413 too large, 415 not an allowed image type, 422 invalid support set,
404 unknown model, 503 if the backbone cannot be loaded.
"""

from __future__ import annotations

import logging
import time
from typing import Annotated, Any

import numpy as np
import torch
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from fscl.inference import (
    ALLOWED_FORMATS,
    InferenceEngine,
    InputError,
    decode_upload,
    get_engine,
    max_upload_bytes,
    validate_labels,
)

log = logging.getLogger(__name__)
MAX_QUERIES = 64


class ClassScore(BaseModel):
    class_: str = Field(..., alias="class")
    cosine_similarity: float = Field(..., description="raw cosine to the class prototype")
    probability: float | None = Field(
        None, description="softmax(cosine / T); null when the server has no calibration"
    )


class Prediction(BaseModel):
    predicted_class: str
    scores: list[ClassScore]


class PredictResponse(BaseModel):
    model_id: str | None
    backbone: str
    device: str
    predictions: list[Prediction]
    calibration: dict[str, Any]
    timing_ms: dict[str, float]


def _engine() -> InferenceEngine:
    return get_engine()


Engine = Annotated[InferenceEngine, Depends(_engine)]


def _read(upload: UploadFile) -> bytes:
    data = upload.file.read(max_upload_bytes() + 1)
    if len(data) > max_upload_bytes():
        raise InputError(f"{upload.filename}: larger than {max_upload_bytes()} bytes", 413)
    return data


def _decode_all(engine: InferenceEngine, files: list[UploadFile]) -> list[np.ndarray]:
    return [
        decode_upload(_read(f), engine.resolution, f.filename or f"file{i}")
        for i, f in enumerate(files)
    ]


def _http(exc: Exception) -> HTTPException:
    if isinstance(exc, InputError):
        return HTTPException(exc.status, str(exc))
    log.exception("inference failed")
    return HTTPException(503, f"inference backend unavailable: {type(exc).__name__}")


def build_router(require_key: Any) -> APIRouter:
    router = APIRouter()
    auth = [Depends(require_key)]

    @router.get("/predict/info")
    def info(engine: Engine) -> dict[str, Any]:
        return {
            "backbone": engine.backbone_name,
            "device": str(engine.device),
            "loaded": engine.loaded,
            "resolution": engine.resolution,
            "preprocessing": "RGB, whole-image bilinear resize, ImageNet normalisation",
            "calibration": engine.calibration_info(
                engine.calibration.n_way if engine.calibration else 0,
                engine.calibration.k_shots if engine.calibration else [],
            ),
            "limits": {
                "max_upload_bytes": max_upload_bytes(),
                "formats": sorted(ALLOWED_FORMATS),
                "max_queries": MAX_QUERIES,
            },
        }

    @router.post("/prototype-models", status_code=201, dependencies=auth)
    def create_model(
        engine: Engine,
        files: Annotated[list[UploadFile], File(description="support images")],
        labels: Annotated[list[str], Form(description="one label per support image")],
        name: Annotated[str, Form(max_length=64)] = "unnamed",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            validate_labels(labels, len(files))  # cheap checks before any decoding
            images = _decode_all(engine, files)
            model = engine.build_model(name, images, labels)
        except Exception as exc:
            raise _http(exc) from exc
        return {**model.describe(), "build_ms": 1000 * (time.perf_counter() - t0)}

    @router.get("/prototype-models")
    def list_models(engine: Engine) -> list[dict[str, Any]]:
        return engine.list_models()

    @router.get("/prototype-models/{model_id}")
    def get_model(model_id: str, engine: Engine) -> dict[str, Any]:
        try:
            return engine.get_model(model_id).describe()
        except Exception as exc:
            raise _http(exc) from exc

    @router.post("/predict", response_model=PredictResponse, dependencies=auth)
    def predict(
        engine: Engine,
        file: Annotated[UploadFile, File(description="query image")],
        model_id: Annotated[str, Form()],
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            model = engine.get_model(model_id)
            images = _decode_all(engine, [file])
            t1 = time.perf_counter()
            q = engine.embed(images)
            preds = engine.score(q, model.prototypes, model.classes)
        except Exception as exc:
            raise _http(exc) from exc
        t2 = time.perf_counter()
        shots = sorted(set(model.support_counts.values()))
        return {
            "model_id": model.model_id,
            "backbone": engine.backbone_name,
            "device": str(engine.device),
            "predictions": preds,
            "calibration": engine.calibration_info(len(model.classes), shots),
            "timing_ms": _timing(t0, t1, t2),
        }

    @router.post("/predict/episodic", response_model=PredictResponse, dependencies=auth)
    def predict_episodic(
        engine: Engine,
        support_files: Annotated[list[UploadFile], File()],
        support_labels: Annotated[list[str], Form()],
        query_files: Annotated[list[UploadFile], File()],
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            if len(query_files) > MAX_QUERIES:
                raise InputError(f"at most {MAX_QUERIES} query images", 422)
            classes = validate_labels(support_labels, len(support_files))
            s_imgs = _decode_all(engine, support_files)
            q_imgs = _decode_all(engine, query_files)
            t1 = time.perf_counter()
            emb = engine.embed(s_imgs + q_imgs)
            s, q = emb[: len(s_imgs)], emb[len(s_imgs) :]
            y = torch.tensor([classes.index(lab) for lab in support_labels])
            protos = torch.nn.functional.normalize(
                torch.stack([s[y == c].mean(0) for c in range(len(classes))]), dim=1
            )
            preds = engine.score(q, protos, classes)
        except Exception as exc:
            raise _http(exc) from exc
        t2 = time.perf_counter()
        shots = sorted({support_labels.count(c) for c in classes})
        return {
            "model_id": None,
            "backbone": engine.backbone_name,
            "device": str(engine.device),
            "predictions": preds,
            "calibration": engine.calibration_info(len(classes), shots),
            "timing_ms": _timing(t0, t1, t2),
        }

    return router


def _timing(t0: float, t1: float, t2: float) -> dict[str, float]:
    return {
        "decode": round(1000 * (t1 - t0), 3),
        "inference": round(1000 * (t2 - t1), 3),
        "total": round(1000 * (t2 - t0), 3),
    }
