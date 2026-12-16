"""Few-shot inference: image validation, embedding, prototype models and calibrated scores.

Preprocessing is identical to training and evaluation (:func:`fscl.data.images._decode`):
RGB, whole-image bilinear resize to ``resolution`` (no crop), ``uint8``, then the
backbone's own ImageNet normalisation. Embeddings are the backbone's pooled ``top`` output,
L2-normalised; a class prototype is the mean embedding of its support images
(``protonet_frozen``: the cosine nearest-prototype classifier evaluated in the study).

Scores
------
``cosine_similarity`` is the raw similarity to each prototype; it is **not** a probability.
``probability`` is ``softmax(cosine / T)`` with a temperature ``T`` fitted on
*validation-category* episodes (``fscl calibrate``) and is only returned when such a
calibration file exists. Calibration holds for the episode sizes it was fitted on (N-way,
K-shot are recorded); other sizes give probabilities whose calibration is unverified, and
the response says so.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError

from fscl.models.backbones import SplitBackbone, build_backbone
from fscl.utils import artifacts_dir, get_device

log = logging.getLogger(__name__)

ALLOWED_FORMATS = frozenset({"PNG", "JPEG", "BMP", "TIFF", "WEBP"})
MIN_SIDE, MAX_SIDE = 16, 8192
MAX_PIXELS = 40_000_000
LABEL_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-./ ")


class InputError(ValueError):
    """A client error; ``status`` is the HTTP status the API should return."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def max_upload_bytes() -> int:
    return int(os.environ.get("FSCL_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))


def decode_upload(data: bytes, resolution: int, name: str = "image") -> np.ndarray:
    """Validate and decode one uploaded image into ``uint8 [3, res, res]``.

    Raises :class:`InputError` with 400 (empty/corrupt), 413 (too large) or 415 (not an
    allowed image format).
    """
    if not data:
        raise InputError(f"{name}: empty file")
    if len(data) > max_upload_bytes():
        raise InputError(f"{name}: larger than {max_upload_bytes()} bytes", 413)
    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt = probe.format
            w, h = probe.size
            if fmt not in ALLOWED_FORMATS:
                raise InputError(f"{name}: format {fmt} not allowed", 415)
            if not (MIN_SIDE <= w <= MAX_SIDE and MIN_SIDE <= h <= MAX_SIDE) or w * h > MAX_PIXELS:
                raise InputError(f"{name}: dimensions {w}x{h} outside the allowed range")
            probe.verify()  # structural integrity (truncation, bad checksums)
        with Image.open(io.BytesIO(data)) as raw:
            im = raw.convert("RGB").resize((resolution, resolution), Image.Resampling.BILINEAR)
            return np.asarray(im, dtype=np.uint8).transpose(2, 0, 1).copy()
    except InputError:
        raise
    except UnidentifiedImageError as exc:
        raise InputError(f"{name}: not a recognised image", 415) from exc
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InputError(f"{name}: corrupt or unreadable image ({exc})") from exc


def validate_labels(labels: list[str], n_files: int) -> list[str]:
    if len(labels) != n_files:
        raise InputError(f"{n_files} support images but {len(labels)} labels", 422)
    for lab in labels:
        if not lab or len(lab) > 64 or set(lab) - LABEL_CHARS:
            raise InputError(f"invalid label {lab!r} (1-64 chars of [A-Za-z0-9_-./ ])", 422)
    classes = sorted(set(labels))
    if len(classes) < 2:
        raise InputError("support set needs at least 2 classes", 422)
    if len(classes) > 50 or n_files > 500:
        raise InputError("support set too large (max 50 classes, 500 images)", 422)
    return classes


@dataclass
class Calibration:
    temperature: float
    n_way: int
    k_shots: list[int]
    ece_before: float
    ece_after: float
    fitted_on: str

    @classmethod
    def load(cls, path: Path) -> Calibration | None:
        if not path.exists():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(**{k: raw[k] for k in cls.__dataclass_fields__})


@dataclass
class PrototypeModel:
    model_id: str
    name: str
    classes: list[str]
    prototypes: torch.Tensor  # [C, d], L2-normalised, CPU
    support_counts: dict[str, int]
    backbone: str
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def describe(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "name": self.name,
            "classes": self.classes,
            "support_counts": self.support_counts,
            "backbone": self.backbone,
            "created_at": self.created_at,
        }


def prototype_models_dir() -> Path:
    return artifacts_dir() / "prototype_models"


class InferenceEngine:
    """Backbone loaded once and cached; thread-safe embedding; prototype-model storage."""

    def __init__(
        self,
        backbone: str | None = None,
        device: str | None = None,
        resolution: int = 224,
        calibration_path: Path | None = None,
    ) -> None:
        default_bb = os.environ.get("FSCL_PREDICT_BACKBONE", "resnet18_imagenet")
        self.backbone_name = backbone or default_bb
        self.device = get_device(device or os.environ.get("FSCL_DEVICE", "auto"))
        self.resolution = resolution
        cal = calibration_path or Path(
            os.environ.get("FSCL_CALIBRATION", f"results/calibration/{self.backbone_name}.json")
        )
        self.calibration = Calibration.load(cal)
        self._bb: SplitBackbone | None = None
        self._lock = threading.Lock()
        self._models: dict[str, PrototypeModel] = {}

    # ------------------------------------------------------------------ backbone
    def backbone(self) -> SplitBackbone:
        with self._lock:
            if self._bb is None:
                t = time.perf_counter()
                bb = build_backbone(self.backbone_name)
                bb.trunk.to(self.device).eval()
                bb.top.to(self.device).eval()
                self._bb = bb
                log.info(
                    "loaded %s on %s in %.1fs",
                    self.backbone_name,
                    self.device,
                    time.perf_counter() - t,
                )
            return self._bb

    @property
    def loaded(self) -> bool:
        return self._bb is not None

    @torch.no_grad()
    def embed(self, images: list[np.ndarray]) -> torch.Tensor:
        """L2-normalised embeddings ``[n, d]`` on CPU."""
        bb = self.backbone()
        x = torch.from_numpy(np.stack(images)).to(self.device)
        out = []
        with self._lock:  # one forward at a time: the GPU is a shared resource
            for i in range(0, len(x), 32):
                out.append(bb.top(bb.trunk(x[i : i + 32])).float())
        return F.normalize(torch.cat(out), dim=1).cpu()

    # ------------------------------------------------------------------ scoring
    def score(self, q: torch.Tensor, protos: torch.Tensor, classes: list[str]) -> list[dict]:
        """Per-query predictions with raw cosine and (if calibrated) probabilities."""
        cos = q @ protos.T
        probs = (
            torch.softmax(cos / self.calibration.temperature, dim=1)
            if self.calibration is not None
            else None
        )
        out = []
        for i in range(len(q)):
            order = torch.argsort(cos[i], descending=True).tolist()
            out.append(
                {
                    "predicted_class": classes[order[0]],
                    "scores": [
                        {
                            "class": classes[j],
                            "cosine_similarity": round(float(cos[i, j]), 6),
                            "probability": None if probs is None else round(float(probs[i, j]), 6),
                        }
                        for j in order
                    ],
                }
            )
        return out

    def calibration_info(self, n_way: int, shots: list[int]) -> dict[str, Any]:
        c = self.calibration
        if c is None:
            return {
                "calibrated": False,
                "note": "no calibration file; probabilities are omitted",
            }
        in_range = n_way == c.n_way and all(k in c.k_shots for k in shots)
        return {
            "calibrated": True,
            "temperature": c.temperature,
            "fitted_on": c.fitted_on,
            "fitted_n_way": c.n_way,
            "fitted_k_shots": c.k_shots,
            "ece_validation": c.ece_after,
            "matches_fitted_episode_size": in_range,
        }

    # ------------------------------------------------------------------ prototype models
    def build_model(self, name: str, images: list[np.ndarray], labels: list[str]) -> PrototypeModel:
        classes = validate_labels(labels, len(images))
        emb = self.embed(images)
        y = torch.tensor([classes.index(lab) for lab in labels])
        protos = F.normalize(torch.stack([emb[y == c].mean(0) for c in range(len(classes))]), dim=1)
        h = hashlib.sha256(self.backbone_name.encode())
        h.update(protos.numpy().tobytes())
        h.update(json.dumps(classes).encode())
        model = PrototypeModel(
            model_id=h.hexdigest()[:16],
            name=name,
            classes=classes,
            prototypes=protos,
            support_counts={c: int((y == i).sum()) for i, c in enumerate(classes)},
            backbone=self.backbone_name,
        )
        self._save(model)
        return model

    def _path(self, model_id: str) -> Path:
        if not (len(model_id) == 16 and all(ch in "0123456789abcdef" for ch in model_id)):
            raise InputError("model_id must be 16 lowercase hex characters", 422)
        return prototype_models_dir() / f"{model_id}.pt"

    def _save(self, model: PrototypeModel) -> None:
        path = self._path(model.model_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save({**model.describe(), "prototypes": model.prototypes}, tmp)
        tmp.replace(path)
        self._models[model.model_id] = model

    def get_model(self, model_id: str) -> PrototypeModel:
        if model_id in self._models:
            return self._models[model_id]
        path = self._path(model_id)
        if not path.exists():
            raise InputError(f"prototype model {model_id} not found", 404)
        raw = torch.load(path, map_location="cpu", weights_only=True)
        model = PrototypeModel(**raw)
        if model.backbone != self.backbone_name:
            raise InputError(
                f"model {model_id} was built with {model.backbone}, "
                f"server runs {self.backbone_name}",
                409,
            )
        self._models[model_id] = model
        return model

    def list_models(self) -> list[dict[str, Any]]:
        out = []
        for p in sorted(prototype_models_dir().glob("*.pt")):
            try:
                out.append(self.get_model(p.stem).describe())
            except (InputError, RuntimeError, TypeError) as exc:
                log.warning("skipping unreadable prototype model %s: %s", p.name, exc)
        return out


_engine: InferenceEngine | None = None
_engine_lock = threading.Lock()


def get_engine() -> InferenceEngine:
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = InferenceEngine()
        return _engine


def reset_engine() -> None:
    """Forget the cached engine (tests; configuration changes)."""
    global _engine
    with _engine_lock:
        _engine = None
