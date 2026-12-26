"""Shared experiment plumbing: dataset + backbone preparation and checkpoint I/O."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from fscl import __version__
from fscl.config import AugmentConfig
from fscl.data.images import load_image_tensor
from fscl.data.registry import Dataset, load_dataset
from fscl.models.backbones import (
    SplitBackbone,
    build_backbone,
    cached_trunk_features,
    cached_view_features,
)
from fscl.utils import artifacts_dir, long_path

log = logging.getLogger(__name__)

CHECKPOINT_FORMAT = 1


@dataclass
class Prepared:
    ds: Dataset
    labels: np.ndarray  # int label per record, index into ``class_names``
    class_names: list[str]
    feats: torch.Tensor  # trunk features per record (CPU, fp16)
    bb: SplitBackbone
    resolution: int = 224

    @property
    def cache_key(self) -> str:
        return f"{self.ds.name}_{self.ds.fingerprint()}_{self.resolution}"


def prepare(dataset: str, backbone: str, resolution: int, device: torch.device) -> Prepared:
    ds = load_dataset(dataset)
    names = ds.classes
    index = {c: i for i, c in enumerate(names)}
    labels = np.array([index[r.label] for r in ds.records], dtype=np.int64)
    images = load_image_tensor(ds, resolution)
    bb = build_backbone(backbone)
    feats = cached_trunk_features(bb, images, f"{ds.name}_{ds.fingerprint()}_{resolution}", device)
    return Prepared(ds, labels, names, feats, bb, resolution)


def prepare_views(p: Prepared, augment: AugmentConfig, device: torch.device) -> torch.Tensor:
    """``[V, N, ...]`` trunk features; ``V = 1`` (the plain features) without augmentation."""
    if augment.policy == "none":
        return p.feats.unsqueeze(0)
    images = load_image_tensor(p.ds, p.resolution)
    return cached_view_features(
        p.bb, images, p.cache_key, device, augment.policy, augment.views, augment.seed
    )


def checkpoint_path(*parts: str) -> Path:
    return artifacts_dir().joinpath(*parts)


def save_checkpoint(path: Path, module: nn.Module, meta: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    final = long_path(path)
    tmp = final.with_suffix(".tmp")
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "fscl_version": __version__,
            "meta": meta,
            "state_dict": module.state_dict(),
        },
        tmp,
    )
    tmp.replace(final)  # atomic: an interrupted save never leaves a truncated checkpoint
    return path


class CheckpointError(RuntimeError):
    pass


def load_checkpoint(path: Path, module: nn.Module) -> dict[str, object]:
    if not path.exists():
        raise CheckpointError(f"checkpoint not found: {path}")
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(blob, dict) or blob.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointError(f"incompatible checkpoint format in {path}")
    try:
        module.load_state_dict(blob["state_dict"])
    except RuntimeError as exc:
        raise CheckpointError(f"checkpoint does not match model: {exc}") from exc
    meta = blob.get("meta", {})
    return meta if isinstance(meta, dict) else {}
