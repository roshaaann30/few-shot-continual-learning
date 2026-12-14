"""Image decoding, caching and augmentation.

Images are decoded once into a ``uint8`` tensor ``[N, 3, S, S]`` (grayscale replicated to
three channels) and cached on disk keyed by the dataset fingerprint and resolution. The
whole image is resized (no cropping) because defects can lie anywhere in the frame.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from fscl.data.registry import Dataset, DatasetError, ImageRecord
from fscl.utils import data_dir

log = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _decode(path: Path, size: int) -> np.ndarray:
    try:
        with Image.open(path) as raw:
            im = raw.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
            return np.asarray(im, dtype=np.uint8).transpose(2, 0, 1).copy()
    except (OSError, ValueError) as exc:
        raise DatasetError(f"cannot decode image {path}: {exc}") from exc


def decode_records(
    root: Path, records: list[ImageRecord] | tuple[ImageRecord, ...], size: int, workers: int = 8
) -> torch.Tensor:
    if not records:
        raise DatasetError("no records to decode")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        arrays = list(pool.map(lambda r: _decode(root / r.rel_path, size), records))
    return torch.from_numpy(np.stack(arrays))


def load_image_tensor(ds: Dataset, size: int, cache: bool = True) -> torch.Tensor:
    """All images of ``ds`` in ``ds.records`` order, as uint8 ``[N, 3, size, size]``."""
    path = data_dir() / "cache" / f"images_{ds.name}_{ds.fingerprint()}_{size}.pt"
    if cache and path.exists():
        return torch.load(path, weights_only=True)
    log.info("decoding %d images of %s at %dpx", len(ds.records), ds.name, size)
    x = decode_records(ds.root, ds.records, size)
    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(x, path)
    return x


class Normalize(nn.Module):
    """uint8 or [0,1] float images -> ImageNet-normalised float tensors."""

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        return (x - self.mean) / self.std


def simclr_augment(x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Batched SimCLR-style augmentation on GPU for float images in [0, 1].

    Random resized crop (scale 0.3-1), horizontal + vertical flips (industrial images have
    no canonical orientation), colour jitter (brightness/contrast/saturation) and random
    grayscale. Implemented with tensor ops so the whole batch is augmented on-device.
    """
    import torch.nn.functional as F

    n, _, h, w = x.shape
    dev = x.device

    def rand(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, device=dev, generator=generator)

    scale = 0.3 + 0.7 * rand(n)
    log_ratio = (rand(n) - 0.5) * 2 * np.log(4 / 3)
    ratio = torch.exp(log_ratio)
    cw = torch.sqrt(scale * ratio).clamp(max=1.0)
    ch = torch.sqrt(scale / ratio).clamp(max=1.0)
    cx = (rand(n) * 2 - 1) * (1 - cw)
    cy = (rand(n) * 2 - 1) * (1 - ch)
    flip_x = torch.where(rand(n) < 0.5, -1.0, 1.0)
    flip_y = torch.where(rand(n) < 0.5, -1.0, 1.0)
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0] = cw * flip_x
    theta[:, 1, 1] = ch * flip_y
    theta[:, 0, 2] = cx
    theta[:, 1, 2] = cy
    grid = F.affine_grid(theta, [n, 3, h, w], align_corners=False)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    b = 1 + (rand(n, 1, 1, 1) - 0.5) * 0.8
    c = 1 + (rand(n, 1, 1, 1) - 0.5) * 0.8
    s = 1 + (rand(n, 1, 1, 1) - 0.5) * 0.8
    out = out * b
    mean = out.mean(dim=(1, 2, 3), keepdim=True)
    out = (out - mean) * c + mean
    gray = 0.299 * out[:, 0:1] + 0.587 * out[:, 1:2] + 0.114 * out[:, 2:3]
    out = (out - gray) * s + gray
    to_gray = rand(n, 1, 1, 1) < 0.2
    out = torch.where(to_gray, gray.expand_as(out), out)
    return out.clamp(0, 1)
