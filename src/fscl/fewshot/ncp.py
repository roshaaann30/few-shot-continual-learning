"""Normal-centred prototypes (NCP) and its ablation arms (docs/PREREGISTRATION.md §3).

Training-free. For every product ``p`` a reference set ``R_p`` of defect-free images gives
the mean ``mu_p`` and per-dimension variance ``sigma2_p`` of the frozen embedding. Every
image is assigned to a product without labels or metadata (nearest normal mean by cosine),
then transformed and classified by cosine prototypes:

* ``protonet_frozen``  z = phi(x)
* ``simpleshot``       z = phi(x) - mean of base-class defect embeddings (Wang et al. 2019)
* ``ncp_global``       z = phi(x) - mean over all products' normal means
* ``ncp_center``       z = phi(x) - mu_p(x)                                       (C)
* ``ncp_weight``       z = phi(x) / sqrt(v_p(x))                                   (W)
* ``ncp``              z = (phi(x) - mu_p(x)) / sqrt(v_p(x))                      (C + W)

with the shrunk variance ``v_p = (1 - lam) sigma2_p + lam * mean_j(sigma2_p) + eps``.
Cost: one pass over the reference images per backbone (cached), then O(P d) per image for
the assignment and O(d) for the transform; prediction is the same as frozen prototypes.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from fscl.data.images import _decode
from fscl.fewshot.core import embed, prototype_predict
from fscl.utils import data_dir

log = logging.getLogger(__name__)

NCP_METHODS = ("simpleshot", "ncp_global", "ncp_center", "ncp_weight", "ncp")
LAMBDA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
EPS = 1e-6
VAL_SEED = 100  # lambda selection episodes (validation products only)
VAL_EPISODES = 300
NORMAL_DIR = "mvtec_ad_normal"


def normal_image_paths(root: Path | None = None) -> dict[str, list[Path]]:
    """Reference images per product: ``raw/mvtec_ad_normal/<product>/<id>.png``."""
    root = root or data_dir() / "raw" / NORMAL_DIR
    if not root.is_dir():
        raise FileNotFoundError(
            f"{root} missing: run `fscl data download mvtec_ad_normal` (ENGINEERING_DECISIONS D31)"
        )
    out = {d.name: sorted(d.glob("*.png")) for d in sorted(root.iterdir()) if d.is_dir()}
    if not out or any(not v for v in out.values()):
        raise FileNotFoundError(f"{root} has a product folder without images")
    return out


def reference_digest(paths: dict[str, list[Path]]) -> str:
    """Content key of the reference set (product, file name and size of every image)."""
    h = hashlib.sha256()
    for prod, files in paths.items():
        for f in files:
            h.update(f"{prod}/{f.name}:{f.stat().st_size}|".encode())
    return h.hexdigest()[:12]


def normal_images(size: int, root: Path | None = None) -> tuple[tuple[str, ...], torch.Tensor]:
    """``(product of every image, uint8 [N, 3, size, size])``, cached on disk."""
    paths = normal_image_paths(root)
    products = tuple(p for p, files in paths.items() for _ in files)
    flat = [f for files in paths.values() for f in files]
    cache = data_dir() / "cache" / f"normal_images_{reference_digest(paths)}_{size}.pt"
    if cache.exists():
        x = torch.load(cache, weights_only=True)
        if len(x) == len(flat):
            return products, x
    x = torch.from_numpy(np.stack([_decode(f, size) for f in flat]))
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(x, cache)
    return products, x


@dataclass(frozen=True)
class NormalReference:
    """Per-product statistics of the frozen embedding of defect-free images."""

    products: tuple[str, ...]
    mean: torch.Tensor  # [P, d]
    var: torch.Tensor  # [P, d], unbiased

    @classmethod
    def from_embeddings(cls, products: tuple[str, ...], emb: torch.Tensor) -> NormalReference:
        names = tuple(sorted(set(products)))
        idx = torch.tensor([names.index(p) for p in products], device=emb.device)
        mean = torch.stack([emb[idx == i].mean(0) for i in range(len(names))])
        var = torch.stack([emb[idx == i].var(0) for i in range(len(names))])
        return cls(names, mean, var)

    def assign(self, emb: torch.Tensor) -> torch.Tensor:
        """Index of the nearest product (cosine to the normal means) for every row."""
        sim = F.normalize(emb, dim=1) @ F.normalize(self.mean, dim=1).T
        return sim.argmax(1)

    def scale(self, lam: float) -> torch.Tensor:
        """``[P, d]`` divisors sqrt(v_p) of the shrunk variance."""
        v = (1 - lam) * self.var + lam * self.var.mean(1, keepdim=True) + EPS
        return v.sqrt()


def build_reference(
    top: nn.Module, trunk_feats: torch.Tensor, products: tuple[str, ...], device: torch.device
) -> NormalReference:
    with torch.no_grad():
        emb = embed(top, trunk_feats, device).float()
    return NormalReference.from_embeddings(products, emb)


def transform(
    method: str,
    emb: torch.Tensor,
    ref: NormalReference,
    lam: float = 0.5,
    base_mean: torch.Tensor | None = None,
    assigned: torch.Tensor | None = None,
) -> torch.Tensor:
    """The arm's feature transform (before L2 normalisation and prototypes)."""
    if method == "protonet_frozen":
        return emb
    if method == "simpleshot":
        if base_mean is None:
            raise ValueError("simpleshot needs the base-class mean")
        return emb - base_mean
    if method == "ncp_global":
        return emb - ref.mean.mean(0)
    a = ref.assign(emb) if assigned is None else assigned
    if method == "ncp_center":
        return emb - ref.mean[a]
    if method == "ncp_weight":
        return emb / ref.scale(lam)[a]
    if method == "ncp":
        return (emb - ref.mean[a]) / ref.scale(lam)[a]
    raise ValueError(f"unknown NCP arm {method!r}")


def predict(s: torch.Tensor, s_y: torch.Tensor, q: torch.Tensor, n_way: int) -> torch.Tensor:
    """Cosine prototypes on transformed features (L2-normalised inside)."""
    return prototype_predict(s, s_y, q, n_way, normalize=True)
