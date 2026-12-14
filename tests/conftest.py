"""Shared fixtures: synthetic, well-separated class clusters and tiny datasets on disk."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn


@pytest.fixture(autouse=True)
def _isolated_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FSCL_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("FSCL_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("FSCL_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("FSCL_DISABLE_MLFLOW", "1")
    monkeypatch.setenv("FSCL_DATABASE_URL", f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    torch.manual_seed(0)


def make_clusters(
    n_classes: int, per_class: int, dim: int = 16, sep: float = 4.0, seed: int = 0
) -> tuple[torch.Tensor, np.ndarray]:
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(n_classes, dim, generator=g) * sep
    x = torch.cat([centers[c] + torch.randn(per_class, dim, generator=g) for c in range(n_classes)])
    y = np.repeat(np.arange(n_classes), per_class)
    return x, y


@pytest.fixture
def clusters() -> tuple[torch.Tensor, np.ndarray]:
    return make_clusters(8, 20)


class TinyTop(nn.Module):
    """Stand-in for ResNet layer4: a small MLP with a BatchNorm (to exercise BN freezing)."""

    def __init__(self, dim_in: int = 16, dim_out: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_in, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Linear(32, dim_out)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@pytest.fixture
def tiny_top() -> TinyTop:
    return TinyTop()


def write_image_tree(
    root: Path, layout: dict[str, int], size: int = 12, grouped: bool = True
) -> None:
    rng = np.random.default_rng(0)
    for cls, n in layout.items():
        folder = root / cls
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            arr = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
            Image.fromarray(arr).save(folder / f"{i:03d}.png")
