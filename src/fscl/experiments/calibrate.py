"""Temperature calibration of the cosine nearest-prototype classifier (``fscl calibrate``).

The API's ``probability = softmax(cosine / T)``. ``T`` is fitted by minimising the negative
log-likelihood on *validation-category* episodes (sampler seed 40_000); ECE (15 equal-width
bins) is reported before and after on a disjoint set of validation episodes (seed 41_000)
and, for information only, on novel-category episodes (never used for fitting).
"""

from __future__ import annotations

import itertools
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from fscl.config import AugmentConfig
from fscl.data.episodes import EpisodeSampler
from fscl.data.splits import MVTEC_CLASS_SPLIT, class_split_by_group
from fscl.experiments.common import prepare
from fscl.experiments.fewshot import make_pools
from fscl.fewshot.core import compute_prototypes, embed
from fscl.tracking import _git_commit
from fscl.utils import get_device

log = logging.getLogger(__name__)


def collect_logits(
    emb: torch.Tensor, labels: np.ndarray, n_way: int, shot: int, n_query: int, n: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosine logits ``[n * N * Q, N]`` and labels from ``n`` episodes."""
    sampler = EpisodeSampler(labels, n_way, shot, n_query, seed=seed)
    logits, ys = [], []
    for _ in range(n):
        ep = sampler.sample()
        protos = F.normalize(compute_prototypes(emb[ep.support_idx], ep.support_y, n_way), dim=1)
        logits.append(emb[ep.query_idx] @ protos.T)
        ys.append(ep.query_y)
    return torch.cat(logits).cpu(), torch.cat(ys).cpu()


def ece(probs: torch.Tensor, y: torch.Tensor, bins: int = 15) -> float:
    conf, pred = probs.max(1)
    correct = (pred == y).float()
    edges = torch.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in itertools.pairwise(edges):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += float(m.float().mean()) * abs(float(conf[m].mean()) - float(correct[m].mean()))
    return total


def fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
    grid = torch.logspace(-3, 0.5, 400)
    nll = torch.stack([F.cross_entropy(logits / t, y) for t in grid])
    return float(grid[int(nll.argmin())])


def run_calibration(
    backbone: str = "resnet18_imagenet",
    n_way: int = 5,
    shots: tuple[int, ...] = (1, 5),
    episodes: int = 300,
    n_query: int = 5,
    device: str = "auto",
    out: Path | None = None,
) -> dict[str, Any]:
    dev = get_device(device)
    p = prepare("mvtec_ad", backbone, 224, dev)
    split = class_split_by_group(p.ds, MVTEC_CLASS_SPLIT)
    pools = make_pools(p, split, dev, AugmentConfig())
    val = F.normalize(embed(p.bb.top, pools.val.plain, dev), dim=1)
    novel = F.normalize(embed(p.bb.top, pools.novel.plain, dev), dim=1)
    way = min(n_way, len(np.unique(pools.val_y)))

    def pooled(emb: torch.Tensor, labels: np.ndarray, seed: int) -> tuple[torch.Tensor, ...]:
        parts = [collect_logits(emb, labels, way, k, n_query, episodes, seed + k) for k in shots]
        return torch.cat([a for a, _ in parts]), torch.cat([b for _, b in parts])

    fit_l, fit_y = pooled(val, pools.val_y, 40_000)
    hold_l, hold_y = pooled(val, pools.val_y, 41_000)
    nov_l, nov_y = pooled(novel, pools.novel_y, 42_000)
    t = fit_temperature(fit_l, fit_y)

    def report(lg: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
        return {
            "ece_T1": ece(torch.softmax(lg, 1), y),
            "ece_calibrated": ece(torch.softmax(lg / t, 1), y),
            "nll_T1": float(F.cross_entropy(lg, y)),
            "nll_calibrated": float(F.cross_entropy(lg / t, y)),
            "accuracy": float((lg.argmax(1) == y).float().mean()),
            "n_queries": len(y),
        }

    hold, nov = report(hold_l, hold_y), report(nov_l, nov_y)
    result = {
        "temperature": t,
        "n_way": way,
        "k_shots": list(shots),
        "ece_before": hold["ece_T1"],
        "ece_after": hold["ece_calibrated"],
        "fitted_on": f"mvtec_ad validation categories {list(split.val)}",
        "backbone": backbone,
        "episodes_per_shot": episodes,
        "heldout_validation": hold,
        "novel_report_only": nov,
        "git_commit": _git_commit(),
    }
    path = out or Path("results/calibration") / f"{backbone}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    log.info("T=%.4f ECE %.3f -> %.3f (held-out val)", t, hold["ece_T1"], hold["ece_calibrated"])
    return result
