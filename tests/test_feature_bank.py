"""Augmented feature banks must index the same images as plain ones.

Regression test: the embedding predictor embedded the dataset-wide view tensor and then
indexed it with *pool* positions, so with augmentation on, prototype and linear-probe
support sets used other images' features (near-chance accuracy in the ablation).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from fscl.data.episodes import EpisodeSampler
from fscl.experiments.fewshot import _embedding_predictor
from fscl.fewshot.bank import FeatureBank


def _banks(n_views: int) -> tuple[FeatureBank, FeatureBank, np.ndarray]:
    """A dataset of 60 images (6 classes); the pool is every other image, in shuffled
    order, so pool positions differ from dataset rows."""
    g = torch.Generator().manual_seed(0)
    centres = torch.randn(6, 16, generator=g) * 3
    labels_all = np.repeat(np.arange(6), 10)
    feats = centres[labels_all] + 0.3 * torch.randn(60, 16, generator=g)
    pool = np.random.default_rng(1).permutation(np.arange(1, 60, 2))
    views_same = feats.unsqueeze(0).repeat(n_views, 1, 1)  # every view == the plain image
    aug = FeatureBank.from_views(views_same, pool, torch.device("cpu"))
    plain = FeatureBank.from_views(feats.unsqueeze(0), pool, torch.device("cpu"))
    return aug, plain, labels_all[pool]


@pytest.mark.parametrize("method", ["prototypes", "linear_probe"])
def test_identical_views_give_identical_predictions(method: str):
    aug, plain, labels = _banks(n_views=4)
    assert aug.views is not None and plain.views is None
    lp = {"steps": 30, "lr": 0.05, "weight_decay": 0.0}
    top = nn.Identity()
    with_views = _embedding_predictor(top, aug, torch.device("cpu"), method, lp=lp)
    without = _embedding_predictor(top, plain, torch.device("cpu"), method, lp=lp)
    sampler = EpisodeSampler(labels, 5, 2, 2, seed=0)
    for _ in range(10):
        ep = sampler.sample()
        if method == "linear_probe":
            torch.manual_seed(0)
        a = with_views(ep)
        if method == "linear_probe":
            torch.manual_seed(0)
        b = without(ep)
        if method == "prototypes":
            assert torch.equal(a, b)  # prototypes of 4 identical copies == the plain one
        assert float((a == ep.query_y).float().mean()) >= 0.9  # well-separated classes


def test_views_of_and_train_indexer_use_pool_rows():
    aug, plain, _ = _banks(n_views=3)
    idx = torch.tensor([0, 5, 7])
    assert torch.equal(aug.views_of(idx)[0], plain.plain[idx])
    assert torch.equal(aug.train_indexer(0)[idx], plain.plain[idx])
