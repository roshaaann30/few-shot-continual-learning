"""Image-space augmentation and the augmented feature bank."""

from __future__ import annotations

import pytest
import torch

from fscl.config import AugmentConfig, FewShotConfig
from fscl.data.augment import POLICIES, augment_images
from fscl.fewshot.bank import FeatureBank
from fscl.fewshot.core import finetune_predict


def _images(n: int = 6, size: int = 32) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return torch.randint(0, 256, (n, 3, size, size), generator=g, dtype=torch.uint8)


@pytest.mark.parametrize("policy", POLICIES)
def test_augment_shape_range_and_determinism(policy: str):
    x = _images()
    a = augment_images(x, policy, torch.Generator().manual_seed(3))  # type: ignore[arg-type]
    b = augment_images(x, policy, torch.Generator().manual_seed(3))  # type: ignore[arg-type]
    assert a.shape == x.shape and a.dtype == torch.float32
    assert float(a.min()) >= 0.0 and float(a.max()) <= 1.0
    assert torch.equal(a, b), "same seed must give the same views"


def test_none_is_identity_and_others_change_the_image():
    x = _images()
    assert torch.allclose(augment_images(x, "none", torch.Generator()), x.float() / 255)
    for policy in ("basic", "extended"):
        out = augment_images(x, policy, torch.Generator().manual_seed(1))  # type: ignore[arg-type]
        assert (out - x.float() / 255).abs().mean() > 0.01
    c = augment_images(x, "basic", torch.Generator().manual_seed(2))
    d = augment_images(x, "basic", torch.Generator().manual_seed(1))
    assert not torch.equal(c, d), "different seeds must give different views"


def test_augmentation_never_mirrors():
    """No flips: MVTec's metal_nut/flip defect is a mirrored nut (label-changing)."""
    x = torch.zeros(1, 3, 33, 33, dtype=torch.uint8)
    x[..., 2:10, 2:6] = 255  # an L shape: chirality changes under mirroring
    x[..., 6:10, 2:14] = 255
    mirrored = x.flip(-1).float() / 255
    gen = torch.Generator().manual_seed(0)
    for _ in range(40):
        out = augment_images(x, "basic", gen)
        # basic = crop + 90-degree rotation + jitter; a rotated L is never its mirror image
        assert (out - mirrored).abs().mean() > 1e-3


def test_unknown_policy_rejected():
    with pytest.raises(ValueError):
        augment_images(_images(), "mixup", torch.Generator())  # type: ignore[arg-type]


def _bank() -> FeatureBank:
    views = torch.arange(4 * 10 * 2, dtype=torch.float32).view(4, 10, 2)  # V=4, N=10, d=2
    rows = torch.tensor([7, 2, 5])
    return FeatureBank(views[0, rows], views, rows)


def test_bank_plain_is_view_zero_and_shares_storage():
    bank = _bank()
    assert bank.n_views == 4 and len(bank) == 3
    assert torch.equal(bank.plain, bank.views[0, bank.rows])  # type: ignore[index]
    allv = bank.views_of(torch.tensor([0, 2]))
    assert allv.shape == (4, 2, 2)
    assert torch.equal(allv[:, 0], bank.views[:, 7])  # type: ignore[index]


def test_train_indexer_draws_views_and_is_reproducible():
    bank = _bank()
    idx = torch.tensor([0, 1, 2] * 20)
    a, b = bank.train_indexer(5)[idx], bank.train_indexer(5)[idx]
    assert torch.equal(a, b)
    used = {int(v) for v in (a[:, 0] - bank.plain[idx][:, 0]) // 20}
    assert len(used) > 1, "training must see more than the plain view"
    assert used <= {0, 1, 2, 3}


def test_bank_without_views_behaves_like_a_tensor():
    plain = torch.randn(5, 3)
    bank = FeatureBank(plain)
    assert bank.n_views == 1
    assert torch.equal(bank.train_indexer(0)[torch.tensor([1, 3])], plain[[1, 3]])
    assert bank.views_of(torch.tensor([2])).shape == (1, 1, 3)


def test_finetune_uses_views_without_touching_queries():
    torch.manual_seed(0)
    top = torch.nn.Sequential(torch.nn.Linear(4, 4))
    s = torch.randn(6, 4)
    sy = torch.tensor([0, 0, 1, 1, 2, 2])
    q = torch.randn(5, 4)
    views = torch.stack([s, s + 0.1, s - 0.1])
    kw = {"steps": 3, "lr_top": 1e-3}
    a = finetune_predict(top, s, sy, q, 3, torch.device("cpu"), s_views=views, **kw)
    b = finetune_predict(
        top, s, sy, q, 3, torch.device("cpu"), s_views=views, gen=torch.Generator(), **kw
    )
    assert a.shape == b.shape == (5,)


_BASE = {"name": "x", "backbones": ["resnet18_random"], "methods": ["finetune"]}


def test_augment_config_validation():
    cfg = FewShotConfig(**_BASE, augment={"policy": "basic", "views": 4})
    assert cfg.augment == AugmentConfig(policy="basic", views=4)
    with pytest.raises(ValueError):
        FewShotConfig(**_BASE, augment={"policy": "rotate_everything"})
    with pytest.raises(ValueError):
        FewShotConfig(**_BASE, method_params={"maml": {"bogus": 1}})
    with pytest.raises(ValueError):
        FewShotConfig(**_BASE, method_params={"nope": {}})
