"""The ViT trunk/top split must reproduce the unsplit model exactly (no downloads)."""

from __future__ import annotations

import copy

import pytest
import timm
import torch

from fscl.models.backbones import split_vit


@pytest.mark.parametrize("arch", ["vit_small_patch16_224", "deit_small_patch16_224"])
def test_split_vit_equals_unsplit_model(arch: str):
    torch.manual_seed(0)
    full = timm.create_model(arch, pretrained=False, num_classes=0, img_size=64).eval()
    bb = split_vit("test", copy.deepcopy(full))
    bb.trunk.eval()
    bb.top.eval()
    x = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        expected = full(bb.trunk.norm(x))  # the trunk applies ImageNet normalisation first
        tokens = bb.trunk(x)
        got = bb.top(tokens)
    assert tokens.shape == (2, 1 + (64 // 16) ** 2, 384)
    assert torch.allclose(got, expected, atol=1e-6)
    assert bb.tunable and bb.feature_dim == 384
    assert len(bb.trunk.vit.blocks) == len(full.blocks) - 1


def test_training_the_top_leaves_the_trunk_untouched():
    torch.manual_seed(0)
    bb = split_vit(
        "t",
        timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=0, img_size=32),
    )
    before = copy.deepcopy(bb.trunk.state_dict())
    top = bb.fresh_top()
    opt = torch.optim.SGD(top.parameters(), lr=0.1)
    with torch.no_grad():
        feats = bb.trunk(torch.rand(4, 3, 32, 32))
    top(feats).pow(2).mean().backward()
    opt.step()
    assert all(torch.equal(v, bb.trunk.state_dict()[k]) for k, v in before.items())
    assert not torch.equal(
        top.state_dict()["block.mlp.fc2.weight"], bb.top.state_dict()["block.mlp.fc2.weight"]
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_second_order_maml_trains_a_vit_top(device: str):
    """Regression: on CUDA the fused attention kernel had no double backward, so
    second-order MAML on a ViT top crashed. It must run on the math kernel instead."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from fscl.fewshot.meta import MAMLLearner

    torch.manual_seed(0)
    bb = split_vit(
        "t",
        timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=0, img_size=32),
    )
    dev = torch.device(device)
    with torch.no_grad():
        tokens = bb.trunk(torch.rand(8, 3, 32, 32)).to(dev)
    ml = MAMLLearner(bb.fresh_top(), bb.feature_dim, 2, dev, inner_steps=1, second_order=True)
    before = copy.deepcopy(ml.top.state_dict())
    y = torch.tensor([0, 0, 1, 1], device=dev)
    loss, _ = ml.outer_loss([(tokens[:4], y, tokens[4:], y)])
    ml.opt.zero_grad()
    loss.backward()
    ml.opt.step()
    assert any(not torch.equal(v, ml.top.state_dict()[k]) for k, v in before.items())
