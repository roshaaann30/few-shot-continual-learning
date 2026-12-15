import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from fscl.data.episodes import EpisodeSampler
from fscl.fewshot.core import (
    compute_prototypes,
    finetune_predict,
    linear_probe_predict,
    prototype_predict,
    squared_euclidean_logits,
)
from fscl.fewshot.meta import MAMLLearner, ProtoNetLearner, episodic_accuracy, meta_train
from tests.conftest import TinyTop, make_clusters

CPU = torch.device("cpu")


def test_prototypes_are_class_means():
    emb = torch.tensor([[1.0, 0.0], [3.0, 0.0], [0.0, 2.0], [0.0, 4.0], [0.0, 6.0]])
    y = torch.tensor([0, 0, 1, 1, 1])
    protos = compute_prototypes(emb, y, 2)
    assert torch.allclose(protos, torch.tensor([[2.0, 0.0], [0.0, 4.0]]))
    with pytest.raises(ValueError, match="every class"):
        compute_prototypes(emb, y, 3)


def test_squared_euclidean_logits_match_definition():
    q, p = torch.randn(5, 3), torch.randn(4, 3)
    expected = -((q[:, None, :] - p[None]) ** 2).sum(-1)
    assert torch.allclose(squared_euclidean_logits(q, p), expected, atol=1e-5)


def test_prototype_and_linear_probe_solve_separable_episode():
    x, y = make_clusters(5, 12, sep=6.0)
    sampler = EpisodeSampler(y, 5, 3, 5, seed=0)
    ep = sampler.sample()
    s, q = x[ep.support_idx], x[ep.query_idx]
    assert (prototype_predict(s, ep.support_y, q, 5) == ep.query_y).float().mean() > 0.95
    assert (linear_probe_predict(s, ep.support_y, q, 5) == ep.query_y).float().mean() > 0.95


def test_finetune_does_not_modify_original_and_uses_support_only():
    x, y = make_clusters(3, 10, sep=5.0)
    top = TinyTop()
    before = {k: v.clone() for k, v in top.state_dict().items()}
    ep = EpisodeSampler(y, 3, 5, 5, seed=0).sample()
    pred = finetune_predict(
        top, x[ep.support_idx], ep.support_y, x[ep.query_idx], 3, CPU, steps=30, lr_top=1e-3
    )
    assert pred.shape == ep.query_y.shape
    for k, v in top.state_dict().items():
        assert torch.equal(v, before[k]), f"{k} changed"  # BN stats frozen, weights copied


def test_protonet_meta_training_improves_validation_accuracy():
    torch.manual_seed(0)
    x, y = make_clusters(12, 20, sep=1.2, seed=3)  # hard: needs a learned metric
    train_mask = y < 8
    xt, yt = x[train_mask], y[train_mask]
    xv, yv = x[~train_mask], y[~train_mask]
    learner = ProtoNetLearner(TinyTop(), CPU, lr=3e-3)
    sampler = EpisodeSampler(yt, 4, 3, 5, seed=0)

    def val() -> float:
        return float(
            np.mean(
                episodic_accuracy(
                    lambda ep: learner.predict(xv, ep, 4), EpisodeSampler(yv, 4, 3, 5, seed=1), 50
                )
            )
        )

    res, state = meta_train(
        lambda: learner.train_step(xt, sampler.sample(), 4),
        val,
        learner.top,
        iterations=150,
        val_every=50,
    )
    assert res.best_val_acc >= res.history[0]["val_acc"]
    assert res.best_iteration > 0
    learner.top.load_state_dict(state)
    assert val() == pytest.approx(res.best_val_acc)


class LinearTop(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.lin(x))


def _maml_outer_loss_value(learner: MAMLLearner, batch) -> float:
    with torch.enable_grad():
        loss, _ = learner.outer_loss(batch)
    return float(loss)


@pytest.mark.parametrize("inner", ["all", "head"])
def test_second_order_maml_gradient_matches_finite_differences(inner: str):
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    try:
        learner = MAMLLearner(
            LinearTop(), 3, 2, CPU, inner=inner, inner_lr=0.5, inner_steps=2, second_order=True
        )
        s, q = torch.randn(4, 4), torch.randn(6, 4)
        sy, qy = torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 0, 1, 0, 1])
        batch = [(s, sy, q, qy)]
        loss, _ = learner.outer_loss(batch)
        loss.backward()
        param = learner.top.lin.weight
        analytic = param.grad.clone()
        eps = 1e-6
        for idx in [(0, 0), (1, 2), (2, 3)]:
            with torch.no_grad():
                param[idx] += eps
            up = _maml_outer_loss_value(learner, batch)
            with torch.no_grad():
                param[idx] -= 2 * eps
            down = _maml_outer_loss_value(learner, batch)
            with torch.no_grad():
                param[idx] += eps
            assert analytic[idx].item() == pytest.approx(
                (up - down) / (2 * eps), rel=1e-4, abs=1e-8
            )
    finally:
        torch.set_default_dtype(torch.float32)


def test_first_order_maml_differs_from_second_order_and_equals_query_grad():
    torch.manual_seed(1)
    s, q = torch.randn(4, 4), torch.randn(6, 4)
    sy, qy = torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 0, 1, 0, 1])
    grads = {}
    for second in (True, False):
        torch.manual_seed(2)
        learner = MAMLLearner(
            LinearTop(), 3, 2, CPU, inner="all", inner_lr=0.5, inner_steps=1, second_order=second
        )
        loss, _ = learner.outer_loss([(s, sy, q, qy)])
        loss.backward()
        grads[second] = learner.top.lin.weight.grad.clone()
        if not second:
            # FOMAML: gradient of the query loss evaluated at the adapted parameters
            adapted = learner.adapt(s, sy, create_graph=False)
            adapted = {k: v.detach().requires_grad_(True) for k, v in adapted.items()}
            F.cross_entropy(learner.logits(adapted, q), qy).backward()
            assert torch.allclose(grads[False], adapted["top.lin.weight"].grad, atol=1e-6)
    assert not torch.allclose(grads[True], grads[False], atol=1e-6)


def test_maml_inner_loop_reduces_support_loss_and_handles_any_way():
    x, y = make_clusters(4, 10, dim=4, sep=3.0)
    learner = MAMLLearner(LinearTop(), 3, 2, CPU, inner="all", inner_lr=0.5, inner_steps=5)
    ep = EpisodeSampler(y, 2, 5, 5, seed=0).sample()
    s, sy = x[ep.support_idx], ep.support_y
    before_params = {k: v.clone() for k, v in learner.top.state_dict().items()}
    adapted = learner.adapt(s, sy, create_graph=False)
    assert adapted["head.weight"].shape == (2, 3)
    zero = {k: v * 0 if k.startswith("head") else v for k, v in adapted.items()}
    zero.update({f"top.{k}": v for k, v in learner.top.named_parameters()})
    before = F.cross_entropy(learner.logits(zero, s), sy).item()  # zero head: log(2)
    after = F.cross_entropy(learner.logits(adapted, s), sy).item()
    assert before == pytest.approx(np.log(2), rel=1e-5)
    assert after < before
    for k, v in learner.top.state_dict().items():  # adaptation is functional
        assert torch.equal(v, before_params[k])
    # zero-initialised head: one meta-trained learner serves any N-way episode
    ep3 = EpisodeSampler(y, 3, 2, 2, seed=0).sample()
    assert learner.predict(x, ep3, 3).shape == ep3.query_y.shape


def test_nan_loss_is_detected():
    x, y = make_clusters(4, 10)
    x[0] = float("nan")
    learner = ProtoNetLearner(TinyTop(), CPU)
    # 4-way, 9+1 of the 10 images per class: every episode contains the NaN sample
    ep_sampler = EpisodeSampler(y, 4, 9, 1, seed=0)
    with pytest.raises(FloatingPointError):
        learner.train_step(x, ep_sampler.sample(), 4)


def test_random_backbone_is_identical_across_builds():
    from fscl.models.backbones import build_backbone

    torch.manual_seed(123)
    a = build_backbone("resnet18_random")
    torch.manual_seed(456)  # global RNG state must not matter
    b = build_backbone("resnet18_random")
    for (_, x), (_, y) in zip(
        a.trunk.state_dict().items(), b.trunk.state_dict().items(), strict=True
    ):
        assert torch.equal(x, y)
