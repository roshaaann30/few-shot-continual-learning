import copy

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


@pytest.mark.parametrize("second_order", [True, False])
def test_maml_gradient_accumulation_matches_full_meta_batch(second_order: bool):
    """Splitting the meta-batch into backward chunks only bounds memory: the update,
    reported loss and accuracy equal those of one backward over the whole batch."""
    torch.manual_seed(0)
    # features are gathered as float32, so compare at float32 tolerance
    feats = torch.randn(40, 4)
    labels = torch.arange(40) % 4
    tops = []
    for chunk in (4, 1, 3):
        torch.manual_seed(1)
        ml = MAMLLearner(
            LinearTop(),
            3,
            2,
            CPU,
            inner_lr=0.3,
            inner_steps=2,
            second_order=second_order,
            meta_batch=4,
            max_grad_norm=1e9,
            episodes_per_backward=chunk,
        )
        sampler = EpisodeSampler(labels, 2, 2, 3, seed=7)
        out = ml.train_step(feats, sampler)
        # Adam ignores a uniform gradient scale, so compare the raw gradients as well
        grads = {k: p.grad.clone() for k, p in ml.top.named_parameters()}
        tops.append((out, copy.deepcopy(ml.top.state_dict()), grads))
    (ref_out, ref, ref_g), *others = tops
    for out, state, grads in others:
        assert out == pytest.approx(ref_out, rel=1e-5)
        for k, v in ref.items():
            assert torch.allclose(state[k], v, atol=1e-6), k
        for k, g in ref_g.items():
            assert torch.allclose(grads[k], g, rtol=1e-5, atol=1e-7), k


# ------------------------------------------------------------ checkpoint-selection safeguards
def _scripted(vals):
    """A module whose weight records the iteration, and a validate() replaying ``vals``."""
    from torch import nn

    mod = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        mod.weight.zero_()
    seq = iter(vals)

    def step():
        with torch.no_grad():
            mod.weight += 1
        return 0.0, 0.0

    return mod, step, lambda: next(seq)


def test_meta_train_flags_untrained_selection():
    from fscl.fewshot.meta import meta_train

    mod, step, val = _scripted([0.7, 0.5, 0.6])
    res, state = meta_train(step, val, mod, iterations=2, val_every=1)
    assert res.selected_untrained and res.selection_reason == "untrained_initial_best"
    assert res.best_iteration == 0 and float(state["weight"]) == 0.0
    assert res.best_trained_iteration == 2 and res.gain_over_initial == 0.0


def test_meta_train_records_trained_selection_and_gain():
    from fscl.fewshot.meta import meta_train

    mod, step, val = _scripted([0.5, 0.6, 0.55])
    res, state = meta_train(step, val, mod, iterations=2, val_every=1)
    assert res.selection_reason == "trained_best" and not res.selected_untrained
    assert res.best_iteration == 1 and float(state["weight"]) == 1.0
    assert res.gain_over_initial == pytest.approx(0.1)


def test_meta_train_rejects_non_finite_validation():
    from fscl.fewshot.meta import meta_train

    mod, step, val = _scripted([0.5, float("nan")])
    with pytest.raises(FloatingPointError, match="non-finite validation"):
        meta_train(step, val, mod, iterations=2, val_every=1)


def test_meta_train_patience_and_budgets():
    from fscl.fewshot.meta import meta_train

    # best at iteration 2; iterations 3 and 4 do not improve -> patience 2 stops at 4
    mod, step, val = _scripted([0.1, 0.2, 0.4, 0.3, 0.35, 0.9])
    states: dict = {}
    res, state = meta_train(
        step,
        val,
        mod,
        iterations=5,
        val_every=1,
        patience=2,
        budgets=(1, 3, 10),
        budget_states=states,
    )
    assert res.stopped_early and res.iterations_run == 4
    assert res.best_iteration == 2 and float(state["weight"]) == 2.0
    assert res.budget_best["1"]["iteration"] == 1 and float(states[1]["weight"]) == 1.0
    assert res.budget_best["3"]["iteration"] == 2 and float(states[3]["weight"]) == 2.0
    assert res.budget_best["10"]["iteration"] == 2  # budget beyond the early stop


def test_meta_train_without_new_options_is_unchanged():
    from fscl.fewshot.meta import meta_train

    mod, step, val = _scripted([0.1, 0.3, 0.2, 0.25])
    res, _ = meta_train(step, val, mod, iterations=3, val_every=1)
    assert res.iterations_run == 3 and not res.stopped_early and res.budget_best == {}
    assert [h["iteration"] for h in res.history] == [0, 1, 2, 3]
