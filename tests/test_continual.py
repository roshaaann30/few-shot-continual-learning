import copy

import numpy as np
import pytest
import torch

from fscl.adaptive.selector import (
    FEATURE_NAMES,
    BranchSample,
    StrategySelector,
    branch_outcomes,
    session_features,
)
from fscl.continual.learner import STRATEGIES, CLConfig, ContinualLearner, ExemplarBuffer
from fscl.continual.protocol import build_sessions, run_sequence
from tests.conftest import TinyTop, make_clusters

CPU = torch.device("cpu")


def _setup(n_classes: int = 6, per_class: int = 12, shots: int = 4, sep: float = 3.0):
    x, y = make_clusters(n_classes, per_class, sep=sep, seed=5)
    train_mask = np.zeros(len(y), dtype=bool)
    for c in range(n_classes):
        train_mask[np.flatnonzero(y == c)[:shots]] = True
    groups = [[0, 1], [2, 3], [4, 5]][: n_classes // 2]
    return x, y, build_sessions(groups, y, train_mask)


def _learner(x, cfg=None, seed=0):
    return ContinualLearner(TinyTop(), 8, x, CPU, cfg or CLConfig(steps=20), seed)


def test_buffer_is_class_balanced_and_bounded():
    buf = ExemplarBuffer(per_class=2, seed=0)
    idx, lab = np.arange(20), np.repeat(np.arange(4), 5)
    buf.add(idx, lab)
    assert len(buf) == 8
    for c, items in buf.items.items():
        assert len(items) == 2 and (lab[items] == c).all()
    s_idx, s_lab = buf.sample(5)
    assert len(s_idx) == 5 and (lab[s_idx] == s_lab).all()
    assert buf.nbytes(100) == 800
    with pytest.raises(ValueError):
        ExemplarBuffer(-1, 0)


def test_sessions_reject_overlap_and_empty():
    y = np.repeat(np.arange(4), 3)
    mask = np.tile([True, False, False], 4)
    with pytest.raises(ValueError, match="more than one"):
        build_sessions([[0, 1], [1, 2]], y, mask)
    with pytest.raises(ValueError, match="no train"):
        build_sessions([[0]], y, np.zeros(12, dtype=bool))


def test_ncm_does_not_change_representation_and_imprints():
    x, y, sessions = _setup()
    learner = _learner(x)
    before = copy.deepcopy(learner.top.state_dict())
    learner.learn_session(sessions[0].train_idx, sessions[0].train_y, "ncm")
    assert all(torch.equal(before[k], v) for k, v in learner.top.state_dict().items())
    assert learner.head.weight.shape == (2, 8)
    assert set(learner.class_map) == {0, 1}


def test_run_sequence_accuracy_matrix_shape_and_upper_triangle_nan():
    x, y, sessions = _setup()
    res = run_sequence(_learner(x), sessions, lambda i, lr, s: "replay")
    T = len(sessions)
    assert res.R.shape == (T, T)
    assert np.isnan(res.R[np.triu_indices(T, 1)]).all()
    assert np.isfinite(res.R[np.tril_indices(T)]).all()
    assert res.strategies == ["replay"] * T
    summ = res.summary()
    assert 0 <= summ["final_acc"] <= 1 and summ["forgetting"] >= -1


def test_predictions_only_over_seen_classes():
    x, y, sessions = _setup()
    learner = _learner(x)
    learner.learn_session(sessions[0].train_idx, sessions[0].train_y, "finetune")
    pred = learner.predict(sessions[1].test_idx)
    assert set(pred.tolist()) <= {0, 1}


def test_naive_finetune_forgets_more_than_replay():
    """Core continual-learning sanity check on a controlled problem.

    Low separation + many steps makes naive fine-tuning overwrite old classes; replay
    should retain clearly more old-task accuracy.
    """
    x, y, sessions = _setup(per_class=30, shots=10, sep=1.5)
    cfg = CLConfig(steps=150, lr_top=3e-3, lr_head=3e-2, memory_per_class=10)
    finals = {}
    for strat in ("finetune", "replay"):
        res = run_sequence(_learner(x, cfg, seed=1), sessions, lambda i, lr, s, st=strat: st)
        finals[strat] = res.R[-1, 0]
    assert finals["replay"] > finals["finetune"]


def test_ewc_penalty_zero_at_anchor_and_positive_after_move():
    x, y, sessions = _setup()
    learner = _learner(x, CLConfig(steps=5, ewc_lambda=10.0))
    assert learner._ewc_penalty().item() == 0.0  # no Fisher yet
    learner.learn_session(sessions[0].train_idx, sessions[0].train_y, "ewc")
    assert learner.fisher and all((f >= 0).all() for f in learner.fisher.values())
    assert learner._ewc_penalty().item() == pytest.approx(0.0, abs=1e-12)
    with torch.no_grad():
        for p in learner.top.parameters():
            p.add_(0.1)
    moved_top = learner._ewc_penalty().item()
    assert moved_top > 0
    with torch.no_grad():
        learner.head.weight.add_(0.1)  # moving old head rows is penalised too
    assert learner._ewc_penalty().item() > moved_top
    learner.learn_session(sessions[1].train_idx, sessions[1].train_y, "ewc")  # head grows
    assert learner.fisher["head.weight"].shape == learner.head.weight.shape


def test_ewc_fisher_matches_manual_per_sample_squared_grads():
    x, y, sessions = _setup()
    learner = _learner(x, CLConfig(steps=1))
    s = sessions[0]
    learner._imprint(s.train_idx, s.train_y)
    learner._update_fisher(s.train_idx[:3], s.train_y[:3])
    w = learner.top.net[0].weight
    manual = torch.zeros_like(w)
    for i in range(3):
        learner.top.zero_grad()
        out = learner.head(learner.top(learner._x(s.train_idx[i : i + 1])))
        torch.nn.functional.cross_entropy(out, learner._rows(s.train_y[i : i + 1])).backward()
        manual += w.grad.pow(2)
    assert torch.allclose(learner.fisher["top.net.0.weight"], manual / 3, atol=1e-7)


def test_all_strategies_run_and_state_roundtrip():
    x, y, sessions = _setup()
    for strat in STRATEGIES:
        learner = _learner(x, CLConfig(steps=3, maintain_fisher=True))
        for s in sessions:
            learner.learn_session(s.train_idx, s.train_y, strat)
        state = learner.state()
        clone = _learner(x, CLConfig(steps=3))
        clone.load_state(state)
        assert np.array_equal(
            clone.predict(sessions[0].test_idx), learner.predict(sessions[0].test_idx)
        )
    with pytest.raises(ValueError, match="unknown strategy"):
        learner.learn_session(sessions[0].train_idx, sessions[0].train_y, "magic")


@pytest.mark.parametrize("strategy", ["replay", "replay_ewc"])
def test_restored_learner_continues_exactly_like_an_uninterrupted_one(strategy: str):
    """Regression: the replay RNG was not saved, so a resumed learner drew other exemplars."""
    x, _, sessions = _setup()
    cfg = CLConfig(steps=10, memory_per_class=3, replay_batch=2)
    learner = _learner(x, cfg)
    for s in sessions[:2]:
        learner.learn_session(s.train_idx, s.train_y, strategy)
    snapshot = learner.state()  # must stay valid while the original keeps training
    last = sessions[2]
    learner.learn_session(last.train_idx, last.train_y, strategy)
    resumed = _learner(x, cfg, seed=99)
    resumed.load_state(snapshot)
    resumed.learn_session(last.train_idx, last.train_y, strategy)
    assert torch.equal(resumed.head.weight, learner.head.weight)
    for a, b in zip(resumed.top.parameters(), learner.top.parameters(), strict=True):
        assert torch.equal(a, b)


def test_session_features_and_branching():
    x, y, sessions = _setup()
    learner = _learner(x, CLConfig(steps=3, maintain_fisher=True))
    f0 = session_features(learner, sessions[0])
    assert f0.shape == (len(FEATURE_NAMES),)
    assert f0[FEATURE_NAMES.index("log_old_classes")] == 0
    learner.learn_session(sessions[0].train_idx, sessions[0].train_y, "ncm")
    state_before = copy.deepcopy(learner.head.weight.detach())
    sample = branch_outcomes(learner, sessions[:1], sessions[1])
    assert set(sample.acc) == {"ncm", "replay", "ewc", "lwf"}
    assert torch.equal(learner.head.weight.detach(), state_before)  # branching is side-effect free


def test_selector_learns_a_planted_rule():
    rng = np.random.default_rng(0)
    samples = []
    for _ in range(80):
        f = rng.normal(size=len(FEATURE_NAMES))
        gain = 0.2 * f[0]  # replay helps iff log_shots feature is positive
        samples.append(
            BranchSample(f, {"ncm": 0.5, "replay": 0.5 + gain, "ewc": 0.45, "lwf": 0.4}, {})
        )
    sel = StrategySelector().fit(samples)
    assert sel.cv_report["replay"]["cv_r2"] > 0.9
    hi, lo = np.zeros(len(FEATURE_NAMES)), np.zeros(len(FEATURE_NAMES))
    hi[0], lo[0] = 2.0, -2.0
    assert sel.choose(hi) == "replay"
    assert sel.choose(lo) == "ncm"
    with pytest.raises(ValueError):
        StrategySelector().fit(samples[:3])


def test_deepcopy_shares_feature_store_but_not_state():
    x, y, sessions = _setup()
    learner = _learner(x)
    learner.learn_session(sessions[0].train_idx, sessions[0].train_y, "finetune")
    clone = copy.deepcopy(learner)
    assert clone.feats is learner.feats
    assert clone.top is not learner.top
    clone.learn_session(sessions[1].train_idx, sessions[1].train_y, "finetune")
    assert len(learner.class_map) == 2
    assert len(clone.class_map) == 4


def test_strategy_params_override_only_their_own_strategy():
    from pydantic import ValidationError

    from fscl.config import ContinualConfig
    from fscl.experiments.continual import _cl_config

    cfg = ContinualConfig(
        name="x", steps=30, lr_top=1e-4, strategy_params={"ewc": {"steps": 60, "ewc_lambda": 5.0}}
    )
    ewc = _cl_config(cfg, strategy="ewc")
    assert (ewc.steps, ewc.ewc_lambda, ewc.lr_top) == (60, 5.0, 1e-4)
    assert _cl_config(cfg, strategy="replay") == _cl_config(cfg)
    assert _cl_config(cfg).steps == 30
    for bad in ({"magic": {"steps": 1}}, {"ewc": {"typo": 1}}, {"ewc": {"steps": 0}}):
        with pytest.raises(ValidationError):
            ContinualConfig(name="x", strategy_params=bad)
    with pytest.raises(ValidationError, match="shared setting"):
        ContinualConfig(name="x", include_adaptive=True, strategy_params={"ewc": {"steps": 5}})
