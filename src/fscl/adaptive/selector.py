"""Meta-learned per-session strategy selection.

Hypothesis (H5 in RESEARCH.md)
------------------------------
Whether updating the representation pays off for a new session depends on observable
properties of that session relative to the current model: how confusable the new classes
are with each other and with old classes under the current embedding, how confident the
current model already is on the new data, how many shots and how much replay memory are
available. A regressor trained on *simulated* sessions from base categories can predict the
accuracy gain of each update strategy over the prototype-only update (``ncm``), and choosing
the argmax should beat any single fixed strategy on unseen categories.

Mechanism
---------
1. ``session_features`` computes 7 meta-features from the learner state and the new
   support set only (never test data).
2. For every candidate strategy ``s != ncm`` a ridge regressor predicts
   ``delta_s = acc(s) - acc(ncm)``, where acc is the accuracy on all classes seen so far
   immediately after the session.
3. Training targets are obtained by *branching*: from a simulated learner state, every
   candidate strategy is applied to a deep copy and evaluated on held-out images of the
   simulated classes.
4. At deployment the strategy with the largest predicted gain is chosen; ``ncm`` (gain 0)
   is chosen when no update is predicted to help by more than ``margin``.

The decision is greedy (one session ahead); long-horizon effects are not modelled.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fscl.continual.learner import ContinualLearner
from fscl.continual.protocol import Session

log = logging.getLogger(__name__)

FEATURE_NAMES = (
    "log_shots",
    "log_new_classes",
    "log_old_classes",
    "new_new_max_sim",
    "new_old_max_sim",
    "old_head_confidence",
    "buffer_per_old_class",
)
CANDIDATES = ("ncm", "replay", "ewc", "lwf")


@torch.no_grad()
def session_features(learner: ContinualLearner, s: Session) -> np.ndarray:
    emb = F.normalize(learner.embed(s.train_idx), dim=1)
    y = torch.as_tensor(s.train_y, device=emb.device)
    classes = torch.unique(y)
    protos = F.normalize(torch.stack([emb[y == c].mean(0) for c in classes]), dim=1)
    shots = len(s.train_idx) / len(classes)
    if len(classes) > 1:
        sim = protos @ protos.t()
        sim.fill_diagonal_(-1.0)
        new_new = float(sim.max(1).values.mean())
    else:
        new_new = 0.0
    n_old = len(learner.class_map)
    if n_old > 0:
        old_w = F.normalize(learner.head.weight, dim=1)
        new_old = float((protos @ old_w.t()).max(1).values.mean())
        conf = float(F.softmax(learner.head(emb), dim=1).max(1).values.mean())
        buf = len(learner.buffer) / n_old
    else:
        new_old, conf, buf = 0.0, 0.0, 0.0
    return np.array(
        [np.log(shots), np.log(len(classes)), np.log1p(n_old), new_new, new_old, conf, buf],
        dtype=np.float64,
    )


def evaluate_seen(learner: ContinualLearner, sessions: list[Session]) -> float:
    idx = np.concatenate([s.test_idx for s in sessions])
    y = np.concatenate([s.test_y for s in sessions])
    return float((learner.predict(idx) == y).mean())


@dataclass
class BranchSample:
    features: np.ndarray
    acc: dict[str, float]
    seconds: dict[str, float]


def branch_outcomes(
    learner: ContinualLearner,
    history: list[Session],
    s: Session,
    candidates: tuple[str, ...] = CANDIDATES,
) -> BranchSample:
    """Apply every candidate strategy to a copy of ``learner``; return their accuracies."""
    feats = session_features(learner, s)
    acc, secs = {}, {}
    for strat in candidates:
        clone = copy.deepcopy(learner)
        entry = clone.learn_session(s.train_idx, s.train_y, strat)
        acc[strat] = evaluate_seen(clone, [*history, s])
        secs[strat] = entry.adapt_seconds
        del clone
    return BranchSample(feats, acc, secs)


@dataclass
class StrategySelector:
    candidates: tuple[str, ...] = CANDIDATES
    margin: float = 0.0
    models: dict[str, object] = field(default_factory=dict)
    cv_report: dict[str, dict[str, float]] = field(default_factory=dict)

    def fit(self, samples: list[BranchSample]) -> StrategySelector:
        if len(samples) < 10:
            raise ValueError("need at least 10 simulated sessions to fit the selector")
        X = np.stack([s.features for s in samples])
        for strat in self.candidates:
            if strat == "ncm":
                continue
            y = np.array([s.acc[strat] - s.acc["ncm"] for s in samples])
            model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
            pred = cross_val_predict(model, X, y, cv=min(5, len(samples)))
            ss_res = float(((y - pred) ** 2).sum())
            ss_tot = float(((y - y.mean()) ** 2).sum()) or 1e-12
            self.cv_report[strat] = {
                "cv_r2": 1 - ss_res / ss_tot,
                "cv_mae": float(np.abs(y - pred).mean()),
                "mean_delta": float(y.mean()),
            }
            self.models[strat] = model.fit(X, y)
        return self

    def predict_gains(self, features: np.ndarray) -> dict[str, float]:
        gains = {"ncm": 0.0}
        for strat, model in self.models.items():
            gains[strat] = float(model.predict(features[None])[0])  # type: ignore[attr-defined]
        return gains

    def choose(self, features: np.ndarray) -> str:
        gains = self.predict_gains(features)
        best = max(gains, key=gains.__getitem__)
        return best if gains[best] > self.margin else "ncm"

    def coefficients(self) -> dict[str, dict[str, float]]:
        out = {}
        for strat, model in self.models.items():
            ridge = model.steps[-1][1]  # type: ignore[attr-defined]
            out[strat] = dict(zip(FEATURE_NAMES, map(float, ridge.coef_), strict=True))
        return out
