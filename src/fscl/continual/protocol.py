"""Class-incremental evaluation protocol.

A *scenario* is an ordered list of sessions; each session introduces a disjoint set of
classes with K labelled shots per class (the train pool of a :class:`SampleSplit`). After
every session the learner is evaluated on the held-out test images of **all** sessions
(accuracy matrix ``R``; unseen sessions are recorded as NaN) and, for forward transfer, a
task-local nearest-prototype probe is evaluated on every session (matrix ``P``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from fscl.continual.learner import ContinualLearner, SessionLog
from fscl.fewshot.core import compute_prototypes, squared_euclidean_logits
from fscl.metrics import continual_summary, forward_transfer


@dataclass(frozen=True)
class Session:
    classes: tuple[int, ...]
    train_idx: np.ndarray
    train_y: np.ndarray
    test_idx: np.ndarray
    test_y: np.ndarray


@dataclass
class SequenceResult:
    R: np.ndarray
    P: np.ndarray
    P_init: np.ndarray
    logs: list[SessionLog]
    strategies: list[str]
    per_class_acc: dict[int, float] = field(default_factory=dict)
    sample_weighted_final_acc: float = float("nan")

    def summary(self) -> dict[str, float]:
        out = continual_summary(self.R)
        out["fwt_probe"] = forward_transfer(self.P, self.P_init)
        out["adapt_seconds_total"] = float(sum(e.adapt_seconds for e in self.logs))
        out["sample_weighted_final_acc"] = self.sample_weighted_final_acc
        return out


def build_sessions(
    groups: list[list[int]], labels: np.ndarray, train_mask: np.ndarray
) -> list[Session]:
    """``groups[i]`` lists the dataset labels introduced at session ``i``."""
    seen: set[int] = set()
    sessions = []
    for g in groups:
        if seen & set(g):
            raise ValueError("a class appears in more than one session")
        seen |= set(g)
        in_g = np.isin(labels, g)
        tr, te = np.flatnonzero(in_g & train_mask), np.flatnonzero(in_g & ~train_mask)
        if len(tr) == 0 or len(te) == 0:
            raise ValueError(f"session {g} has no train or no test data")
        sessions.append(Session(tuple(g), tr, labels[tr], te, labels[te]))
    return sessions


@torch.no_grad()
def probe_accuracy(learner: ContinualLearner, s: Session) -> float:
    """Task-local nearest-prototype accuracy (support = session shots, query = its test)."""
    cls = sorted(s.classes)
    remap = {c: i for i, c in enumerate(cls)}
    sy = torch.as_tensor([remap[int(c)] for c in s.train_y], device=learner.device)
    qy = torch.as_tensor([remap[int(c)] for c in s.test_y], device=learner.device)
    if len(cls) == 1:
        return 1.0  # a single-class task is trivially solved; kept for matrix completeness
    se = F.normalize(learner.embed(s.train_idx), dim=1)
    qe = F.normalize(learner.embed(s.test_idx), dim=1)
    pred = squared_euclidean_logits(qe, compute_prototypes(se, sy, len(cls))).argmax(1)
    return float((pred == qy).float().mean())


def run_sequence(
    learner: ContinualLearner,
    sessions: list[Session],
    choose: Callable[[int, ContinualLearner, Session], str],
) -> SequenceResult:
    T = len(sessions)
    R = np.full((T, T), np.nan)
    P = np.full((T, T), np.nan)
    P_init = np.array([probe_accuracy(learner, s) for s in sessions])
    strategies: list[str] = []
    for i, s in enumerate(sessions):
        strategy = choose(i, learner, s)
        strategies.append(strategy)
        learner.learn_session(s.train_idx, s.train_y, strategy)
        for j in range(T):
            if j <= i:
                pred = learner.predict(sessions[j].test_idx)
                R[i, j] = float((pred == sessions[j].test_y).mean())
            P[i, j] = probe_accuracy(learner, sessions[j])
    all_idx = np.concatenate([s.test_idx for s in sessions])
    all_y = np.concatenate([s.test_y for s in sessions])
    pred = learner.predict(all_idx)
    per_class = {int(c): float((pred[all_y == c] == c).mean()) for c in np.unique(all_y)}
    return SequenceResult(
        R, P, P_init, list(learner.history), strategies, per_class, float((pred == all_y).mean())
    )
