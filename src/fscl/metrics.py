r"""Evaluation metrics with explicit mathematical definitions.

Few-shot
--------
Episode accuracy :math:`a_e`; reported as mean over :math:`E` episodes with a 95% normal
confidence interval :math:`1.96\,s/\sqrt{E}` (the standard convention in the few-shot
literature). Across independent seeds we report mean and sample standard deviation of
the per-seed means, and a Student-t 95% CI.

Continual
---------
Let :math:`R \in [0,1]^{T\times T}` with :math:`R_{i,j}` the accuracy on the *test* data of
task :math:`j` after training stage :math:`i` (only defined for :math:`j \le i` in
class-incremental learning; evaluated with a single head over all classes seen so far).

* Final average accuracy  :math:`\mathrm{ACC} = \frac1T \sum_j R_{T-1,j}`
* Average incremental acc.  :math:`\mathrm{AIA} = \frac1T \sum_i \frac{1}{i+1}\sum_{j\le i} R_{i,j}`
  (Rebuffi et al., 2017)
* Forgetting  :math:`F = \frac{1}{T-1}\sum_{j<T-1} \max_{l\in[j,T-2]} R_{l,j} - R_{T-1,j}`
  (Chaudhry et al., 2018)
* Backward transfer  :math:`\mathrm{BWT} = \frac{1}{T-1}\sum_{j<T-1} R_{T-1,j}-R_{j,j}`
  (Lopez-Paz & Ranzato, 2017); negative values mean forgetting.
* Forward transfer  :math:`\mathrm{FWT} = \frac{1}{T-1}\sum_{j\ge1} R_{j-1,j}-b_j`
  (Lopez-Paz & Ranzato, 2017) with :math:`b_j` the accuracy of the initial model.
  In class-incremental learning :math:`R_{j-1,j}` is degenerate (unseen classes cannot be
  predicted), so we apply this formula to a *probe* matrix :math:`P_{i,j}`: nearest-prototype
  accuracy on task :math:`j` (task-local, using its K support shots) with the backbone after
  stage :math:`i`, and :math:`b_j = P_{-1,j}` from the initial backbone. It measures whether
  representation updates on earlier tasks help or hurt *future* few-shot tasks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class MeanCI:
    mean: float
    ci95: float
    std: float
    n: int

    def as_dict(self) -> dict[str, float | int]:
        return {"mean": self.mean, "ci95": self.ci95, "std": self.std, "n": self.n}


def episode_summary(accs: np.ndarray | list[float]) -> MeanCI:
    """Mean and normal-approximation 95% CI over episodes."""
    a = np.asarray(accs, dtype=np.float64)
    if a.size == 0:
        raise ValueError("no episodes")
    std = float(a.std(ddof=1)) if a.size > 1 else 0.0
    return MeanCI(float(a.mean()), 1.96 * std / math.sqrt(a.size), std, int(a.size))


def seed_summary(values: np.ndarray | list[float]) -> MeanCI:
    """Mean, sample std and Student-t 95% CI across independent seeds."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        raise ValueError("no seeds")
    if v.size == 1:
        return MeanCI(float(v[0]), float("nan"), 0.0, 1)
    std = float(v.std(ddof=1))
    t = float(stats.t.ppf(0.975, df=v.size - 1))
    return MeanCI(float(v.mean()), t * std / math.sqrt(v.size), std, int(v.size))


def accuracy(pred: np.ndarray, target: np.ndarray) -> float:
    pred, target = np.asarray(pred), np.asarray(target)
    if pred.shape != target.shape or pred.size == 0:
        raise ValueError("pred/target shape mismatch or empty")
    return float((pred == target).mean())


def _check_square(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    if R.ndim != 2 or R.shape[0] != R.shape[1] or R.shape[0] < 1:
        raise ValueError("accuracy matrix must be square T x T")
    lower = np.tril(R)
    if np.isnan(lower).any():
        raise ValueError("accuracy matrix has NaN in its lower triangle")
    return R


def final_average_accuracy(R: np.ndarray) -> float:
    R = _check_square(R)
    return float(R[-1].mean())


def average_incremental_accuracy(R: np.ndarray) -> float:
    R = _check_square(R)
    T = R.shape[0]
    return float(np.mean([R[i, : i + 1].mean() for i in range(T)]))


def forgetting(R: np.ndarray) -> float:
    R = _check_square(R)
    T = R.shape[0]
    if T < 2:
        return 0.0
    return float(np.mean([R[j : T - 1, j].max() - R[T - 1, j] for j in range(T - 1)]))


def backward_transfer(R: np.ndarray) -> float:
    R = _check_square(R)
    T = R.shape[0]
    if T < 2:
        return 0.0
    return float(np.mean([R[T - 1, j] - R[j, j] for j in range(T - 1)]))


def forward_transfer(P: np.ndarray, baseline: np.ndarray) -> float:
    """GEM forward transfer. ``P[i, j]``: accuracy on task j after stage i (any j)."""
    P = np.asarray(P, dtype=np.float64)
    b = np.asarray(baseline, dtype=np.float64)
    T = P.shape[0]
    if P.shape != (T, T) or b.shape != (T,):
        raise ValueError("P must be T x T and baseline length T")
    if T < 2:
        return 0.0
    return float(np.mean([P[j - 1, j] - b[j] for j in range(1, T)]))


def continual_summary(R: np.ndarray) -> dict[str, float]:
    return {
        "final_acc": final_average_accuracy(R),
        "avg_incremental_acc": average_incremental_accuracy(R),
        "forgetting": forgetting(R),
        "bwt": backward_transfer(R),
    }


def label_efficiency_auc(shots: list[int], accs: list[float]) -> float:
    """Normalised area under accuracy-vs-log2(shots) curve (trapezoid), in [0, 1]."""
    if len(shots) != len(accs) or len(shots) < 2:
        raise ValueError("need >= 2 matching points")
    order = np.argsort(shots)
    x = np.log2(np.asarray(shots, dtype=np.float64)[order])
    y = np.asarray(accs, dtype=np.float64)[order]
    return float(np.trapezoid(y, x) / (x[-1] - x[0]))


def holm_adjust(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values (family-wise error control).

    Sort p ascending; adjusted p_(i) = max_{j<=i} min(1, (m - j) * p_(j)) with j 0-based.
    Reject H_(i) at level alpha iff its adjusted p < alpha.
    """
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for j, (name, p) in enumerate(items):
        if not 0.0 <= p <= 1.0 or math.isnan(p):
            raise ValueError(f"invalid p-value for {name!r}: {p}")
        running = max(running, min(1.0, (m - j) * p))
        out[name] = running
    return out
