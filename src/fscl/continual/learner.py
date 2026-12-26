"""Class-incremental continual learner with interchangeable per-session update strategies.

State shared by all strategies
------------------------------
* ``top``: tunable feature block (ResNet-18 ``layer4``) on top of the frozen, cached trunk;
* ``head``: cosine classifier whose rows grow as classes arrive; a new class row is
  *imprinted* with the normalised mean embedding of its support shots (Qi et al., 2018);
* ``buffer``: class-balanced exemplar memory with a fixed total budget;
* ``fisher``/``anchor``: online-EWC importance and reference weights for ``top``.

Because every strategy reads and writes the same state, a different strategy can be used at
each session -- which is what the adaptive selector (:mod:`fscl.adaptive`) relies on.

Strategies (``learn_session(..., strategy=...)``)
-------------------------------------------------
``ncm``       imprint new class rows only; representation untouched (no gradient steps).
``finetune``  imprint, then train top+head on the new session data only (naive baseline).
``replay``    as finetune, mixing a class-balanced batch from the exemplar buffer
              (experience replay, Chaudhry et al., 2019).
``ewc``       as finetune, plus ``lambda/2 * sum_k F_k (theta_k - theta*_k)^2`` over layer4
              and the existing head rows (online EWC, Kirkpatrick et al., 2017; Schwarz et
              al., 2018).
``lwf``       as finetune, plus distillation of the previous model's old-class logits
              (Li & Hoiem, 2017), temperature 2.
``replay_ewc`` replay and EWC combined (ablation).

``JointTrainer`` (upper bound) retrains from the initial weights on all data seen so far.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from fscl.fewshot.core import CosineClassifier, set_bn_eval
from fscl.utils import Timer

log = logging.getLogger(__name__)

STRATEGIES = ("ncm", "finetune", "replay", "ewc", "lwf", "replay_ewc")


@dataclass(frozen=True)
class CLConfig:
    steps: int = 60
    lr_top: float = 1e-4
    lr_head: float = 1e-2
    memory_per_class: int = 2
    replay_batch: int = 32
    ewc_lambda: float = 100.0
    ewc_gamma: float = 1.0  # online-EWC decay of past Fisher
    lwf_alpha: float = 1.0
    lwf_temperature: float = 2.0
    cosine_scale: float = 10.0
    maintain_fisher: bool = False  # compute Fisher every session (needed by the selector)


@dataclass
class SessionLog:
    session: int
    strategy: str
    new_classes: list[int]
    adapt_seconds: float
    steps: int
    final_loss: float
    buffer_size: int


class ExemplarBuffer:
    """Class-balanced memory storing *indices* into the feature store.

    Each class keeps up to ``per_class`` exemplars chosen uniformly at random from its
    training shots (random selection is a strong baseline at small budgets; Chaudhry et
    al., 2019). Raw-image storage cost is reported via :meth:`nbytes`.
    """

    def __init__(self, per_class: int, seed: int) -> None:
        if per_class < 0:
            raise ValueError("per_class must be >= 0")
        self.per_class = per_class
        self.items: dict[int, np.ndarray] = {}
        self.rng = np.random.default_rng(seed)

    def add(self, idx: np.ndarray, labels: np.ndarray) -> None:
        for c in np.unique(labels):
            pool = idx[labels == c]
            k = min(self.per_class, len(pool))
            self.items[int(c)] = self.rng.choice(pool, size=k, replace=False)

    def __len__(self) -> int:
        return int(sum(len(v) for v in self.items.values()))

    def all(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.items:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        idx = np.concatenate(list(self.items.values()))
        lab = np.concatenate([np.full(len(v), c) for c, v in self.items.items()])
        return idx.astype(np.int64), lab.astype(np.int64)

    def sample(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        idx, lab = self.all()
        if len(idx) == 0:
            return idx, lab
        pick = self.rng.choice(len(idx), size=min(n, len(idx)), replace=False)
        return idx[pick], lab[pick]

    def nbytes(self, bytes_per_item: int) -> int:
        return len(self) * bytes_per_item


class ContinualLearner:
    def __init__(
        self,
        top: nn.Module,
        feature_dim: int,
        feats: torch.Tensor,
        device: torch.device,
        cfg: CLConfig,
        seed: int,
    ) -> None:
        self.top = copy.deepcopy(top).to(device)
        # trunk features for *all* images, kept on the device (fp16, ~100 KB/image)
        self.feats = feats.to(device)
        self.device, self.cfg = device, cfg
        self.feature_dim = feature_dim
        self.head = CosineClassifier(torch.empty(0, feature_dim), cfg.cosine_scale).to(device)
        self.class_map: dict[int, int] = {}  # dataset label -> head row
        self.buffer = ExemplarBuffer(cfg.memory_per_class, seed)
        self.fisher: dict[str, torch.Tensor] = {}
        self.anchor: dict[str, torch.Tensor] = {}
        self.history: list[SessionLog] = []

    def __deepcopy__(self, memo: dict[int, object]) -> ContinualLearner:
        """Copy all learner state but *share* the read-only feature store (branching)."""
        new = self.__class__.__new__(self.__class__)
        memo[id(self)] = new
        memo[id(self.feats)] = self.feats
        for k, v in self.__dict__.items():
            setattr(new, k, copy.deepcopy(v, memo))
        return new

    # ------------------------------------------------------------------ helpers
    def _x(self, idx: np.ndarray) -> torch.Tensor:
        return self.feats[torch.as_tensor(idx)].to(self.device).float()

    def _rows(self, labels: np.ndarray) -> torch.Tensor:
        return torch.as_tensor([self.class_map[int(c)] for c in labels], device=self.device)

    @torch.no_grad()
    def embed(self, idx: np.ndarray) -> torch.Tensor:
        self.top.eval()
        out = [self.top(self._x(idx[i : i + 256])) for i in range(0, len(idx), 256)]
        return torch.cat(out) if out else torch.empty(0, self.feature_dim, device=self.device)

    @torch.no_grad()
    def _imprint(self, idx: np.ndarray, labels: np.ndarray) -> list[int]:
        new = [int(c) for c in np.unique(labels) if int(c) not in self.class_map]
        if not new:
            return []
        emb = F.normalize(self.embed(idx), dim=1)
        rows = [emb[torch.as_tensor(labels == c, device=self.device)].mean(0) for c in new]
        weight = torch.cat([self.head.weight.data, torch.stack(rows)])
        self.head.weight = nn.Parameter(weight)
        for c in new:
            self.class_map[c] = len(self.class_map)
        return new

    def _ewc_params(self) -> dict[str, torch.Tensor]:
        """Parameters protected by EWC: ``layer4`` *and* the classifier head.

        Protecting only the representation is not enough here: with few-shot sessions the
        dominant cause of forgetting is the head (old-class rows only receive "push away"
        gradients from new-class data). Old head rows are anchored like any other weight.
        """
        params: dict[str, torch.Tensor] = {f"top.{n}": p for n, p in self.top.named_parameters()}
        params["head.weight"] = self.head.weight
        return params

    def _ewc_penalty(self) -> torch.Tensor:
        if not self.fisher:
            return torch.zeros((), device=self.device)
        pen = torch.zeros((), device=self.device)
        for n, p in self._ewc_params().items():
            anchor = self.anchor[n]
            cur = p[: anchor.shape[0]] if n == "head.weight" else p  # only rows that existed
            pen = pen + (self.fisher[n] * (cur - anchor).pow(2)).sum()
        return 0.5 * self.cfg.ewc_lambda * pen

    def _update_fisher(self, idx: np.ndarray, labels: np.ndarray) -> None:
        """Diagonal empirical Fisher of the CE loss (per-sample squared gradients)."""
        self.top.eval()
        params = self._ewc_params()
        fisher = {n: torch.zeros_like(p) for n, p in params.items()}
        rows = self._rows(labels)
        for i in range(len(idx)):
            self.top.zero_grad(set_to_none=True)
            self.head.zero_grad(set_to_none=True)
            loss = F.cross_entropy(self.head(self.top(self._x(idx[i : i + 1]))), rows[i : i + 1])
            loss.backward()
            for n, p in params.items():
                if p.grad is not None:
                    fisher[n] += p.grad.detach().pow(2)
        for n in fisher:
            fisher[n] /= max(len(idx), 1)
            old = self.fisher.get(n)
            if old is not None and old.shape != fisher[n].shape:  # head grew: pad old rows
                old = torch.cat(
                    [old, old.new_zeros(fisher[n].shape[0] - old.shape[0], *old.shape[1:])]
                )
            self.fisher[n] = fisher[n] if old is None else self.cfg.ewc_gamma * old + fisher[n]
        self.anchor = {n: p.detach().clone() for n, p in params.items()}
        self.top.zero_grad(set_to_none=True)
        self.head.zero_grad(set_to_none=True)

    # ------------------------------------------------------------------ learning
    def learn_session(self, idx: np.ndarray, labels: np.ndarray, strategy: str) -> SessionLog:
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}")
        if len(idx) == 0:
            raise ValueError("empty session")
        timer = Timer()
        final_loss = float("nan")
        steps = 0
        with timer.measure():
            n_old = len(self.class_map)
            old_model = (copy.deepcopy(self.top).eval(), self.head.weight.detach()[:n_old].clone())
            new = self._imprint(idx, labels)
            if strategy != "ncm":
                final_loss = self._train(idx, labels, strategy, n_old, old_model)
                steps = self.cfg.steps
            if strategy in ("ewc", "replay_ewc") or self.cfg.maintain_fisher:
                # With ``maintain_fisher`` the importance estimate stays valid whichever
                # strategy ran, so the adaptive selector can switch to EWC at any session.
                self._update_fisher(idx, labels)
            self.buffer.add(idx, labels)
        entry = SessionLog(
            len(self.history), strategy, new, timer.elapsed, steps, final_loss, len(self.buffer)
        )
        self.history.append(entry)
        return entry

    def _train(
        self,
        idx: np.ndarray,
        labels: np.ndarray,
        strategy: str,
        n_old: int,
        old_model: tuple[nn.Module, torch.Tensor],
    ) -> float:
        cfg = self.cfg
        opt = torch.optim.Adam(
            [
                {"params": self.top.parameters(), "lr": cfg.lr_top},
                {"params": self.head.parameters(), "lr": cfg.lr_head},
            ]
        )
        x_new, y_new = self._x(idx), self._rows(labels)
        use_replay = strategy in ("replay", "replay_ewc") and len(self.buffer) > 0
        use_ewc = strategy in ("ewc", "replay_ewc")
        use_lwf = strategy == "lwf" and n_old > 0
        old_top, old_w = old_model
        loss = torch.zeros(())
        for _ in range(cfg.steps):
            self.top.train()
            set_bn_eval(self.top)
            x, y = x_new, y_new
            if use_replay:
                r_idx, r_lab = self.buffer.sample(cfg.replay_batch)
                x = torch.cat([x, self._x(r_idx)])
                y = torch.cat([y, self._rows(r_lab)])
            emb = self.top(x)
            logits = self.head(emb)
            loss = F.cross_entropy(logits, y)
            if use_ewc:
                loss = loss + self._ewc_penalty()
            if use_lwf:
                T = cfg.lwf_temperature
                with torch.no_grad():
                    old_logits = (
                        cfg.cosine_scale
                        * F.normalize(old_top(x), dim=1)
                        @ F.normalize(old_w, dim=1).t()
                    )
                loss = loss + cfg.lwf_alpha * T * T * F.kl_div(
                    F.log_softmax(logits[:, :n_old] / T, dim=1),
                    F.softmax(old_logits / T, dim=1),
                    reduction="batchmean",
                )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss in strategy {strategy}")
            opt.zero_grad()
            loss.backward()
            opt.step()
        return float(loss)

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def predict(self, idx: np.ndarray) -> np.ndarray:
        """Predicted *dataset labels* over all classes seen so far (single head)."""
        self.head.eval()
        logits = self.head(self.embed(idx))
        inv = np.array(sorted(self.class_map, key=self.class_map.__getitem__))
        return inv[logits.argmax(1).cpu().numpy()]

    def state(self) -> dict[str, object]:
        """Everything needed to continue exactly, as an independent copy.

        Includes the replay buffer's random state: without it a restored learner draws other
        exemplars than an uninterrupted one. Later training never changes a returned state.
        """
        return copy.deepcopy(
            {
                "top": self.top.state_dict(),
                "head": self.head.weight.detach().cpu(),
                "class_map": self.class_map,
                "buffer": self.buffer.items,
                "buffer_rng": self.buffer.rng.bit_generator.state,
                "fisher": self.fisher,
                "anchor": self.anchor,
                "history": [vars(h) for h in self.history],
            }
        )

    def load_state(self, state: dict[str, object]) -> None:
        state = copy.deepcopy(state)  # several learners may be restored from one state
        self.top.load_state_dict(state["top"])  # type: ignore[arg-type]
        w = state["head"]
        assert isinstance(w, torch.Tensor)
        self.head.weight = nn.Parameter(w.to(self.device))
        self.class_map = dict(state["class_map"])  # type: ignore[call-overload]
        self.buffer.items = dict(state["buffer"])  # type: ignore[call-overload]
        if "buffer_rng" in state:  # absent in states saved before it was recorded
            self.buffer.rng.bit_generator.state = state["buffer_rng"]  # type: ignore[assignment]
        self.fisher = state["fisher"]  # type: ignore[assignment]
        self.anchor = state["anchor"]  # type: ignore[assignment]
        self.history = [SessionLog(**h) for h in state["history"]]  # type: ignore[attr-defined]


@dataclass
class JointResult:
    adapt_seconds: float
    learner: ContinualLearner = field(repr=False)


def joint_upper_bound(
    top: nn.Module,
    feature_dim: int,
    feats: torch.Tensor,
    device: torch.device,
    cfg: CLConfig,
    seed: int,
    idx: np.ndarray,
    labels: np.ndarray,
    steps_per_session: int,
    n_sessions: int,
) -> JointResult:
    """Offline training on all data seen so far, from the initial weights (upper bound).

    Uses ``steps_per_session * n_sessions`` steps so that the total gradient budget equals
    that of the sequential learners.
    """
    jcfg = CLConfig(
        **{
            **vars(cfg),
            "steps": steps_per_session * n_sessions,
            "memory_per_class": 0,
            "maintain_fisher": False,
        }
    )
    learner = ContinualLearner(top, feature_dim, feats, device, jcfg, seed)
    log_ = learner.learn_session(idx, labels, "finetune")
    return JointResult(log_.adapt_seconds, learner)
