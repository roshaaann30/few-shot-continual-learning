"""Episodic meta-training: Prototypical Networks and MAML.

Both learners adapt the tunable ``top`` (ResNet-18 ``layer4``) on *base* classes only,
select the checkpoint with the best accuracy on *validation-class* episodes, and are then
evaluated on *novel-class* episodes they have never seen.

MAML (Finn et al., 2017) is implemented exactly, with ``torch.func.functional_call``:

* inner loop: ``theta'_i = theta - alpha * grad_theta L_support(theta)`` for a chosen
  subset of parameters (``inner="all"``: layer4 + head = full MAML; ``inner="head"``:
  linear head only = ANIL, Raghu et al., 2020);
* outer loop: ``theta <- theta - beta * grad_theta sum_i L_query(theta'_i)``;
* ``second_order=True`` back-propagates through the inner-loop gradients
  (``create_graph=True``); ``False`` gives first-order MAML (FOMAML), where the inner
  gradients are treated as constants.

The head initialisation ``W0, b0`` is meta-learned as in the original MAML. Because
episode labels are randomly permuted, the learned head init carries no class identity;
this is a known weakness of vanilla MAML in N-way classification and is reported.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call

from fscl.data.episodes import Episode, EpisodeSampler
from fscl.fewshot.core import compute_prototypes, set_bn_eval, squared_euclidean_logits
from fscl.utils import Timer

log = logging.getLogger(__name__)


@dataclass
class MetaTrainResult:
    best_val_acc: float
    best_iteration: int
    history: list[dict[str, float]] = field(default_factory=list)
    train_seconds: float = 0.0


def _gather(
    feats: torch.Tensor, ep: Episode, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        feats[ep.support_idx].to(device).float(),
        ep.support_y.to(device),
        feats[ep.query_idx].to(device).float(),
        ep.query_y.to(device),
    )


class ProtoNetLearner:
    """Prototypical Networks (Snell et al., 2017) with squared Euclidean distance."""

    def __init__(
        self, top: nn.Module, device: torch.device, lr: float = 1e-4, normalize: bool = False
    ) -> None:
        self.top = top.to(device)
        self.device = device
        self.normalize = normalize
        self.opt = torch.optim.Adam(self.top.parameters(), lr=lr)

    def episode_loss(
        self, s: torch.Tensor, sy: torch.Tensor, q: torch.Tensor, qy: torch.Tensor, n_way: int
    ) -> tuple[torch.Tensor, float]:
        emb = self.top(torch.cat([s, q]))
        if self.normalize:
            emb = F.normalize(emb, dim=1)
        s_emb, q_emb = emb[: len(s)], emb[len(s) :]
        logits = squared_euclidean_logits(q_emb, compute_prototypes(s_emb, sy, n_way))
        loss = F.cross_entropy(logits, qy)
        return loss, float((logits.argmax(1) == qy).float().mean())

    def train_step(self, feats: torch.Tensor, ep: Episode, n_way: int) -> tuple[float, float]:
        self.top.train()
        set_bn_eval(self.top)
        s, sy, q, qy = _gather(feats, ep, self.device)
        loss, acc = self.episode_loss(s, sy, q, qy, n_way)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite ProtoNet loss")
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return float(loss), acc

    @torch.no_grad()
    def predict(self, feats: torch.Tensor, ep: Episode, n_way: int) -> torch.Tensor:
        self.top.eval()
        s, sy, q, _ = _gather(feats, ep, self.device)
        s_emb, q_emb = self.top(s), self.top(q)
        if self.normalize:
            s_emb, q_emb = F.normalize(s_emb, dim=1), F.normalize(q_emb, dim=1)
        return squared_euclidean_logits(q_emb, compute_prototypes(s_emb, sy, n_way)).argmax(1)


class MAMLModel(nn.Module):
    """Feature module followed by a linear N-way head."""

    def __init__(self, top: nn.Module, feature_dim: int, n_way: int) -> None:
        super().__init__()
        self.top = top
        self.head = nn.Linear(feature_dim, n_way)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.top(x))


class MAMLLearner:
    def __init__(
        self,
        top: nn.Module,
        feature_dim: int,
        n_way: int,
        device: torch.device,
        inner: str = "all",
        inner_lr: float = 0.01,
        inner_steps: int = 5,
        outer_lr: float = 1e-4,
        second_order: bool = True,
        meta_batch: int = 2,
        inner_lr_top: float | None = None,
        max_grad_norm: float = 10.0,
    ) -> None:
        if inner not in ("all", "head"):
            raise ValueError("inner must be 'all' or 'head'")
        self.model = MAMLModel(top, feature_dim, n_way).to(device)
        self.device, self.n_way = device, n_way
        self.inner, self.inner_lr, self.inner_steps = inner, inner_lr, inner_steps
        # Pretrained conv weights need a much smaller inner step than the zero-initialised
        # head; one shared step size made second-order MAML diverge on layer4.
        self.inner_lr_top = inner_lr if inner_lr_top is None else inner_lr_top
        self.max_grad_norm = max_grad_norm
        self.second_order, self.meta_batch = second_order, meta_batch
        self.opt = torch.optim.Adam(self.model.parameters(), lr=outer_lr)
        self.buffers = dict(self.model.named_buffers())

    def _inner_names(self) -> list[str]:
        names = [n for n, _ in self.model.named_parameters()]
        return names if self.inner == "all" else [n for n in names if n.startswith("head.")]

    def adapt(
        self, s: torch.Tensor, sy: torch.Tensor, create_graph: bool
    ) -> dict[str, torch.Tensor]:
        """Inner loop. Returns adapted parameters (a differentiable function of theta)."""
        params: dict[str, torch.Tensor] = dict(self.model.named_parameters())
        names = self._inner_names()
        for _ in range(self.inner_steps):
            logits = functional_call(self.model, ({**params, **self.buffers}), (s,))
            loss = F.cross_entropy(logits, sy)
            grads = torch.autograd.grad(loss, [params[n] for n in names], create_graph=create_graph)
            params = {**params}
            for n, g in zip(names, grads, strict=True):
                if not create_graph:
                    g = g.detach()
                lr = self.inner_lr if n.startswith("head.") else self.inner_lr_top
                params[n] = params[n] - lr * g
        return params

    def outer_loss(
        self, episodes: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
    ) -> tuple[torch.Tensor, float]:
        total = torch.zeros((), device=self.device)
        accs = []
        for s, sy, q, qy in episodes:
            adapted = self.adapt(s, sy, create_graph=self.second_order)
            logits = functional_call(self.model, ({**adapted, **self.buffers}), (q,))
            total = total + F.cross_entropy(logits, qy)
            accs.append(float((logits.argmax(1) == qy).float().mean()))
        return total / len(episodes), float(np.mean(accs))

    def train_step(self, feats: torch.Tensor, sampler: EpisodeSampler) -> tuple[float, float]:
        self.model.train()
        set_bn_eval(self.model)
        batch = [_gather(feats, sampler.sample(), self.device) for _ in range(self.meta_batch)]
        loss, acc = self.outer_loss(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite MAML outer loss")
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        self.opt.step()
        return float(loss), acc

    def predict(self, feats: torch.Tensor, ep: Episode, n_way: int) -> torch.Tensor:
        if n_way != self.n_way:
            raise ValueError(f"MAML head was meta-trained for {self.n_way}-way")
        self.model.eval()
        s, sy, q, _ = _gather(feats, ep, self.device)
        with torch.enable_grad():
            adapted = self.adapt(s, sy, create_graph=False)
        with torch.no_grad():
            adapted = {k: v.detach() for k, v in adapted.items()}
            return functional_call(self.model, ({**adapted, **self.buffers}), (q,)).argmax(1)


def episodic_accuracy(
    predict: Callable[[Episode], torch.Tensor], sampler: EpisodeSampler, n_episodes: int
) -> list[float]:
    accs = []
    for _ in range(n_episodes):
        ep = sampler.sample()
        pred = predict(ep).cpu()
        accs.append(float((pred == ep.query_y).float().mean()))
    return accs


def meta_train(
    step: Callable[[], tuple[float, float]],
    validate: Callable[[], float],
    module: nn.Module,
    iterations: int,
    val_every: int,
) -> tuple[MetaTrainResult, dict[str, torch.Tensor]]:
    """Generic meta-training loop with validation-based checkpoint selection.

    Returns the best state dict (by validation accuracy; never by test accuracy).
    """
    timer = Timer()
    best = MetaTrainResult(best_val_acc=validate(), best_iteration=0)
    best_state = copy.deepcopy(module.state_dict())
    best.history.append({"iteration": 0, "val_acc": best.best_val_acc})
    losses: list[float] = []
    for it in range(1, iterations + 1):
        with timer.measure():
            loss, _ = step()
        losses.append(loss)
        if it % val_every == 0 or it == iterations:
            val = validate()
            best.history.append(
                {"iteration": it, "val_acc": val, "train_loss": float(np.mean(losses))}
            )
            log.info("meta-train it=%d loss=%.4f val_acc=%.4f", it, np.mean(losses), val)
            losses.clear()
            if val > best.best_val_acc:
                best.best_val_acc, best.best_iteration = val, it
                best_state = copy.deepcopy(module.state_dict())
    best.train_seconds = timer.elapsed
    return best, best_state
