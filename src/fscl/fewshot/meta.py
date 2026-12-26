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

Adaptation (documented deviation from vanilla MAML): the linear head is zero-initialised
for every episode instead of meta-learned (Kao et al., 2022), so one meta-trained model
serves any N-way setting; the inner/outer loops are otherwise exactly MAML.
"""

from __future__ import annotations

import contextlib
import copy
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call
from torch.nn.attention import SDPBackend, sdpa_kernel

from fscl.data.episodes import Episode, EpisodeSampler
from fscl.fewshot.core import compute_prototypes, set_bn_eval, squared_euclidean_logits
from fscl.utils import Timer

log = logging.getLogger(__name__)


class Features(Protocol):
    """Anything indexable like a feature tensor: a tensor, or an augmented-view indexer."""

    def __getitem__(self, idx: Any) -> torch.Tensor: ...


@dataclass
class MetaTrainResult:
    best_val_acc: float
    best_iteration: int
    history: list[dict[str, float]] = field(default_factory=list)
    # Best checkpoint *after* some training (iteration >= 1). Selection may legitimately keep
    # iteration 0 (no training); studies of "a meta-trained network" need this one (D19).
    best_trained_val_acc: float = float("-inf")
    best_trained_iteration: int = -1
    train_seconds: float = 0.0
    # Why the returned checkpoint was chosen, so that keeping the untrained weights is never
    # silent: "trained_best", "untrained_initial_best" or "no_training_requested".
    selection_reason: str = ""
    selected_untrained: bool = False
    gain_over_initial: float = 0.0  # best_val_acc - validation accuracy at iteration 0
    iterations_run: int = 0
    stopped_early: bool = False
    # Best checkpoint among iterations <= B, for each requested budget B (convergence study).
    budget_best: dict[str, dict[str, float]] = field(default_factory=dict)


def _gather(
    feats: Features, ep: Episode, device: torch.device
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
        self,
        top: nn.Module,
        device: torch.device,
        lr: float = 1e-4,
        normalize: bool = False,
        weight_decay: float = 0.0,
    ) -> None:
        self.top = top.to(device)
        self.device = device
        self.normalize = normalize
        self.opt = torch.optim.Adam(self.top.parameters(), lr=lr, weight_decay=weight_decay)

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

    def train_step(self, feats: Features, ep: Episode, n_way: int) -> tuple[float, float]:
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


class MAMLLearner:
    """MAML / FOMAML / ANIL over ``top`` with a per-episode zero-initialised linear head.

    The head is *not* meta-learned: every episode starts from ``W = 0, b = 0`` of shape
    ``[n_way, d]`` (the "zeroing trick", Kao et al., 2022). Under random label permutation a
    meta-learned head initialisation carries no class information, and zeroing makes the
    learner usable for any N. All meta-learned parameters are in ``top``.
    """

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
        weight_decay: float = 0.0,
        episodes_per_backward: int = 1,
    ) -> None:
        if inner not in ("all", "head"):
            raise ValueError("inner must be 'all' or 'head'")
        self.top = top.to(device)
        self.feature_dim = feature_dim
        self.device, self.n_way = device, n_way  # n_way used for meta-training episodes
        self.inner, self.inner_lr, self.inner_steps = inner, inner_lr, inner_steps
        # Pretrained conv weights need a much smaller inner step than the zero-initialised
        # head; one shared step size made second-order MAML diverge on layer4.
        self.inner_lr_top = inner_lr if inner_lr_top is None else inner_lr_top
        self.max_grad_norm = max_grad_norm
        self.second_order, self.meta_batch = second_order, meta_batch
        # Gradient accumulation: the second-order graph of every episode in a chunk is
        # held until backward, so at most this many episodes are alive at once. The
        # summed gradient equals that of the full meta-batch (it only bounds memory).
        # Episodes are processed sequentially anyway, so 1 costs no parallelism.
        self.episodes_per_backward = max(1, episodes_per_backward)
        self.opt = torch.optim.Adam(self.top.parameters(), lr=outer_lr, weight_decay=weight_decay)
        self.buffers = dict(self.top.named_buffers())

    @property
    def model(self) -> nn.Module:
        """The meta-learned module (for checkpointing / state selection)."""
        return self.top

    def logits(self, params: dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
        top_params = {k[4:]: v for k, v in params.items() if k.startswith("top.")}
        feats = functional_call(self.top, {**top_params, **self.buffers}, (x,))
        return F.linear(feats, params["head.weight"], params["head.bias"])

    def adapt(
        self, s: torch.Tensor, sy: torch.Tensor, create_graph: bool, n_way: int | None = None
    ) -> dict[str, torch.Tensor]:
        """Inner loop. Returns adapted parameters (a differentiable function of theta)."""
        n = n_way if n_way is not None else int(sy.max()) + 1
        params: dict[str, torch.Tensor] = {f"top.{k}": v for k, v in self.top.named_parameters()}
        params["head.weight"] = torch.zeros(
            n, self.feature_dim, device=s.device, requires_grad=True
        )
        params["head.bias"] = torch.zeros(n, device=s.device, requires_grad=True)
        names = list(params) if self.inner == "all" else ["head.weight", "head.bias"]
        for _ in range(self.inner_steps):
            loss = F.cross_entropy(self.logits(params, s), sy)
            grads = torch.autograd.grad(loss, [params[k] for k in names], create_graph=create_graph)
            params = {**params}
            for k, g in zip(names, grads, strict=True):
                if not create_graph:
                    g = g.detach()
                lr = self.inner_lr if k.startswith("head.") else self.inner_lr_top
                params[k] = params[k] - lr * g
        return params

    def outer_loss(
        self, episodes: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
    ) -> tuple[torch.Tensor, float]:
        total = torch.zeros((), device=self.device)
        accs = []
        # Second-order MAML differentiates through the inner-loop gradients. The fused
        # attention kernels (flash / memory-efficient) have no double backward, so a ViT
        # top must run on the math kernel here; conv tops have no attention to affect.
        for s, sy, q, qy in episodes:
            with sdpa_kernel(SDPBackend.MATH) if self.second_order else contextlib.nullcontext():
                adapted = self.adapt(s, sy, create_graph=self.second_order)
                logits = self.logits(adapted, q)
            total = total + F.cross_entropy(logits, qy)
            accs.append(float((logits.argmax(1) == qy).float().mean()))
        return total / len(episodes), float(np.mean(accs))

    def train_step(self, feats: Features, sampler: EpisodeSampler) -> tuple[float, float]:
        self.top.train()
        set_bn_eval(self.top)
        episodes = [sampler.sample() for _ in range(self.meta_batch)]
        self.opt.zero_grad()
        total, accs, step = 0.0, [], self.episodes_per_backward
        for i in range(0, len(episodes), step):
            chunk = [_gather(feats, ep, self.device) for ep in episodes[i : i + step]]
            loss, acc = self.outer_loss(chunk)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite MAML outer loss")
            # outer_loss averages over its chunk; reweight so the sum is the batch mean
            (loss * (len(chunk) / len(episodes))).backward()
            total += float(loss) * len(chunk)
            accs.append(acc * len(chunk))
        torch.nn.utils.clip_grad_norm_(self.top.parameters(), self.max_grad_norm)
        self.opt.step()
        return total / len(episodes), float(sum(accs) / len(episodes))

    def copy_with_state(self, state: dict[str, torch.Tensor]) -> MAMLLearner:
        """An independent learner for prediction with ``state`` loaded (not for training)."""
        other = copy.copy(self)
        other.top = copy.deepcopy(self.top)
        other.top.load_state_dict(state)
        other.buffers = dict(other.top.named_buffers())
        return other

    def predict(self, feats: torch.Tensor, ep: Episode, n_way: int) -> torch.Tensor:
        self.top.eval()
        s, sy, q, _ = _gather(feats, ep, self.device)
        with torch.enable_grad():
            adapted = self.adapt(s, sy, create_graph=False, n_way=n_way)
        with torch.no_grad():
            adapted = {k: v.detach() for k, v in adapted.items()}
            return self.logits(adapted, q).argmax(1)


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
    trained_state: dict[str, dict[str, torch.Tensor]] | None = None,
    patience: int | None = None,
    budgets: tuple[int, ...] = (),
    budget_states: dict[int, dict[str, torch.Tensor]] | None = None,
) -> tuple[MetaTrainResult, dict[str, torch.Tensor]]:
    """Generic meta-training loop with validation-based checkpoint selection.

    Returns the best state dict (by validation accuracy; never by test accuracy). If
    ``trained_state`` is given, its ``"state"`` entry receives the best state among
    iterations >= 1, i.e. excluding the untrained starting point.

    Safeguards: a non-finite validation accuracy raises instead of being compared; the
    result records why its checkpoint was selected and flags (and logs) a selection of the
    untrained starting point. ``patience`` stops training after that many consecutive
    validations without a new best. For each budget ``B`` in ``budgets``, ``budget_states``
    receives the best state among iterations <= B and ``budget_best`` its iteration and
    validation accuracy; a budget beyond an early stop gets the final best.
    """

    def checked(val: float, it: int) -> float:
        if not math.isfinite(val):
            raise FloatingPointError(f"non-finite validation accuracy {val} at iteration {it}")
        return float(val)

    timer = Timer()
    initial = checked(validate(), 0)
    best = MetaTrainResult(best_val_acc=initial, best_iteration=0)
    best_state = copy.deepcopy(module.state_dict())
    best.history.append({"iteration": 0, "val_acc": initial})
    pending = sorted(b for b in set(budgets) if b >= 1)

    def close_budgets(upto: int) -> None:
        while pending and pending[0] <= upto:
            b = pending.pop(0)
            best.budget_best[str(b)] = {
                "iteration": best.best_iteration,
                "val_acc": best.best_val_acc,
            }
            if budget_states is not None:
                budget_states[b] = copy.deepcopy(best_state)

    losses: list[float] = []
    stale = 0
    it = 0
    for it in range(1, iterations + 1):
        with timer.measure():
            loss, _ = step()
        losses.append(loss)
        if it % val_every == 0 or it == iterations:
            val = checked(validate(), it)
            best.history.append(
                {"iteration": it, "val_acc": val, "train_loss": float(np.mean(losses))}
            )
            log.info("meta-train it=%d loss=%.4f val_acc=%.4f", it, np.mean(losses), val)
            losses.clear()
            if val > best.best_val_acc:
                best.best_val_acc, best.best_iteration = val, it
                best_state = copy.deepcopy(module.state_dict())
                stale = 0
            else:
                stale += 1
            if val > best.best_trained_val_acc:
                best.best_trained_val_acc, best.best_trained_iteration = val, it
                if trained_state is not None:
                    trained_state["state"] = copy.deepcopy(module.state_dict())
            close_budgets(it)
            if patience is not None and stale >= patience:
                best.stopped_early = it < iterations
                break
    close_budgets(10**12)  # budgets past an early stop (or past ``iterations``)
    best.iterations_run = it
    best.train_seconds = timer.elapsed
    best.gain_over_initial = best.best_val_acc - initial
    if iterations == 0:
        best.selection_reason = "no_training_requested"
    elif best.best_iteration == 0:
        best.selection_reason, best.selected_untrained = "untrained_initial_best", True
        log.warning(
            "validation never beat the untrained start (%.4f; best after training %.4f at "
            "iteration %d): keeping the initial weights",
            initial,
            best.best_trained_val_acc,
            best.best_trained_iteration,
        )
    else:
        best.selection_reason = "trained_best"
    return best, best_state
