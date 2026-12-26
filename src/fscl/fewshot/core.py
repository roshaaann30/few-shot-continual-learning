"""Few-shot primitives and episode-level adaptation methods.

All methods consume *trunk features* (see :mod:`fscl.models.backbones`) and a ``top``
module, and return query predictions for one episode. They never see query labels.

Implemented methods (all reproduced from the literature):

* :func:`prototype_predict` — nearest class mean (Snell et al., 2017 at test time;
  "SimpleShot", Wang et al., 2019, with L2-normalised features).
* :func:`linear_probe_predict` — multinomial logistic regression on frozen embeddings
  (Tian et al., 2020).
* :func:`finetune_predict` — fine-tune ``layer4`` plus a cosine classifier initialised from
  the prototypes on the support set (Chen et al., 2019, "Baseline++" style).
"""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn


def set_bn_eval(module: nn.Module) -> None:
    """Freeze BatchNorm statistics: support sets of 5-50 images give unusable batch stats."""
    for m in module.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def compute_prototypes(emb: torch.Tensor, y: torch.Tensor, n_way: int) -> torch.Tensor:
    """Class means ``[n_way, d]``. Raises if a class has no support example."""
    counts = torch.bincount(y, minlength=n_way)
    if (counts == 0).any() or counts.numel() != n_way:
        raise ValueError(f"every class needs >=1 support example; counts={counts.tolist()}")
    protos = torch.zeros(n_way, emb.shape[1], device=emb.device, dtype=emb.dtype)
    protos.index_add_(0, y, emb)
    return protos / counts.unsqueeze(1).to(emb.dtype)


def squared_euclidean_logits(q: torch.Tensor, protos: torch.Tensor) -> torch.Tensor:
    """``-||q - p||^2`` computed stably via ``torch.cdist``."""
    return -torch.cdist(q, protos).pow(2)


@torch.no_grad()
def embed(
    top: nn.Module, feats: torch.Tensor, device: torch.device, batch_size: int = 256
) -> torch.Tensor:
    top.to(device).eval()
    outs = [
        top(feats[i : i + batch_size].to(device).float()) for i in range(0, len(feats), batch_size)
    ]
    return torch.cat(outs)


@torch.no_grad()
def prototype_predict(
    s_emb: torch.Tensor, s_y: torch.Tensor, q_emb: torch.Tensor, n_way: int, normalize: bool = True
) -> torch.Tensor:
    if normalize:
        s_emb, q_emb = F.normalize(s_emb, dim=1), F.normalize(q_emb, dim=1)
    protos = compute_prototypes(s_emb, s_y, n_way)
    return squared_euclidean_logits(q_emb, protos).argmax(1)


def linear_probe_predict(
    s_emb: torch.Tensor,
    s_y: torch.Tensor,
    q_emb: torch.Tensor,
    n_way: int,
    steps: int = 100,
    lr: float = 0.1,
    weight_decay: float = 1e-3,
) -> torch.Tensor:
    """L2-regularised multinomial logistic regression on L2-normalised embeddings.

    Full-batch Adam for a fixed number of steps. The objective is convex; measured on 50
    MVTec 5-way 5-shot episodes, 100 Adam steps end within 1.4e-5 (mean) of the LBFGS
    objective, give identical query predictions, and take ~3x less time (210 vs 644 ms).
    """
    s, q = F.normalize(s_emb, dim=1), F.normalize(q_emb, dim=1)
    clf = nn.Linear(s.shape[1], n_way).to(s.device)
    opt = torch.optim.Adam(clf.parameters(), lr=lr)
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad()
            loss = F.cross_entropy(clf(s), s_y) + weight_decay * clf.weight.pow(2).sum()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return clf(q).argmax(1)


class CosineClassifier(nn.Module):
    """Scaled cosine-similarity classifier (Gidaris & Komodakis, 2018; Chen et al., 2019)."""

    def __init__(self, weight: torch.Tensor, scale: float = 10.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight.clone())
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * F.normalize(x, dim=1) @ F.normalize(self.weight, dim=1).t()


def finetune_predict(
    top: nn.Module,
    s_feats: torch.Tensor,
    s_y: torch.Tensor,
    q_feats: torch.Tensor,
    n_way: int,
    device: torch.device,
    steps: int = 50,
    lr_top: float = 1e-4,
    lr_head: float = 1e-2,
    tune_top: bool = True,
    weight_decay: float = 0.0,
    s_views: torch.Tensor | None = None,
    gen: torch.Generator | None = None,
) -> torch.Tensor:
    """Fine-tune a copy of ``top`` + cosine head on the support set only.

    With ``s_views`` (``[V, n, ...]``, augmented views of the support images, view 0 =
    ``s_feats``) every step trains on a freshly drawn view of each support image, and the
    head is initialised from the prototypes of all views.
    """
    model = copy.deepcopy(top).to(device)
    s_feats, q_feats = s_feats.to(device).float(), q_feats.to(device).float()
    s_y = s_y.to(device)
    views = None if s_views is None or len(s_views) == 1 else s_views.to(device).float()
    with torch.no_grad():
        model.eval()
        if views is None:
            protos = compute_prototypes(model(s_feats), s_y, n_way)
        else:
            protos = compute_prototypes(model(views.flatten(0, 1)), s_y.repeat(len(views)), n_way)
        head = CosineClassifier(protos).to(device)
    groups: list[dict[str, object]] = [{"params": head.parameters(), "lr": lr_head}]
    if tune_top:
        groups.append({"params": model.parameters(), "lr": lr_top})
    else:
        model.requires_grad_(False)
    opt = torch.optim.Adam(groups, weight_decay=weight_decay)
    model.train()
    set_bn_eval(model)
    rows = torch.arange(len(s_y), device=device)
    for _ in range(steps):
        x = s_feats
        if views is not None:
            pick = torch.randint(len(views), (len(s_y),), generator=gen).to(device)
            x = views[pick, rows]
        opt.zero_grad()
        F.cross_entropy(head(model(x)), s_y).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return head(model(q_feats)).argmax(1)
