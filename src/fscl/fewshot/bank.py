"""Feature pools with optional augmented views, shared by training and evaluation.

A :class:`FeatureBank` holds the trunk features of one pool of images (base, validation or
novel classes). ``plain`` is the deterministic, un-augmented view on the compute device;
``views`` (CPU, ``[V, n, ...]``, view 0 = plain) are image-space augmentations computed
once by :func:`fscl.models.backbones.cached_view_features`.

* Evaluation and validation always use ``plain`` for queries.
* Training uses :meth:`FeatureBank.train_indexer`, which returns a random view of every
  requested image at every call. Learners only ever index features with ``feats[idx]``, so
  the indexer is a drop-in replacement for a tensor.
* Support-set methods without gradient steps (prototypes, linear probe) use all views of
  the support images via :meth:`views_of`.
"""

from __future__ import annotations

import numpy as np
import torch


class _TrainIndexer:
    """``indexer[idx]`` -> one randomly chosen view per element, on the bank's device."""

    def __init__(self, bank: FeatureBank, gen: torch.Generator) -> None:
        self.bank, self.gen = bank, gen

    def __getitem__(self, idx: torch.Tensor | np.ndarray) -> torch.Tensor:
        idx = torch.as_tensor(idx)
        if self.bank.n_views == 1:
            return self.bank.plain[idx.to(self.bank.plain.device)]
        assert self.bank.views is not None
        v = torch.randint(self.bank.n_views, (len(idx),), generator=self.gen)
        return self.bank.views[v, self.bank.rows[idx.cpu()]].to(self.bank.plain.device).float()

    def __len__(self) -> int:
        return len(self.bank)


class FeatureBank:
    """``views`` may be a dataset-wide tensor shared by several banks; ``rows`` maps this
    pool's positions to its rows (no copy, so base/val/novel banks share one tensor)."""

    def __init__(
        self,
        plain: torch.Tensor,
        views: torch.Tensor | None = None,
        rows: torch.Tensor | None = None,
    ) -> None:
        self.plain = plain
        self.views = views if views is not None and len(views) > 1 else None
        self.rows = torch.arange(len(plain)) if rows is None else torch.as_tensor(rows)
        if len(self.rows) != len(plain):
            raise ValueError("rows must have one entry per plain feature")
        if self.views is not None and (
            self.views.dim() != plain.dim() + 1 or int(self.rows.max()) >= self.views.shape[1]
        ):
            raise ValueError("views must be [V, N, ...] and cover every row")

    @property
    def n_views(self) -> int:
        return 1 if self.views is None else len(self.views)

    def __len__(self) -> int:
        return len(self.plain)

    @classmethod
    def from_views(
        cls, all_views: torch.Tensor, idx: np.ndarray, device: torch.device
    ) -> FeatureBank:
        """Restrict a dataset-wide ``[V, N, ...]`` view tensor to the pool ``idx``."""
        t = torch.as_tensor(idx)
        plain = all_views[0, t].to(device)
        return cls(plain, all_views if len(all_views) > 1 else None, t)

    def train_indexer(self, seed: int) -> _TrainIndexer:
        return _TrainIndexer(self, torch.Generator().manual_seed(seed))

    def views_of(self, idx: torch.Tensor | np.ndarray) -> torch.Tensor:
        """All views of the given images, ``[V, len(idx), ...]`` on the bank's device."""
        idx = torch.as_tensor(idx)
        if self.views is None:
            return self.plain[idx.to(self.plain.device)].unsqueeze(0)
        return self.views[:, self.rows[idx.cpu()]].to(self.plain.device)
