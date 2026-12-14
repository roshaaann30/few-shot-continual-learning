"""N-way K-shot episode sampling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Episode:
    """Indices into a pool plus episode-local labels in ``[0, n_way)``.

    ``classes[j]`` is the pool label mapped to local label ``j``.
    """

    support_idx: torch.Tensor
    support_y: torch.Tensor
    query_idx: torch.Tensor
    query_y: torch.Tensor
    classes: tuple[int, ...]


class EpisodeSampler:
    """Samples episodes from a labelled pool without support/query overlap.

    Only classes with at least ``k_shot + n_query`` examples are eligible, so every episode
    is balanced. The sampler owns its RNG (seeded), making evaluation episodes identical
    across methods compared under the same seed.
    """

    def __init__(
        self,
        labels: np.ndarray | torch.Tensor,
        n_way: int,
        k_shot: int,
        n_query: int,
        seed: int,
        groups: dict[int, str] | None = None,
    ) -> None:
        labels_np = labels.numpy() if isinstance(labels, torch.Tensor) else np.asarray(labels)
        if n_way < 2 or k_shot < 1 or n_query < 1:
            raise ValueError("need n_way>=2, k_shot>=1, n_query>=1")
        self.n_way, self.k_shot, self.n_query = n_way, k_shot, n_query
        self.by_class = {int(c): np.flatnonzero(labels_np == c) for c in np.unique(labels_np)}
        self.eligible = sorted(
            c for c, idx in self.by_class.items() if len(idx) >= k_shot + n_query
        )
        if len(self.eligible) < n_way:
            raise ValueError(
                f"only {len(self.eligible)} classes have >= {k_shot + n_query} "
                f"examples; cannot sample {n_way}-way episodes"
            )
        # Within-group mode: all N classes of an episode share a group (e.g. the same MVTec
        # product), so the episode tests fine-grained defect discrimination, not product
        # recognition. ``groups`` maps class label -> group name.
        self.group_pools: list[list[int]] | None = None
        if groups is not None:
            by_group: dict[str, list[int]] = {}
            for c in self.eligible:
                by_group.setdefault(groups[c], []).append(c)
            self.group_pools = [v for _, v in sorted(by_group.items()) if len(v) >= n_way]
            if not self.group_pools:
                raise ValueError(f"no group has {n_way} eligible classes")
        self.rng = np.random.default_rng(seed)

    def sample(self) -> Episode:
        if self.group_pools is not None:
            pool = self.group_pools[int(self.rng.integers(len(self.group_pools)))]
            classes = self.rng.choice(pool, size=self.n_way, replace=False)
        else:
            classes = self.rng.choice(self.eligible, size=self.n_way, replace=False)
        s_idx, s_y, q_idx, q_y = [], [], [], []
        for local, c in enumerate(classes):
            picked = self.rng.choice(
                self.by_class[int(c)], size=self.k_shot + self.n_query, replace=False
            )
            s_idx.append(picked[: self.k_shot])
            q_idx.append(picked[self.k_shot :])
            s_y += [local] * self.k_shot
            q_y += [local] * self.n_query
        return Episode(
            torch.as_tensor(np.concatenate(s_idx)),
            torch.as_tensor(s_y),
            torch.as_tensor(np.concatenate(q_idx)),
            torch.as_tensor(q_y),
            tuple(int(c) for c in classes),
        )
