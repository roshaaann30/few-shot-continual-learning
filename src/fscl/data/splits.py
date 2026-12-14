"""Reproducible, leakage-checked data splits.

Two kinds of split are used:

* **Class split** (few-shot meta-learning): classes are partitioned into base / validation /
  novel sets *by group* (MVTec object category), so the novel set contains no defect types
  of products seen during meta-training. Model selection uses the validation set only.
* **Sample split** (continual learning): within every class, images are split into a
  *train pool* (from which the K labelled shots are drawn) and a *test* set that is never
  used for training, model selection or replay.

Every split carries an id derived from its content so results can cite the exact split.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from fscl.data.registry import Dataset, DatasetError, ImageRecord

# Fixed MVTec AD category partition (see docs/DATASETS.md). Textures and objects are mixed
# into every partition so that no split is a pure domain shift.
MVTEC_CLASS_SPLIT: dict[str, tuple[str, ...]] = {
    "base": (
        "bottle",
        "cable",
        "capsule",
        "carpet",
        "grid",
        "hazelnut",
        "pill",
        "tile",
        "transistor",
    ),
    "val": ("toothbrush", "wood"),
    "novel": ("leather", "metal_nut", "screw", "zipper"),
}


@dataclass(frozen=True)
class ClassSplit:
    base: tuple[str, ...]
    val: tuple[str, ...]
    novel: tuple[str, ...]

    @property
    def split_id(self) -> str:
        payload = "|".join(",".join(p) for p in (self.base, self.val, self.novel))
        return "cls-" + hashlib.sha256(payload.encode()).hexdigest()[:10]

    def assert_disjoint(self) -> None:
        b, v, n = set(self.base), set(self.val), set(self.novel)
        if b & v or b & n or v & n:
            raise DatasetError("class split is not disjoint")


def class_split_by_group(ds: Dataset, partition: dict[str, tuple[str, ...]]) -> ClassSplit:
    groups = set(ds.groups)
    named = set(partition["base"]) | set(partition["val"]) | set(partition["novel"])
    if missing := named - groups:
        raise DatasetError(f"partition names unknown groups: {sorted(missing)}")
    by_group: dict[str, list[str]] = defaultdict(list)
    for cls in ds.classes:
        by_group[cls.split("/", 1)[0]].append(cls)

    def collect(key: str) -> tuple[str, ...]:
        return tuple(sorted(c for g in partition[key] for c in by_group[g]))

    split = ClassSplit(collect("base"), collect("val"), collect("novel"))
    split.assert_disjoint()
    return split


@dataclass(frozen=True)
class SampleSplit:
    train: tuple[ImageRecord, ...]
    test: tuple[ImageRecord, ...]
    seed: int

    @property
    def split_id(self) -> str:
        h = hashlib.sha256()
        for r in sorted(self.test, key=lambda r: r.rel_path):
            h.update(r.rel_path.encode())
        return f"smp-s{self.seed}-" + h.hexdigest()[:10]

    def assert_no_leakage(self) -> None:
        if {r.rel_path for r in self.train} & {r.rel_path for r in self.test}:
            raise DatasetError("train/test overlap detected")


def sample_split(
    records: tuple[ImageRecord, ...] | list[ImageRecord], *, n_train: int, min_test: int, seed: int
) -> SampleSplit:
    """Per class: ``n_train`` images to the train pool, the rest (>= ``min_test``) to test.

    The permutation is seeded and computed over sorted paths, so it is independent of
    filesystem enumeration order.
    """
    by_class: dict[str, list[ImageRecord]] = defaultdict(list)
    for r in sorted(records, key=lambda r: r.rel_path):
        by_class[r.label].append(r)
    rng = np.random.default_rng(seed)
    train: list[ImageRecord] = []
    test: list[ImageRecord] = []
    for cls in sorted(by_class):
        items = by_class[cls]
        if len(items) < n_train + min_test:
            raise DatasetError(
                f"class {cls} has {len(items)} images; needs n_train+min_test={n_train + min_test}"
            )
        order = rng.permutation(len(items))
        train += [items[i] for i in order[:n_train]]
        test += [items[i] for i in order[n_train:]]
    split = SampleSplit(tuple(train), tuple(test), seed)
    split.assert_no_leakage()
    return split
