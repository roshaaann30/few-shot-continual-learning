"""Product-disjoint folds: reproducible, leakage-free, every product novel and val once."""

from __future__ import annotations

import typing

import pytest

from fscl.config import ClassSplitName
from fscl.data.splits import (
    CLASS_SPLITS,
    MVTEC_CLASS_SPLIT,
    MVTEC_PRODUCT_GROUPS,
    MVTEC_TEXTURES,
    fold_partition,
    generate_product_groups,
)

# Defect-type counts per MVTec AD product (the 73 defect classes; docs/DATASETS.md).
CLASS_COUNTS = {
    "bottle": 3,
    "cable": 8,
    "capsule": 5,
    "carpet": 5,
    "grid": 5,
    "hazelnut": 4,
    "leather": 5,
    "metal_nut": 4,
    "pill": 7,
    "screw": 5,
    "tile": 5,
    "toothbrush": 1,
    "transistor": 4,
    "wood": 5,
    "zipper": 7,
}


def test_generator_reproduces_the_committed_groups():
    assert generate_product_groups(CLASS_COUNTS) == MVTEC_PRODUCT_GROUPS


def test_groups_partition_all_products_and_meet_constraints():
    flat = [p for g in MVTEC_PRODUCT_GROUPS for p in g]
    assert sorted(flat) == sorted(CLASS_COUNTS) and len(flat) == len(set(flat))
    for g in MVTEC_PRODUCT_GROUPS:
        assert sum(CLASS_COUNTS[p] for p in g) >= 10
        assert sum(CLASS_COUNTS[p] >= 4 for p in g) >= 2
        assert len(MVTEC_TEXTURES & set(g)) == 1


def test_every_fold_is_disjoint_and_complete():
    novel_seen, val_seen = [], []
    for k in range(len(MVTEC_PRODUCT_GROUPS)):
        part = fold_partition(k)
        b, v, n = (set(part[x]) for x in ("base", "val", "novel"))
        assert not (b & v or b & n or v & n)
        assert b | v | n == set(CLASS_COUNTS)
        novel_seen += part["novel"]
        val_seen += part["val"]
    assert sorted(novel_seen) == sorted(CLASS_COUNTS)
    assert sorted(val_seen) == sorted(CLASS_COUNTS)


def test_validation_is_larger_than_the_original_split():
    original = sum(CLASS_COUNTS[p] for p in MVTEC_CLASS_SPLIT["val"])
    assert original == 6
    for k in range(len(MVTEC_PRODUCT_GROUPS)):
        assert sum(CLASS_COUNTS[p] for p in fold_partition(k)["val"]) >= 14


def test_config_literal_matches_split_names():
    assert typing.get_args(ClassSplitName) == CLASS_SPLITS


def test_bad_fold_rejected():
    with pytest.raises(ValueError):
        fold_partition(5)
