from pathlib import Path

import numpy as np
import pytest
import torch

from fscl.data.episodes import EpisodeSampler
from fscl.data.images import decode_records, simclr_augment
from fscl.data.registry import DatasetError, ImageRecord, load_dataset, validate_records
from fscl.data.splits import class_split_by_group, sample_split
from tests.conftest import write_image_tree

MVTEC_LAYOUT = {
    "bottle/broken": 6,
    "bottle/crack": 5,
    "cable/cut": 7,
    "wood/hole": 5,
    "screw/thread": 6,
}


@pytest.fixture
def mvtec_like(tmp_path: Path) -> Path:
    root = tmp_path / "data" / "raw" / "mvtec_ad"
    write_image_tree(root, MVTEC_LAYOUT)
    return root


def test_load_dataset_and_fingerprint(mvtec_like: Path):
    ds = load_dataset("mvtec_ad")
    assert len(ds.records) == sum(MVTEC_LAYOUT.values())
    assert ds.classes == sorted(MVTEC_LAYOUT)
    assert ds.groups == ["bottle", "cable", "screw", "wood"]
    fp = ds.fingerprint()
    assert fp == load_dataset("mvtec_ad").fingerprint()
    (mvtec_like / "wood" / "hole" / "000.png").write_bytes(b"changed")
    assert load_dataset("mvtec_ad").fingerprint() != fp  # content change -> new version


def test_missing_and_unknown_dataset():
    with pytest.raises(DatasetError, match="not found"):
        load_dataset("mvtec_ad")
    with pytest.raises(DatasetError, match="unknown dataset"):
        load_dataset("../etc")


def test_validate_records_rejects_bad_input():
    with pytest.raises(DatasetError, match="empty"):
        validate_records([])
    with pytest.raises(DatasetError, match="invalid"):
        validate_records([ImageRecord("../x.png", "a", "g")])
    dup = [ImageRecord("a.png", "a", "g"), ImageRecord("a.png", "a", "g")]
    with pytest.raises(DatasetError, match="duplicate"):
        validate_records(dup)
    with pytest.raises(DatasetError, match="minimum"):
        validate_records([ImageRecord("a.png", "a", "g")], min_per_class=2)


def test_corrupt_image_raises(mvtec_like: Path):
    ds = load_dataset("mvtec_ad")
    (mvtec_like / ds.records[0].rel_path).write_bytes(b"not an image")
    with pytest.raises(DatasetError, match="cannot decode"):
        decode_records(ds.root, list(ds.records[:2]), size=8)


def test_class_split_by_group_is_disjoint(mvtec_like: Path):
    ds = load_dataset("mvtec_ad")
    split = class_split_by_group(
        ds, {"base": ("bottle", "cable"), "val": ("wood",), "novel": ("screw",)}
    )
    assert split.base == ("bottle/broken", "bottle/crack", "cable/cut")
    assert split.novel == ("screw/thread",)
    with pytest.raises(DatasetError, match="unknown groups"):
        class_split_by_group(ds, {"base": ("nope",), "val": (), "novel": ()})


def test_sample_split_deterministic_and_leak_free(mvtec_like: Path):
    ds = load_dataset("mvtec_ad")
    a = sample_split(ds.records, n_train=2, min_test=3, seed=7)
    b = sample_split(tuple(reversed(ds.records)), n_train=2, min_test=3, seed=7)
    assert a.split_id == b.split_id  # independent of enumeration order
    assert {r.rel_path for r in a.train}.isdisjoint({r.rel_path for r in a.test})
    assert len(a.train) == 2 * len(MVTEC_LAYOUT)
    c = sample_split(ds.records, n_train=2, min_test=3, seed=8)
    assert c.split_id != a.split_id
    with pytest.raises(DatasetError, match="needs"):
        sample_split(ds.records, n_train=4, min_test=3, seed=0)


def test_episode_sampler_properties():
    labels = np.repeat(np.arange(6), 10)
    labels = np.concatenate([labels, [6, 6]])  # class 6 too small to be eligible
    sampler = EpisodeSampler(labels, n_way=5, k_shot=3, n_query=4, seed=0)
    assert 6 not in sampler.eligible
    for _ in range(20):
        ep = sampler.sample()
        assert len(ep.support_idx) == 15 and len(ep.query_idx) == 20
        assert set(ep.support_idx.tolist()).isdisjoint(ep.query_idx.tolist())
        for local, cls in enumerate(ep.classes):
            assert (labels[ep.support_idx[ep.support_y == local].numpy()] == cls).all()
            assert (labels[ep.query_idx[ep.query_y == local].numpy()] == cls).all()
    # same seed -> identical episodes (paired comparisons across methods)
    e1 = EpisodeSampler(labels, 5, 3, 4, seed=1).sample()
    e2 = EpisodeSampler(labels, 5, 3, 4, seed=1).sample()
    assert torch.equal(e1.support_idx, e2.support_idx)


def test_episode_sampler_rejects_infeasible():
    with pytest.raises(ValueError, match="cannot sample"):
        EpisodeSampler(np.repeat(np.arange(3), 5), n_way=4, k_shot=1, n_query=1, seed=0)
    with pytest.raises(ValueError):
        EpisodeSampler(np.zeros(10), n_way=1, k_shot=1, n_query=1, seed=0)


def test_simclr_augment_shapes_and_range():
    x = torch.rand(4, 3, 32, 32)
    out = simclr_augment(x, torch.Generator().manual_seed(0))
    assert out.shape == x.shape
    assert out.min() >= 0 and out.max() <= 1
    assert not torch.allclose(out, x)


def test_within_group_episodes_stay_in_one_group():
    labels = np.repeat(np.arange(9), 8)
    groups = {c: ("a" if c < 4 else "b" if c < 8 else "c") for c in range(9)}
    sampler = EpisodeSampler(labels, n_way=4, k_shot=2, n_query=2, seed=0, groups=groups)
    seen = set()
    for _ in range(30):
        ep = sampler.sample()
        g = {groups[c] for c in ep.classes}
        assert len(g) == 1
        seen |= g
    assert seen == {"a", "b"}  # group "c" has only one class: never eligible for 4-way
    with pytest.raises(ValueError, match="no group"):
        EpisodeSampler(labels, n_way=5, k_shot=2, n_query=2, seed=0, groups=groups)
