"""End-to-end runs of the real experiment runners on a synthetic MVTec-shaped dataset.

CPU only, random-init ResNet-18 (no downloads), 32 px images. These tests check the whole
pipeline (registry -> cache -> splits -> training -> evaluation -> tracking -> report -> DB),
not accuracy.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fscl.config import ContinualConfig, FewShotConfig
from fscl.data.splits import MVTEC_CLASS_SPLIT
from fscl.tracking import load_records
from tests.conftest import write_image_tree

pytestmark = pytest.mark.integration


@pytest.fixture
def fake_mvtec(tmp_path: Path) -> None:
    layout = {}
    for part, cats in MVTEC_CLASS_SPLIT.items():
        for cat in cats:
            n_cls = {"toothbrush": 1, "wood": 4}.get(cat, 3)
            for d in range(n_cls):
                layout[f"{cat}/defect{d}"] = 12 if part != "base" else 9
    write_image_tree(tmp_path / "data" / "raw" / "mvtec_ad", layout, size=32)


def test_fewshot_runner_end_to_end(fake_mvtec: None, tmp_path: Path):
    from fscl.experiments.fewshot import run_fewshot

    cfg = FewShotConfig(
        name="it_fewshot",
        backbones=["resnet18_random"],
        resolution=32,
        device="cpu",
        methods=[
            "protonet_frozen",
            "linear_probe",
            "finetune",
            "supervised_base",
            "protonet_meta",
            "maml",
            "fomaml",
            "anil",
        ],
        n_way=[5],
        k_shot=[1, 5],
        n_query=3,
        episodes=4,
        seeds=[0],
        meta={"iterations": 3, "val_every": 3, "val_episodes": 10, "supervised_epochs": 1},
        finetune={"steps": [2], "lr_top": [1e-4]},
    )
    rec = run_fewshot(cfg)
    assert rec.status == "finished"
    agg = rec.metrics["resnet18_random"]
    assert set(agg) == {"5w1s", "5w5s"}
    assert set(agg["5w5s"]) == set(cfg.methods)
    for v in agg["5w5s"].values():
        assert 0.0 <= v["mean"] <= 1.0
    ckpt = tmp_path / "artifacts" / "fewshot" / "it_fewshot" / "protonet_meta_resnet18_random_s0.pt"
    assert ckpt.exists()
    assert load_records("fewshot")[0]["run_id"] == rec.run_id


def test_continual_runner_end_to_end_with_selector(fake_mvtec: None, tmp_path: Path):
    from fscl.db.session import ingest_results, init_db
    from fscl.experiments.continual import run_continual
    from fscl.viz.report import build_report

    cfg = ContinualConfig(
        name="continual_mvtec",
        backbone="resnet18_random",
        resolution=32,
        device="cpu",
        shots=2,
        min_test=3,
        strategies=["ncm", "finetune", "replay", "ewc", "lwf"],
        include_adaptive=True,
        include_joint=True,
        selector_sim_sequences=3,
        seeds=[0, 1],
        steps=2,
    )
    rec = run_continual(cfg)
    assert rec.status == "finished"
    methods = {m for m in rec.metrics if not m.startswith("_")}
    assert {"ncm", "replay", "adaptive", "oracle_greedy", "random_select", "joint"} <= methods
    run0 = rec.details["per_seed"]["0"]
    R = np.array(run0["replay"]["R"], dtype=float)
    assert R.shape == (5, 5)  # val session + 4 novel categories
    assert np.isnan(R[np.triu_indices(5, 1)]).all()
    assert run0["ncm"]["memory_bytes"] == 0
    assert run0["replay"]["memory_bytes"] > 0
    assert rec.details["selector"]["n_samples"] >= 10
    # sessions identical across strategies: same per-class keys
    assert run0["ncm"]["per_class_acc"].keys() == run0["replay"]["per_class_acc"].keys()

    init_db()
    assert ingest_results() == 1
    report = build_report(tmp_path / "figs")
    assert "continual_mvtec" in report.read_text()
    assert (tmp_path / "figs" / "continual_mvtec_summary.png").exists()


def test_fewshot_runner_resumes_after_interruption(
    fake_mvtec: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A run killed after seed 0 resumes at seed 1 and gives the uninterrupted result."""
    import fscl.experiments.fewshot as fs

    cfg = FewShotConfig(
        name="it_resume",
        backbones=["resnet18_random"],
        resolution=32,
        device="cpu",
        methods=["protonet_frozen", "linear_probe"],
        n_way=[5],
        k_shot=[1],
        n_query=3,
        episodes=5,
        seeds=[0, 1],
    )
    reference = fs.run_fewshot(cfg)
    partial_dir = tmp_path / "results" / "partial"
    assert not list(partial_dir.glob("*.json"))  # cleaned up after a complete run

    real_seed = fs.seed_everything

    def crash_on_seed_1(seed: int, deterministic: bool = False) -> None:
        if seed == 1:
            raise KeyboardInterrupt  # what stopping the job looks like
        real_seed(seed, deterministic)

    monkeypatch.setattr(fs, "seed_everything", crash_on_seed_1)
    with pytest.raises(KeyboardInterrupt):
        fs.run_fewshot(cfg)
    assert len(list(partial_dir.glob("*-s0.json"))) == 1
    assert not list(partial_dir.glob("*-s1.json"))

    monkeypatch.setattr(fs, "seed_everything", real_seed)
    resumed = fs.run_fewshot(cfg)
    assert resumed.details["resumed_seeds"] == {"resnet18_random": [0]}
    for m in cfg.methods:
        assert resumed.metrics["resnet18_random"]["5w1s"][m]["mean"] == pytest.approx(
            reference.metrics["resnet18_random"]["5w1s"][m]["mean"]
        )
    assert not list(partial_dir.glob("*.json"))

    changed = cfg.model_copy(update={"episodes": 6})  # different config never reuses partials
    assert fs._partial_path(changed, "x", "resnet18_random", 0) != fs._partial_path(
        cfg, "x", "resnet18_random", 0
    )


def test_fewshot_runner_with_augmentation_and_method_params(fake_mvtec: None, tmp_path: Path):
    from fscl.experiments.fewshot import protonet_checkpoint, run_fewshot

    cfg = FewShotConfig(
        name="it_aug",
        backbones=["resnet18_random"],
        resolution=32,
        device="cpu",
        methods=["protonet_frozen", "linear_probe", "finetune", "protonet_meta"],
        n_way=[5],
        k_shot=[1],
        n_query=3,
        episodes=3,
        seeds=[0],
        settings=["5w1s"],
        meta={"iterations": 4, "val_every": 2, "val_episodes": 10},
        method_params={"finetune": {"steps": 2, "lr_top": 1e-4}, "protonet_meta": {"lr": 1e-3}},
        augment={"policy": "basic", "views": 3},
        save_trained_checkpoints=True,
    )
    rec = run_fewshot(cfg)
    assert rec.status == "finished"
    assert set(rec.metrics["resnet18_random"]) == {"5w1s"}
    res = rec.details["per_seed"]["resnet18_random"]
    assert res["params"]["finetune"]["steps"] == 2  # method_params override, no grid
    assert "finetune" not in res["train"]["0"]
    m = res["seeds"]["0"]["5w1s"]["finetune"]
    assert 0.0 <= m["macro_f1"] <= 1.0 and m["ms_per_episode"] > 0
    assert protonet_checkpoint("it_aug", "resnet18_random", 0, trained=True).exists()
    view_caches = list((tmp_path / "data" / "cache").glob("views_*basic_v3_s0*.pt"))
    assert len(view_caches) == 1


def test_tuning_gives_every_method_the_same_budget_and_resumes(fake_mvtec: None):
    from fscl.config import TuneConfig
    from fscl.experiments.tune import run_tuning, trial_params, tuning_dir

    cfg = TuneConfig(
        name="it_tune",
        backbone="resnet18_random",
        resolution=32,
        device="cpu",
        methods=["linear_probe", "finetune", "anil"],
        trials=3,
        score_shots=[1],
        score_episodes=10,
        n_query=2,
        meta={"iterations": 2, "val_every": 2, "val_episodes": 10},
    )
    # small iteration counts so the test is fast; the search space itself is not changed
    small = {"steps": 2, "iterations": 2}
    import fscl.experiments.tune as tune

    orig = tune.trial_params
    tune.trial_params = lambda c, m: [
        {**p, **{k: v for k, v in small.items() if k in p}} for p in orig(c, m)
    ]
    try:
        summary = run_tuning(cfg)
        lines = (tuning_dir("it_tune") / "trials.jsonl").read_text().splitlines()
        assert len(lines) == 9
        assert summary["budget_trials_per_method"] == 3
        assert set(summary["method_params"]) <= set(cfg.methods)
        assert all(v is not None for v in summary["best"].values())
        # resume: nothing re-runs
        run_tuning(cfg)
        assert len((tuning_dir("it_tune") / "trials.jsonl").read_text().splitlines()) == 9
    finally:
        tune.trial_params = orig
    # trial 0 is the default; draws are deterministic
    assert trial_params(cfg, "finetune") == trial_params(cfg, "finetune")
    assert trial_params(cfg, "finetune")[0]["steps"] == 50


def test_tuning_can_score_on_within_product_episodes(
    fake_mvtec: None, monkeypatch: pytest.MonkeyPatch
):
    """Trials and checkpoints are scored on the endpoint's kind of episode when asked to."""
    import fscl.experiments.fewshot as fewshot
    from fscl.config import TuneConfig
    from fscl.experiments.tune import run_tuning

    seen: list[tuple[int, bool]] = []
    original = fewshot.EpisodeSampler

    def spy(labels, way, shot, n_query, seed, groups=None):
        sampler = original(labels, way, shot, n_query, seed=seed, groups=groups)
        for _ in range(5):
            products = {groups[c] for c in sampler.sample().classes} if groups else {"a", "b"}
            seen.append((way, len(products) == 1))
        return original(labels, way, shot, n_query, seed=seed, groups=groups)

    monkeypatch.setattr(fewshot, "EpisodeSampler", spy)
    cfg = TuneConfig(
        name="it_within",
        backbone="resnet18_random",
        resolution=32,
        device="cpu",
        methods=["linear_probe", "supervised_base"],
        trials=1,
        score_shots=[1],
        score_within_way=4,
        score_episodes=10,
        n_query=2,
        meta={"val_episodes": 10, "supervised_epochs": 1, "train_shot": 1, "val_within_way": 4},
    )
    summary = run_tuning(cfg)
    assert not any(summary["failed_trials"].values())
    assert len(seen) >= 15 and set(seen) == {(4, True)}


def test_cross_domain_evaluation_reuses_the_fitted_models(
    fake_mvtec: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """extra_novel: trained on MVTec base, also evaluated on every class of another dataset.
    MLflow is switched on here: the ``neu_cls:`` keys must be valid MLflow metric names."""
    from fscl.experiments.fewshot import run_fewshot

    monkeypatch.setenv("FSCL_DISABLE_MLFLOW", "0")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").resolve().as_uri())

    write_image_tree(
        tmp_path / "data" / "raw" / "neu_cls" / "images",
        {c: 10 for c in ("crazing", "inclusion", "patches", "pitted", "rolled", "scratches")},
        size=32,
        grouped=False,
    )
    cfg = FewShotConfig(
        name="it_xdomain",
        backbones=["resnet18_random"],
        resolution=32,
        device="cpu",
        methods=["protonet_frozen", "protonet_meta"],
        n_way=[5, 10],
        k_shot=[1],
        n_query=3,
        episodes=3,
        seeds=[0],
        meta={"iterations": 2, "val_every": 2, "val_episodes": 10},
        extra_novel=["neu_cls"],
    )
    rec = run_fewshot(cfg)
    res = rec.details["per_seed"]["resnet18_random"]["seeds"]["0"]
    assert "neu_cls:5w1s" in res and set(res["neu_cls:5w1s"]) == set(cfg.methods)
    assert "neu_cls:10w1s" not in res  # NEU has 6 classes: 10-way is skipped, not faked
    assert "5w1s" in res and "10w1s" in res  # in-domain results are unchanged
    assert "neu_cls:5w1s" in rec.metrics["resnet18_random"]
    assert rec.status == "finished"
    logged = [
        f
        for f in (tmp_path / "mlruns").rglob("5w1s.protonet_meta.acc")
        if f.parent.name == "resnet18_random.neu_cls"  # "/" in a metric name = a folder
    ]
    assert logged, "cross-domain metric missing from MLflow"
