"""Few-shot experiment: representation x adaptation method x (N-way, K-shot) x seed.

Protocol
--------
* Classes are split by MVTec category into base / val / novel (``MVTEC_CLASS_SPLIT``).
* Meta-trained and supervised-transfer methods learn on base classes only; checkpoints are
  selected on validation-class episodes; fine-tuning hyper-parameters are chosen on
  validation-class episodes. Novel classes are touched only for the final evaluation.
* For each (seed, N, K) a single list of novel-class episodes is sampled and **every
  method is evaluated on exactly the same episodes** (paired comparison).
* Reported: mean accuracy with 95% CI over episodes per seed, and mean/std/t-CI over seeds,
  plus adaptation time per episode, meta-training time and peak GPU memory.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from fscl.config import TUNABLE_METHODS, FewShotConfig
from fscl.data.episodes import Episode, EpisodeSampler
from fscl.data.splits import MVTEC_CLASS_SPLIT, class_split_by_group
from fscl.experiments.common import Prepared, checkpoint_path, prepare, save_checkpoint
from fscl.fewshot.core import (
    embed,
    finetune_predict,
    linear_probe_predict,
    prototype_predict,
    set_bn_eval,
)
from fscl.fewshot.meta import MAMLLearner, ProtoNetLearner, episodic_accuracy, meta_train
from fscl.metrics import episode_summary, seed_summary
from fscl.tracking import RunRecord, Tracker, results_dir
from fscl.utils import Timer, get_device, long_path, peak_gpu_mb, seed_everything

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------- resume support
def _partial_path(cfg: FewShotConfig, fingerprint: str, backbone: str, seed: int) -> Path:
    """Per-seed checkpoint of results, keyed by everything that determines them.

    The key hashes the config (minus the seed list and device), the dataset fingerprint and
    the backbone, so a changed setting never reuses stale results. Seeds are independent
    (episodes and training are seeded per seed), so resuming at a seed boundary yields the
    same experiment as an uninterrupted run.
    """
    conf = cfg.model_dump(exclude={"seeds", "device"})
    key = json.dumps({"cfg": conf, "fp": fingerprint, "bb": backbone}, sort_keys=True)
    digest = hashlib.sha256(key.encode()).hexdigest()[:12]
    return results_dir() / "partial" / f"{cfg.name}-{backbone}-{digest}-s{seed}.json"


def _load_partial(path: Path) -> dict[str, Any] | None:
    path = long_path(path)
    if not path.is_file():
        return None
    try:
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:  # truncated write: recompute the seed
        log.warning("ignoring unreadable partial result %s: %s", path, exc)
        return None
    return data if {"train", "results", "git_commit"} <= data.keys() else None


def _save_partial(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    final = long_path(path)
    tmp = final.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, default=float), encoding="utf-8")
    tmp.replace(final)  # atomic: a crash never leaves a half-written partial


Predictor = Callable[[Episode], torch.Tensor]


def _pool(
    p: Prepared, classes: tuple[str, ...], device: torch.device
) -> tuple[torch.Tensor, np.ndarray]:
    wanted = {p.class_names.index(c) for c in classes}
    idx = np.flatnonzero(np.isin(p.labels, list(wanted)))
    return p.feats[torch.as_tensor(idx)].to(device), p.labels[idx]


def _frozen_predictor(
    top: nn.Module, feats: torch.Tensor, device: torch.device, method: str, normalize: bool = True
) -> Predictor:
    emb = embed(top, feats, device)  # embeddings computed once; episodes index into them

    def predict(ep: Episode) -> torch.Tensor:
        s, q, sy = emb[ep.support_idx], emb[ep.query_idx], ep.support_y.to(device)
        n = len(ep.classes)
        if method == "linear_probe":
            return linear_probe_predict(s, sy, q, n)
        return prototype_predict(s, sy, q, n, normalize=normalize)

    return predict


def _finetune_predictor(
    top: nn.Module,
    feats: torch.Tensor,
    device: torch.device,
    steps: int,
    lr_top: float,
    lr_head: float,
) -> Predictor:
    def predict(ep: Episode) -> torch.Tensor:
        return finetune_predict(
            top,
            feats[ep.support_idx],
            ep.support_y,
            feats[ep.query_idx],
            len(ep.classes),
            device,
            steps=steps,
            lr_top=lr_top,
            lr_head=lr_head,
        )

    return predict


def _maml_predictor(ml: MAMLLearner, feats: torch.Tensor) -> Predictor:
    def predict(ep: Episode) -> torch.Tensor:
        return ml.predict(feats, ep, len(ep.classes))

    return predict


def _train_supervised(
    top: nn.Module,
    feats: torch.Tensor,
    labels: np.ndarray,
    validate: Callable[[nn.Module], float],
    cfg: FewShotConfig,
    device: torch.device,
    seed: int,
    feature_dim: int,
) -> tuple[nn.Module, dict[str, Any]]:
    """Conventional supervised transfer: CE over all base classes, then prototypes."""
    model = copy.deepcopy(top).to(device)
    uniq = np.unique(labels)
    remap = {int(c): i for i, c in enumerate(uniq)}
    y = torch.as_tensor([remap[int(c)] for c in labels])
    head = nn.Linear(feature_dim, len(uniq)).to(device)
    opt = torch.optim.Adam([*model.parameters(), *head.parameters()], lr=cfg.meta.supervised_lr)
    gen = torch.Generator().manual_seed(seed)
    batch = 64
    steps_per_epoch = max(1, len(y) // batch)

    def step() -> tuple[float, float]:
        model.train()
        set_bn_eval(model)
        pick = torch.randint(len(y), (batch,), generator=gen)
        logits = head(model(feats[pick].to(device).float()))
        loss = F.cross_entropy(logits, y[pick].to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        return float(loss), 0.0

    result, state = meta_train(
        step,
        lambda: validate(model),
        model,
        cfg.meta.supervised_epochs * steps_per_epoch,
        steps_per_epoch * 5,
    )
    model.load_state_dict(state)
    return model, {
        "best_val_acc": result.best_val_acc,
        "best_iteration": result.best_iteration,
        "train_seconds": result.train_seconds,
        "history": result.history,
    }


def run_fewshot(cfg: FewShotConfig) -> RunRecord:
    device = get_device(cfg.device)
    first = prepare(cfg.dataset, cfg.backbones[0], cfg.resolution, device)
    split = class_split_by_group(first.ds, MVTEC_CLASS_SPLIT)
    record = RunRecord(
        kind="fewshot",
        name=cfg.name,
        config=cfg.model_dump(),
        dataset=cfg.dataset,
        dataset_fingerprint=first.ds.fingerprint(),
        split_ids=[split.split_id],
        seeds=list(cfg.seeds),
    )
    results: dict[str, Any] = {}
    with Tracker(record) as tracker:
        for backbone in cfg.backbones:
            p = (
                first
                if backbone == first.bb.name
                else prepare(cfg.dataset, backbone, cfg.resolution, device)
            )
            results[backbone] = _run_backbone(cfg, p, split, device, tracker, record)
        for backbone in cfg.backbones:  # run complete: per-seed partials are now redundant
            for seed in cfg.seeds:
                long_path(_partial_path(cfg, record.dataset_fingerprint, backbone, seed)).unlink(
                    missing_ok=True
                )
        record.metrics = _aggregate(results)
        record.details["per_seed"] = results
        record.details["class_split"] = {"base": split.base, "val": split.val, "novel": split.novel}
    return record


def _run_backbone(
    cfg: FewShotConfig,
    p: Prepared,
    split: Any,
    device: torch.device,
    tracker: Tracker,
    record: RunRecord,
) -> dict[str, Any]:
    base_f, base_y = _pool(p, split.base, device)
    val_f, val_y = _pool(p, split.val, device)
    novel_f, novel_y = _pool(p, split.novel, device)
    methods = [m for m in cfg.methods if p.bb.tunable or m not in TUNABLE_METHODS]
    out: dict[str, Any] = {"methods": methods, "seeds": {}, "train": {}}
    val_way = min(5, len(np.unique(val_y)))
    mc = cfg.meta

    def val_sampler(seed: int, shot: int) -> EpisodeSampler:
        return EpisodeSampler(val_y, val_way, shot, mc.train_query, seed=10_000 + seed)

    resumed: list[int] = record.details.setdefault("resumed_seeds", {}).setdefault(p.bb.name, [])
    for seed in cfg.seeds:
        partial = _partial_path(cfg, record.dataset_fingerprint, p.bb.name, seed)
        done = _load_partial(partial)
        if done is not None:
            log.info(
                "%s seed=%d: resumed from %s (commit %s)",
                p.bb.name,
                seed,
                partial,
                done["git_commit"],
            )
            out["train"][str(seed)] = done["train"]
            out["seeds"][str(seed)] = done["results"]
            resumed.append(seed)
            continue
        seed_everything(seed)
        tops: dict[str, nn.Module] = {}
        protonet_normalize: dict[str, bool] = {}
        train_info: dict[str, Any] = {}

        def val_proto(top: nn.Module, seed: int = seed) -> float:
            pred = _frozen_predictor(top, val_f, device, "protonet_frozen")
            return float(
                np.mean(episodic_accuracy(pred, val_sampler(seed, mc.train_shot), mc.val_episodes))
            )

        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        if "supervised_base" in methods:
            tops["supervised_base"], train_info["supervised_base"] = _train_supervised(
                p.bb.fresh_top(), base_f, base_y, val_proto, cfg, device, seed, p.bb.feature_dim
            )
        if "protonet_meta" in methods:
            learner = ProtoNetLearner(p.bb.fresh_top(), device, lr=mc.protonet_lr)
            sampler = EpisodeSampler(base_y, val_way, mc.train_shot, mc.train_query, seed)

            def pn_val(learner: ProtoNetLearner = learner, seed: int = seed) -> float:
                return float(
                    np.mean(
                        episodic_accuracy(
                            lambda e: learner.predict(val_f, e, len(e.classes)),
                            val_sampler(seed, mc.train_shot),
                            mc.val_episodes,
                        )
                    )
                )

            res, state = meta_train(
                lambda learner=learner, sampler=sampler: learner.train_step(  # type: ignore[misc]
                    base_f, sampler.sample(), val_way
                ),
                pn_val,
                learner.top,
                mc.iterations,
                mc.val_every,
            )
            learner.top.load_state_dict(state)
            tops["protonet_meta"] = learner.top
            protonet_normalize["protonet_meta"] = False
            train_info["protonet_meta"] = vars(res)
            save_checkpoint(
                checkpoint_path("fewshot", f"protonet_meta_{p.bb.name}_s{seed}.pt"),
                learner.top,
                {
                    "best_val_acc": res.best_val_acc,
                    "seed": seed,
                    "backbone": p.bb.name,
                    "split": split.split_id,
                },
            )
        maml_learners: dict[str, MAMLLearner] = {}
        for m, (inner, second) in {
            "maml": ("all", True),
            "fomaml": ("all", False),
            "anil": ("head", True),
        }.items():
            if m not in methods:
                continue
            ml = MAMLLearner(
                p.bb.fresh_top(),
                p.bb.feature_dim,
                val_way,
                device,
                inner=inner,
                inner_lr=mc.maml_inner_lr,
                inner_steps=mc.maml_inner_steps,
                outer_lr=mc.maml_outer_lr,
                second_order=second,
                meta_batch=mc.maml_meta_batch,
                inner_lr_top=mc.maml_inner_lr_top,
            )
            sampler = EpisodeSampler(base_y, val_way, mc.train_shot, mc.train_query, seed)

            def mval(ml: MAMLLearner = ml, seed: int = seed) -> float:
                return float(
                    np.mean(
                        episodic_accuracy(
                            lambda e: ml.predict(val_f, e, len(e.classes)),
                            val_sampler(seed, mc.train_shot),
                            mc.val_episodes,
                        )
                    )
                )

            res, state = meta_train(
                lambda ml=ml, sampler=sampler: ml.train_step(  # type: ignore[misc]
                    base_f, sampler
                ),
                mval,
                ml.model,
                mc.iterations,
                mc.val_every,
            )
            ml.model.load_state_dict(state)
            maml_learners[m] = ml
            train_info[m] = {**vars(res), "peak_gpu_mb": peak_gpu_mb(reset=True)}

        # Fine-tuning hyper-parameters: chosen on validation episodes at the training shot.
        ft_choice = None
        if "finetune" in methods:
            best = -1.0
            for steps, lr_top in itertools.product(cfg.finetune.steps, cfg.finetune.lr_top):
                pred = _finetune_predictor(
                    p.bb.top, val_f, device, steps, lr_top, cfg.finetune.lr_head
                )
                acc = float(
                    np.mean(
                        episodic_accuracy(
                            pred, val_sampler(seed, mc.train_shot), mc.val_episodes // 2
                        )
                    )
                )
                if acc > best:
                    best, ft_choice = acc, (steps, lr_top)
            train_info["finetune"] = {
                "selected_steps": ft_choice[0],  # type: ignore[index]
                "selected_lr_top": ft_choice[1],  # type: ignore[index]
                "val_acc": best,
            }
        out["train"][str(seed)] = train_info

        seed_res: dict[str, Any] = {}
        groups = {i: c.split("/", 1)[0] for i, c in enumerate(p.class_names)}
        settings: list[tuple[str, int, int, dict[int, str] | None]] = [
            (f"{n}w{k}s", n, k, None) for n, k in itertools.product(cfg.n_way, cfg.k_shot)
        ]
        if cfg.within_n_way:
            settings += [
                (f"wc{cfg.within_n_way}w{k}s", cfg.within_n_way, k, groups) for k in cfg.k_shot
            ]
        for key, n_way, k, grp in settings:
            try:
                sampler = EpisodeSampler(novel_y, n_way, k, cfg.n_query, seed=seed, groups=grp)
            except ValueError as exc:
                log.warning("skip %s: %s", key, exc)
                continue
            episodes = [sampler.sample() for _ in range(cfg.episodes)]
            predictors: dict[str, Predictor] = {}
            for m in methods:
                if m in ("protonet_frozen", "linear_probe"):
                    predictors[m] = _frozen_predictor(p.bb.top, novel_f, device, m)
                elif m in ("supervised_base", "protonet_meta"):
                    predictors[m] = _frozen_predictor(
                        tops[m],
                        novel_f,
                        device,
                        "protonet_frozen",
                        normalize=protonet_normalize.get(m, True),
                    )
                elif m == "finetune" and ft_choice is not None:
                    predictors[m] = _finetune_predictor(
                        p.bb.top, novel_f, device, *ft_choice, cfg.finetune.lr_head
                    )
                elif m in maml_learners:
                    predictors[m] = _maml_predictor(maml_learners[m], novel_f)
            seed_res[key] = {}
            for m, predict in predictors.items():
                timer = Timer()
                accs = []
                for ep in episodes:
                    with timer.measure():
                        query_pred = predict(ep).cpu()
                    accs.append(float((query_pred == ep.query_y).float().mean()))
                summ = episode_summary(accs)
                seed_res[key][m] = {
                    **summ.as_dict(),
                    "ms_per_episode": 1000 * timer.elapsed / len(episodes),
                }
                tracker.log_metrics({f"{p.bb.name}.{key}.{m}.acc": summ.mean}, step=seed)
                log.info(
                    "%s seed=%d %s %-16s acc=%.4f +- %.4f",
                    p.bb.name,
                    seed,
                    key,
                    m,
                    summ.mean,
                    summ.ci95,
                )
        out["seeds"][str(seed)] = seed_res
        _save_partial(
            partial,
            {"train": train_info, "results": seed_res, "git_commit": record.git_commit},
        )
    return out


def _aggregate(results: dict[str, Any]) -> dict[str, Any]:
    """Mean/std/t-CI across seeds for every (backbone, setting, method)."""
    agg: dict[str, Any] = {}
    for bb, res in results.items():
        per: dict[tuple[str, str], list[float]] = {}
        for seed_res in res["seeds"].values():
            for key, methods in seed_res.items():
                for m, v in methods.items():
                    per.setdefault((key, m), []).append(v["mean"])
        for (key, m), vals in per.items():
            agg.setdefault(bb, {}).setdefault(key, {})[m] = seed_summary(vals).as_dict()
    return agg
