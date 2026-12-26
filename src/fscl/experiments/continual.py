"""Continual (class-incremental, few-shot) experiments, including the adaptive selector.

Protocols
---------
``mvtec_fscil``  Session 0 introduces the validation categories (toothbrush, wood); sessions
                 1-4 introduce one novel category each (leather, metal_nut, screw, zipper)
                 in a seed-dependent order. K shots per defect type; all remaining images
                 are test data. Base categories are reserved for meta-training the
                 representation and the strategy selector, so nothing learnable has seen
                 any evaluation category.
``neu_cil``      NEU-CLS, 3 sessions x 2 steel-defect classes, seed-dependent class order.

For every seed all strategies see identical sessions, shots and test images.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats
from torch import nn

from fscl.adaptive.selector import (
    CANDIDATES,
    BranchSample,
    StrategySelector,
    branch_outcomes,
    evaluate_seen,
    session_features,
)
from fscl.config import ContinualConfig
from fscl.continual.learner import CLConfig, ContinualLearner, joint_upper_bound
from fscl.continual.protocol import SequenceResult, Session, build_sessions, run_sequence
from fscl.data.splits import MVTEC_CLASS_SPLIT, sample_split
from fscl.experiments.common import Prepared, load_checkpoint, prepare
from fscl.metrics import continual_summary, seed_summary
from fscl.tracking import RunRecord, Tracker
from fscl.utils import get_device, peak_gpu_mb, seed_everything

log = logging.getLogger(__name__)
RAW_IMAGE_BYTES = 3 * 224 * 224  # uint8 exemplar storage cost used for memory accounting


def _cl_config(
    cfg: ContinualConfig, maintain_fisher: bool = False, strategy: str | None = None
) -> CLConfig:
    """Learner settings: the shared values, overridden by ``strategy_params[strategy]``."""
    own = cfg.strategy_params.get(strategy, {}) if strategy else {}
    return CLConfig(
        steps=int(own.get("steps", cfg.steps)),
        lr_top=own.get("lr_top", cfg.lr_top),
        lr_head=own.get("lr_head", cfg.lr_head),
        memory_per_class=cfg.memory_per_class,
        ewc_lambda=own.get("ewc_lambda", cfg.ewc_lambda),
        lwf_alpha=own.get("lwf_alpha", cfg.lwf_alpha),
        maintain_fisher=maintain_fisher,
    )


def _train_mask(
    p: Prepared, classes: list[int], shots: int, min_test: int, seed: int
) -> np.ndarray:
    names = {p.class_names[c] for c in classes}
    recs = [r for r in p.ds.records if r.label in names]
    split = sample_split(recs, n_train=shots, min_test=min_test, seed=seed)
    train_paths = {r.rel_path for r in split.train}
    return np.array([r.rel_path in train_paths for r in p.ds.records])


def _classes_of(p: Prepared, group: str) -> list[int]:
    return [i for i, c in enumerate(p.class_names) if c.split("/", 1)[0] == group]


def make_sessions(cfg: ContinualConfig, p: Prepared, seed: int) -> list[Session]:
    rng = np.random.default_rng(seed)
    if cfg.protocol == "mvtec_fscil":
        first = [c for g in MVTEC_CLASS_SPLIT["val"] for c in _classes_of(p, g)]
        later = [_classes_of(p, g) for g in rng.permutation(list(MVTEC_CLASS_SPLIT["novel"]))]
        groups = [first, *later]
    else:
        order = rng.permutation(len(p.class_names))
        groups = [order[i : i + 2].tolist() for i in range(0, len(order), 2)]
    all_cls = [c for g in groups for c in g]
    mask = _train_mask(p, all_cls, cfg.shots, cfg.min_test, seed)
    return build_sessions(groups, p.labels, mask)


def init_checkpoint_for(cfg: ContinualConfig, backbone: str, seed: int) -> Path | None:
    """The ProtoNet checkpoint that initialises run ``seed`` (None for ImageNet init)."""
    if cfg.init_top != "protonet_meta":
        return None
    from fscl.experiments.fewshot import protonet_checkpoint

    i = cfg.seeds.index(seed) if seed in cfg.seeds else seed
    ck = cfg.init_checkpoints[i % len(cfg.init_checkpoints)]
    return protonet_checkpoint(cfg.init_source, backbone, ck, trained=cfg.init_trained)


def _initial_top(cfg: ContinualConfig, p: Prepared, seed: int) -> nn.Module:
    top = p.bb.fresh_top()
    ckpt = init_checkpoint_for(cfg, p.bb.name, seed)
    if ckpt is not None:
        load_checkpoint(ckpt, top)
    return top


# --------------------------------------------------------------------- selector training
def simulate_selector_data(
    cfg: ContinualConfig, device: torch.device, n_sequences: int, seed: int = 12345
) -> list[BranchSample]:
    """Branching simulations on MVTec *base* categories only (never evaluation classes)."""
    p = prepare("mvtec_ad", cfg.backbone, cfg.resolution, device)
    base = list(MVTEC_CLASS_SPLIT["base"])
    rng = np.random.default_rng(seed)
    samples: list[BranchSample] = []
    for r in range(n_sequences):
        cats = rng.permutation(base)
        shots = int(rng.choice([1, 2, 3, 5]))
        n_first = int(rng.integers(1, 4))
        groups = [[c for g in cats[:n_first] for c in _classes_of(p, g)]]
        groups += [_classes_of(p, g) for g in cats[n_first : n_first + 4]]
        mask = _train_mask(p, [c for g in groups for c in g], shots, 3, seed + r)
        sessions = build_sessions(groups, p.labels, mask)
        learner = ContinualLearner(
            _initial_top(cfg, p, r),
            p.bb.feature_dim,
            p.feats,
            device,
            _cl_config(cfg, maintain_fisher=True),
            seed + r,
        )
        for i, s in enumerate(sessions):
            sample = branch_outcomes(learner, sessions[:i], s)
            samples.append(sample)
            # continue the trajectory with a random strategy to diversify learner states
            learner.learn_session(s.train_idx, s.train_y, str(rng.choice(CANDIDATES)))
        log.info("selector simulation %d/%d: %d samples", r + 1, n_sequences, len(samples))
    return samples


def selector_selection_quality(samples: list[BranchSample], margin: float) -> dict[str, Any]:
    """Leave-one-sequence-out is approximated by 5-fold CV over sessions."""
    from sklearn.model_selection import KFold

    chosen_acc: list[float] = []
    best_acc: list[float] = []
    ncm_acc: list[float] = []
    fixed: dict[str, list[float]] = {c: [] for c in CANDIDATES}
    hits = 0
    for tr, te in KFold(5, shuffle=True, random_state=0).split(samples):
        sel = StrategySelector(margin=margin).fit([samples[i] for i in tr])
        for i in te:
            s = samples[i]
            pick = sel.choose(s.features)
            best = max(s.acc, key=s.acc.__getitem__)
            hits += int(s.acc[pick] == s.acc[best])
            chosen_acc.append(s.acc[pick])
            best_acc.append(s.acc[best])
            ncm_acc.append(s.acc["ncm"])
            for c in CANDIDATES:
                fixed[c].append(s.acc[c])
    return {
        "cv_hit_rate": hits / len(samples),
        "cv_mean_acc_selected": float(np.mean(chosen_acc)),
        "cv_mean_acc_oracle": float(np.mean(best_acc)),
        "cv_mean_acc_fixed": {c: float(np.mean(v)) for c, v in fixed.items()},
    }


# --------------------------------------------------------------------- main runner
def _result_dict(res: SequenceResult, buffer_items: int) -> dict[str, Any]:
    return {
        "summary": res.summary(),
        "R": res.R,
        "P": res.P,
        "P_init": res.P_init,
        "strategies": res.strategies,
        "adapt_seconds": [e.adapt_seconds for e in res.logs],
        "per_class_acc": res.per_class_acc,
        "memory_bytes": buffer_items * RAW_IMAGE_BYTES,
    }


def run_continual(cfg: ContinualConfig) -> RunRecord:
    device = get_device(cfg.device)
    p = prepare(cfg.dataset, cfg.backbone, cfg.resolution, device)
    probe_sessions = make_sessions(cfg, p, cfg.seeds[0])
    record = RunRecord(
        kind="continual",
        name=cfg.name,
        config=cfg.model_dump(),
        dataset=cfg.dataset,
        dataset_fingerprint=p.ds.fingerprint(),
        split_ids=[f"{cfg.protocol}-K{cfg.shots}-seeds{cfg.seeds}"],
        seeds=list(cfg.seeds),
    )
    with Tracker(record) as tracker:
        selector = None
        if cfg.include_adaptive:
            samples = simulate_selector_data(cfg, device, cfg.selector_sim_sequences)
            selector = StrategySelector(margin=cfg.selector_margin).fit(samples)
            record.details["selector"] = {
                "n_samples": len(samples),
                "cv_report": selector.cv_report,
                "coefficients": selector.coefficients(),
                "selection_quality": selector_selection_quality(samples, cfg.selector_margin),
                "mean_branch_acc": {
                    c: float(np.mean([s.acc[c] for s in samples])) for c in CANDIDATES
                },
            }
        per_seed: dict[str, dict[str, Any]] = {}
        if cfg.init_top == "protonet_meta":
            record.details["init_checkpoints"] = {
                str(seed): str(init_checkpoint_for(cfg, p.bb.name, seed)) for seed in cfg.seeds
            }
        for seed in cfg.seeds:
            seed_everything(seed)
            sessions = make_sessions(cfg, p, seed)
            runs: dict[str, Any] = {}
            for strat in cfg.strategies:
                learner = ContinualLearner(
                    _initial_top(cfg, p, seed),
                    p.bb.feature_dim,
                    p.feats,
                    device,
                    _cl_config(cfg, strategy=strat),
                    seed,
                )
                res = run_sequence(learner, sessions, _fixed(strat))
                runs[strat] = _result_dict(
                    res, len(learner.buffer) if strat in ("replay", "replay_ewc") else 0
                )
            if selector is not None:
                for name, chooser in _adaptive_choosers(selector, sessions, seed).items():
                    learner = ContinualLearner(
                        _initial_top(cfg, p, seed),
                        p.bb.feature_dim,
                        p.feats,
                        device,
                        _cl_config(cfg, True),
                        seed,
                    )
                    res = run_sequence(learner, sessions, chooser)
                    used_replay = any(s in ("replay", "replay_ewc") for s in res.strategies)
                    runs[name] = _result_dict(res, len(learner.buffer) if used_replay else 0)
            if cfg.include_joint:
                runs["joint"] = _joint(cfg, p, sessions, device, seed)
            per_seed[str(seed)] = runs
            for strat, r in runs.items():
                tracker.log_metrics({f"{strat}.{k}": v for k, v in r["summary"].items()}, step=seed)
            log.info(
                "seed %d: %s",
                seed,
                {k: round(v["summary"]["final_acc"], 3) for k, v in runs.items()},
            )
        record.metrics = _aggregate(per_seed)
        record.details["per_seed"] = per_seed
        record.details["sessions"] = [[p.class_names[c] for c in s.classes] for s in probe_sessions]
        record.details["peak_gpu_mb"] = peak_gpu_mb()
    return record


Chooser = Callable[[int, ContinualLearner, Session], str]


def _fixed(strategy: str) -> Chooser:
    def choose(i: int, learner: ContinualLearner, s: Session) -> str:
        return strategy

    return choose


def _adaptive_choosers(
    selector: StrategySelector, sessions: list[Session], seed: int
) -> dict[str, Any]:
    rng = np.random.default_rng(seed + 777)

    def adaptive(i: int, learner: ContinualLearner, s: Session) -> str:
        return selector.choose(session_features(learner, s))

    def random_choice(i: int, learner: ContinualLearner, s: Session) -> str:
        return str(rng.choice(CANDIDATES))

    def oracle(i: int, learner: ContinualLearner, s: Session) -> str:
        # Greedy hindsight oracle: uses *test* labels -> an upper bound, never deployable.
        best, best_acc = "ncm", -1.0
        for strat in CANDIDATES:
            clone = copy.deepcopy(learner)
            clone.learn_session(s.train_idx, s.train_y, strat)
            acc = evaluate_seen(clone, sessions[: i + 1])
            if acc > best_acc:
                best, best_acc = strat, acc
        return best

    return {"adaptive": adaptive, "random_select": random_choice, "oracle_greedy": oracle}


def _joint(
    cfg: ContinualConfig, p: Prepared, sessions: list[Session], device: torch.device, seed: int
) -> dict[str, Any]:
    T = len(sessions)
    R = np.full((T, T), np.nan)
    secs = []
    jcfg = _cl_config(cfg, strategy="joint")
    for i in range(T):
        idx = np.concatenate([s.train_idx for s in sessions[: i + 1]])
        y = np.concatenate([s.train_y for s in sessions[: i + 1]])
        res = joint_upper_bound(
            _initial_top(cfg, p, seed),
            p.bb.feature_dim,
            p.feats,
            device,
            jcfg,
            seed,
            idx,
            y,
            jcfg.steps,
            i + 1,
        )
        secs.append(res.adapt_seconds)
        for j in range(i + 1):
            R[i, j] = float(
                (res.learner.predict(sessions[j].test_idx) == sessions[j].test_y).mean()
            )
    summ = continual_summary(R)
    summ["adapt_seconds_total"] = float(sum(secs))
    return {
        "summary": summ,
        "R": R,
        "adapt_seconds": secs,
        "strategies": ["joint"] * T,
        "memory_bytes": int(sum(len(s.train_idx) for s in sessions) * RAW_IMAGE_BYTES),
    }


def _aggregate(per_seed: dict[str, dict[str, Any]]) -> dict[str, Any]:
    methods = list(next(iter(per_seed.values())))
    agg: dict[str, Any] = {}
    for m in methods:
        keys = per_seed[next(iter(per_seed))][m]["summary"].keys()
        agg[m] = {
            k: seed_summary([per_seed[s][m]["summary"][k] for s in per_seed]).as_dict()
            for k in keys
        }
    # Paired significance tests of every method against NCM and against the adaptive
    # selector (Wilcoxon signed-rank on per-seed final accuracy).
    tests: dict[str, Any] = {}
    for ref in ("ncm", "adaptive"):
        if ref not in methods:
            continue
        a = np.array([per_seed[s][ref]["summary"]["final_acc"] for s in per_seed])
        for m in methods:
            if m == ref:
                continue
            b = np.array([per_seed[s][m]["summary"]["final_acc"] for s in per_seed])
            diff = b - a
            p_val = (
                float(stats.wilcoxon(diff).pvalue)
                if np.any(diff != 0) and len(diff) > 5
                else float("nan")
            )
            tests[f"{m}_vs_{ref}"] = {
                "mean_diff": float(diff.mean()),
                "wilcoxon_p": p_val,
                "wins": int((diff > 0).sum()),
                "losses": int((diff < 0).sum()),
            }
    agg["_paired_tests"] = tests
    return agg
