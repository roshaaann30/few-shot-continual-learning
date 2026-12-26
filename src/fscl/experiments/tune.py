"""Equal-budget random hyper-parameter search on validation categories (``fscl tune``).

Fairness rules
--------------
* Every method gets exactly ``cfg.trials`` configurations. Trial 0 is the method's
  default configuration; trials 1.. are independent draws from the method's search space
  (:data:`SEARCH_SPACES`, declared up front, roughly equally wide for every method).
* Training uses base categories only; every trial is scored on *validation*-category
  episodes (``score_way``-way, averaged over ``score_shots``). Novel categories are never
  loaded into a predictor. Scoring episodes use a sampler seed (``30_000 + seed``) that
  differs from the checkpoint-selection episodes inside training (``10_000 + seed``).
* A trial that fails (e.g. CUDA out of memory) is recorded with ``status="failed"`` and
  still counts towards the budget.
* Each finished trial is appended to ``results/tuning/<name>/trials.jsonl``; re-running
  the same config resumes. ``best.json`` holds the selected ``method_params`` block.
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from fscl.config import AugmentConfig, TuneConfig
from fscl.data.splits import resolve_class_split
from fscl.experiments.common import prepare
from fscl.experiments.fewshot import default_params, fit_method, make_pools, val_accuracy
from fscl.tracking import _git_commit, results_dir
from fscl.utils import get_device, long_path, seed_everything

log = logging.getLogger(__name__)

# (kind, low, high) for "log"/"uniform"; ("choice", [values]) for discrete choices.
Space = dict[str, tuple[Any, ...]]
_WD: tuple[Any, ...] = ("choice", [0.0, 1e-5, 1e-4, 1e-3, 1e-2])
_MAML: Space = {
    "outer_lr": ("log", 1e-5, 1e-3),
    "inner_lr": ("log", 1e-3, 0.3),
    "inner_lr_top": ("log", 1e-5, 3e-3),
    "inner_steps": ("choice", [1, 3, 5]),
    "meta_batch": ("choice", [2, 4]),
    "iterations": ("choice", [500, 1000, 1500]),
    "weight_decay": _WD,
}
SEARCH_SPACES: dict[str, Space] = {
    "linear_probe": {
        "lr": ("log", 1e-3, 1.0),
        "steps": ("choice", [50, 100, 200, 400]),
        "weight_decay": ("log", 1e-5, 1e-1),
    },
    "finetune": {
        "steps": ("choice", [10, 25, 50, 100, 150]),
        "lr_top": ("log", 1e-5, 3e-3),
        "lr_head": ("log", 1e-3, 1e-1),
        "weight_decay": _WD,
    },
    "supervised_base": {
        "lr": ("log", 1e-5, 1e-3),
        "epochs": ("choice", [10, 20, 30, 50]),
        "weight_decay": _WD,
    },
    "protonet_meta": {
        "lr": ("log", 1e-5, 1e-3),
        "weight_decay": _WD,
        "iterations": ("choice", [500, 1000, 1500, 2500]),
        "train_shot": ("choice", [1, 5]),
    },
    "maml": _MAML,
    "fomaml": _MAML,
    "anil": {k: v for k, v in _MAML.items() if k != "inner_lr_top"},
}


def sample_params(space: Space, rng: np.random.Generator) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, spec in space.items():
        kind = spec[0]
        if kind == "log":
            out[key] = float(math.exp(rng.uniform(math.log(spec[1]), math.log(spec[2]))))
        elif kind == "uniform":
            out[key] = float(rng.uniform(spec[1], spec[2]))
        elif kind == "choice":
            out[key] = spec[1][int(rng.integers(len(spec[1])))]
        else:
            raise ValueError(f"unknown search-space kind {kind!r}")
    return out


def trial_params(cfg: TuneConfig, method: str) -> list[dict[str, float]]:
    """The full, deterministic list of configurations for ``method`` (trial 0 = default)."""
    default = default_params(cfg.meta)[method]
    rng = np.random.default_rng([cfg.seed, sorted(SEARCH_SPACES).index(method)])
    draws = [{**default, **sample_params(SEARCH_SPACES[method], rng)} for _ in range(cfg.trials)]
    return [dict(default), *draws[1:]]


def tuning_dir(name: str) -> Path:
    return results_dir() / "tuning" / name


def _load_trials(path: Path) -> list[dict[str, Any]]:
    if not long_path(path).exists():
        return []
    lines = long_path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def select_best(trials: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Best finished trial per method by validation score (ties -> lower trial index)."""
    best: dict[str, dict[str, Any]] = {}
    for t in trials:
        if t["status"] != "finished":
            continue
        cur = best.get(t["method"])
        if cur is None or t["score"] > cur["score"]:
            best[t["method"]] = t
    return best


def run_tuning(cfg: TuneConfig) -> dict[str, Any]:
    device = get_device(cfg.device)
    p = prepare(cfg.dataset, cfg.backbone, cfg.resolution, device)
    if not p.bb.tunable and any(m not in ("linear_probe",) for m in cfg.methods):
        raise ValueError(f"backbone {cfg.backbone} has no tunable layers")
    split = resolve_class_split(p.ds, cfg.class_split)
    pools = make_pools(p, split, device, AugmentConfig())
    within = cfg.score_within_way > 0
    way = cfg.score_within_way if within else min(cfg.score_way, len(np.unique(pools.val_y)))

    out_dir = tuning_dir(cfg.name)
    long_path(out_dir).mkdir(parents=True, exist_ok=True)
    trials_path = out_dir / "trials.jsonl"
    trials = _load_trials(trials_path)
    done = {(t["method"], t["trial"]) for t in trials}

    for method in cfg.methods:
        for i, prm in enumerate(trial_params(cfg, method)):
            if (method, i) in done:
                continue
            seed_everything(cfg.seed)
            row: dict[str, Any] = {"method": method, "trial": i, "params": prm}
            t0 = time.perf_counter()
            try:
                fitted = fit_method(method, prm, pools, p.bb, device, cfg.seed, cfg.meta)
                fit_s = time.perf_counter() - t0
                per_shot = {
                    str(k): val_accuracy(
                        fitted.make,
                        pools,
                        way,
                        k,
                        cfg.n_query,
                        cfg.score_episodes,
                        30_000 + cfg.seed,
                        within_product=within,
                    )
                    for k in cfg.score_shots
                }
                row.update(
                    status="finished",
                    score=float(np.mean(list(per_shot.values()))),
                    per_shot=per_shot,
                    fit_seconds=fit_s,
                    total_seconds=time.perf_counter() - t0,
                )
            except (RuntimeError, FloatingPointError) as exc:  # OOM, divergence
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                row.update(
                    status="failed",
                    score=None,
                    error=repr(exc)[:500],
                    total_seconds=time.perf_counter() - t0,
                )
            log.info(
                "tune %s trial %d/%d: %s score=%s (%.0fs)",
                method,
                i + 1,
                cfg.trials,
                row["status"],
                row.get("score"),
                row["total_seconds"],
            )
            trials.append(row)
            with long_path(trials_path).open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")

    best = select_best([t for t in trials if t["method"] in cfg.methods])
    summary = {
        "name": cfg.name,
        "git_commit": _git_commit(),
        "config": cfg.model_dump(),
        "search_spaces": {m: SEARCH_SPACES[m] for m in cfg.methods},
        "budget_trials_per_method": cfg.trials,
        "method_params": {m: b["params"] for m, b in best.items()},
        "best": {
            m: {
                "trial": b["trial"],
                "score": b["score"],
                "per_shot": b["per_shot"],
                "default_score": next(
                    (t["score"] for t in trials if t["method"] == m and t["trial"] == 0), None
                ),
            }
            for m, b in best.items()
        },
        "compute_seconds": {
            m: float(sum(t["total_seconds"] for t in trials if t["method"] == m))
            for m in cfg.methods
        },
        "failed_trials": {
            m: sum(1 for t in trials if t["method"] == m and t["status"] != "finished")
            for m in cfg.methods
        },
    }
    long_path(out_dir / "best.json").write_text(
        json.dumps(summary, indent=2, default=list), encoding="utf-8"
    )
    return summary
