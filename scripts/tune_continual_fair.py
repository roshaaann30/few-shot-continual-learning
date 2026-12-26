"""Equal-budget tuning of every continual strategy (docs/FAIR_TUNING.md, part A).

``scripts/tune_continual.py`` chose ``steps`` and ``lr_top`` by the accuracy of *replay* and
gave them to every strategy. Here each strategy that trains, and joint training, gets the
same number of configurations and is scored by its own final accuracy, on the same sequences
of MVTec *base* categories (seeds 100-102). Trial 0 is the old shared setting. Evaluation
categories are never used.

Every trial is appended to results/tuning/continual_fair/trials.jsonl; re-running resumes.
Writes best.json there.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from fscl.config import ContinualConfig
from fscl.continual.learner import ContinualLearner
from fscl.continual.protocol import Session, build_sessions, run_sequence
from fscl.data.splits import MVTEC_CLASS_SPLIT
from fscl.experiments.common import Prepared, prepare
from fscl.experiments.continual import _cl_config, _classes_of, _fixed, _joint, _train_mask
from fscl.experiments.tune import Space, sample_params
from fscl.tracking import _git_commit
from fscl.utils import seed_everything, setup_logging

SEEDS = (100, 101, 102)
TRIALS = 12
SHARED = {"steps": 30, "lr_top": 1e-4, "lr_head": 1e-2, "ewc_lambda": 1e8, "lwf_alpha": 2.0}
COMMON: Space = {
    "steps": ("choice", [15, 30, 60, 120]),
    "lr_top": ("log", 1e-5, 1e-3),
    "lr_head": ("log", 1e-3, 1e-1),
}
EWC: Space = {**COMMON, "ewc_lambda": ("log", 1e6, 1e11)}
SPACES: dict[str, Space] = {
    "finetune": COMMON,
    "replay": COMMON,
    "ewc": EWC,
    "lwf": {**COMMON, "lwf_alpha": ("log", 0.1, 30.0)},
    "replay_ewc": EWC,
    "joint": COMMON,
}
OUT = Path("results/tuning/continual_fair")


def trial_params(strategy: str) -> list[dict[str, float]]:
    """Trial 0 = the old shared setting; the rest are seeded draws from the space."""
    space = SPACES[strategy]
    rng = np.random.default_rng([100, sorted(SPACES).index(strategy)])
    return [{k: SHARED[k] for k in space}, *(sample_params(space, rng) for _ in range(TRIALS - 1))]


def base_sessions(p: Prepared, seed: int) -> list[Session]:
    """Three base categories first, then one per session (7 sessions, 5 shots)."""
    cats = np.random.default_rng(seed).permutation(list(MVTEC_CLASS_SPLIT["base"]))
    groups = [[c for g in cats[:3] for c in _classes_of(p, g)]]
    groups += [_classes_of(p, g) for g in cats[3:]]
    mask = _train_mask(p, [c for g in groups for c in g], 5, 3, seed)
    return build_sessions(groups, p.labels, mask)


def score(p: Prepared, strategy: str, prm: dict[str, float], device: torch.device) -> list[float]:
    cfg = ContinualConfig(name="tune", strategy_params={strategy: prm})
    accs = []
    for seed in SEEDS:
        seed_everything(seed)
        sessions = base_sessions(p, seed)
        if strategy == "joint":
            accs.append(_joint(cfg, p, sessions, device, seed)["summary"]["final_acc"])
            continue
        learner = ContinualLearner(
            p.bb.fresh_top(),
            p.bb.feature_dim,
            p.feats,
            device,
            _cl_config(cfg, strategy=strategy),
            seed,
        )
        accs.append(run_sequence(learner, sessions, _fixed(strategy)).summary()["final_acc"])
    return accs


def main() -> None:
    setup_logging("WARNING")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = prepare("mvtec_ad", "resnet18_imagenet", 224, device)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "trials.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    rows = [json.loads(line) for line in lines]
    done = {(r["strategy"], r["trial"]) for r in rows}
    for strategy in SPACES:
        for i, prm in enumerate(trial_params(strategy)):
            if (strategy, i) in done:
                continue
            t0 = time.perf_counter()
            row = {"strategy": strategy, "trial": i, "params": prm}
            try:
                accs = score(p, strategy, prm, device)
                row |= {"status": "finished", "per_seed": accs, "score": float(np.mean(accs))}
            except FloatingPointError as exc:  # divergence still uses up the budget
                row |= {"status": "failed", "score": None, "error": repr(exc)}
            row["seconds"] = time.perf_counter() - t0
            rows.append(row)
            with path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
    best = {}
    for s in SPACES:
        ok = [r for r in rows if r["strategy"] == s and r["status"] == "finished"]
        best[s] = max(ok, key=lambda r: (r["score"], -r["trial"]))
    summary = {
        "git_commit": _git_commit(),
        "trials_per_strategy": TRIALS,
        "seeds": SEEDS,
        "strategy_params": {s: b["params"] for s, b in best.items()},
        "best": {
            s: {
                "trial": b["trial"],
                "score": b["score"],
                "shared_setting_score": next(
                    r["score"] for r in rows if r["strategy"] == s and r["trial"] == 0
                ),
            }
            for s, b in best.items()
        },
    }
    (OUT / "best.json").write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
