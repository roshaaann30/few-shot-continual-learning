"""Continual-learning hyper-parameters, tuned on MVTec *base* categories only.

Sequences: 3 base categories as session 0, then one base category per session (7 sessions),
5 shots, 3 seeds. Stage 1 picks the shared optimisation budget (``steps``, ``lr_top``) by the
final accuracy of experience replay; stage 2 picks ``ewc_lambda`` and ``lwf_alpha`` for their
strategies under that budget. Evaluation categories (val/novel) are never used.
Output: results/tuning/continual.json
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import torch

from fscl.continual.learner import CLConfig, ContinualLearner
from fscl.continual.protocol import build_sessions, run_sequence
from fscl.data.splits import MVTEC_CLASS_SPLIT
from fscl.experiments.common import prepare
from fscl.experiments.continual import _classes_of, _fixed, _train_mask
from fscl.utils import seed_everything, setup_logging

SEEDS = (100, 101, 102)


def evaluate(p, cfg: CLConfig, strategy: str, device: torch.device) -> float:  # type: ignore[no-untyped-def]
    accs = []
    for seed in SEEDS:
        seed_everything(seed)
        cats = np.random.default_rng(seed).permutation(list(MVTEC_CLASS_SPLIT["base"]))
        groups = [[c for g in cats[:3] for c in _classes_of(p, g)]]
        groups += [_classes_of(p, g) for g in cats[3:]]
        mask = _train_mask(p, [c for g in groups for c in g], 5, 3, seed)
        sessions = build_sessions(groups, p.labels, mask)
        learner = ContinualLearner(p.bb.fresh_top(), 512, p.feats, device, cfg, seed)
        accs.append(run_sequence(learner, sessions, _fixed(strategy)).summary()["final_acc"])
    return float(np.mean(accs))


def main() -> None:
    setup_logging("WARNING")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = prepare("mvtec_ad", "resnet18_imagenet", 224, device)
    out: dict[str, object] = {"seeds": SEEDS}
    stage1 = []
    for steps, lr_top in itertools.product([30, 60, 120], [1e-4, 1e-3]):
        acc = evaluate(p, CLConfig(steps=steps, lr_top=lr_top), "replay", device)
        stage1.append({"steps": steps, "lr_top": lr_top, "replay_final_acc": acc})
        print(json.dumps(stage1[-1]), flush=True)
    best = max(stage1, key=lambda r: r["replay_final_acc"])
    out["stage1"], out["budget"] = stage1, best
    base = {"steps": best["steps"], "lr_top": best["lr_top"]}
    ewc = []
    for lam in [10.0, 100.0, 1000.0, 10000.0]:
        acc = evaluate(p, CLConfig(**base, ewc_lambda=lam), "ewc", device)
        ewc.append({"ewc_lambda": lam, "final_acc": acc})
        print(json.dumps(ewc[-1]), flush=True)
    lwf = []
    for alpha in [0.5, 1.0, 2.0, 5.0]:
        acc = evaluate(p, CLConfig(**base, lwf_alpha=alpha), "lwf", device)
        lwf.append({"lwf_alpha": alpha, "final_acc": acc})
        print(json.dumps(lwf[-1]), flush=True)
    out["ewc"], out["lwf"] = ewc, lwf
    out["selected"] = {**base,
                       "ewc_lambda": max(ewc, key=lambda r: r["final_acc"])["ewc_lambda"],
                       "lwf_alpha": max(lwf, key=lambda r: r["final_acc"])["lwf_alpha"]}
    path = Path("results/tuning/continual.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print("selected", out["selected"])


if __name__ == "__main__":
    main()
