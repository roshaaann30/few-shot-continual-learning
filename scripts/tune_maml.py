"""Grid search of MAML inner-loop learning rates on *validation* categories only.

Short meta-training (``--iterations``) per grid point, 5-way 5-shot, seed 0. The selected
values are written to results/tuning/maml_inner_lr.json and copied into the configs by hand
(see EXPERIMENTS.md). Novel categories are never touched.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from fscl.data.episodes import EpisodeSampler
from fscl.data.splits import MVTEC_CLASS_SPLIT, class_split_by_group
from fscl.experiments.common import prepare
from fscl.experiments.fewshot import _pool
from fscl.fewshot.meta import MAMLLearner, episodic_accuracy
from fscl.utils import seed_everything, setup_logging


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=150)
    ap.add_argument("--second-order", action="store_true")
    ap.add_argument("--head-lrs", type=float, nargs="+", default=[0.001, 0.003, 0.01, 0.03, 0.1])
    ap.add_argument("--top-lrs", type=float, nargs="+", default=[1e-4, 5e-4, 2e-3])
    args = ap.parse_args()
    setup_logging("WARNING")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = prepare("mvtec_ad", "resnet18_imagenet", 224, device)
    split = class_split_by_group(p.ds, MVTEC_CLASS_SPLIT)
    base_f, base_y = _pool(p, split.base, device)
    val_f, val_y = _pool(p, split.val, device)
    results = []
    for lr_head, lr_top in itertools.product(args.head_lrs, args.top_lrs):
        seed_everything(0)
        ml = MAMLLearner(
            p.bb.fresh_top(),
            512,
            5,
            device,
            inner="all",
            inner_lr=lr_head,
            inner_lr_top=lr_top,
            inner_steps=5,
            second_order=args.second_order,
        )
        sampler = EpisodeSampler(base_y, 5, 5, 3, seed=0)
        diverged = False
        for _ in range(args.iterations):
            try:
                ml.train_step(base_f, sampler)
            except FloatingPointError:
                diverged = True
                break
        acc = (
            float("nan")
            if diverged
            else float(
                np.mean(
                    episodic_accuracy(
                        lambda ep, ml=ml: ml.predict(val_f, ep, 5),
                        EpisodeSampler(val_y, 5, 5, 3, 1),
                        100,
                    )
                )
            )
        )
        results.append(
            {"inner_lr_head": lr_head, "inner_lr_top": lr_top, "val_acc": acc, "diverged": diverged}
        )
        print(json.dumps(results[-1]))
    best = max((r for r in results if not r["diverged"]), key=lambda r: r["val_acc"])
    out = Path("results/tuning/maml_inner_lr.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "grid": results,
                "best": best,
                "iterations": args.iterations,
                "second_order": args.second_order,
            },
            indent=1,
        )
    )
    print("best", best)


if __name__ == "__main__":
    main()
