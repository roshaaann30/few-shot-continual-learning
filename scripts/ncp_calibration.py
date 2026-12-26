"""Secondary analysis (PREREGISTRATION §3/§5): calibration of frozen prototypes vs NCP.

For each backbone and fold, a temperature per arm is fitted on **base-class** episodes
(within-product 4-way 5-shot, 300 episodes, seed 200) by minimising NLL over a log grid.
Novel-class episodes are re-created with the registered runs' seeds (same sampler, so the
same episodes), giving per-(fold, seed) ECE (15 equal-width bins, top label), NLL and
accuracy; the accuracy must equal the registered run's, which is checked. Writes
results/analysis/prereg/calibration.{csv,json}.

Run after the ncp_* runs (they build the GPU reference-feature cache):

    uv run python scripts/ncp_calibration.py
"""

from __future__ import annotations

import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fscl.analysis import fold_level_test  # noqa: E402
from fscl.config import AugmentConfig  # noqa: E402
from fscl.data.episodes import EpisodeSampler  # noqa: E402
from fscl.data.splits import resolve_class_split  # noqa: E402
from fscl.experiments.common import prepare  # noqa: E402
from fscl.experiments.fewshot import build_ncp_context, make_pools  # noqa: E402
from fscl.fewshot import ncp  # noqa: E402
from fscl.fewshot.core import compute_prototypes, embed, squared_euclidean_logits  # noqa: E402
from fscl.utils import get_device  # noqa: E402
from fscl.viz.report import latest  # noqa: E402

ARMS = ("protonet_frozen", "ncp")
BB = {"resnet": "resnet18_imagenet", "dino": "vits16_dino"}
TAUS = np.exp(np.linspace(np.log(0.005), np.log(2.0), 60))
SHOTS = (1, 5)
EPISODES, N_QUERY = 300, 5


def episode_logits(z: torch.Tensor, ep) -> torch.Tensor:
    s, q = F.normalize(z[ep.support_idx], dim=1), F.normalize(z[ep.query_idx], dim=1)
    protos = compute_prototypes(s, ep.support_y.to(z.device), len(ep.classes))
    return squared_euclidean_logits(q, protos)


def ece(probs: torch.Tensor, y: torch.Tensor, bins: int = 15) -> float:
    conf, pred = probs.max(1)
    acc = (pred == y).float()
    edges = torch.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in itertools.pairwise(edges):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += float(m.float().mean()) * abs(float(acc[m].mean()) - float(conf[m].mean()))
    return total


def collect(z, labels, groups, shot, seed, n):
    sampler = EpisodeSampler(labels, 4, shot, N_QUERY, seed=seed, groups=groups)
    logits, ys = [], []
    for _ in range(n):
        ep = sampler.sample()
        logits.append(episode_logits(z, ep))
        ys.append(ep.query_y.to(z.device))
    return logits, ys


def main() -> None:
    device = get_device("auto")
    rows, pairs = [], {arm: {} for arm in ARMS}
    for bb_key, bb in BB.items():
        for k in range(5):
            rec = latest("fewshot", f"ncp_{bb_key}_f{k}")
            if rec is None:
                print(f"skip {bb_key} fold {k}: ncp run not finished")
                continue
            p = prepare("mvtec_ad", bb, 224, device)
            split = resolve_class_split(p.ds, f"fold{k}")
            pools = make_pools(p, split, device, AugmentConfig())
            params = rec["details"]["per_seed"][bb]["params"]
            ctx = build_ncp_context(p, pools, list(ARMS), params, device)
            groups = {i: c.split("/", 1)[0] for i, c in enumerate(p.class_names)}
            with torch.no_grad():
                base = embed(p.bb.top, pools.base.plain, device).float()
                novel = embed(p.bb.top, pools.novel.plain, device).float()
                for arm in ARMS:
                    zb = ncp.transform(arm, base, ctx.ref, ctx.lam.get(arm, 0.5), ctx.base_mean)
                    lb, yb = collect(zb, pools.base_y, groups, 5, 200, EPISODES)
                    lb, yb = torch.cat(lb), torch.cat(yb)
                    nll = [float(F.cross_entropy(lb / t, yb)) for t in TAUS]
                    tau = float(TAUS[int(np.argmin(nll))])
                    zn = ncp.transform(arm, novel, ctx.ref, ctx.lam.get(arm, 0.5), ctx.base_mean)
                    for seed in rec["seeds"]:
                        res = {}
                        for shot in SHOTS:
                            ln, yn = collect(zn, pools.novel_y, groups, shot, seed, EPISODES)
                            acc_ep = [
                                float((lg.argmax(1) == y).float().mean())
                                for lg, y in zip(ln, yn, strict=True)
                            ]
                            ln, yn = torch.cat(ln), torch.cat(yn)
                            probs = F.softmax(ln / tau, 1)
                            setting = f"wc4w{shot}s"
                            reg = rec["details"]["per_seed"][bb]["seeds"][str(seed)][setting][arm][
                                "mean"
                            ]
                            if abs(np.mean(acc_ep) - reg) > 1e-4:
                                raise RuntimeError(
                                    f"episodes differ from run: {bb} f{k} s{seed} {setting} {arm}"
                                )
                            res[setting] = (
                                ece(probs.cpu(), yn.cpu()),
                                float(F.cross_entropy(ln / tau, yn)),
                                float(np.mean(acc_ep)),
                            )
                        e = float(np.mean([v[0] for v in res.values()]))
                        nl = float(np.mean([v[1] for v in res.values()]))
                        rows.append(
                            {
                                "backbone": bb_key,
                                "fold": k,
                                "seed": seed,
                                "arm": arm,
                                "tau": tau,
                                "ece": e,
                                "nll": nl,
                                "acc": float(np.mean([v[2] for v in res.values()])),
                            }
                        )
                        pairs[arm][(bb_key, k, seed)] = (e, nl)
            print(f"done {bb_key} fold {k}")
    out = ROOT / "results/analysis/prereg"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "calibration.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for bb_key in BB:
        for i, metric in enumerate(("ece", "nll")):
            d = {
                (k, s): pairs["ncp"][(b, k, s)][i] - pairs["protonet_frozen"][(b, k, s)][i]
                for (b, k, s) in pairs["ncp"]
                if b == bb_key
            }
            if len({k for k, _ in d}) >= 2:
                summary[f"{metric}: ncp - protonet_frozen ({bb_key})"] = fold_level_test(d)
    (out / "calibration.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name, r in summary.items():
        print(
            f"{name}: {r['mean_diff']:+.4f} "
            f"[{r['diff_ci95_low']:+.4f}, {r['diff_ci95_high']:+.4f}] p={r['p_t']:.4f}"
        )


if __name__ == "__main__":
    main()
