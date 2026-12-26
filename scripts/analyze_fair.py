"""The analysis planned in docs/FAIR_TUNING.md, computed from run records only.

Writes results/analysis/fair/{continual,fewshot}.json and prints a summary. Parts whose runs
are not finished are reported as pending; a family is only complete with all its runs.

    uv run python scripts/analyze_fair.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from analyze_prereg import ENDPOINT, FOLDS, accuracies, paired  # noqa: E402

from fscl.analysis import describe, fold_level_test, holm_family, wilcoxon_p  # noqa: E402
from fscl.viz.report import latest  # noqa: E402

PROTOCOLS = {"mvtec": "continual_mvtec", "mvtec_1shot": "continual_mvtec_1shot"}
PROTOCOLS["neu"] = "continual_neu"
CONTRASTS = [
    ("replay", "finetune"),
    ("ewc", "finetune"),
    ("lwf", "finetune"),
    ("replay_ewc", "finetune"),
    ("replay_ewc", "replay"),
]
PRIMARY = ["linear_probe", "finetune"]


def final_acc(rec: dict[str, Any], strategy: str) -> np.ndarray:
    per_seed = rec["details"]["per_seed"]
    return np.array([per_seed[s][strategy]["summary"]["final_acc"] for s in sorted(per_seed)])


def continual() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, old_name in PROTOCOLS.items():
        new, old = latest("continual", f"continual_fair_{key}"), latest("continual", old_name)
        if new is None or old is None:
            out[key] = {"status": "pending"}
            continue
        strategies = list(new["metrics"].keys() - {"_paired_tests"})
        # NCM has no training: identical results show that sessions and shots are the same
        same = bool(np.allclose(final_acc(new, "ncm"), final_acc(old, "ncm"), atol=1e-9))
        tests = {}
        for a, b in CONTRASTS:
            d = final_acc(new, a) - final_acc(new, b)
            tests[f"{a} - {b}"] = {**describe(d), "p": wilcoxon_p(d), "wins": int((d > 0).sum())}
        out[key] = {
            "status": "complete",
            "same_sessions_as_original": same,
            "accuracy": {
                s: {
                    "shared_tuning": float(final_acc(old, s).mean()),
                    "own_tuning": float(final_acc(new, s).mean()),
                    "forgetting": new["metrics"][s]["forgetting"]["mean"],
                }
                for s in sorted(strategies)
            },
            "tests": holm_family(tests, key="p"),
        }
    return out


def fewshot() -> dict[str, Any]:
    primary: dict[str, dict[str, Any]] = {}
    other: dict[str, dict[str, Any]] = {}
    for bb in ("resnet", "dino"):
        fair, ncp = f"fair_{bb}", f"ncp_{bb}"
        folds = {k for k, *_ in accuracies(fair)}
        if folds != set(FOLDS):
            primary[bb] = {"status": f"pending ({len(folds)} of 5 folds)"}
            continue
        check = paired(ncp, "protonet_frozen", fair, "protonet_frozen", ENDPOINT)
        if max(map(abs, check.values())) > 1e-9:
            raise SystemExit(f"{bb}: the fair and NCP runs did not use the same episodes")
        for m in PRIMARY:
            primary[f"ncp - {m} ({bb})"] = fold_level_test(paired(ncp, "ncp", fair, m, ENDPOINT))
        for m in (*PRIMARY, "supervised_base"):
            r = fold_level_test(paired(fair, m, fair, "protonet_frozen", ENDPOINT))
            other[f"{m} - protonet_frozen ({bb})"] = r
            r = fold_level_test(paired(fair, m, f"fold_{bb}", m, ENDPOINT))
            other[f"{m}: within-product - mixed tuning ({bb})"] = r
    complete = all("p_t" in r for r in primary.values())
    return {
        "status": "complete" if complete else "pending",
        "primary": holm_family(primary) if complete else primary,
        "descriptive": other,
    }


def main() -> None:
    out = ROOT / "results/analysis/fair"
    out.mkdir(parents=True, exist_ok=True)
    cl, fs = continual(), fewshot()
    for name, res in (("continual", cl), ("fewshot", fs)):
        (out / f"{name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8", newline="\n")
    for key, r in cl.items():
        print(f"== continual {key}: {r['status']}")
        for s, v in r.get("accuracy", {}).items():
            old, new = 100 * v["shared_tuning"], 100 * v["own_tuning"]
            print(f"  {s:12} {old:5.1f} -> {new:5.1f}  forgetting {100 * v['forgetting']:.1f}")
        for n, t in r.get("tests", {}).items():
            lo, hi = 100 * t["ci95_low"], 100 * t["ci95_high"]
            mean, wins = 100 * t["mean"], t["wins"]
            print(f"  {n:24} {mean:+.2f} [{lo:+.2f}, {hi:+.2f}] {wins}/10 holm={t['p_holm']:.4f}")
    print(f"== few-shot: {fs['status']}")
    for n, t in {**fs["primary"], **fs["descriptive"]}.items():
        if "mean_diff" not in t:
            print(f"  {n}: {t['status']}")
            continue
        lo, hi = 100 * t["diff_ci95_low"], 100 * t["diff_ci95_high"]
        p = f"holm={t['p_holm']:.4f}" if "p_holm" in t else "(descriptive)"
        wins = t["folds_favouring"]
        print(f"  {n:52} {100 * t['mean_diff']:+.2f} [{lo:+.2f}, {hi:+.2f}] {wins}/5 folds {p}")


if __name__ == "__main__":
    main()
