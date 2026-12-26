"""The registered analysis of docs/PREREGISTRATION.md §5, computed from run records only.

Writes results/analysis/prereg/{primary,secondary}.{csv,json} and prints a summary.
Folds whose run is not finished yet are left out and the row is marked incomplete, so the
script can be re-run as the staged queue progresses; a family is only *confirmatory* when
all 5 folds are present.

    uv run python scripts/analyze_prereg.py
"""

from __future__ import annotations

import csv
import json
import sys
from functools import cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fscl.analysis import fold_level_test, holm_family  # noqa: E402
from fscl.viz.report import latest  # noqa: E402

FOLDS = range(5)
ENDPOINT = ("wc4w1s", "wc4w5s")
BB = {"resnet": "resnet18_imagenet", "dino": "vits16_dino"}


@cache
def accuracies(run: str) -> dict[tuple[int, int, str, str], float]:
    """(fold, seed, setting, method) -> accuracy, over the finished fold runs ``run_f{k}``."""
    out: dict[tuple[int, int, str, str], float] = {}
    for k in FOLDS:
        rec = latest("fewshot", f"{run}_f{k}")
        if rec is None:
            continue
        for _, res in rec["details"]["per_seed"].items():
            for seed, settings in res["seeds"].items():
                for setting, methods in settings.items():
                    for method, v in methods.items():
                        out[(k, int(seed), setting, method)] = float(v["mean"])
    return out


def paired(
    a_run: str, a: str, b_run: str, b: str, settings: tuple[str, ...]
) -> dict[tuple[int, int], float]:
    """(fold, seed) -> mean over ``settings`` of acc(a) - acc(b); runs share episodes."""
    ra, rb = accuracies(a_run), accuracies(b_run)
    out = {}
    for k, s in sorted({(k, s) for (k, s, _, _) in ra}):
        keys = [(k, s, st) for st in settings]
        if all((*x, a) in ra for x in keys) and all((*x, b) in rb for x in keys):
            out[(k, s)] = sum(ra[(*x, a)] - rb[(*x, b)] for x in keys) / len(keys)
    return out


Spec = tuple[str, str, str, str, str, tuple[str, ...]]  # name, a_run, a, b_run, b, settings


def primary_specs() -> list[Spec]:
    return [
        (
            "P1 ncp - protonet_frozen (ResNet)",
            "ncp_resnet",
            "ncp",
            "ncp_resnet",
            "protonet_frozen",
            ENDPOINT,
        ),
        (
            "P2 ncp - protonet_frozen (DINO)",
            "ncp_dino",
            "ncp",
            "ncp_dino",
            "protonet_frozen",
            ENDPOINT,
        ),
        (
            "P3 ncp_center - ncp_global (DINO)",
            "ncp_dino",
            "ncp_center",
            "ncp_dino",
            "ncp_global",
            ENDPOINT,
        ),
        (
            "P4 finetune - protonet_frozen (ResNet)",
            "fold_resnet",
            "finetune",
            "fold_resnet",
            "protonet_frozen",
            ENDPOINT,
        ),
        (
            "P5 protonet_meta - protonet_frozen (ResNet)",
            "fold_resnet",
            "protonet_meta",
            "fold_resnet",
            "protonet_frozen",
            ENDPOINT,
        ),
    ]


def secondary_specs() -> list[Spec]:
    out: list[Spec] = []
    for st in ("5w1s", "5w5s", "wc4w10s"):
        out += [
            (f"P1@{st}", "ncp_resnet", "ncp", "ncp_resnet", "protonet_frozen", (st,)),
            (f"P2@{st}", "ncp_dino", "ncp", "ncp_dino", "protonet_frozen", (st,)),
            (f"P3@{st}", "ncp_dino", "ncp_center", "ncp_dino", "ncp_global", (st,)),
        ]
    for bb in ("resnet", "dino"):
        run = f"ncp_{bb}"
        for arm in ("simpleshot", "ncp_weight", "ncp_center"):
            out.append(
                (f"{arm} - protonet_frozen ({bb})", run, arm, run, "protonet_frozen", ENDPOINT)
            )
        out.append((f"ncp - ncp_center ({bb})", run, "ncp", run, "ncp_center", ENDPOINT))
        out.append((f"ncp - finetune ({bb})", run, "ncp", f"fold_{bb}", "finetune", ENDPOINT))
    out.append(("P3 on ResNet", "ncp_resnet", "ncp_center", "ncp_resnet", "ncp_global", ENDPOINT))
    out.append(
        (
            "finetune - protonet_frozen (dino)",
            "fold_dino",
            "finetune",
            "fold_dino",
            "protonet_frozen",
            ENDPOINT,
        )
    )
    for m in ("maml", "fomaml", "anil"):
        out.append(
            (
                f"{m} - protonet_frozen (resnet)",
                "fold_resnet",
                m,
                "fold_resnet",
                "protonet_frozen",
                ENDPOINT,
            )
        )
    return out


def ece_results(out: Path) -> dict[str, dict[str, Any]]:
    """The registered ECE comparisons, written by ``ncp_calibration.py`` (run it first).

    ECE differences: negative favours NCP, so ``folds_favouring`` counts folds where NCP is worse.
    """
    path = out / "calibration.json"
    done = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    res = {}
    for bb in BB:
        r = dict(done.get(f"ece: ncp - protonet_frozen ({bb})", {"n_folds": 0, "p_t": 1.0}))
        n = r["n_folds"]
        r["status"] = "complete" if n == 5 else f"incomplete ({n} of 5 folds)"
        res[f"ECE ncp - protonet_frozen ({bb}), lower is better"] = r
    return res


def run_family(
    specs: list[Spec], extra: dict[str, dict[str, Any]] | None = None
) -> dict[str, dict[str, Any]]:
    res: dict[str, dict[str, Any]] = {}
    for name, a_run, a, b_run, b, settings in specs:
        pairs = paired(a_run, a, b_run, b, settings)
        folds = {k for k, _ in pairs}
        if len(folds) < 2:
            res[name] = {"status": f"pending ({len(folds)} of 5 folds)", "p_t": 1.0}
            continue
        r = fold_level_test(pairs)
        r["status"] = "complete" if len(folds) == 5 else f"incomplete ({len(folds)} of 5 folds)"
        r.update(a=f"{a_run}:{a}", b=f"{b_run}:{b}", settings="+".join(settings))
        res[name] = r
    return holm_family(res | (extra or {}))


def write(name: str, fam: dict[str, dict[str, Any]], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(fam, indent=2), encoding="utf-8")
    cols = [
        "comparison",
        "status",
        "n_folds",
        "n_pairs",
        "mean_diff",
        "diff_ci95_low",
        "diff_ci95_high",
        "sd_between_folds",
        "d_z",
        "t",
        "p_t",
        "p_holm",
        "p_signflip",
        "folds_favouring",
        "pairs_favouring",
        "worst_fold",
        "best_fold",
        "mde_at_alpha",
    ]
    with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for comp, r in fam.items():
            w.writerow({"comparison": comp, **r})


def main() -> None:
    out = ROOT / "results/analysis/prereg"
    for name, specs in (("primary", primary_specs()), ("secondary", secondary_specs())):
        fam = run_family(specs, ece_results(out) if name == "secondary" else None)
        write(name, fam, out)
        print(f"== {name} (Holm over {len(fam)})")
        for comp, r in fam.items():
            if "mean_diff" not in r:
                print(f"  {comp:48} {r['status']}")
                continue
            print(
                f"  {comp:48} {100 * r['mean_diff']:+6.2f} pts "
                f"[{100 * r['diff_ci95_low']:+.2f}, {100 * r['diff_ci95_high']:+.2f}] "
                f"d_z={r['d_z']:.2f} p={r['p_t']:.4f} holm={r['p_holm']:.4f} "
                f"folds {r['folds_favouring']}/{r['n_folds']}  {r['status']}"
            )


if __name__ == "__main__":
    main()
