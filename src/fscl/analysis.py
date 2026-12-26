"""Seed-level analysis of run records: raw CSV, descriptive statistics, paired tests.

Every number written here is computed from the per-seed values stored in a run record
(``results/runs/*.json``); nothing is entered by hand.

* ``describe``: n, mean, sample std, Student-t 95 % CI, median, min, max over seeds.
* ``paired_vs``: for each (setting, method) vs a reference method, the per-seed paired
  difference, its t-CI, a two-sided Wilcoxon signed-rank p-value, the number of seeds where
  the method wins, and a Holm-adjusted p-value over the whole family of comparisons.
* ``checkpoint_effect`` (H6): the paired init effect averaged within each independently
  meta-trained checkpoint, then summarised with *checkpoints* as the unit, plus a one-way
  variance decomposition (between-checkpoint vs within-checkpoint seed variance).
"""

from __future__ import annotations

import csv
import itertools
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from fscl.metrics import holm_adjust


def describe(values: list[float] | np.ndarray) -> dict[str, float]:
    v = np.asarray(values, dtype=np.float64)
    n = int(v.size)
    if n == 0:
        raise ValueError("no values")
    std = float(v.std(ddof=1)) if n > 1 else float("nan")
    half = float(stats.t.ppf(0.975, n - 1)) * std / math.sqrt(n) if n > 1 else float("nan")
    return {
        "n": n,
        "mean": float(v.mean()),
        "std": std,
        "ci95_low": float(v.mean()) - half,
        "ci95_high": float(v.mean()) + half,
        "median": float(np.median(v)),
        "min": float(v.min()),
        "max": float(v.max()),
    }


def wilcoxon_p(diffs: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank p; 1.0 when every difference is zero."""
    d = np.asarray(diffs, dtype=np.float64)
    if np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)


# ------------------------------------------------------------------ few-shot records
def fewshot_rows(record: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per (backbone, seed, setting, method): the raw per-seed results."""
    rows = []
    for bb, res in record["details"]["per_seed"].items():
        for seed, settings in res["seeds"].items():
            for setting, methods in settings.items():
                for method, v in methods.items():
                    rows.append(
                        {
                            "run_id": record["run_id"],
                            "backbone": bb,
                            "seed": int(seed),
                            "setting": setting,
                            "method": method,
                            "accuracy": v["mean"],
                            "accuracy_ci95_episodes": v["ci95"],
                            "episodes": v["n"],
                            "macro_f1": v.get("macro_f1"),
                            "ms_per_episode": v.get("ms_per_episode"),
                        }
                    )
    return rows


def _by(rows: list[dict[str, Any]], metric: str) -> dict[tuple[str, str, str], dict[int, float]]:
    out: dict[tuple[str, str, str], dict[int, float]] = defaultdict(dict)
    for r in rows:
        if r.get(metric) is not None:
            out[(r["backbone"], r["setting"], r["method"])][r["seed"]] = float(r[metric])
    return out


def summary_table(rows: list[dict[str, Any]], metric: str = "accuracy") -> list[dict[str, Any]]:
    return [
        {"backbone": bb, "setting": s, "method": m, "metric": metric, **describe(list(v.values()))}
        for (bb, s, m), v in sorted(_by(rows, metric).items())
    ]


def paired_vs(
    rows: list[dict[str, Any]], reference: str, metric: str = "accuracy"
) -> list[dict[str, Any]]:
    """Every method vs ``reference`` in every (backbone, setting); Holm over the family."""
    by = _by(rows, metric)
    out: list[dict[str, Any]] = []
    for (bb, setting, method), vals in sorted(by.items()):
        if method == reference or (bb, setting, reference) not in by:
            continue
        ref = by[(bb, setting, reference)]
        seeds = sorted(set(vals) & set(ref))
        d = np.array([vals[s] - ref[s] for s in seeds])
        desc = describe(d)
        out.append(
            {
                "backbone": bb,
                "setting": setting,
                "method": method,
                "reference": reference,
                "n_seeds": len(seeds),
                "mean_diff": desc["mean"],
                "diff_ci95_low": desc["ci95_low"],
                "diff_ci95_high": desc["ci95_high"],
                "median_diff": desc["median"],
                "wins": int((d > 0).sum()),
                "losses": int((d < 0).sum()),
                "p_wilcoxon": wilcoxon_p(d),
            }
        )
    adj = holm_adjust({str(i): r["p_wilcoxon"] for i, r in enumerate(out)}) if out else {}
    for i, r in enumerate(out):
        r["p_holm"] = adj[str(i)]
    return out


def paired_between(
    variant: list[dict[str, Any]],
    base: list[dict[str, Any]],
    variant_label: str,
    base_label: str,
    metric: str = "accuracy",
) -> list[dict[str, Any]]:
    """The same method in two runs (e.g. augmentation on/off, two backbones), paired by seed.

    Pairs on (setting, method, seed), ignoring the backbone, so each side must hold a single
    backbone. Only seeds present in both runs are used. Holm over the whole family.
    """
    for side, rows in (("variant", variant), ("base", base)):
        if len({r["backbone"] for r in rows}) > 1:
            raise ValueError(f"{side} run has more than one backbone")
    va = _by([{**r, "backbone": ""} for r in variant], metric)
    ba = _by([{**r, "backbone": ""} for r in base], metric)
    out: list[dict[str, Any]] = []
    for key in sorted(set(va) & set(ba)):
        _, setting, method = key
        seeds = sorted(set(va[key]) & set(ba[key]))
        if not seeds:
            continue
        d = np.array([va[key][s] - ba[key][s] for s in seeds])
        desc = describe(d)
        out.append(
            {
                "setting": setting,
                "method": method,
                "variant": variant_label,
                "base": base_label,
                "n_seeds": len(seeds),
                "mean_diff": desc["mean"],
                "diff_ci95_low": desc["ci95_low"],
                "diff_ci95_high": desc["ci95_high"],
                "median_diff": desc["median"],
                "wins": int((d > 0).sum()),
                "losses": int((d < 0).sum()),
                "p_wilcoxon": wilcoxon_p(d),
            }
        )
    adj = holm_adjust({str(i): r["p_wilcoxon"] for i, r in enumerate(out)}) if out else {}
    for i, r in enumerate(out):
        r["p_holm"] = adj[str(i)]
    return out


# ------------------------------------------------------------------ continual records
def continual_rows(record: dict[str, Any]) -> list[dict[str, Any]]:
    ckpts = record["details"].get("init_checkpoints", {})
    rows = []
    for seed, strategies in record["details"]["per_seed"].items():
        for strat, v in strategies.items():
            rows.append(
                {
                    "run_id": record["run_id"],
                    "config": record["name"],
                    "seed": int(seed),
                    "strategy": strat,
                    "init_checkpoint": Path(ckpts[seed]).stem if seed in ckpts else "imagenet",
                    **{k: v["summary"][k] for k in sorted(v["summary"])},
                }
            )
    return rows


def checkpoint_effect(
    init_rows: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    metric: str = "final_acc",
) -> list[dict[str, Any]]:
    """H6 per strategy: effect of ProtoNet init vs ImageNet init, checkpoint as the unit."""
    base = {(r["strategy"], r["seed"]): r[metric] for r in base_rows}
    groups: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in init_rows:
        key = (r["strategy"], r["seed"])
        if key in base:
            groups[r["strategy"]][r["init_checkpoint"]].append(r[metric] - base[key])
    out: list[dict[str, Any]] = []
    for strat, per_ck in sorted(groups.items()):
        ck_means = [float(np.mean(v)) for v in per_ck.values()]
        all_d = np.concatenate([np.asarray(v) for v in per_ck.values()])
        k, n = len(per_ck), len(all_d)
        grand = float(all_d.mean())
        ss_between = sum(len(v) * (np.mean(v) - grand) ** 2 for v in per_ck.values())
        ss_within = sum(float(((np.asarray(v) - np.mean(v)) ** 2).sum()) for v in per_ck.values())
        ms_b = ss_between / (k - 1) if k > 1 else float("nan")
        ms_w = ss_within / (n - k) if n > k else float("nan")
        anova_p = float(stats.f.sf(ms_b / ms_w, k - 1, n - k)) if k > 1 and ms_w > 0 else None
        desc = describe(ck_means)
        out.append(
            {
                "strategy": strat,
                "metric": metric,
                "n_checkpoints": k,
                "n_runs": n,
                "mean_effect": desc["mean"],
                "ci95_low_over_checkpoints": desc["ci95_low"],
                "ci95_high_over_checkpoints": desc["ci95_high"],
                "checkpoints_positive": int(sum(m > 0 for m in ck_means)),
                "p_wilcoxon_checkpoints": wilcoxon_p(np.array(ck_means)) if k > 1 else None,
                "between_checkpoint_ms": ms_b,
                "within_checkpoint_ms": ms_w,
                "anova_p_checkpoint_differs": anova_p,
                "per_checkpoint_mean": dict(zip(per_ck, ck_means, strict=True)),
            }
        )
    adj = holm_adjust(
        {r["strategy"]: r["p_wilcoxon_checkpoints"] for r in out if r["p_wilcoxon_checkpoints"]}
    )
    for r in out:
        r["p_holm"] = adj.get(r["strategy"])
    return out


def write_csv(rows: list[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = [{k: v for k, v in r.items() if not isinstance(v, dict)} for r in rows]
    fields = list(dict.fromkeys(k for r in flat for k in r))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(flat)
    return path


# ------------------------------------------------------------------ fold-level inference
def fold_level_test(
    per_pair: dict[tuple[int, int], float], alpha_for_mde: float = 0.05
) -> dict[str, Any]:
    """Inference with the *fold* as the unit (docs/PREREGISTRATION.md §5).

    ``per_pair`` maps (fold, seed) -> paired difference (already averaged over the
    endpoint's episodes and settings). Differences are averaged over seeds within each fold;
    the test is a two-sided one-sample t-test on the fold means (df = folds - 1), which for
    balanced data equals the intercept test of a mixed model with a random fold intercept
    and seeds nested in folds. Also: exact sign-flip permutation p over folds, Cohen's d_z,
    95 % t-interval, wins, and the minimal detectable mean difference at ``alpha_for_mde``.
    """
    folds = sorted({f for f, _ in per_pair})
    fold_means = np.array([np.mean([v for (f, _), v in per_pair.items() if f == k]) for k in folds])
    n = len(fold_means)
    if n < 2:
        raise ValueError("need at least two folds")
    desc = describe(fold_means)
    sd = desc["std"]
    if sd == 0:
        t, p = (math.inf if desc["mean"] != 0 else 0.0), (0.0 if desc["mean"] != 0 else 1.0)
    else:
        res = stats.ttest_1samp(fold_means, 0.0)
        t, p = float(res.statistic), float(res.pvalue)
    signs = np.array(list(itertools.product((1, -1), repeat=n)))
    null = np.abs((signs * fold_means).mean(1))
    p_perm = float((null >= abs(fold_means.mean()) - 1e-12).mean())
    t_crit = float(stats.t.ppf(1 - alpha_for_mde / 2, n - 1))
    pairs = np.array(list(per_pair.values()))
    return {
        "n_folds": n,
        "n_pairs": len(pairs),
        "mean_diff": desc["mean"],
        "diff_ci95_low": desc["ci95_low"],
        "diff_ci95_high": desc["ci95_high"],
        "sd_between_folds": sd,
        "d_z": desc["mean"] / sd if sd > 0 else math.inf,
        "t": t,
        "p_t": p,
        "p_signflip": p_perm,
        "folds_favouring": int((fold_means > 0).sum()),
        "pairs_favouring": int((pairs > 0).sum()),
        "worst_fold": float(fold_means.min()),
        "best_fold": float(fold_means.max()),
        "per_fold": {str(k): float(v) for k, v in zip(folds, fold_means, strict=True)},
        "mde_at_alpha": t_crit * sd / math.sqrt(n),
        "alpha_for_mde": alpha_for_mde,
    }


def holm_family(results: dict[str, dict[str, Any]], key: str = "p_t") -> dict[str, dict[str, Any]]:
    """Add ``p_holm`` (Holm over exactly the given comparisons) to every result."""
    adj = holm_adjust({name: r[key] for name, r in results.items()})
    return {name: {**r, "p_holm": adj[name]} for name, r in results.items()}
