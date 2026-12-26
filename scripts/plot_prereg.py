"""Figures for the registered fold study, drawn from finished run records only.

Re-runnable while the queue progresses: every title states how many of the 5 folds are
present, and figures whose runs do not exist yet are skipped (and said to be skipped).

    uv run python scripts/plot_prereg.py            # -> docs/figures/prereg/
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from analyze_prereg import BB, FOLDS, accuracies, paired, primary_specs, run_family  # noqa: E402

from fscl.viz.report import (  # noqa: E402
    MARKERS,
    PALETTE,
    TEXT,
    _style,
    latest,
    plt,
)

OUT = ROOT / "docs/figures/prereg"
META = ("protonet_meta", "maml", "fomaml", "anil")
ARMS = ("simpleshot", "ncp_global", "ncp_center", "ncp_weight", "ncp")
SETTINGS = ("5w1s", "5w5s", "wc4w1s", "wc4w5s", "wc4w10s")


def save(fig: Any, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.set_layout_engine("constrained")
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)


def primary_figure() -> None:
    """Per-fold paired differences for P1-P5; mean and 95% t-interval once 2+ folds exist."""
    specs = primary_specs()
    fam = run_family(specs)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    present: set[int] = set()
    for i, (name, a_run, a, b_run, b, settings) in enumerate(specs):
        by_fold: dict[int, list[float]] = defaultdict(list)
        for (k, _), d in paired(a_run, a, b_run, b, settings).items():
            by_fold[k].append(100 * d)
        present |= set(by_fold)
        means = [float(np.mean(v)) for v in by_fold.values()]
        ax.scatter(means, [i] * len(means), s=42, color="#9c9c9c", zorder=3)
        r = fam[name]
        if "mean_diff" in r:
            lo, mid, hi = (100 * r[x] for x in ("diff_ci95_low", "mean_diff", "diff_ci95_high"))
            ax.plot([lo, hi], [i - 0.22] * 2, color=PALETTE[0], lw=2)
            ax.scatter([mid], [i - 0.22], s=64, color=PALETTE[0], marker="D", zorder=4)
    ax.axvline(0, color=TEXT, lw=1)
    _style(ax, "", "accuracy difference (points)", "")
    fig.suptitle(
        f"Primary comparisons, within-product 1+5 shot, novel products ({len(present)} of 5 folds)"
        "\ngrey: fold means; blue: mean over folds with 95% interval (needs 2+ folds)",
        x=0.01,
        ha="left",
        fontsize=11,
        color=TEXT,
    )
    ax.set_yticks(range(len(specs)), [s[0] for s in specs])
    ax.set_ylim(len(specs) - 0.5, -0.6)
    save(fig, "primary_fold_differences")


def ablation_figure() -> None:
    """Each NCP arm minus the plain frozen prototypes, by setting, averaged over folds."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, bb in zip(axes, BB, strict=True):
        n = {}
        for j, arm in enumerate(ARMS):
            ys = []
            for st in SETTINGS:
                d = paired(f"ncp_{bb}", arm, f"ncp_{bb}", "protonet_frozen", (st,))
                folds = sorted({k for k, _ in d})
                n[st] = len(folds)
                per_fold = [np.mean([v for (k, _), v in d.items() if k == f]) for f in folds]
                ys.append(100 * float(np.mean(per_fold)) if per_fold else np.nan)
            x = np.arange(len(SETTINGS)) + (j - 2) * 0.13
            ax.scatter(x, ys, s=52, color=PALETTE[j], marker=MARKERS[j], label=arm, zorder=3)
        ax.axhline(0, color=TEXT, lw=1)
        _style(ax, BB[bb], "", "points vs protonet_frozen")
        ax.set_xticks(range(len(SETTINGS)), [f"{s}\n({n[s]} of 5 folds)" for s in SETTINGS])
    axes[1].set_ylabel("")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5, frameon=False
    )
    save(fig, "ncp_ablation")


def _train(run: str) -> list[tuple[int, str, dict[str, Any]]]:
    rec = latest("fewshot", run)
    if rec is None:
        return []
    return [
        (int(seed), m, info)
        for res in rec["details"]["per_seed"].values()
        for seed, ms in res["train"].items()
        for m, info in ms.items()
    ]


def training_figure() -> None:
    """Meta-training loss and validation accuracy; one line per fold (mean over seeds)."""
    curves: dict[tuple[str, int, str], dict[int, list[float]]] = {}
    for k in FOLDS:
        for _, m, info in _train(f"fold_resnet_f{k}"):
            if m not in META:
                continue
            for h in info["history"]:
                for key in ("val_acc", "train_loss"):
                    if key in h:
                        c = curves.setdefault((m, k, key), defaultdict(list))
                        c[h["iteration"]].append(h[key])
    if not curves:
        print("skipped training_curves (no finished fold_resnet run)")
        return
    folds = sorted({k for _, k, _ in curves})
    fig, axes = plt.subplots(2, len(META), figsize=(13, 5.6), sharex=True, sharey="row")
    for col, m in enumerate(META):
        for row, (key, lab) in enumerate(
            (("val_acc", "validation accuracy"), ("train_loss", "training loss"))
        ):
            ax = axes[row][col]
            for k in folds:
                c = curves.get((m, k, key), {})
                xs = sorted(c)
                ys = [float(np.mean(c[x])) for x in xs]
                ax.plot(xs, ys, color=PALETTE[k], marker=MARKERS[k], ms=5, lw=2, label=f"fold {k}")
            _style(ax, m if row == 0 else "", "iteration" if row else "", "" if col else lab)
    fig.suptitle(
        f"ResNet-18 meta-training, mean over seeds ({len(folds)} of 5 folds); "
        "iteration 0 = untrained",
        x=0.01,
        ha="left",
        fontsize=11,
        color=TEXT,
    )
    if len(folds) > 1:
        fig.legend(
            *axes[0][0].get_legend_handles_labels(),
            loc="outside lower center",
            ncol=len(folds),
            frameon=False,
        )
    save(fig, "training_curves")


def convergence_figure() -> None:
    """DINO MAML: validation curve per seed, and novel-class accuracy by training budget."""
    rec = latest("fewshot", "dino_maml_convergence")
    if rec is None:
        print("skipped dino_maml_convergence (run not finished)")
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4))
    for seed, m, info in _train("dino_maml_convergence"):
        if m == "maml":
            h = [(x["iteration"], x["val_acc"]) for x in info["history"] if "val_acc" in x]
            a.plot(*zip(*h, strict=True), color=PALETTE[seed], lw=2, label=f"seed {seed}")
    _style(a, "DINO MAML validation accuracy", "iteration", "validation accuracy")
    a.legend(frameon=False)
    metrics = next(iter(rec["metrics"].values()))
    for j, (st, ms) in enumerate(metrics.items()):
        pts = sorted((int(m.split("@")[1]), v["mean"]) for m, v in ms.items() if "@" in m)
        if pts:
            b.plot(*zip(*pts, strict=True), color=PALETTE[j], marker=MARKERS[j], lw=2, label=st)
    _style(b, "Novel-class accuracy by budget", "training budget (iterations)", "accuracy")
    fig.legend(*b.get_legend_handles_labels(), loc="outside lower right", ncol=6, frameon=False)
    save(fig, "dino_maml_convergence")


def selection_table() -> None:
    """How often each meta-learner kept its untrained initial weights, per fold."""
    out = ROOT / "results/analysis/prereg/checkpoint_selection.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in [f"fold_resnet_f{k}" for k in FOLDS] + ["dino_maml_convergence"]:
        by: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for _, m, info in _train(run):
            by[m].append(info)
        for m, infos in by.items():
            rows.append(
                {
                    "run": run,
                    "method": m,
                    "seeds": len(infos),
                    "kept_untrained": sum(i["best_iteration"] == 0 for i in infos),
                    "best_iterations": " ".join(str(i["best_iteration"]) for i in infos),
                }
            )
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=["run", "method", "seeds", "kept_untrained", "best_iterations"]
        )
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"  {r['run']:24} {r['method']:16} untrained {r['kept_untrained']}/{r['seeds']}")


def main() -> None:
    if not accuracies("ncp_resnet"):
        print("no finished fold runs")
        return
    primary_figure()
    ablation_figure()
    training_figure()
    convergence_figure()
    selection_table()


if __name__ == "__main__":
    main()
